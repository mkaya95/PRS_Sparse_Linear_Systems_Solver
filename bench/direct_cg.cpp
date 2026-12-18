// The conjugate gradient entries of the comparison: what the iterative method does on the same systems.
//
// Our CG works on real matrices, so a complex Hermitian A = B + iC is given to it as the real matrix of twice
// the size
//
//      [ B  -C ]
//      [ C   B ]      with the two rows and columns of every unknown next to each other.
//
// It is symmetric positive definite whenever A is. Eigen's CG works on the complex matrix itself.
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseCore>
#include <algorithm>
#include <limits>
#include <stdexcept>

#include "direct_solvers.hpp"
#include "eigen_sparse.hpp"
#include "registry.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"

using namespace ssolve;

namespace ssolve_bench {

namespace {

constexpr double kTolerance = 1e-10;

// Real numbers per unknown.
template <class Scalar>
constexpr Index kParts = sizeof(Scalar) / sizeof(double);

// Writes entry (i, j) = v of A as the rows of the real form. put(row, column, value) is called in ascending
// order of columns within each row.
template <class Put>
void real_entries(Index i, Index j, double v, const Put& put) {
  put(i, j, v);
}
template <class Put>
void real_entries(Index i, Index j, Complex v, const Put& put) {
  put(2 * i, 2 * j, v.real());
  put(2 * i, 2 * j + 1, -v.imag());
  put(2 * i + 1, 2 * j, v.imag());
  put(2 * i + 1, 2 * j + 1, v.real());
}
double conjugate(double v) { return v; }
Complex conjugate(Complex v) { return std::conj(v); }

// The whole matrix by rows, in real form, from its lower triangle by columns.
template <class Scalar>
CsrMatrix real_form(const LowerCsc<Scalar>& a) {
  constexpr Index parts = kParts<Scalar>;
  if (a.n > std::numeric_limits<Index>::max() / parts) throw std::runtime_error("the matrix is too large for CG");
  const Index rows = a.n * parts;
  CsrMatrix m;
  m.n_rows = m.n_cols = rows;
  m.row_ptr = AlignedArray<std::int64_t>(static_cast<std::size_t>(rows) + 1);
  std::fill(m.row_ptr.data(), m.row_ptr.data() + rows + 1, 0);
  const auto for_entries = [&](const auto& put) {
    // Row i first gets its entries left of the diagonal, as their columns j < i come first, then the
    // diagonal and the ones right of it, when column i itself is visited.
    for (Index j = 0; j < a.n; ++j) {
      for (std::int64_t p = a.col_ptr[j]; p < a.col_ptr[j + 1]; ++p) {
        real_entries(j, a.row[p], conjugate(a.val[p]), put);
        if (a.row[p] != j) real_entries(a.row[p], j, a.val[p], put);
      }
    }
  };
  for_entries([&](Index i, Index, double) { ++m.row_ptr[i + 1]; });
  for (Index i = 0; i < rows; ++i) m.row_ptr[i + 1] += m.row_ptr[i];
  const std::size_t nnz = static_cast<std::size_t>(m.row_ptr[rows]);
  m.col = AlignedArray<Index>(nnz);
  m.val = AlignedArray<double>(nnz);
  std::vector<std::int64_t> next(m.row_ptr.data(), m.row_ptr.data() + rows);
  for_entries([&](Index i, Index j, double v) {
    m.col[next[i]] = j;
    m.val[next[i]++] = v;
  });
  return m;
}

}  // namespace

namespace {

// Eigen's CG on the whole matrix by rows, the one layout whose product Eigen runs on several threads.
template <class Scalar, class Preconditioner>
DirectRun eigen_cg_with(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  using RowMajor = Eigen::SparseMatrix<Scalar, Eigen::RowMajor, int>;
  Eigen::setNbThreads(max_threads());
  DirectRun run;
  const double start = wall_seconds();
  const RowMajor matrix = to_eigen(a).template selfadjointView<Eigen::Lower>();
  Eigen::ConjugateGradient<RowMajor, Eigen::Lower | Eigen::Upper, Preconditioner> solver;
  solver.setTolerance(kTolerance);
  solver.setMaxIterations(2 * static_cast<Eigen::Index>(a.n));
  solver.compute(matrix);
  const double ready = wall_seconds();
  if (solver.preconditioner().info() != Eigen::Success) {
    run.analyze_s = ready - start;
    run.status = "failed";
    run.reason = "the preconditioner could not be computed";
    return run;
  }
  Eigen::Map<Vector>(x, a.n) = solver.solve(Eigen::Map<const Vector>(b, a.n));
  run.solve_s = wall_seconds() - ready;
  run.analyze_s = ready - start;
  run.iterations = solver.iterations() + (solver.info() == Eigen::Success ? 1 : 0);  // as in eigen_solvers.cpp
  if (solver.info() != Eigen::Success) {
    run.status = "not_converged";
    run.reason = "no convergence to 1e-10 in 2n iterations";
  }
  return run;
}

}  // namespace

template <class Scalar>
DirectRun eigen_cg(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return eigen_cg_with<Scalar, Eigen::DiagonalPreconditioner<Scalar>>(a, b, x);
}

// Eigen's incomplete Cholesky keeps as many entries per column of L as A has (Lin and Moré), after AMD, and
// raises a diagonal shift until the factor exists. It is computed and applied on one thread.
template <class Scalar>
DirectRun eigen_cg_ic(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return eigen_cg_with<Scalar, Eigen::IncompleteCholesky<Scalar, Eigen::Lower, Eigen::AMDOrdering<int>>>(a, b, x);
}

// One of our CG variants from registry.hpp on the real form of A.
template <class Scalar>
DirectRun our_variant(const char* variant, const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  DirectRun run;
  const double start = wall_seconds();
  const CsrMatrix matrix = real_form(a);
  const double converted = wall_seconds() - start;
  SolveOptions options;
  options.tol = kTolerance;
  options.max_iterations = 2 * static_cast<std::int64_t>(a.n);
  const SolveResult result =
      find_solver(variant).run(matrix, reinterpret_cast<const double*>(b), reinterpret_cast<double*>(x), options);
  run.analyze_s = converted + result.setup_seconds;
  run.solve_s = result.solve_seconds;
  run.iterations = result.spmv_count;
  if (result.status == SolveStatus::MaxIterations) {
    run.status = "not_converged";
    run.reason = "no convergence to 1e-10 in 2n iterations";
  } else if (result.status != SolveStatus::Converged) {
    run.status = "failed";
    run.reason = result.detail;
  }
  return run;
}

// With one thread our CG is the sequential code, with no OpenMP in it, and with more the OpenMP code, as the
// comparison has Eigen and ours each without threads and with them. On a small matrix the OpenMP code on one
// thread still pays for its parallel regions, which the sequential one does not.
template <class Scalar>
DirectRun our_cg(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return our_variant(max_threads() > 1 ? "ours-omp-jacobi" : "ours-jacobi", a, b, x);
}

template <class Scalar>
DirectRun our_cg_ic0(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return our_variant(max_threads() > 1 ? "ours-omp-rcm-ic0" : "ours-rcm-ic0", a, b, x);
}

// One block per thread, so with one thread it is IC(0) of the whole matrix.
template <class Scalar>
DirectRun our_cg_bj(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return our_variant(max_threads() > 1 ? "ours-bj-rcm-ic0" : "ours-rcm-ic0", a, b, x);
}

template DirectRun eigen_cg(const LowerCsc<double>&, const double*, double*);
template DirectRun eigen_cg(const LowerCsc<Complex>&, const Complex*, Complex*);
template DirectRun eigen_cg_ic(const LowerCsc<double>&, const double*, double*);
template DirectRun eigen_cg_ic(const LowerCsc<Complex>&, const Complex*, Complex*);
template DirectRun our_cg(const LowerCsc<double>&, const double*, double*);
template DirectRun our_cg(const LowerCsc<Complex>&, const Complex*, Complex*);
template DirectRun our_cg_ic0(const LowerCsc<double>&, const double*, double*);
template DirectRun our_cg_ic0(const LowerCsc<Complex>&, const Complex*, Complex*);
template DirectRun our_cg_bj(const LowerCsc<double>&, const double*, double*);
template DirectRun our_cg_bj(const LowerCsc<Complex>&, const Complex*, Complex*);

}  // namespace ssolve_bench
