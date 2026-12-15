#include <Eigen/SparseCholesky>

#include "direct_solvers.hpp"
#include "eigen_sparse.hpp"
#include "ssolve/timer.hpp"

using namespace ssolve;

namespace ssolve_bench {

namespace {

// with_ones: the factor is stored without its diagonal of ones, as L·D·Lᴴ is. They are counted all the same,
// so that the sizes compare with L·Lᴴ.
template <class Solver, class Scalar, class IsPositive>
DirectRun run_simplicial(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x, bool with_ones,
                         const IsPositive& is_positive) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  Eigen::setNbThreads(1);
  DirectRun run;
  const double start = wall_seconds();
  const EigenSparse<Scalar> matrix = to_eigen(a);
  Solver solver;
  solver.analyzePattern(matrix);
  const double analyzed = wall_seconds();
  solver.factorize(matrix);
  const double factorized = wall_seconds();
  run.analyze_s = analyzed - start;
  run.factor_s = factorized - analyzed;
  if (solver.info() != Eigen::Success || !is_positive(solver)) {
    run.status = "not_positive_definite";
    run.reason = "Eigen reports a numerical issue";
    return run;
  }
  Eigen::Map<Vector>(x, a.n) = solver.solve(Eigen::Map<const Vector>(b, a.n));
  run.solve_s = wall_seconds() - factorized;

  // Σ (entries of column j of L)² multiply-adds, the usual count for L·Lᴴ. A complex one is 4 real ones.
  const auto& factor = solver.matrixL().nestedExpression();
  for (Index j = 0; j < a.n; ++j) {
    const double count =
        static_cast<double>(factor.outerIndexPtr()[j + 1] - factor.outerIndexPtr()[j]) + (with_ones ? 1.0 : 0.0);
    run.nnz_l += static_cast<std::int64_t>(count);
    run.flops += count * count;
  }
  if (sizeof(Scalar) == sizeof(Complex)) run.flops *= 4.0;
  return run;
}

}  // namespace

template <class Scalar>
DirectRun eigen_simplicial(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  using Solver = Eigen::SimplicialLLT<EigenSparse<Scalar>, Eigen::Lower>;
  return run_simplicial<Solver>(a, b, x, false, [](const Solver&) { return true; });
}

template <class Scalar>
DirectRun eigen_ldlt(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  using Solver = Eigen::SimplicialLDLT<EigenSparse<Scalar>, Eigen::Lower>;
  return run_simplicial<Solver>(a, b, x, true,
                                [](const Solver& s) { return s.vectorD().real().minCoeff() > 0.0; });
}

template DirectRun eigen_simplicial(const LowerCsc<double>&, const double*, double*);
template DirectRun eigen_simplicial(const LowerCsc<Complex>&, const Complex*, Complex*);
template DirectRun eigen_ldlt(const LowerCsc<double>&, const double*, double*);
template DirectRun eigen_ldlt(const LowerCsc<Complex>&, const Complex*, Complex*);

}  // namespace ssolve_bench
