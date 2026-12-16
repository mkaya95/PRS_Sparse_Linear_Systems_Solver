// The comparison with Eigen in one file, to read and to run on its own.
//
//   check_against_eigen MATRIX [THREADS]
//
// Every solver is called the way its documentation shows: compute(A), then solve(b). None of the code of the larger
// benchmark (apps/bench_direct.cpp, scripts/compare.py) is used, so the two check each other. Eigen computes the
// residual of every solution, ours included. The solvers take turns and the fastest round of each counts, so that
// nothing depends on which one ran while the processor was warm or busy.
#include <Eigen/SparseCholesky>
#ifdef SSOLVE_HAVE_CHOLMOD
#include <Eigen/CholmodSupport>
#endif
#ifdef SSOLVE_HAVE_MKL
#include <Eigen/PardisoSupport>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "mkl_threads.hpp"
#include "ssolve/cholesky.hpp"
#include "ssolve/hpd_input.hpp"
#include "ssolve/threads.hpp"

namespace {

constexpr int kRounds = 10;
constexpr double kEnoughSeconds = 60.0;  // no new round after this

template <class Scalar>
using Matrix = Eigen::SparseMatrix<Scalar>;
template <class Scalar>
using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;

double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class Solver, class Scalar>
Vector<Scalar> solve_with_eigen(const Matrix<Scalar>& A, const Vector<Scalar>& b) {
  Solver solver;
  solver.compute(A);
  return solver.solve(b);
}

// Our solver reads the same three arrays of the lower triangle.
template <class Scalar>
Vector<Scalar> solve_with_ours(const ssolve::LowerCsc<Scalar>& a, const Vector<Scalar>& b) {
  ssolve::CholeskyOptions options;
  options.parallel = ssolve::max_threads() > 1;
  ssolve::Cholesky<Scalar> solver;
  solver.analyze(a, options);
  solver.factorize(a);
  Vector<Scalar> x(a.n);
  solver.solve(b.data(), x.data());
  return x;
}

template <class Scalar>
void compare(const ssolve::LowerCsc<Scalar>& a, int threads) {
  const std::vector<int> starts(a.col_ptr.begin(), a.col_ptr.end());
  const Matrix<Scalar> A =
      Eigen::Map<const Matrix<Scalar>>(a.n, a.n, a.nnz(), starts.data(), a.row.data(), a.val.data());
  const std::vector<Scalar> known = ssolve::known_solution<Scalar>(a.n);
  const Vector<Scalar> b =
      A.template selfadjointView<Eigen::Lower>() * Eigen::Map<const Vector<Scalar>>(known.data(), a.n);

  struct Entry {
    const char* name;
    std::function<Vector<Scalar>()> solve;
    double fastest = 0.0;
    double residual = 0.0;
  };
  std::vector<Entry> entries;
  entries.push_back({"Eigen::SimplicialLLT",
                     [&] { return solve_with_eigen<Eigen::SimplicialLLT<Matrix<Scalar>>>(A, b); }});
  entries.push_back({"Eigen::SimplicialLDLT",
                     [&] { return solve_with_eigen<Eigen::SimplicialLDLT<Matrix<Scalar>>>(A, b); }});
#ifdef SSOLVE_HAVE_CHOLMOD
  entries.push_back({"Eigen::CholmodDecomposition",
                     [&] { return solve_with_eigen<Eigen::CholmodDecomposition<Matrix<Scalar>, Eigen::Lower>>(A, b); }});
#endif
#ifdef SSOLVE_HAVE_MKL
  entries.push_back({"Eigen::PardisoLLT",
                     [&] { return solve_with_eigen<Eigen::PardisoLLT<Matrix<Scalar>, Eigen::Lower>>(A, b); }});
#endif
  entries.push_back({"ssolve::Cholesky (nas)", [&] { return solve_with_ours(a, b); }});

  const double start = seconds();
  int rounds = 0;
  while (rounds < kRounds && (rounds == 0 || seconds() - start < kEnoughSeconds)) {
    for (Entry& entry : entries) {
      const double before = seconds();
      const Vector<Scalar> x = entry.solve();
      const double took = seconds() - before;
      entry.fastest = rounds == 0 ? took : std::min(entry.fastest, took);
      entry.residual = (b - A.template selfadjointView<Eigen::Lower>() * x).norm() / b.norm();
    }
    ++rounds;
  }

  std::printf("red %d, nenula %lld, %s, niti: %d, krugova: %d\n\n", a.n, static_cast<long long>(a.nnz_full()),
              sizeof(Scalar) == sizeof(double) ? "realna" : "kompleksna", threads, rounds);
  std::printf("%-30s %12s %12s\n", "solver", "vrijeme", "ostatak");
  for (const Entry& entry : entries) {
    std::printf("%-30s %9.2f ms %12.1e\n", entry.name, entry.fastest * 1e3, entry.residual);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::fprintf(stderr, "usage: check_against_eigen MATRIX [THREADS]\n");
    return 1;
  }
  try {
    const int threads = argc == 3 ? std::atoi(argv[2]) : 1;
    ssolve::set_threads(threads);
    ssolve_bench::use_mkl_threads();
    const ssolve::HpdInput input = ssolve::load_hpd_input(argv[1]);
    std::printf("%s: ", ssolve::hpd_display_name(argv[1]).c_str());
    if (input.is_complex) {
      compare(input.complex, threads);
    } else {
      compare(input.real, threads);
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
  return 0;
}
