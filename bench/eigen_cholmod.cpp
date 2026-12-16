// Compiled against CHOLMOD when CMake was given SSOLVE_CHOLMOD_DIR, and a stub otherwise.
#include "direct_solvers.hpp"

#ifdef SSOLVE_HAVE_CHOLMOD
#include <Eigen/CholmodSupport>

#include "eigen_sparse.hpp"
#include "mkl_threads.hpp"
#include "ssolve/timer.hpp"
#endif

using namespace ssolve;

namespace ssolve_bench {

#ifdef SSOLVE_HAVE_CHOLMOD

namespace {

// Eigen's class, with what else its factor says.
template <class Scalar>
class Solver : public Eigen::CholmodDecomposition<EigenSparse<Scalar>, Eigen::Lower> {
 public:
  explicit Solver(CholmodOrdering ordering) {
    cholmod_common& options = this->cholmod();
    options.print = 0;  // an error for a matrix that is not positive definite. The status says it already
    if (ordering == CholmodOrdering::MinimumDegree) {
      options.nmethods = 1;
      options.method[0].ordering = CHOLMOD_AMD;
    }
  }

  bool analyzed() const { return this->m_cholmodFactor != nullptr; }

  // With dense blocks: those of L, the largest update matrix, and the list of rows. Otherwise the entries of L.
  std::int64_t peak_bytes() {
    const cholmod_factor& factor = *this->m_cholmodFactor;
    if (factor.is_super == 0) return static_cast<std::int64_t>(this->cholmod().lnz * (sizeof(Scalar) + sizeof(int)));
    return static_cast<std::int64_t>((factor.xsize + factor.maxcsize) * sizeof(Scalar) + factor.ssize * sizeof(int));
  }

  // Without dense blocks CHOLMOD computes L·D·Lᴴ, which also exists for some indefinite matrices.
  bool is_positive() const {
    const cholmod_factor& factor = *this->m_cholmodFactor;
    if (factor.is_super != 0 || factor.is_ll != 0) return true;
    const int* const start = static_cast<const int*>(factor.p);
    const Scalar* const value = static_cast<const Scalar*>(factor.x);
    for (std::size_t j = 0; j < factor.n; ++j) {
      if (!(Eigen::numext::real(value[start[j]]) > 0.0)) return false;
    }
    return true;
  }
};

}  // namespace

bool cholmod_available() { return true; }

std::string cholmod_version() {
  return std::to_string(CHOLMOD_MAIN_VERSION) + "." + std::to_string(CHOLMOD_SUB_VERSION) + "." +
         std::to_string(CHOLMOD_SUBSUB_VERSION);
}

template <class Scalar>
DirectRun eigen_cholmod(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x, CholmodOrdering ordering) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  use_mkl_threads();
  Eigen::setNbThreads(max_threads());
  DirectRun run;
  const EigenSparse<Scalar> matrix = to_eigen(a);
  const double start = wall_seconds();
  Solver<Scalar> solver(ordering);
  solver.analyzePattern(matrix);
  const double analyzed = wall_seconds();
  run.analyze_s = analyzed - start;
  if (!solver.analyzed()) {
    run.status = "failed";
    run.reason = "CHOLMOD failed in the analysis";
    return run;
  }
  run.nnz_l = static_cast<std::int64_t>(solver.cholmod().lnz);
  run.flops = solver.cholmod().fl * (sizeof(Scalar) == sizeof(Complex) ? 4.0 : 1.0);
  solver.factorize(matrix);
  const double factorized = wall_seconds();
  run.factor_s = factorized - analyzed;
  if (solver.cholmod().status == CHOLMOD_OUT_OF_MEMORY || solver.cholmod().status == CHOLMOD_TOO_LARGE) {
    run.status = "failed";
    run.reason = "CHOLMOD ran out of memory";
    return run;
  }
  if (solver.info() != Eigen::Success || !solver.is_positive()) {
    run.status = "not_positive_definite";
    run.reason = "Eigen::CholmodDecomposition reports a numerical issue";
    return run;
  }
  Eigen::Map<Vector>(x, a.n) = solver.solve(Eigen::Map<const Vector>(b, a.n));
  run.solve_s = wall_seconds() - factorized;
  return run;
}

template <class Scalar>
std::int64_t cholmod_peak_bytes(const LowerCsc<Scalar>& a, CholmodOrdering ordering) {
  use_mkl_threads();
  const EigenSparse<Scalar> matrix = to_eigen(a);
  Solver<Scalar> solver(ordering);
  solver.analyzePattern(matrix);
  return solver.analyzed() ? solver.peak_bytes() : 0;
}

#else

bool cholmod_available() { return false; }
std::string cholmod_version() { return ""; }

template <class Scalar>
DirectRun eigen_cholmod(const LowerCsc<Scalar>&, const Scalar*, Scalar*, CholmodOrdering) {
  DirectRun run;
  run.status = "skipped";
  run.reason = "this build has no CHOLMOD; configure with -DSSOLVE_CHOLMOD_DIR=<folder with include and lib>";
  return run;
}

template <class Scalar>
std::int64_t cholmod_peak_bytes(const LowerCsc<Scalar>&, CholmodOrdering) {
  return 0;
}

#endif

template std::int64_t cholmod_peak_bytes(const LowerCsc<double>&, CholmodOrdering);
template std::int64_t cholmod_peak_bytes(const LowerCsc<Complex>&, CholmodOrdering);
template DirectRun eigen_cholmod(const LowerCsc<double>&, const double*, double*, CholmodOrdering);
template DirectRun eigen_cholmod(const LowerCsc<Complex>&, const Complex*, Complex*, CholmodOrdering);

}  // namespace ssolve_bench
