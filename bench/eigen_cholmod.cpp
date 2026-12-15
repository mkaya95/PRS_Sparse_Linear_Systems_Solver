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

// Eigen's class, with the sizes CHOLMOD's analysis found.
template <class Scalar>
class Supernodal : public Eigen::CholmodSupernodalLLT<EigenSparse<Scalar>, Eigen::Lower> {
 public:
  // CHOLMOD prints an error for a matrix that is not positive definite. The status says it already.
  Supernodal() { this->cholmod().print = 0; }

  // The blocks of L, the largest update matrix, and the list of rows.
  std::int64_t peak_bytes() const {
    const cholmod_factor& factor = *this->m_cholmodFactor;
    return static_cast<std::int64_t>((factor.xsize + factor.maxcsize) * sizeof(Scalar) + factor.ssize * sizeof(int));
  }
  bool analyzed() const { return this->m_cholmodFactor != nullptr; }
};

}  // namespace

bool cholmod_available() { return true; }

std::string cholmod_version() {
  return std::to_string(CHOLMOD_MAIN_VERSION) + "." + std::to_string(CHOLMOD_SUB_VERSION) + "." +
         std::to_string(CHOLMOD_SUBSUB_VERSION);
}

template <class Scalar>
DirectRun eigen_cholmod(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  use_mkl_threads();
  Eigen::setNbThreads(max_threads());
  DirectRun run;
  const double start = wall_seconds();
  const EigenSparse<Scalar> matrix = to_eigen(a);
  Supernodal<Scalar> solver;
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
  if (solver.info() != Eigen::Success) {
    run.status = "not_positive_definite";
    run.reason = "Eigen::CholmodSupernodalLLT reports a numerical issue";
    return run;
  }
  Eigen::Map<Vector>(x, a.n) = solver.solve(Eigen::Map<const Vector>(b, a.n));
  run.solve_s = wall_seconds() - factorized;
  return run;
}

template <class Scalar>
std::int64_t cholmod_peak_bytes(const LowerCsc<Scalar>& a) {
  use_mkl_threads();
  const EigenSparse<Scalar> matrix = to_eigen(a);
  Supernodal<Scalar> solver;
  solver.analyzePattern(matrix);
  return solver.analyzed() ? solver.peak_bytes() : 0;
}

#else

bool cholmod_available() { return false; }
std::string cholmod_version() { return ""; }

template <class Scalar>
DirectRun eigen_cholmod(const LowerCsc<Scalar>&, const Scalar*, Scalar*) {
  DirectRun run;
  run.status = "skipped";
  run.reason = "this build has no CHOLMOD; configure with -DSSOLVE_CHOLMOD_DIR=<folder with include and lib>";
  return run;
}

template <class Scalar>
std::int64_t cholmod_peak_bytes(const LowerCsc<Scalar>&) {
  return 0;
}

#endif

template std::int64_t cholmod_peak_bytes(const LowerCsc<double>&);
template std::int64_t cholmod_peak_bytes(const LowerCsc<Complex>&);
template DirectRun eigen_cholmod(const LowerCsc<double>&, const double*, double*);
template DirectRun eigen_cholmod(const LowerCsc<Complex>&, const Complex*, Complex*);

}  // namespace ssolve_bench
