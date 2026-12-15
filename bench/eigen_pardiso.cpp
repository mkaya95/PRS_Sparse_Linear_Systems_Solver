// Compiled against MKL when CMake was given SSOLVE_MKL_DIR, and a stub otherwise.
#include "direct_solvers.hpp"

#ifdef SSOLVE_HAVE_MKL
#include <mkl_service.h>

#include <Eigen/PardisoSupport>

#include "eigen_sparse.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"
#endif

using namespace ssolve;

namespace ssolve_bench {

#ifdef SSOLVE_HAVE_MKL

namespace {

// MKL must share GCC's OpenMP runtime: its default, Intel's, would be a second one in this process.
// Only takes effect before the first other MKL call.
void use_threads() {
  static const int once = mkl_set_threading_layer(MKL_THREADING_GNU);
  (void)once;
  mkl_set_dynamic(0);
  mkl_set_num_threads(max_threads());
}

}  // namespace

bool pardiso_available() { return true; }

std::string mkl_version() {
  use_threads();
  MKLVersion version;
  mkl_get_version(&version);
  return std::to_string(version.MajorVersion) + "." + std::to_string(version.MinorVersion) + "." +
         std::to_string(version.UpdateVersion);
}

template <class Scalar>
DirectRun eigen_pardiso(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x, PardisoOrdering ordering) {
  using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
  use_threads();
  Eigen::setNbThreads(max_threads());
  DirectRun run;
  const double start = wall_seconds();
  const EigenSparse<Scalar> matrix = to_eigen(a);
  Eigen::PardisoLLT<EigenSparse<Scalar>, Eigen::Lower> solver;
  if (ordering == PardisoOrdering::MinimumDegree) solver.pardisoParameterArray()[1] = 0;
  solver.analyzePattern(matrix);
  const double analyzed = wall_seconds();
  run.analyze_s = analyzed - start;
  if (solver.info() != Eigen::Success) {
    run.status = "failed";
    run.reason = "Eigen::PardisoLLT failed in the analysis";
    return run;
  }
  solver.factorize(matrix);
  const double factorized = wall_seconds();
  run.factor_s = factorized - analyzed;
  if (solver.info() != Eigen::Success) {
    run.status = "not_positive_definite";
    run.reason = "Eigen::PardisoLLT reports a numerical issue";
    return run;
  }
  Eigen::Map<Vector>(x, a.n) = solver.solve(Eigen::Map<const Vector>(b, a.n));
  run.solve_s = wall_seconds() - factorized;
  run.nnz_l = solver.pardisoParameterArray()[17];
  run.flops = 1e6 * solver.pardisoParameterArray()[18];
  return run;
}

#else

bool pardiso_available() { return false; }
std::string mkl_version() { return ""; }

template <class Scalar>
DirectRun eigen_pardiso(const LowerCsc<Scalar>&, const Scalar*, Scalar*, PardisoOrdering) {
  DirectRun run;
  run.status = "skipped";
  run.reason = "this build has no Intel MKL; configure with -DSSOLVE_MKL_DIR=<folder with include and lib>";
  return run;
}

#endif

template DirectRun eigen_pardiso(const LowerCsc<double>&, const double*, double*, PardisoOrdering);
template DirectRun eigen_pardiso(const LowerCsc<Complex>&, const Complex*, Complex*, PardisoOrdering);

}  // namespace ssolve_bench
