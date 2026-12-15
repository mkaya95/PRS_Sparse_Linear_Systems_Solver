#include "direct_solvers.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"

using namespace ssolve;

namespace ssolve_bench {

template <class Scalar>
DirectRun our_cholesky(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x, FactorKind kind) {
  DirectRun run;
  Cholesky<Scalar> solver;
  const double start = wall_seconds();
  solver.analyze(a, {kind, max_threads() > 1});
  const double analyzed = wall_seconds();
  run.analyze_s = analyzed - start;
  run.nnz_l = solver.stats().nnz_l;
  run.flops = solver.stats().flops;
  try {
    solver.factorize(a);
  } catch (const NotPositiveDefinite& e) {
    run.status = "not_positive_definite";
    run.reason = e.what();
    return run;
  }
  const double factorized = wall_seconds();
  run.factor_s = factorized - analyzed;
  solver.solve(b, x);
  run.solve_s = wall_seconds() - factorized;
  return run;
}

template DirectRun our_cholesky(const LowerCsc<double>&, const double*, double*, FactorKind);
template DirectRun our_cholesky(const LowerCsc<Complex>&, const Complex*, Complex*, FactorKind);

}  // namespace ssolve_bench
