// Times one solver on one matrix and prints one CSV row per repeat. scripts/compare.py runs it for every
// combination, each in its own process, so that one crash or one solver's memory cannot affect another.
//
// Usage: bench_direct --matrix SPEC --solver NAME [--threads 1] [--repeat 7] [--warmup 1]
//                     [--scalar auto|complex] [--long-run SECONDS --long-repeat 2]
//        bench_direct --matrix SPEC --plan 1   prints the size of the problem as "name=value" lines: what our
//                                              analysis says about the factor, without computing it.
//                                              With --solver eigen-pardiso[-md|-pnd] or eigen-cholmod[-md],
//                                              only the memory that library asks for
//        bench_direct --describe 1             prints the machine and build the same way
//
// SPEC is a generated spec such as poisson2d:100, a Matrix Market file, or a headerless "row col re [im]"
// file (ssolve/hpd_input.hpp). The right-hand side is b = A·x for a fixed random x, so both the residual
// and the error of the answer are known.
//
// With --long-run, a solve that takes longer than that many seconds is run --long-repeat times in all, with
// no warm-up: a run of a minute does not depend on one.
//
// Exit status: 0 if every repeat is ok, 2 if the solver failed, 1 for an input error.
#include <sys/resource.h>

#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.hpp"
#include "direct_solvers.hpp"
#include "registry.hpp"
#include "ssolve/csv.hpp"
#include "ssolve/hpd_input.hpp"
#include "ssolve/manifest.hpp"
#include "ssolve/threads.hpp"

using namespace ssolve;
using namespace ssolve_bench;

namespace {

constexpr double kAcceptedResidual = 1e-10;

template <class Scalar>
using Solver = std::function<DirectRun(const LowerCsc<Scalar>&, const Scalar*, Scalar*)>;

template <class Scalar, FactorKind kind>
DirectRun ours(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return our_cholesky(a, b, x, kind);
}

template <class Scalar, PardisoOrdering ordering>
DirectRun pardiso(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return eigen_pardiso(a, b, x, ordering);
}

template <class Scalar, CholmodOrdering ordering>
DirectRun cholmod(const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
  return eigen_cholmod(a, b, x, ordering);
}

template <class Scalar>
Solver<Scalar> find_direct_solver(const std::string& name) {
  const std::map<std::string, Solver<Scalar>> solvers = {
      {"eigen-simplicial", eigen_simplicial<Scalar>},
      {"eigen-ldlt", eigen_ldlt<Scalar>},
      {"eigen-pardiso", pardiso<Scalar, PardisoOrdering::NestedDissection>},
      {"eigen-pardiso-md", pardiso<Scalar, PardisoOrdering::MinimumDegree>},
      {"eigen-pardiso-pnd", pardiso<Scalar, PardisoOrdering::ParallelNestedDissection>},
      {"eigen-cholmod", cholmod<Scalar, CholmodOrdering::Default>},
      {"eigen-cholmod-md", cholmod<Scalar, CholmodOrdering::MinimumDegree>},
      {"ours-cholesky", ours<Scalar, FactorKind::Auto>},
      {"ours-cholesky-simple", ours<Scalar, FactorKind::Simple>},
      {"ours-cholesky-multifrontal", ours<Scalar, FactorKind::Multifrontal>},
      {"eigen-cg", eigen_cg<Scalar>},
      {"eigen-cg-ic", eigen_cg_ic<Scalar>},
      {"ours-cg", our_cg<Scalar>},
      {"ours-cg-ic0", our_cg_ic0<Scalar>},
      {"ours-cg-bj", our_cg_bj<Scalar>},
  };
  const auto found = solvers.find(name);
  if (found != solvers.end()) return found->second;
  std::string names;
  for (const auto& solver : solvers) names += (names.empty() ? "" : ", ") + solver.first;
  throw std::runtime_error("unknown solver '" + name + "': use " + names);
}

// The largest amount of memory this process has held so far.
double peak_megabytes() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#if defined(__APPLE__)
  return static_cast<double>(usage.ru_maxrss) / 1e6;
#else
  return static_cast<double>(usage.ru_maxrss) / 1e3;
#endif
}

template <class Scalar>
int bench(const LowerCsc<Scalar>& a, const std::string& matrix, const std::string& solver_name, int threads,
          int repeats, int warmups, double long_run, int long_repeats) {
  const Solver<Scalar> solver = find_direct_solver<Scalar>(solver_name);
  const std::vector<Scalar> expected = known_solution<Scalar>(a.n);
  std::vector<Scalar> b(expected.size()), x(expected.size());
  multiply(a, expected.data(), b.data());

  std::printf("matrix,n,nnz,scalar,solver,threads,repeat,status,reason,analyze_s,factor_s,solve_s,total_s,nnz_l,flops,"
              "iterations,peak_mb,rel_residual,fwd_error\n");
  int exit_status = 0;
  for (int repeat = -warmups; repeat < repeats; ++repeat) {
    std::fill(x.begin(), x.end(), Scalar(0));
    DirectRun run = solver(a, b.data(), x.data());
    double residual = 0.0, error = 0.0;
    if (run.status == "ok" || run.status == "not_converged") {
      residual = relative_residual(a, b.data(), x.data());
      error = relative_error(a.n, x.data(), expected.data());
      if (run.status == "ok" && !(residual <= kAcceptedResidual)) {
        run.status = "failed";
        run.reason = "the relative residual is above 1e-10";
      }
    }
    if (run.status != "ok") exit_status = 2;
    const double total = run.analyze_s + run.factor_s + run.solve_s;
    if (long_run > 0.0 && total > long_run) {
      repeat = std::max(repeat, 0);
      repeats = std::min(repeats, long_repeats);
    }
    if (repeat >= 0 || run.status != "ok") {
      std::printf("%s,%d,%lld,%s,%s,%d,%d,%s,%s,%.9f,%.9f,%.9f,%.9f,%lld,%.6g,%lld,%.1f,%.3e,%.3e\n",
                  csv_escape(matrix).c_str(), a.n, static_cast<long long>(a.nnz_full()),
                  sizeof(Scalar) == sizeof(Complex) ? "complex" : "real", solver_name.c_str(), threads, repeat,
                  run.status.c_str(), csv_escape(run.reason).c_str(), run.analyze_s, run.factor_s, run.solve_s,
                  total, static_cast<long long>(run.nnz_l), run.flops,
                  static_cast<long long>(run.iterations), peak_megabytes(), residual, error);
      std::fflush(stdout);
    }
    // A solver that failed once fails the same way again: the input does not change.
    if (run.status != "ok") break;
  }
  return exit_status;
}

template <class Scalar>
void plan(const LowerCsc<Scalar>& a, const std::string& solver_name) {
  if (solver_name.rfind("eigen-pardiso", 0) == 0) {
    const PardisoOrdering ordering =
        solver_name == "eigen-pardiso-md"    ? PardisoOrdering::MinimumDegree
        : solver_name == "eigen-pardiso-pnd" ? PardisoOrdering::ParallelNestedDissection
                                             : PardisoOrdering::NestedDissection;
    std::printf("peak_bytes=%lld\n", static_cast<long long>(pardiso_peak_bytes(a, ordering)));
    return;
  }
  if (solver_name.rfind("eigen-cholmod", 0) == 0) {
    const CholmodOrdering ordering =
        solver_name == "eigen-cholmod" ? CholmodOrdering::Default : CholmodOrdering::MinimumDegree;
    std::printf("peak_bytes=%lld\n", static_cast<long long>(cholmod_peak_bytes(a, ordering)));
    return;
  }
  Cholesky<Scalar> solver;
  solver.analyze(a, {FactorKind::Auto, max_threads() > 1});
  const CholeskyStats& stats = solver.stats();
  std::printf("n=%d\nnnz=%lld\nscalar=%s\nkind=%s\nordering=%s\nnnz_l=%lld\nflops=%.6g\npeak_bytes=%lld\ninput_mb=%.1f\n", a.n,
              static_cast<long long>(a.nnz_full()), sizeof(Scalar) == sizeof(Complex) ? "complex" : "real",
              to_string(stats.kind), to_string(stats.ordering), static_cast<long long>(stats.nnz_l), stats.flops,
              static_cast<long long>(stats.peak_bytes), peak_megabytes());
}

void describe() {
  const Manifest manifest = collect_manifest();
  const std::vector<std::string> names = manifest_columns(), values = manifest_values(manifest);
  for (std::size_t i = 0; i < names.size(); ++i) std::printf("%s=%s\n", names[i].c_str(), values[i].c_str());
  std::printf("eigen_version=%s\nmkl_version=%s\ncholmod_version=%s\n", eigen_version().c_str(),
              mkl_version().c_str(), cholmod_version().c_str());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const ssolve_cli::Args args(argc, argv,
                                {"matrix", "solver", "threads", "repeat", "warmup", "scalar", "describe", "plan",
                                 "long-run", "long-repeat"});
    const int threads = args.get_count("threads", 1, 1);
    set_threads(threads);
    if (args.has("describe")) {
      describe();
      return 0;
    }
    const std::string spec = args.required("matrix");
    const std::string scalar = args.get("scalar", "auto");
    if (scalar != "auto" && scalar != "complex") throw std::runtime_error("--scalar must be auto or complex");
    const int repeats = args.get_count("repeat", 7, 1), warmups = args.get_count("warmup", 1);
    const HpdInput input =
        load_hpd_input(spec, scalar == "complex" ? ScalarChoice::Complex : ScalarChoice::Auto);
    if (args.has("plan")) {
      const std::string planned = args.get("solver", "ours-cholesky");
      input.is_complex ? plan(input.complex, planned) : plan(input.real, planned);
      return 0;
    }
    const std::string name = hpd_display_name(spec), solver = args.required("solver");
    const double long_run = args.get_count("long-run", 0);
    const int long_repeats = args.get_count("long-repeat", 2, 1);
    return input.is_complex
               ? bench(input.complex, name, solver, threads, repeats, warmups, long_run, long_repeats)
               : bench(input.real, name, solver, threads, repeats, warmups, long_run, long_repeats);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_direct: %s\n", e.what());
    return 1;
  }
}
