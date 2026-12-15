// Times one solver on one matrix and prints one CSV row per repeat. scripts/compare.py runs it for every
// combination, each in its own process, so that one crash or one solver's memory cannot affect another.
//
// Usage: bench_direct --matrix SPEC --solver NAME [--threads 1] [--repeat 7] [--warmup 1]
//                     [--scalar auto|complex]
//        bench_direct --describe 1     prints the machine and build as "name=value" lines
//
// SPEC is a generated spec such as poisson2d:100, a Matrix Market file, or a headerless "row col re [im]"
// file (ssolve/hpd_input.hpp). The right-hand side is b = A·x for a fixed random x, so both the residual
// and the error of the answer are known.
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

template <class Scalar>
Solver<Scalar> find_direct_solver(const std::string& name) {
  const std::map<std::string, Solver<Scalar>> solvers = {
      {"eigen-simplicial", eigen_simplicial<Scalar>},
      {"eigen-pardiso", eigen_pardiso<Scalar>},
      {"ours-cholesky", ours<Scalar, FactorKind::Auto>},
      {"ours-cholesky-simple", ours<Scalar, FactorKind::Simple>},
      {"ours-cholesky-multifrontal", ours<Scalar, FactorKind::Multifrontal>},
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
          int repeats, int warmups) {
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
    if (repeat >= 0 || run.status != "ok") {
      std::printf("%s,%d,%lld,%s,%s,%d,%d,%s,%s,%.9f,%.9f,%.9f,%.9f,%lld,%.6g,%lld,%.1f,%.3e,%.3e\n",
                  csv_escape(matrix).c_str(), a.n, static_cast<long long>(a.nnz_full()),
                  sizeof(Scalar) == sizeof(Complex) ? "complex" : "real", solver_name.c_str(), threads, repeat,
                  run.status.c_str(), csv_escape(run.reason).c_str(), run.analyze_s, run.factor_s, run.solve_s,
                  run.analyze_s + run.factor_s + run.solve_s, static_cast<long long>(run.nnz_l), run.flops,
                  static_cast<long long>(run.iterations), peak_megabytes(), residual, error);
      std::fflush(stdout);
    }
    // A solver that failed once fails the same way again: the input does not change.
    if (run.status != "ok") break;
  }
  return exit_status;
}

void describe() {
  const Manifest manifest = collect_manifest();
  const std::vector<std::string> names = manifest_columns(), values = manifest_values(manifest);
  for (std::size_t i = 0; i < names.size(); ++i) std::printf("%s=%s\n", names[i].c_str(), values[i].c_str());
  std::printf("eigen_version=%s\nmkl_version=%s\n", eigen_version().c_str(), mkl_version().c_str());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const ssolve_cli::Args args(argc, argv,
                                {"matrix", "solver", "threads", "repeat", "warmup", "scalar", "describe"});
    const int threads = args.get_count("threads", 1, 1);
    set_threads(threads);
    if (args.has("describe")) {
      describe();
      return 0;
    }
    const std::string spec = args.required("matrix"), solver = args.required("solver");
    const std::string scalar = args.get("scalar", "auto");
    if (scalar != "auto" && scalar != "complex") throw std::runtime_error("--scalar must be auto or complex");
    const int repeats = args.get_count("repeat", 7, 1), warmups = args.get_count("warmup", 1);
    const HpdInput input =
        load_hpd_input(spec, scalar == "complex" ? ScalarChoice::Complex : ScalarChoice::Auto);
    const std::string name = hpd_display_name(spec);
    return input.is_complex ? bench(input.complex, name, solver, threads, repeats, warmups)
                            : bench(input.real, name, solver, threads, repeats, warmups);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_direct: %s\n", e.what());
    return 1;
  }
}
