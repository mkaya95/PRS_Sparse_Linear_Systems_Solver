// What every one-method executable shares: reading the matrix, building b, timing and printing.
//
// Each method (nine sequential, six parallel) has its own executable (apps/methods/*.cpp) with its own
// main, so VTune profiles one method's code at a time and nothing of the others. The method file builds
// its storage and its preconditioner, then runs the iterations inside a ProfiledRegion.
//
// Usage: <method> --matrix SPEC [--tol 1e-8] [--maxit N] [--problem random|a1|unit] [--repeat 1]
//                 [--threads N] [--blocks B]
//
// Without --threads a method runs exactly the sequential code it ran before parallelization, on one thread.
// --threads N runs it on the OpenMP backends (ssolve/omp_backend.hpp) with N threads; the triangular sweeps
// of the exact methods stay sequential. --blocks B sets the blocks of the *_bj methods (ssolve/block_jacobi.hpp),
// by default the thread count, or 1 without --threads.
//
// With VTune started paused (vtune -start-paused ...), only the code inside ProfiledRegion is collected:
// the iterations, not the reading of the file or the setup. Without VTune the region costs nothing.
#pragma once

#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>

#include "../cli.hpp"
#include "../problem.hpp"
#include "ssolve/aligned_array.hpp"
#include "ssolve/backend.hpp"
#include "ssolve/matrix.hpp"
#include "ssolve/matrix_spec.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/solver.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"
#include "ssolve/verify.hpp"

#ifdef SSOLVE_ITT
#include <ittnotify.h>
#endif

namespace ssolve_methods {

// Tells VTune to collect from construction to destruction. VTune must have been started with -start-paused.
class ProfiledRegion {
 public:
  ProfiledRegion() {
#ifdef SSOLVE_ITT
    __itt_resume();
#endif
  }
  ~ProfiledRegion() {
#ifdef SSOLVE_ITT
    __itt_pause();
#endif
  }
  ProfiledRegion(const ProfiledRegion&) = delete;
  ProfiledRegion& operator=(const ProfiledRegion&) = delete;
};

// One method: builds what it needs from a (setup, timed into setup_seconds), then solves inside a
// ProfiledRegion. The returned result's solve_seconds covers only the iterations.
// --threads and --blocks, as method_main parsed them. threads = 0 means sequential, as without --threads.
struct Settings {
  int threads = 0;
  int blocks = 1;
};

inline Settings& settings() {
  static Settings s;
  return s;
}

// The backend the method runs on: the sequential one, or with --threads the OpenMP one.
inline std::unique_ptr<ssolve::Backend> csr_backend(ssolve::CsrMatrix a) {
  return settings().threads > 0 ? ssolve::make_omp_backend(std::move(a)) : ssolve::make_seq_backend(std::move(a));
}

inline std::unique_ptr<ssolve::Backend> csr_backend_unit_diagonal(ssolve::CsrMatrix off_diagonal) {
  return settings().threads > 0 ? ssolve::make_omp_backend_unit_diagonal(std::move(off_diagonal))
                                : ssolve::make_seq_backend_unit_diagonal(std::move(off_diagonal));
}

inline std::unique_ptr<ssolve::Backend> sell_backend_unit_diagonal(const ssolve::CsrMatrix& off_diagonal) {
  return settings().threads > 0 ? ssolve::make_omp_sell_backend_unit_diagonal(off_diagonal)
                                : ssolve::make_sell_backend_unit_diagonal(off_diagonal);
}

// Whether a method can run on threads: ours can; Eigen's sequential baselines cannot, and its OpenMP ones
// always do, with all the threads given.
enum class Threading { Ours, Sequential, Eigen };

using Method = std::function<ssolve::SolveResult(const ssolve::CsrMatrix& a, const double* b, double* x,
                                                 const ssolve::SolveOptions& options)>;

inline int method_main(int argc, char** argv, const char* name, const char* description, const Method& method,
                       Threading threading = Threading::Ours) {
  using namespace ssolve;
  try {
    const ssolve_cli::Args args(argc, argv, {"matrix", "tol", "maxit", "problem", "repeat", "threads", "blocks"});
    if (threading == Threading::Sequential && args.has("threads")) {
      throw std::runtime_error("this method is sequential; its OpenMP counterpart is the *_omp executable");
    }
    settings().threads = args.has("threads") ? args.get_count("threads", 1, 1) : 0;
    settings().blocks = args.get_count("blocks", settings().threads > 0 ? settings().threads : 1, 1);
    set_threads(settings().threads > 0 ? settings().threads : 1);
    SolveOptions options;
    options.tol = args.get_double("tol", 1e-8);
    options.max_iterations = args.get_int("maxit", 0);
    validate_options(options);
    const int repeats = args.get_count("repeat", 1, 1);
    const std::string spec = args.required("matrix");

    const CsrMatrix a = load_matrix_spec(spec);
    validate_cg_matrix(a);
    const AlignedArray<double> b = ssolve_cli::rhs_for_problem(args.get("problem", "random"), a);
    AlignedArray<double> x(static_cast<std::size_t>(a.n_rows));

    std::printf("method         %s (%s)\n", name, description);
    std::printf("matrix         %s, n = %d, nnz = %lld\n", matrix_display_name(spec).c_str(), a.n_rows,
                static_cast<long long>(a.nnz()));
    if (settings().threads > 0) {
      std::printf("threads        %d, OpenMP backend%s%s\n", settings().threads,
                  openmp_environment().empty() ? "" : ", ", openmp_environment().c_str());
    } else {
      std::printf("threads        1, sequential backend\n");
    }
    int exit_status = 0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
      x.fill(0.0);
      const SolveResult result = method(a, b.data(), x.data(), options);
      const double per_iteration =
          result.spmv_count > 0 ? result.solve_seconds / static_cast<double>(result.spmv_count) : 0.0;
      std::printf("run %d          %s, %lld iterations, setup %.3f s, solve %.3f s, %.3f ms per iteration, "
                  "residual %.2e (true %.2e)\n",
                  repeat + 1, to_string(result.status), static_cast<long long>(result.spmv_count),
                  result.setup_seconds, result.solve_seconds, per_iteration * 1e3, result.recursive_residual,
                  result.true_residual);
      if (result.detail[0] != '\0') std::printf("reason         %s\n", result.detail);
      if (result.status != SolveStatus::Converged) exit_status = 2;
    }
    return exit_status;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s: %s\n", name, e.what());
    return 1;
  }
}

}  // namespace ssolve_methods
