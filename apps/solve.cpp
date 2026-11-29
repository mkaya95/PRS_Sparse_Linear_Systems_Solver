// Solves A x = b for one matrix and reports what happened.
//
// Usage: solve --matrix SPEC [--rhs b.txt | --problem a1|random|unit] [--precond none|jacobi|sgs|ic] [--tol 1e-8]
//              [--maxit N] [--out x.txt] [--history h.txt] [--format csr|sell [--chunk 8] [--sigma 256]]
//              [--threads N] [--blocks B]
//
// SPEC is poisson2d:N, poisson3d:N, point27:N, poisson3d:llc=4 or a Matrix Market file.
// Without --rhs, b comes from --problem as in bench_cg, and defaults to b = A·1, a manufactured/demo problem.
// --format sell stores the matrix as SELL-C-sigma: chunks of C rows (4, 8, 16 or 32), sorted by length
// inside windows of sigma rows. The default is CSR.
// --history writes ‖r‖ / ‖b‖ before the first iteration and after each one, one value per line.
// --threads N runs the OpenMP backend on N threads (ssolve/omp_backend.hpp); without it the solve is sequential.
// --blocks B uses the block-Jacobi form of sgs, ic, ic-fixed or ic0 with B blocks (ssolve/block_jacobi.hpp).
//
// Exit status: 0 converged, 2 not converged or breakdown, 1 input error.
#include <cstdio>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli.hpp"
#include "problem.hpp"
#include "ssolve/matrix_spec.hpp"
#include "ssolve/backend.hpp"
#include "ssolve/block_jacobi.hpp"
#include "ssolve/cg.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/preconditioner.hpp"
#include "ssolve/reorder.hpp"
#include "ssolve/sell.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"
#include "ssolve/verify.hpp"

using namespace ssolve;

namespace {

template <class Values>
void write_lines(const std::string& path, const Values& values, const char* what) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error(std::string("cannot write ") + what + " file: " + path);
  out.precision(17);
  for (const double value : values) out << value << '\n';
  if (!out) throw std::runtime_error(std::string("failed while writing ") + what + " file: " + path);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const ssolve_cli::Args args(argc, argv, {"matrix", "rhs", "problem", "precond", "tol", "maxit", "out", "history",
                                                  "format", "chunk", "sigma", "order", "threads", "blocks"});
    const int threads = args.get_count("threads", 1, 1);
    set_threads(threads);
    const bool parallel = args.has("threads");
    const int blocks = args.get_count("blocks", 1, 1);
    const std::string spec = args.required("matrix");
    const std::string precond = args.get("precond", "none");
    Precond kind = Precond::None;
    if (precond == "jacobi") {
      kind = Precond::Jacobi;
    } else if (precond == "sgs") {
      kind = Precond::SymGaussSeidel;
    } else if (precond == "ic") {
      kind = Precond::IncompleteCholesky;
    } else if (precond == "ic-fixed") {
      kind = Precond::IncompleteCholeskyFixed;
    } else if (precond == "ic0") {
      kind = Precond::IncompleteCholeskyZero;
    } else if (precond != "none") {
      throw std::runtime_error("unknown preconditioner '" + precond +
                               "': use none, jacobi, sgs, ic, ic-fixed or ic0");
    }
    if (args.has("rhs") && args.has("problem")) throw std::runtime_error("give either --rhs or --problem, not both");
    const std::string order_name = args.get("order", "natural");
    if (order_name != "natural" && order_name != "rcm") {
      throw std::runtime_error("unknown order '" + order_name + "': use natural or rcm");
    }
    const std::string format = args.get("format", "csr");
    if (format != "csr" && format != "sell") throw std::runtime_error("unknown format '" + format + "': use csr or sell");
    if (format != "sell" && (args.has("chunk") || args.has("sigma"))) {
      throw std::runtime_error("--chunk and --sigma need --format sell");
    }
    const long long chunk = args.get_int("chunk", kSellChunk);
    const long long sigma = args.get_int("sigma", kSellSigma);
    if (chunk < 1 || chunk > 32 || sigma < 1 || sigma > std::numeric_limits<Index>::max()) {
      throw std::runtime_error("SELL chunk must be 4, 8, 16 or 32, and sigma 1 or a multiple of the chunk");
    }

    SolveOptions options;
    options.tol = args.get_double("tol", 1e-8);
    options.max_iterations = args.get_int("maxit", 0);
    validate_options(options);

    const double end_to_end_start = wall_seconds();
    const CsrMatrix a = load_matrix_spec(spec);
    validate_cg_matrix(a);

    const AlignedArray<double> b = args.has("rhs") ? read_rhs(args.required("rhs"), a.n_rows)
                                                   : ssolve_cli::rhs_for_problem(args.get("problem", "a1"), a);
    AlignedArray<double> x(static_cast<std::size_t>(a.n_rows));
    const double preparation_seconds = wall_seconds() - end_to_end_start;

    const double setup_start = wall_seconds();
    // With --order rcm the backend and the preconditioner see P A Pᵀ, and the solve runs on P b.
    std::vector<Index> order;
    CsrMatrix reordered;
    std::string ordering = "natural";
    if (order_name == "rcm") {
      order = reverse_cuthill_mckee(a);
      reordered = permute_symmetric(a, order);
      char text[96];
      std::snprintf(text, sizeof text, "rcm (bandwidth %lld, was %lld)", static_cast<long long>(bandwidth(reordered)),
                    static_cast<long long>(bandwidth(a)));
      ordering = text;
    }
    const CsrMatrix& system = order.empty() ? a : reordered;
    std::unique_ptr<Backend> backend;
    std::string storage = "csr";
    if (format == "sell") {
      SellMatrix sell = sell_from_csr(system, static_cast<int>(chunk), static_cast<Index>(sigma));
      char text[96];
      std::snprintf(text, sizeof text, "sell (C = %lld, sigma = %lld, stored/nnz = %.2f)", chunk, sigma,
                    a.nnz() > 0 ? static_cast<double>(sell.stored()) / static_cast<double>(a.nnz()) : 1.0);
      storage = text;
      backend = parallel ? make_omp_sell_backend(std::move(sell)) : make_sell_backend(std::move(sell));
    } else {
      backend = parallel ? make_omp_backend(clone(system)) : make_seq_backend(clone(system));
    }
    const std::unique_ptr<Preconditioner> preconditioner =
        args.has("blocks") ? make_block_jacobi_preconditioner(kind, system, blocks) : make_preconditioner(kind, system);
    const double setup_seconds = wall_seconds() - setup_start;

    std::vector<double> history;
    SolveOptions run_options = options;
    if (args.has("history")) run_options.history = &history;
    SolveResult result;
    if (order.empty()) {
      result = verified_cg(a, *backend, *preconditioner, b.data(), x.data(), run_options);
    } else {
      // b goes in and x comes back in the file's order, inside the solve time.
      const double solve_start = wall_seconds();
      AlignedArray<double> new_b(x.size()), new_x(x.size());
      to_new_order(order, b.data(), new_b.data());
      result = cg(*backend, *preconditioner, new_b.data(), new_x.data(), run_options);
      to_original_order(order, new_x.data(), x.data());
      result.solve_seconds = wall_seconds() - solve_start;
      verify_result(a, b.data(), x.data(), options, result);
    }
    const double end_to_end_seconds = wall_seconds() - end_to_end_start;

    std::printf("matrix         %s\n", spec.c_str());
    std::printf("size           n = %d, nnz = %lld\n", a.n_rows, static_cast<long long>(a.nnz()));
    std::printf("format         %s\n", storage.c_str());
    std::printf("ordering       %s\n", ordering.c_str());
    if (args.has("blocks")) {
      const std::vector<Index> starts = block_starts(system, blocks);
      std::printf("preconditioner %s, block Jacobi with %zu blocks dropping %.3f%% of the lower triangle\n",
                  precond.c_str(), starts.size() - 1, 100.0 * dropped_share(system, starts));
    } else {
      std::printf("preconditioner %s\n", precond.c_str());
    }
    std::printf("threads        %d%s\n", parallel ? threads : 1, parallel ? ", OpenMP backend" : ", sequential");
    std::printf("status         %s\n", to_string(result.status));
    if (result.detail[0] != '\0') std::printf("reason         %s\n", result.detail);
    std::printf("spmv count     %lld\n", static_cast<long long>(result.spmv_count));
    std::printf("setup time     %.6f s\n", setup_seconds);
    std::printf("preparation time %.6f s\n", preparation_seconds);
    std::printf("solve time     %.6f s\n", result.solve_seconds);
    std::printf("recursive residual %.3e\n", result.recursive_residual);
    std::printf("true residual  %.3e\n", result.true_residual);
    std::printf("verification time %.6f s\n", result.verification_seconds);
    std::printf("end-to-end time %.6f s\n", end_to_end_seconds);

    if (args.has("out")) write_lines(args.required("out"), x, "solution");
    if (args.has("history")) write_lines(args.required("history"), history, "history");
    return result.status == SolveStatus::Converged ? 0 : 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "solve: %s\n", e.what());
    return 1;
  }
}
