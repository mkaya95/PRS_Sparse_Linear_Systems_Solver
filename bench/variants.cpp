// Our solver with other storage formats, orderings and preconditioners, beside the ladder's shipping CSR
// solvers. Each times reordering, storage and preconditioner construction as setup, as run_backend does.
//
// ours-omp-* are the same solvers on the OpenMP backends (ssolve/omp_backend.hpp), with as many threads as
// bench_cg --threads sets; their triangular sweeps stay sequential. ours-bj-* use the block-Jacobi form of
// the triangular preconditioners (ssolve/block_jacobi.hpp), with bench_cg --blocks blocks.
#include <memory>
#include <stdexcept>
#include <vector>

#include "registry.hpp"
#include "ssolve/aligned_array.hpp"
#include "ssolve/backend.hpp"
#include "ssolve/block_jacobi.hpp"
#include "ssolve/cg.hpp"
#include "ssolve/jacobi_scaled.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/preconditioner.hpp"
#include "ssolve/reorder.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"
#include "ssolve/verify.hpp"

using namespace ssolve;

namespace ssolve_bench {

namespace {

int blocks_setting = 0;

enum class Format { Csr, Sell };
enum class Order { Natural, Rcm };

template <Precond P>
SolveResult run_sell(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  const double setup_start = wall_seconds();
  const std::unique_ptr<Backend> backend = make_sell_backend(a);
  AlignedArray<double> inv_diag;
  if (P == Precond::Jacobi) inv_diag = jacobi_inverse_diagonal(a);
  const double setup_seconds = wall_seconds() - setup_start;
  SolveResult result = verified_cg(a, *backend, P == Precond::Jacobi ? inv_diag.data() : nullptr, b, x, options);
  result.setup_seconds = setup_seconds;
  return result;
}

// Jacobi on SELL as cg_sell_jacobi in apps/methods runs it: CG on the scaled system, whose unit diagonal is
// not stored (ssolve/jacobi_scaled.hpp).
SolveResult run_sell_scaled_jacobi(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  const double setup_start = wall_seconds();
  const JacobiScaling scaling = jacobi_scaling(a);
  const std::unique_ptr<Backend> backend = make_sell_backend_unit_diagonal(scaling.off_diagonal);
  const double setup_seconds = wall_seconds() - setup_start;
  SolveResult result = cg_scaled_jacobi(*backend, scaling, b, x, options);
  result.setup_seconds = setup_seconds;
  verify_result(a, b, x, options, result);
  return result;
}

// Any format with any preconditioner, in the natural order. The backend comes first, so a non-square
// matrix gets its message.
template <Format F, Precond P>
SolveResult run_precond(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  const double setup_start = wall_seconds();
  const std::unique_ptr<Backend> backend = F == Format::Sell ? make_sell_backend(a) : make_seq_backend(clone(a));
  const std::unique_ptr<Preconditioner> precond = make_preconditioner(P, a);
  const double setup_seconds = wall_seconds() - setup_start;
  SolveResult result = verified_cg(a, *backend, *precond, b, x, options);
  result.setup_seconds = setup_seconds;
  return result;
}

// The system reordered by reverse Cuthill-McKee: P A Pᵀ (P x) = P b. The backend and the preconditioner
// see only the reordered matrix. b goes in and x comes back in the caller's order, inside the solve time,
// and the answer is checked against the matrix the caller gave.
template <Format F, Precond P>
SolveResult run_rcm(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  if (a.n_rows != a.n_cols) throw std::runtime_error("the solver backend needs a square matrix");
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  const double setup_start = wall_seconds();
  const std::vector<Index> order = reverse_cuthill_mckee(a);
  const CsrMatrix reordered = permute_symmetric(a, order);
  const std::unique_ptr<Backend> backend =
      F == Format::Sell ? make_sell_backend(reordered) : make_seq_backend(clone(reordered));
  const std::unique_ptr<Preconditioner> precond = make_preconditioner(P, reordered);
  const double setup_seconds = wall_seconds() - setup_start;

  const double solve_start = wall_seconds();
  AlignedArray<double> new_b(n), new_x(n);
  to_new_order(order, b, new_b.data());
  if (options.use_initial_guess) to_new_order(order, x, new_x.data());
  SolveResult result = cg(*backend, *precond, new_b.data(), new_x.data(), options);
  to_original_order(order, new_x.data(), x);
  result.solve_seconds = wall_seconds() - solve_start;
  result.setup_seconds = setup_seconds;
  verify_result(a, b, x, options, result);
  return result;
}

// The OpenMP solvers. The preconditioner is built by make, from the matrix the solve runs on.
enum class Precondition { Exact, BlockJacobi };

std::unique_ptr<Preconditioner> omp_preconditioner(Precondition how, Precond kind, const CsrMatrix& a) {
  if (how == Precondition::BlockJacobi) return make_block_jacobi_preconditioner(kind, a, block_count());
  return make_preconditioner(kind, a);
}

template <Format F>
SolveResult run_omp_scaled_jacobi(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  const double setup_start = wall_seconds();
  const JacobiScaling scaling = jacobi_scaling(a);
  const std::unique_ptr<Backend> backend = F == Format::Sell
                                               ? make_omp_sell_backend_unit_diagonal(scaling.off_diagonal)
                                               : make_omp_backend_unit_diagonal(clone(scaling.off_diagonal));
  const double setup_seconds = wall_seconds() - setup_start;
  SolveResult result = cg_scaled_jacobi(*backend, scaling, b, x, options);
  result.setup_seconds = setup_seconds;
  verify_result(a, b, x, options, result);
  return result;
}

template <Precondition How, Precond P>
SolveResult run_omp(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  const double setup_start = wall_seconds();
  const std::unique_ptr<Backend> backend = make_omp_backend(clone(a));
  const std::unique_ptr<Preconditioner> precond = omp_preconditioner(How, P, a);
  const double setup_seconds = wall_seconds() - setup_start;
  SolveResult result = verified_cg(a, *backend, *precond, b, x, options);
  result.setup_seconds = setup_seconds;
  return result;
}

// As run_rcm, on the OpenMP backend.
template <Precondition How, Precond P>
SolveResult run_omp_rcm(const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
  if (a.n_rows != a.n_cols) throw std::runtime_error("the solver backend needs a square matrix");
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  const double setup_start = wall_seconds();
  const std::vector<Index> order = reverse_cuthill_mckee(a);
  const CsrMatrix reordered = permute_symmetric(a, order);
  const std::unique_ptr<Backend> backend = make_omp_backend(clone(reordered));
  const std::unique_ptr<Preconditioner> precond = omp_preconditioner(How, P, reordered);
  const double setup_seconds = wall_seconds() - setup_start;

  const double solve_start = wall_seconds();
  AlignedArray<double> new_b(n), new_x(n);
  to_new_order(order, b, new_b.data());
  if (options.use_initial_guess) to_new_order(order, x, new_x.data());
  SolveResult result = cg(*backend, *precond, new_b.data(), new_x.data(), options);
  to_original_order(order, new_x.data(), x);
  result.solve_seconds = wall_seconds() - solve_start;
  result.setup_seconds = setup_seconds;
  verify_result(a, b, x, options, result);
  return result;
}

}  // namespace

void set_block_count(int blocks) {
  if (blocks < 0) throw std::runtime_error("the block count must not be negative");
  blocks_setting = blocks;
}

int block_count() { return blocks_setting > 0 ? blocks_setting : max_threads(); }

std::vector<NamedSolver> variant_solvers() {
  using P = Precond;
  return {
      {"ours-sell", P::None, run_sell<P::None>},
      {"ours-sell-jacobi", P::Jacobi, run_sell_scaled_jacobi},
      {"ours-sgs", P::SymGaussSeidel, run_precond<Format::Csr, P::SymGaussSeidel>},
      {"ours-ic", P::IncompleteCholesky, run_precond<Format::Csr, P::IncompleteCholesky>},
      {"ours-ic-fixed", P::IncompleteCholeskyFixed, run_precond<Format::Csr, P::IncompleteCholeskyFixed>},
      {"ours-ic0", P::IncompleteCholeskyZero, run_precond<Format::Csr, P::IncompleteCholeskyZero>},
      // SELL-C-σ storage with the preconditioners that store z.
      {"ours-sell-sgs", P::SymGaussSeidel, run_precond<Format::Sell, P::SymGaussSeidel>},
      {"ours-sell-ic", P::IncompleteCholesky, run_precond<Format::Sell, P::IncompleteCholesky>},
      {"ours-sell-ic0", P::IncompleteCholeskyZero, run_precond<Format::Sell, P::IncompleteCholeskyZero>},
      // Reverse Cuthill-McKee ordering.
      {"ours-rcm-jacobi", P::Jacobi, run_rcm<Format::Csr, P::Jacobi>},
      {"ours-rcm-ic0", P::IncompleteCholeskyZero, run_rcm<Format::Csr, P::IncompleteCholeskyZero>},
      {"ours-sell-rcm-jacobi", P::Jacobi, run_rcm<Format::Sell, P::Jacobi>},
      {"ours-sell-rcm-ic0", P::IncompleteCholeskyZero, run_rcm<Format::Sell, P::IncompleteCholeskyZero>},
      // OpenMP backends, exact preconditioners.
      {"ours-omp", P::None, run_omp<Precondition::Exact, P::None>},
      {"ours-omp-jacobi", P::Jacobi, run_omp_scaled_jacobi<Format::Csr>},
      {"ours-omp-sell-jacobi", P::Jacobi, run_omp_scaled_jacobi<Format::Sell>},
      {"ours-omp-sgs", P::SymGaussSeidel, run_omp<Precondition::Exact, P::SymGaussSeidel>},
      {"ours-omp-ic", P::IncompleteCholesky, run_omp<Precondition::Exact, P::IncompleteCholesky>},
      {"ours-omp-ic-fixed", P::IncompleteCholeskyFixed, run_omp<Precondition::Exact, P::IncompleteCholeskyFixed>},
      {"ours-omp-ic0", P::IncompleteCholeskyZero, run_omp<Precondition::Exact, P::IncompleteCholeskyZero>},
      {"ours-omp-rcm-ic0", P::IncompleteCholeskyZero, run_omp_rcm<Precondition::Exact, P::IncompleteCholeskyZero>},
      // OpenMP backends, block-Jacobi preconditioners.
      {"ours-bj-sgs", P::SymGaussSeidel, run_omp<Precondition::BlockJacobi, P::SymGaussSeidel>},
      {"ours-bj-ic", P::IncompleteCholesky, run_omp<Precondition::BlockJacobi, P::IncompleteCholesky>},
      {"ours-bj-ic-fixed", P::IncompleteCholeskyFixed,
       run_omp<Precondition::BlockJacobi, P::IncompleteCholeskyFixed>},
      {"ours-bj-ic0", P::IncompleteCholeskyZero, run_omp<Precondition::BlockJacobi, P::IncompleteCholeskyZero>},
      {"ours-bj-rcm-ic0", P::IncompleteCholeskyZero,
       run_omp_rcm<Precondition::BlockJacobi, P::IncompleteCholeskyZero>},
  };
}

}  // namespace ssolve_bench
