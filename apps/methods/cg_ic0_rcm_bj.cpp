// Method 13: conjugate gradient with block-Jacobi IC(0) on the matrix reordered by reverse Cuthill-McKee.
//
// The block-Jacobi form of IC(0) in RCM order (cg_ic0_rcm) (ssolve/block_jacobi.hpp): the rows, in RCM order, are cut into --blocks
// contiguous blocks, each with its own IC(0) factor of its diagonal block, and the blocks run in
// parallel with no synchronization inside the sweeps. The coupling between blocks is dropped, so the
// iteration count is that of a slightly weaker preconditioner; the share dropped is printed.
// Its own executable, so a VTune run of it sees this method's code only (see method_main.hpp).
#include <cstdio>
#include <vector>

#include "method_main.hpp"
#include "ssolve/backend.hpp"
#include "ssolve/block_jacobi.hpp"
#include "ssolve/cg.hpp"
#include "ssolve/preconditioner.hpp"
#include "ssolve/reorder.hpp"

using namespace ssolve;

int main(int argc, char** argv) {
  return ssolve_methods::method_main(
      argc, argv, "cg_ic0_rcm_bj", "CG + block-Jacobi IC(0), CSR, RCM order",
      [](const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
        const int blocks = ssolve_methods::settings().blocks;
        const std::size_t n = static_cast<std::size_t>(a.n_rows);
        const double setup_start = wall_seconds();
        const std::vector<Index> order = reverse_cuthill_mckee(a);
        const CsrMatrix reordered = permute_symmetric(a, order);
        const auto backend = ssolve_methods::csr_backend(clone(reordered));
        const auto precond = make_block_jacobi_preconditioner(Precond::IncompleteCholeskyZero, reordered, blocks);
        const double setup_seconds = wall_seconds() - setup_start;
        const std::vector<Index> starts = block_starts(reordered, blocks);
        std::printf("blocks         %zu, dropping %.3f%% of the lower triangle\n", starts.size() - 1,
                    100.0 * dropped_share(reordered, starts));

        SolveResult result;
        {
          const ssolve_methods::ProfiledRegion region;
          const double solve_start = wall_seconds();
          AlignedArray<double> new_b(n), new_x(n);
          to_new_order(order, b, new_b.data());
          result = cg(*backend, *precond, new_b.data(), new_x.data(), options);
          to_original_order(order, new_x.data(), x);
          result.solve_seconds = wall_seconds() - solve_start;
        }
        result.setup_seconds = setup_seconds;
        verify_result(a, b, x, options, result);
        return result;
      });
}
