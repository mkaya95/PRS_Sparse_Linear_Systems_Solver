// Method 10: conjugate gradient with block-Jacobi symmetric Gauss-Seidel.
//
// The block-Jacobi form of symmetric Gauss-Seidel (cg_sgs) (ssolve/block_jacobi.hpp): the rows are cut into --blocks
// contiguous blocks, each with its own symmetric Gauss-Seidel factor of its diagonal block, and the blocks run in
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

using namespace ssolve;

int main(int argc, char** argv) {
  return ssolve_methods::method_main(
      argc, argv, "cg_sgs_bj", "CG + block-Jacobi symmetric Gauss-Seidel, CSR",
      [](const CsrMatrix& a, const double* b, double* x, const SolveOptions& options) {
        const int blocks = ssolve_methods::settings().blocks;
        const double setup_start = wall_seconds();
        const auto backend = ssolve_methods::csr_backend(clone(a));
        const auto precond = make_block_jacobi_preconditioner(Precond::SymGaussSeidel, a, blocks);
        const double setup_seconds = wall_seconds() - setup_start;
        const std::vector<Index> starts = block_starts(a, blocks);
        std::printf("blocks         %zu, dropping %.3f%% of the lower triangle\n", starts.size() - 1,
                    100.0 * dropped_share(a, starts));

        SolveResult result;
        {
          const ssolve_methods::ProfiledRegion region;
          result = cg(*backend, *precond, b, x, options);
        }
        result.setup_seconds = setup_seconds;
        verify_result(a, b, x, options, result);
        return result;
      });
}
