// Block Jacobi over the triangular preconditioners, the parallel form of SGS, IC and IC(0).
//
// The rows are cut into B contiguous blocks. Each block gets the preconditioner of its own diagonal block
// A_bb, built by the sequential code (triangular.hpp), and the entries coupling it to other blocks are
// dropped. So M = diag(M_1, ..., M_B), SPD whenever every M_b is, and the blocks are applied in parallel
// with no synchronization inside the sweeps. This is PETSc's default parallel preconditioner (block Jacobi
// with ILU or ICC per block) and the block-diagonal form of hypre's hybrid Gauss-Seidel. The form in which
// a block reads its neighbours' old values is not symmetric, and CG cannot use it.
//
// M depends on B and on the order of the rows, not on the thread count: the blocks' sums are added in block
// order, so a solve gives bitwise the same answer for any number of threads. With B = 1 it is exactly the
// sequential preconditioner. How much it weakens M is roughly the share of the lower triangle it drops
// (dropped_share): on thermal2 in RCM order, 16 blocks drop 0.5%, in natural order 13.5%
// (docs/openmp-plan.md, section 3).
#pragma once

#include <memory>
#include <vector>

#include "ssolve/matrix.hpp"
#include "ssolve/preconditioner.hpp"
#include "ssolve/solver.hpp"

namespace ssolve {

// Block starts 0 = s₀ < s₁ < ... < s_B = n, with nearly equal non-zeros plus rows per block and starts on
// multiples of 8 rows where n allows. Fewer than `blocks` blocks if n is too small; {0} for n = 0.
// Throws if blocks < 1.
std::vector<Index> block_starts(const CsrMatrix& a, int blocks);

// The share of the strict lower triangle of a outside the diagonal blocks, from 0 to 1.
double dropped_share(const CsrMatrix& a, const std::vector<Index>& starts);

// Rows and columns begin .. end - 1 of a, renumbered from 0.
CsrMatrix diagonal_block(const CsrMatrix& a, Index begin, Index end);

// Block Jacobi of kind SymGaussSeidel, IncompleteCholesky, IncompleteCholeskyFixed or IncompleteCholeskyZero,
// with block_starts(a, blocks). The blocks are factorized in parallel. Throws for another kind, and as the
// kind's own preconditioner does on any block.
std::unique_ptr<Preconditioner> make_block_jacobi_preconditioner(Precond kind, const CsrMatrix& a, int blocks);

}  // namespace ssolve
