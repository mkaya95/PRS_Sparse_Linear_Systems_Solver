// Approximate minimum degree ordering: the order of elimination that keeps the Cholesky factor sparse.
//
// P. Amestoy, T. Davis, I. Duff, "An Approximate Minimum Degree Ordering Algorithm", SIAM J. Matrix Anal.
// Appl. 17(4), 1996. Written from the paper.
#pragma once

#include <cstdint>
#include <vector>

#include "ssolve/matrix.hpp"

namespace ssolve {

// order[k] is the row of A to eliminate k-th. Takes the pattern of the lower triangle by columns; diagonal
// entries may be present and are ignored.
std::vector<Index> amd_order(Index n, const std::int64_t* col_ptr, const Index* row);

}  // namespace ssolve
