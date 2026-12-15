// Approximate minimum degree ordering: the order of elimination that keeps the Cholesky factor sparse.
//
// P. Amestoy, T. Davis, I. Duff, "An Approximate Minimum Degree Ordering Algorithm", SIAM J. Matrix Anal.
// Appl. 17(4), 1996. Written from the paper.
#pragma once

#include <vector>

#include "graph.hpp"

namespace ssolve::cholesky {

// order[k] is the vertex to eliminate k-th. Vertices that depend on each other are close in it: it goes through
// the tree of the eliminations subtree by subtree, so what follows finds its data in the caches.
std::vector<Index> amd_order(const Graph& graph);

}  // namespace ssolve::cholesky
