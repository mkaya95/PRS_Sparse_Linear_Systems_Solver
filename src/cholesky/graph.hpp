// The graph of a symmetric matrix, which is all that the ordering and the symbolic factorization look at:
// vertex i for row i, and an edge for every entry off the diagonal.
#pragma once

#include <cstdint>
#include <vector>

#include "huge_pages.hpp"
#include "ssolve/matrix.hpp"

namespace ssolve::cholesky {

struct Graph {
  std::vector<std::int64_t> ptr;  // the neighbours of v are adj[ptr[v]] .. adj[ptr[v + 1] - 1]
  LargeVector<Index> adj;
  std::vector<Index> weight;      // how many rows v stands for

  Index size() const { return static_cast<Index>(weight.size()); }
  std::int64_t entries() const { return static_cast<std::int64_t>(adj.size()); }
};

// The graph of the matrix whose lower triangle has this pattern. Diagonal entries are ignored.
Graph graph_of(Index n, const std::int64_t* col_ptr, const Index* row, int threads = 1);

// Rows with the same neighbours, themselves included, have the same structure all through the elimination. A
// finite element mesh with several unknowns per node is full of them. Here each such group is one vertex.
struct CompressedGraph {
  Graph graph;
  std::vector<Index> member_ptr;  // the rows of vertex v are member[member_ptr[v]] .. in increasing order
  std::vector<Index> member;
};
// Leaves every row its own vertex when there is little to gain.
CompressedGraph compress(Graph graph, int threads = 1);

}  // namespace ssolve::cholesky
