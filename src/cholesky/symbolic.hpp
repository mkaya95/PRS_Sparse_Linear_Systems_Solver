// Symbolic factorization: the structure of L, its size and the work, before any value is computed.
//
// "Column" always means a column of L. The elimination tree (J. Liu, SIAM J. Matrix Anal. Appl. 11(1), 1990)
// has parent[j] = the first row below the diagonal in column j. Column j changes only its ancestors, so
// disjoint subtrees are independent.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "graph.hpp"
#include "ssolve/matrix.hpp"

namespace ssolve::cholesky {

// Eliminating the vertices of a graph one after the other. Steps are numbered in a postorder of the elimination
// tree: children come before parents and every subtree is contiguous. The vertex of step k stands for
// graph.weight[order[k]] rows, which are consecutive columns of L and a chain in the tree of the rows.
struct Elimination {
  std::vector<Index> order;     // order[k] is the vertex eliminated in step k
  std::vector<Index> parent;    // of step k, -1 for a root
  std::vector<Index> count;     // entries of the first column of step k in L, the diagonal included
  std::vector<std::int64_t> later_ptr;  // the neighbours of step k in the graph that are eliminated after it:
  LargeVector<Index> later;             // the steps later[later_ptr[k]] .. later[later_ptr[k + 1] - 1]
  // Parts of the tree that different threads can work on: each is a range of steps [first, second) that holds all the
  // descendants of its steps. In increasing order, and none if the work is not shared.
  std::vector<std::pair<Index, Index>> domains;
  double entries = 0.0;         // of L
  double squares = 0.0;         // Σ (entries of a column)², the multiply-adds of the factorization
};
// Takes any order of the vertices and replaces it by an equivalent postorder, which gives the same fill. The
// time is almost proportional to the size of the graph, not of L. This, find_supernodes and by_rows share their work
// with the team that calls them (see team.hpp). The result does not depend on it.
Elimination eliminate(const Graph& graph, const std::vector<Index>& order);

// post[k] is the k-th node of a forest, with children before parents and every subtree contiguous.
std::vector<Index> postorder(const std::vector<Index>& parent);

// Supernodes: runs of columns with the same rows below the run, which are then one dense block of L.
//
// Supernode s has the columns start[s] .. start[s + 1] - 1 and, below them, the rows
// rows[row_ptr[s]] .. rows[row_ptr[s + 1] - 1]. Its front is the dense matrix over its columns followed by
// its rows. place[k] is the position of rows[k] in the front of the parent supernode. Columns and rows are
// those of L, so they count the rows each vertex stands for.
struct Supernodes {
  std::vector<Index> start;
  std::vector<Index> parent;                 // supernode, -1 for a root
  std::vector<std::int64_t> row_ptr;
  LargeVector<Index> rows;
  LargeVector<Index> place;
  std::vector<std::int64_t> child_ptr;       // children of s: child[child_ptr[s]] ..., in increasing order
  std::vector<Index> child;
  std::vector<std::int64_t> factor_ptr;      // where the (columns + rows) x columns block of s starts in L

  Index size() const { return static_cast<Index>(parent.size()); }
  Index columns(Index s) const { return start[s + 1] - start[s]; }
  Index below(Index s) const { return static_cast<Index>(row_ptr[s + 1] - row_ptr[s]); }
};
Supernodes find_supernodes(const Graph& graph, const Elimination& steps);

// Multiply-adds to factorize supernode s, the measure used to share work between threads.
double supernode_work(const Supernodes& nodes, Index s);

// The most update-matrix entries alive at once when supernodes are factorized one after the other.
std::int64_t peak_update_entries(const Supernodes& nodes);

// The same elimination row by row: order[k] is the row of A that is row k of L, and so on.
struct RowElimination {
  std::vector<Index> order;
  std::vector<Index> parent;
  std::vector<Index> count;
};
RowElimination by_rows(const CompressedGraph& graph, const Elimination& steps);

// One triangle of P A Pᵀ by columns, not sorted inside a column. Row i of A becomes row new_index[i].
struct PermutedTriangle {
  std::vector<std::int64_t> ptr;
  LargeVector<Index> index;           // row indices
  LargeVector<std::int64_t> source;   // which value of A: entry k, or the conjugate of entry -k - 1
};
enum class Triangle { Upper, Lower };
PermutedTriangle permute_triangle(Index n, const std::int64_t* col_ptr, const Index* row,
                                  const std::vector<Index>& new_index, Triangle triangle, int threads = 1);

std::vector<Index> inverse(const std::vector<Index>& order);

}  // namespace ssolve::cholesky
