// Symbolic factorization: the structure of L, its size and the work, before any value is computed.
//
// Everything here uses the new numbering, in which row k is row order[k] of A. "Column" always means a column
// of L. The elimination tree (J. Liu, SIAM J. Matrix Anal. Appl. 11(1), 1990) has parent[j] = the first row
// below the diagonal in column j. Column j changes only its ancestors, so disjoint subtrees are independent.
#pragma once

#include <cstdint>
#include <vector>

#include "ssolve/matrix.hpp"

namespace ssolve::cholesky {

// One triangle of P A Pᵀ by columns, not sorted inside a column.
struct PermutedTriangle {
  std::vector<std::int64_t> ptr;
  std::vector<Index> index;           // row indices
  std::vector<std::int64_t> source;   // which value of A: entry k, or the conjugate of entry -k - 1
};
enum class Triangle { Upper, Lower };
PermutedTriangle permute_triangle(Index n, const std::int64_t* col_ptr, const Index* row,
                                  const std::vector<Index>& new_index, Triangle triangle);

// Both take the upper triangle. A root has parent -1.
std::vector<Index> elimination_tree(const PermutedTriangle& upper);
// The entries of each column of L, the diagonal included. Takes time proportional to their sum.
std::vector<Index> column_counts(const PermutedTriangle& upper, const std::vector<Index>& parent);

// post[k] is the k-th node, children before parents and every subtree contiguous.
std::vector<Index> postorder(const std::vector<Index>& parent);

// Supernodes: runs of columns with the same rows below the run, which are then one dense block of L.
//
// Supernode s has the columns start[s] .. start[s + 1] - 1 and, below them, the rows
// rows[row_ptr[s]] .. rows[row_ptr[s + 1] - 1]. Its front is the dense matrix over its columns followed by
// its rows. place[k] is the position of rows[k] in the front of the parent supernode.
struct Supernodes {
  std::vector<Index> start;
  std::vector<Index> parent;                 // supernode, -1 for a root
  std::vector<std::int64_t> row_ptr;
  std::vector<Index> rows;
  std::vector<Index> place;
  std::vector<std::int64_t> child_ptr;       // children of s: child[child_ptr[s]] ..., in increasing order
  std::vector<Index> child;
  std::vector<std::int64_t> factor_ptr;      // where the (columns + rows) x columns block of s starts in L

  Index size() const { return static_cast<Index>(parent.size()); }
  Index columns(Index s) const { return start[s + 1] - start[s]; }
  Index below(Index s) const { return static_cast<Index>(row_ptr[s + 1] - row_ptr[s]); }
};
// parent and count must be in postorder numbering; lower is the same matrix's lower triangle.
Supernodes find_supernodes(const PermutedTriangle& lower, const std::vector<Index>& parent,
                           const std::vector<Index>& count);

// Multiply-adds to factorize supernode s, the measure used to share work between threads.
double supernode_work(const Supernodes& nodes, Index s);

// The most update-matrix entries alive at once when supernodes are factorized one after the other.
std::int64_t peak_update_entries(const Supernodes& nodes);

}  // namespace ssolve::cholesky
