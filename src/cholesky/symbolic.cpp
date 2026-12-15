#include "symbolic.hpp"

#include <algorithm>

namespace ssolve::cholesky {

namespace {
constexpr Index kNone = -1;
}

PermutedTriangle permute_triangle(Index n, const std::int64_t* col_ptr, const Index* row,
                                  const std::vector<Index>& new_index, Triangle triangle) {
  PermutedTriangle out;
  out.ptr.assign(static_cast<std::size_t>(n) + 1, 0);
  const bool upper = triangle == Triangle::Upper;
  const auto column_of = [upper](Index r, Index c) { return upper ? std::max(r, c) : std::min(r, c); };
  for (Index j = 0; j < n; ++j) {
    for (std::int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
      ++out.ptr[static_cast<std::size_t>(column_of(new_index[row[k]], new_index[j])) + 1];
    }
  }
  for (Index j = 0; j < n; ++j) out.ptr[j + 1] += out.ptr[j];
  out.index.resize(static_cast<std::size_t>(out.ptr[n]));
  out.source.resize(static_cast<std::size_t>(out.ptr[n]));
  std::vector<std::int64_t> fill(out.ptr.begin(), out.ptr.end() - 1);
  for (Index j = 0; j < n; ++j) {
    for (std::int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
      const Index r = new_index[row[k]], c = new_index[j];
      const std::int64_t to = fill[column_of(r, c)]++;
      out.index[to] = upper ? std::min(r, c) : std::max(r, c);
      // A(row, j) sits at (r, c). If that is in the other triangle, the wanted entry is its conjugate.
      out.source[to] = (upper ? r <= c : r >= c) ? k : -k - 1;
    }
  }
  return out;
}

std::vector<Index> elimination_tree(const PermutedTriangle& upper) {
  const Index n = static_cast<Index>(upper.ptr.size()) - 1;
  std::vector<Index> parent(static_cast<std::size_t>(n), kNone);
  std::vector<Index> shortcut(static_cast<std::size_t>(n), kNone);  // an ancestor, to skip walked paths
  for (Index k = 0; k < n; ++k) {
    for (std::int64_t p = upper.ptr[k]; p < upper.ptr[k + 1]; ++p) {
      Index i = upper.index[p];
      while (i != kNone && i < k) {
        const Index up = shortcut[i];
        shortcut[i] = k;
        if (up == kNone) parent[i] = k;
        i = up;
      }
    }
  }
  return parent;
}

std::vector<Index> column_counts(const PermutedTriangle& upper, const std::vector<Index>& parent) {
  const Index n = static_cast<Index>(parent.size());
  std::vector<Index> count(static_cast<std::size_t>(n), 1), visited(static_cast<std::size_t>(n), kNone);
  // Row k of L holds exactly the nodes on the tree paths from the entries of row k of A up to k.
  for (Index k = 0; k < n; ++k) {
    visited[k] = k;
    for (std::int64_t p = upper.ptr[k]; p < upper.ptr[k + 1]; ++p) {
      for (Index i = upper.index[p]; visited[i] != k; i = parent[i]) {
        visited[i] = k;
        ++count[i];
      }
    }
  }
  return count;
}

std::vector<Index> postorder(const std::vector<Index>& parent) {
  const Index n = static_cast<Index>(parent.size());
  std::vector<Index> first_child(static_cast<std::size_t>(n), kNone), sibling(static_cast<std::size_t>(n), kNone);
  for (Index i = n - 1; i >= 0; --i) {
    if (parent[i] == kNone) continue;
    sibling[i] = first_child[parent[i]];
    first_child[parent[i]] = i;
  }
  std::vector<Index> post, stack;
  post.reserve(static_cast<std::size_t>(n));
  for (Index root = 0; root < n; ++root) {
    if (parent[root] != kNone) continue;
    stack.push_back(root);
    while (!stack.empty()) {
      const Index i = stack.back();
      const Index child = first_child[i];
      if (child != kNone) {
        first_child[i] = sibling[child];  // visit this child now and the next one when back at i
        stack.push_back(child);
      } else {
        post.push_back(i);
        stack.pop_back();
      }
    }
  }
  return post;
}

namespace {

// Stored entries of a block of `columns` dense columns above `below` rows, the lower triangle only.
double trapezoid(double columns, double below) { return columns * (columns + 1) / 2 + columns * below; }

// Whether to store a supernode and its last child as one, given the share of explicit zeros that adds.
// Small blocks cost more in bookkeeping than in arithmetic, so they may hold more zeros.
bool worth_merging(double columns, double zeros, double stored) {
  const double share = zeros / stored;
  if (columns <= 4) return true;
  if (columns <= 16) return share < 0.5;
  if (columns <= 48) return share < 0.1;
  return share < 0.05;
}

}  // namespace

Supernodes find_supernodes(const PermutedTriangle& lower, const std::vector<Index>& parent,
                           const std::vector<Index>& count) {
  const Index n = static_cast<Index>(parent.size());
  struct Block {
    Index first;
    Index columns;
    Index below;
    double entries;  // of L itself, without the zeros merging added
  };
  // Blocks in column order. In a postorder, the block before a block is its last child, or is unrelated.
  std::vector<Block> blocks;
  for (Index j = 0; j < n;) {
    Index end = j + 1;
    double entries = count[j];
    while (end < n && parent[end - 1] == end && count[end] == count[end - 1] - 1) entries += count[end++];
    Block block = {j, end - j, count[end - 1] - 1, entries};
    while (!blocks.empty()) {
      const Block& child = blocks.back();
      const Index up = parent[child.first + child.columns - 1];
      if (up < block.first || up >= block.first + block.columns) break;  // also when it is a root, up = -1
      const double columns = static_cast<double>(child.columns) + block.columns;
      const double stored = trapezoid(columns, block.below);
      const double held = child.entries + block.entries;
      if (!worth_merging(columns, stored - held, stored)) break;
      block = {child.first, child.columns + block.columns, block.below, held};
      blocks.pop_back();
    }
    blocks.push_back(block);
    j = end;
  }

  Supernodes nodes;
  const Index count_s = static_cast<Index>(blocks.size());
  std::vector<Index> node_of(static_cast<std::size_t>(n));
  nodes.start.reserve(blocks.size() + 1);
  nodes.row_ptr.assign(1, 0);
  nodes.factor_ptr.assign(1, 0);
  for (Index s = 0; s < count_s; ++s) {
    const Block& block = blocks[s];
    nodes.start.push_back(block.first);
    for (Index j = 0; j < block.columns; ++j) node_of[block.first + j] = s;
    nodes.row_ptr.push_back(nodes.row_ptr.back() + block.below);
    nodes.factor_ptr.push_back(nodes.factor_ptr.back() +
                               (static_cast<std::int64_t>(block.columns) + block.below) * block.columns);
  }
  nodes.start.push_back(n);

  nodes.parent.resize(blocks.size());
  nodes.child_ptr.assign(blocks.size() + 1, 0);
  for (Index s = 0; s < count_s; ++s) {
    const Index up = parent[nodes.start[s + 1] - 1];
    nodes.parent[s] = up == kNone ? kNone : node_of[up];
    if (up != kNone) ++nodes.child_ptr[nodes.parent[s] + 1];
  }
  for (Index s = 0; s < count_s; ++s) nodes.child_ptr[s + 1] += nodes.child_ptr[s];
  nodes.child.resize(static_cast<std::size_t>(nodes.child_ptr[count_s]));
  std::vector<std::int64_t> fill(nodes.child_ptr.begin(), nodes.child_ptr.end() - 1);
  for (Index s = 0; s < count_s; ++s) {
    if (nodes.parent[s] != kNone) nodes.child[fill[nodes.parent[s]]++] = s;
  }

  // The rows below s: those of A in its columns and those of its children, without its own columns.
  nodes.rows.resize(static_cast<std::size_t>(nodes.row_ptr[count_s]));
  std::vector<Index> added(static_cast<std::size_t>(n), kNone);
  for (Index s = 0; s < count_s; ++s) {
    std::int64_t to = nodes.row_ptr[s];
    const Index end = nodes.start[s + 1];
    const auto add = [&](Index r) {
      if (r < end || added[r] == s) return;
      added[r] = s;
      nodes.rows[to++] = r;
    };
    for (std::int64_t p = lower.ptr[nodes.start[s]]; p < lower.ptr[end]; ++p) add(lower.index[p]);
    for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) {
      const Index child = nodes.child[c];
      for (std::int64_t k = nodes.row_ptr[child]; k < nodes.row_ptr[child + 1]; ++k) add(nodes.rows[k]);
    }
    std::sort(nodes.rows.begin() + nodes.row_ptr[s], nodes.rows.begin() + to);
  }

  nodes.place.resize(nodes.rows.size());
  std::vector<Index>& position = added;  // reused: the position of a row in the front of the current parent
  for (Index s = 0; s < count_s; ++s) {
    const Index columns = nodes.columns(s);
    for (Index j = 0; j < columns; ++j) position[nodes.start[s] + j] = j;
    for (std::int64_t k = nodes.row_ptr[s]; k < nodes.row_ptr[s + 1]; ++k) {
      position[nodes.rows[k]] = columns + static_cast<Index>(k - nodes.row_ptr[s]);
    }
    for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) {
      const Index child = nodes.child[c];
      for (std::int64_t k = nodes.row_ptr[child]; k < nodes.row_ptr[child + 1]; ++k) {
        nodes.place[k] = position[nodes.rows[k]];
      }
    }
  }
  return nodes;
}

double supernode_work(const Supernodes& nodes, Index s) {
  const double columns = nodes.columns(s), below = nodes.below(s);
  // Σ (below + i)² for i = 1 .. columns, halved, plus a share for assembling the front.
  const double squares = columns * (below * below + below * (columns + 1) + (columns + 1) * (2 * columns + 1) / 6);
  return squares / 2 + 2 * (columns + below) * (columns + below) / 2 + 200;
}

std::int64_t peak_update_entries(const Supernodes& nodes) {
  std::int64_t alive = 0, peak = 0;
  const auto update = [&](Index s) {
    const std::int64_t below = nodes.below(s);
    return below * below;
  };
  for (Index s = 0; s < nodes.size(); ++s) {
    alive += update(s);
    peak = std::max(peak, alive);
    for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) alive -= update(nodes.child[c]);
  }
  return peak;
}

}  // namespace ssolve::cholesky
