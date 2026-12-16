#include "symbolic.hpp"

#include <algorithm>
#include <utility>

#include "parallel_buckets.hpp"

namespace ssolve::cholesky {

namespace {

constexpr Index kNone = -1;

// Returns the elimination tree, and gathers for every step the neighbours that come after it. Half of the neighbours
// do, in no order a processor could predict, so they are told apart without a branch.
std::vector<Index> elimination_tree(const Graph& graph, const std::vector<Index>& order,
                                    std::vector<std::int64_t>& later_ptr, LargeVector<Index>& later) {
  const Index n = graph.size();
  const std::vector<Index> position = inverse(order);
  std::vector<Index> parent(static_cast<std::size_t>(n), kNone);
  std::vector<Index> shortcut(static_cast<std::size_t>(n), kNone);  // an ancestor, to skip walked paths
  std::vector<Index> earlier(static_cast<std::size_t>(n) + 1);
  later_ptr.resize(static_cast<std::size_t>(n) + 1);
  later.resize(static_cast<std::size_t>(graph.entries()) / 2 + 1);
  std::int64_t found = 0;
  for (Index k = 0; k < n; ++k) {
    const Index v = order[k];
    later_ptr[k] = found;
    Index before = 0;
    for (std::int64_t p = graph.ptr[v]; p < graph.ptr[v + 1]; ++p) {
      const Index i = position[graph.adj[p]];
      earlier[before] = later[found] = i;
      before += i < k;
      found += i > k;
    }
    for (Index p = 0; p < before; ++p) {
      for (Index i = earlier[p]; i != kNone && i < k;) {
        const Index up = shortcut[i];
        shortcut[i] = k;
        if (up == kNone) parent[i] = k;
        i = up;
      }
    }
  }
  later_ptr[n] = found;
  later.resize(static_cast<std::size_t>(found));
  return parent;
}

// The entries of every column, without visiting them (J. Gilbert, E. Ng, B. Peyton, SIAM J. Matrix Anal. Appl.
// 15(4), 1994). Row i of L holds the steps of a subtree: the paths from the entries of row i of A up to i. So
// column j has as many entries as there are subtrees through j. Here each subtree adds its weight at its leaves
// and takes it away where two of its branches meet and above its root. The sum over the descendants of j is
// then the number of subtrees through j.
std::vector<Index> column_counts(const Graph& graph, const Elimination& steps) {
  const std::vector<Index>& parent = steps.parent;
  const Index n = graph.size();
  const std::size_t size = static_cast<std::size_t>(n);
  std::vector<std::int64_t> sum(size, 0);
  std::vector<Index> first(size);                  // the first descendant of j in the postorder
  std::vector<Index> last_leaf(size, kNone);       // of the subtree of row i, so far
  std::vector<Index> above(size);                  // towards the root of the part of the tree visited so far
  for (Index j = 0; j < n; ++j) first[j] = above[j] = j;
  for (Index j = 0; j < n; ++j) {
    if (parent[j] != kNone) first[parent[j]] = std::min(first[parent[j]], first[j]);
  }
  const auto visited_root = [&](Index i) {
    Index root = i;
    while (above[root] != root) root = above[root];
    while (above[i] != root) i = std::exchange(above[i], root);
    return root;
  };
  for (Index j = 0; j < n; ++j) {
    const Index own = graph.weight[steps.order[j]];
    if (first[j] == j) sum[j] += own;  // j is a leaf of the tree, and so of its own subtree
    if (parent[j] != kNone) sum[parent[j]] -= own;
    for (std::int64_t p = steps.later_ptr[j]; p < steps.later_ptr[j + 1]; ++p) {
      const Index i = steps.later[p];
      if (last_leaf[i] >= first[j]) continue;  // a leaf below j is known
      const std::int64_t w = graph.weight[steps.order[i]];
      sum[j] += w;
      // The branches of j and of the leaf before it meet at their lowest common ancestor. The first leaf meets
      // the root of the subtree, i, which counted itself only if it has no descendants.
      if (last_leaf[i] != kNone) sum[visited_root(last_leaf[i])] -= w;
      last_leaf[i] = j;
    }
    if (parent[j] != kNone) above[j] = parent[j];
  }
  std::vector<Index> count(size);
  for (Index j = 0; j < n; ++j) {
    if (parent[j] != kNone) sum[parent[j]] += sum[j];
    count[j] = static_cast<Index>(sum[j]);
  }
  return count;
}

}  // namespace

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

std::vector<Index> inverse(const std::vector<Index>& order) {
  std::vector<Index> to(order.size());
  for (std::size_t k = 0; k < order.size(); ++k) to[order[k]] = static_cast<Index>(k);
  return to;
}

Elimination eliminate(const Graph& graph, const std::vector<Index>& order) {
  Elimination steps;
  const std::size_t n = order.size();
  std::vector<std::int64_t> later_ptr;
  LargeVector<Index> later;
  const std::vector<Index> tree = elimination_tree(graph, order, later_ptr, later);
  const std::vector<Index> post = postorder(tree);
  const std::vector<Index> step = inverse(post);
  steps.order.resize(n);
  steps.parent.resize(n);
  steps.later_ptr.resize(n + 1);
  steps.later.resize(later.size());
  std::int64_t to = 0;
  for (std::size_t k = 0; k < n; ++k) {
    const Index old = post[k];
    steps.order[k] = order[old];
    steps.parent[k] = tree[old] == kNone ? kNone : step[tree[old]];
    // Neighbours are on one path to the root, so they are still later steps.
    steps.later_ptr[k] = to;
    for (std::int64_t p = later_ptr[old]; p < later_ptr[old + 1]; ++p) steps.later[to++] = step[later[p]];
  }
  steps.later_ptr[n] = to;
  steps.count = column_counts(graph, steps);
  for (std::size_t k = 0; k < n; ++k) {
    const Index weight = graph.weight[steps.order[k]];
    for (Index c = 0; c < weight; ++c) {
      const double count = steps.count[k] - c;
      steps.entries += count;
      steps.squares += count * count;
    }
  }
  return steps;
}

RowElimination by_rows(const CompressedGraph& compressed, const Elimination& steps) {
  RowElimination out;
  const std::size_t n = compressed.member.size();
  out.order.reserve(n);
  out.parent.resize(n);
  out.count.resize(n);
  std::vector<Index> first(steps.order.size());  // the first row of each step
  for (std::size_t k = 0; k < steps.order.size(); ++k) {
    first[k] = static_cast<Index>(out.order.size());
    const Index v = steps.order[k];
    for (Index m = compressed.member_ptr[v]; m < compressed.member_ptr[v + 1]; ++m) {
      out.order.push_back(compressed.member[m]);
    }
  }
  for (std::size_t k = 0; k < steps.order.size(); ++k) {
    const Index rows = compressed.graph.weight[steps.order[k]];
    for (Index i = 0; i < rows; ++i) {
      const Index row = first[k] + i;
      out.count[row] = steps.count[k] - i;
      out.parent[row] = i + 1 < rows ? row + 1 : steps.parent[k] == kNone ? kNone : first[steps.parent[k]];
    }
  }
  return out;
}

PermutedTriangle permute_triangle(Index n, const std::int64_t* col_ptr, const Index* row,
                                  const std::vector<Index>& new_index, Triangle triangle, int threads) {
  PermutedTriangle out;
  const bool upper = triangle == Triangle::Upper;
  const auto column_of = [upper](Index r, Index c) { return upper ? std::max(r, c) : std::min(r, c); };
  ParallelBuckets buckets(n, col_ptr, threads);
  out.ptr = buckets.count([&](Index j, const auto& take) {
    for (std::int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) take(column_of(new_index[row[k]], new_index[j]));
  });
  out.index.resize(static_cast<std::size_t>(out.ptr[n]));
  out.source.resize(static_cast<std::size_t>(out.ptr[n]));
  buckets.fill([&](Index j, const auto& take) {
    const Index c = new_index[j];
    for (std::int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
      const Index r = new_index[row[k]];
      const std::int64_t to = take(column_of(r, c));
      out.index[to] = upper ? std::min(r, c) : std::max(r, c);
      // A(row, j) sits at (r, c). If that is in the other triangle, the wanted entry is its conjugate.
      out.source[to] = (upper ? r <= c : r >= c) ? k : -k - 1;
    }
  });
  return out;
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

Supernodes find_supernodes(const Graph& graph, const Elimination& steps) {
  const std::vector<Index>&parent = steps.parent, &count = steps.count;
  const Index n = graph.size();
  const auto weight = [&](Index k) { return graph.weight[steps.order[k]]; };
  struct Block {
    Index first;     // step
    Index end;
    Index columns;   // of L
    Index below;
    double entries;  // of L itself, without the zeros merging added
  };
  // Blocks in the order of the steps. In a postorder, the block before a block is its last child, or is unrelated.
  std::vector<Block> blocks;
  for (Index k = 0; k < n;) {
    Block block = {k, k, 0, 0, 0.0};
    do {
      const Index rows = weight(block.end);
      block.entries += trapezoid(rows, count[block.end] - rows);
      block.below = count[block.end] - rows;
      block.columns += rows;
      ++block.end;
    } while (block.end < n && parent[block.end - 1] == block.end && count[block.end] == block.below);
    k = block.end;
    while (!blocks.empty()) {
      const Block& child = blocks.back();
      const Index up = parent[child.end - 1];
      if (up < block.first || up >= block.end) break;  // also when it is a root, up = -1
      const double columns = static_cast<double>(child.columns) + block.columns;
      const double stored = trapezoid(columns, block.below);
      const double held = child.entries + block.entries;
      if (!worth_merging(columns, stored - held, stored)) break;
      block = {child.first, block.end, child.columns + block.columns, block.below, held};
      blocks.pop_back();
    }
    blocks.push_back(block);
  }

  Supernodes nodes;
  const Index count_s = static_cast<Index>(blocks.size());
  std::vector<Index> node_of(static_cast<std::size_t>(n));
  std::vector<Index> first_row(static_cast<std::size_t>(n));  // the first column of L of each step
  nodes.start.assign(1, 0);
  nodes.start.reserve(blocks.size() + 1);
  nodes.row_ptr.assign(1, 0);
  nodes.factor_ptr.assign(1, 0);
  for (Index s = 0, row = 0; s < count_s; ++s) {
    const Block& block = blocks[s];
    for (Index k = block.first; k < block.end; ++k) {
      node_of[k] = s;
      first_row[k] = row;
      row += weight(k);
    }
    nodes.start.push_back(row);
    nodes.row_ptr.push_back(nodes.row_ptr.back() + block.below);
    nodes.factor_ptr.push_back(nodes.factor_ptr.back() +
                               (static_cast<std::int64_t>(block.columns) + block.below) * block.columns);
  }

  nodes.parent.resize(blocks.size());
  nodes.child_ptr.assign(blocks.size() + 1, 0);
  for (Index s = 0; s < count_s; ++s) {
    const Index up = parent[blocks[s].end - 1];
    nodes.parent[s] = up == kNone ? kNone : node_of[up];
    if (up != kNone) ++nodes.child_ptr[nodes.parent[s] + 1];
  }
  for (Index s = 0; s < count_s; ++s) nodes.child_ptr[s + 1] += nodes.child_ptr[s];
  nodes.child.resize(static_cast<std::size_t>(nodes.child_ptr[count_s]));
  std::vector<std::int64_t> fill(nodes.child_ptr.begin(), nodes.child_ptr.end() - 1);
  for (Index s = 0; s < count_s; ++s) {
    if (nodes.parent[s] != kNone) nodes.child[fill[nodes.parent[s]]++] = s;
  }

  // The steps below s: the later neighbours of its own and the steps below its children, without its own.
  std::vector<std::int64_t> below_ptr(blocks.size() + 1, 0);
  std::vector<Index> below;
  std::vector<Index> added(static_cast<std::size_t>(n), kNone);
  for (Index s = 0; s < count_s; ++s) {
    const Index end = blocks[s].end;
    const auto add = [&](Index k) {
      if (k < end || added[k] == s) return;
      added[k] = s;
      below.push_back(k);
    };
    const std::int64_t last = steps.later_ptr[end];
    for (std::int64_t p = steps.later_ptr[blocks[s].first]; p < last; ++p) add(steps.later[p]);
    for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) {
      const Index child = nodes.child[c];
      for (std::int64_t k = below_ptr[child]; k < below_ptr[child + 1]; ++k) add(below[k]);
    }
    std::sort(below.begin() + below_ptr[s], below.end());
    below_ptr[s + 1] = static_cast<std::int64_t>(below.size());
  }

  // From steps to rows of L.
  nodes.rows.resize(static_cast<std::size_t>(nodes.row_ptr[count_s]));
  nodes.place.resize(nodes.rows.size());
  std::vector<Index>& position = added;  // reused: the position of a step in the front of the current parent
  for (Index s = 0; s < count_s; ++s) {
    for (Index k = blocks[s].first; k < blocks[s].end; ++k) position[k] = first_row[k] - nodes.start[s];
    Index* const rows = nodes.rows.data() + nodes.row_ptr[s];
    Index row = 0;
    for (std::int64_t k = below_ptr[s]; k < below_ptr[s + 1]; ++k) {
      position[below[k]] = nodes.columns(s) + row;
      const Index weight_k = weight(below[k]);
      for (Index i = 0; i < weight_k; ++i) rows[row++] = first_row[below[k]] + i;
    }
    for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) {
      const Index child = nodes.child[c];
      Index* place = nodes.place.data() + nodes.row_ptr[child];
      for (std::int64_t k = below_ptr[child]; k < below_ptr[child + 1]; ++k) {
        const Index weight_k = weight(below[k]);
        for (Index i = 0; i < weight_k; ++i) *place++ = position[below[k]] + i;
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
