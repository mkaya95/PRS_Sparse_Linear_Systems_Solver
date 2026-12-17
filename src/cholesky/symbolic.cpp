#include "symbolic.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

#include "parallel_buckets.hpp"
#include "team.hpp"

namespace ssolve::cholesky {

namespace {

constexpr Index kNone = -1;
constexpr Index kChunk = 8192;  // of a loop over steps or rows

// The neighbours of every step, as steps: first those after it, then, at the other end, those before it. Half of the
// neighbours are on either side, in no order a processor could predict, so they are told apart without a branch.
struct Neighbours {
  std::vector<std::int64_t> ptr;        // of step k: step[ptr[k]] .. step[ptr[k + 1] - 1]
  std::vector<std::int64_t> later_end;  // those before it start here
  LargeVector<Index> step;
};
Neighbours by_steps(const Graph& graph, const std::vector<Index>& order) {
  const Index n = graph.size();
  const std::vector<Index> position = inverse(order);
  Neighbours out;
  out.ptr.resize(static_cast<std::size_t>(n) + 1);
  out.later_end.resize(static_cast<std::size_t>(n));
  out.step.resize(static_cast<std::size_t>(graph.entries()) + 1);
  out.ptr[0] = 0;
  for (Index k = 0; k < n; ++k) out.ptr[k + 1] = out.ptr[k] + graph.ptr[order[k] + 1] - graph.ptr[order[k]];
  for_chunks(n, kChunk, [&](Index begin, Index end) {
    std::vector<Index> earlier;
    for (Index k = begin; k < end; ++k) {
      const Index v = order[k];
      std::int64_t after = out.ptr[k];
      Index before = 0;
      earlier.resize(static_cast<std::size_t>(graph.ptr[v + 1] - graph.ptr[v]) + 1);
      for (std::int64_t p = graph.ptr[v]; p < graph.ptr[v + 1]; ++p) {
        const Index i = position[graph.adj[p]];
        earlier[before] = i;
        out.step[after] = i;
        before += i < k;
        after += i > k;
      }
      out.later_end[k] = after;
      std::copy_n(earlier.begin(), before, out.step.begin() + after);
    }
  });
  return out;
}

std::vector<Index> elimination_tree(const Neighbours& neighbours) {
  const Index n = static_cast<Index>(neighbours.later_end.size());
  std::vector<Index> parent(static_cast<std::size_t>(n), kNone);
  std::vector<Index> shortcut(static_cast<std::size_t>(n), kNone);  // an ancestor, to skip walked paths
  for (Index k = 0; k < n; ++k) {
    for (std::int64_t p = neighbours.later_end[k]; p < neighbours.ptr[k + 1]; ++p) {
      for (Index i = neighbours.step[p]; i != kNone && i < k;) {
        const Index up = shortcut[i];
        shortcut[i] = k;
        if (up == kNone) parent[i] = k;
        i = up;
      }
    }
  }
  return parent;
}

// For Elimination::domains. descendant[j] is the first descendant of j, so j and all of them are the steps
// descendant[j] .. j. Neighbouring subtrees become one domain until it is large enough to be worth a task.
std::vector<std::pair<Index, Index>> find_domains(const std::vector<Index>& descendant) {
  std::vector<std::pair<Index, Index>> domains;
  const Index n = static_cast<Index>(descendant.size());
  const Index threads = omp_get_num_threads();
  if (threads == 1) return domains;
  const Index largest = std::max<Index>(500, n / (8 * threads));
  for (Index j = n - 1; j >= 0;) {
    if (j - descendant[j] >= largest) {
      --j;
      continue;
    }
    if (!domains.empty() && domains.back().first == j + 1 && domains.back().second - descendant[j] <= largest) {
      domains.back().first = descendant[j];
    } else {
      domains.emplace_back(descendant[j], j + 1);
    }
    j = descendant[j] - 1;
  }
  std::reverse(domains.begin(), domains.end());
  return domains;
}

// The entries of every column, without visiting them (J. Gilbert, E. Ng, B. Peyton, SIAM J. Matrix Anal. Appl.
// 15(4), 1994). Row i of L holds the steps of a subtree: the paths from the entries of row i of A up to i. So
// column j has as many entries as there are subtrees through j. Here each subtree adds its weight at its leaves
// and takes it away where two of its branches meet and above its root. The sum over the descendants of j is
// then the number of subtrees through j.
//
// The steps of a domain add only to each other, apart from a few amounts for the steps above. These, and the subtrees
// whose branches meet above the domains, wait until all domains are done.
std::vector<Index> column_counts(const Graph& graph, const Elimination& steps, const std::vector<Index>& first) {
  const std::vector<Index>& parent = steps.parent;
  const Index n = graph.size();
  const std::size_t size = static_cast<std::size_t>(n);
  std::vector<std::int64_t> sum(size, 0);
  std::vector<Index> count(size);
  std::vector<Index> above(size);  // towards the root of the part of the tree visited so far
  std::iota(above.begin(), above.end(), 0);
  const auto visited_root = [&](Index i) {
    Index root = i;
    while (above[root] != root) root = above[root];
    while (above[i] != root) i = std::exchange(above[i], root);
    return root;
  };
  // Goes through the steps of [begin, end). last_leaf[i]: of the subtree of row i, so far. add: to the sum of a step.
  const auto visit = [&](Index begin, Index end, std::vector<Index>& last_leaf, const auto& add, const auto& met) {
    for (Index j = begin; j < end; ++j) {
      const Index own = graph.weight[steps.order[j]];
      if (first[j] == j) sum[j] += own;  // j is a leaf of the tree, and so of its own subtree
      if (parent[j] != kNone) add(parent[j], -own);
      for (std::int64_t p = steps.later_ptr[j]; p < steps.later_ptr[j + 1]; ++p) {
        const Index i = steps.later[p];
        if (last_leaf[i] >= first[j]) continue;  // a leaf below j is known
        const std::int64_t w = graph.weight[steps.order[i]];
        sum[j] += w;
        // The branches of j and of the leaf before it meet at their lowest common ancestor. The first leaf meets
        // the root of the subtree, i, which counted itself only if it has no descendants.
        if (last_leaf[i] != kNone) {
          add(visited_root(last_leaf[i]), -w);
        } else {
          met(i);
        }
        last_leaf[i] = j;
      }
      if (parent[j] != kNone) above[j] = parent[j];
    }
  };

  struct Outside {
    std::vector<std::pair<Index, std::int64_t>> add;  // to the sum of a step
    std::vector<std::pair<Index, Index>> last_leaf;   // of the subtree of a row
  };
  const Index domains = static_cast<Index>(steps.domains.size());
  std::vector<Outside> outside(steps.domains.size());
  PerThread<std::vector<Index>> leaves;
  for_chunks(domains, 1, [&](Index d, Index) {
    const auto [begin, end] = steps.domains[d];
    Outside& out = outside[d];
    std::vector<Index>& last_leaf = leaves.mine();
    if (last_leaf.empty()) last_leaf.assign(size, kNone);
    const auto add = [&, end = end](Index i, std::int64_t amount) {
      if (i < end) {
        sum[i] += amount;
      } else {
        out.add.emplace_back(i, amount);
      }
    };
    visit(begin, end, last_leaf, add, [&, end = end](Index i) {
      if (i >= end) out.last_leaf.emplace_back(i, kNone);
    });
    for (auto& [i, leaf] : out.last_leaf) leaf = std::exchange(last_leaf[i], kNone);
    for (Index j = begin; j < end; ++j) {
      last_leaf[j] = kNone;
      if (parent[j] != kNone) add(parent[j], sum[j]);
      count[j] = static_cast<Index>(sum[j]);
    }
  });

  std::vector<Index> last_leaf(size, kNone);
  const auto add = [&](Index i, std::int64_t amount) { sum[i] += amount; };
  Index next = 0;  // step
  for (Index d = 0; d <= domains; ++d) {
    visit(next, d < domains ? steps.domains[d].first : n, last_leaf, add, [](Index) {});
    if (d == domains) break;
    next = steps.domains[d].second;
    for (const auto& [i, amount] : outside[d].add) sum[i] += amount;
    for (const auto& [i, leaf] : outside[d].last_leaf) {
      if (last_leaf[i] != kNone) sum[visited_root(last_leaf[i])] -= graph.weight[steps.order[i]];
      last_leaf[i] = leaf;
    }
  }
  next = 0;
  for (Index d = 0; d <= domains; ++d) {
    for (Index j = next; j < (d < domains ? steps.domains[d].first : n); ++j) {
      if (parent[j] != kNone) sum[parent[j]] += sum[j];
      count[j] = static_cast<Index>(sum[j]);
    }
    if (d < domains) next = steps.domains[d].second;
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
  for_chunks(static_cast<Index>(order.size()), kChunk, [&](Index begin, Index end) {
    for (Index k = begin; k < end; ++k) to[order[k]] = k;
  });
  return to;
}

Elimination eliminate(const Graph& graph, const std::vector<Index>& order) {
  Elimination steps;
  const Index n = graph.size();
  const Neighbours neighbours = by_steps(graph, order);
  const std::vector<Index> tree = elimination_tree(neighbours);
  const std::vector<Index> post = postorder(tree);
  const std::vector<Index> step = inverse(post);
  steps.order.resize(static_cast<std::size_t>(n));
  steps.parent.resize(static_cast<std::size_t>(n));
  steps.later_ptr.resize(static_cast<std::size_t>(n) + 1);
  steps.later_ptr[0] = 0;
  for (Index k = 0; k < n; ++k) {
    steps.later_ptr[k + 1] = steps.later_ptr[k] + neighbours.later_end[post[k]] - neighbours.ptr[post[k]];
  }
  steps.later.resize(static_cast<std::size_t>(steps.later_ptr[n]));
  for_chunks(n, kChunk, [&](Index begin, Index end) {
    std::int64_t to = steps.later_ptr[begin];
    for (Index k = begin; k < end; ++k) {
      const Index old = post[k];
      steps.order[k] = order[old];
      steps.parent[k] = tree[old] == kNone ? kNone : step[tree[old]];
      // Neighbours are on one path to the root, so they are still later steps.
      for (std::int64_t p = neighbours.ptr[old]; p < neighbours.later_end[old]; ++p) {
        steps.later[to++] = step[neighbours.step[p]];
      }
    }
  });
  std::vector<Index> descendant(static_cast<std::size_t>(n));  // the first one of each step
  for (Index j = 0; j < n; ++j) descendant[j] = j;
  for (Index j = 0; j < n; ++j) {
    const Index up = steps.parent[j];
    if (up != kNone) descendant[up] = std::min(descendant[up], descendant[j]);
  }
  steps.domains = find_domains(descendant);
  steps.count = column_counts(graph, steps, descendant);
  for (Index k = 0; k < n; ++k) {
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
  const std::size_t rows = compressed.member.size();
  const Index n = static_cast<Index>(steps.order.size());
  out.order.resize(rows);
  out.parent.resize(rows);
  out.count.resize(rows);
  std::vector<Index> first(static_cast<std::size_t>(n) + 1);  // the first row of each step
  first[0] = 0;
  for (Index k = 0; k < n; ++k) first[k + 1] = first[k] + compressed.graph.weight[steps.order[k]];
  for_chunks(n, kChunk, [&](Index begin, Index end) {
    for (Index k = begin; k < end; ++k) {
      const Index* const member = compressed.member.data() + compressed.member_ptr[steps.order[k]];
      for (Index row = first[k]; row < first[k + 1]; ++row) {
        out.order[row] = member[row - first[k]];
        out.count[row] = steps.count[k] - (row - first[k]);
        out.parent[row] = row + 1 < first[k + 1] ? row + 1 : steps.parent[k] == kNone ? kNone : first[steps.parent[k]];
      }
    }
  });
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
  // Adds the blocks of the steps [k, end) in their order. In a postorder, the block before a block is its last child,
  // or is unrelated. Returns where it stopped: the end, or the start of a block that goes on after it.
  const auto add_blocks = [&](Index k, Index end, std::vector<Block>& blocks) {
    while (k < end) {
      Block block = {k, k, 0, 0, 0.0};
      const auto goes_on = [&] { return parent[block.end - 1] == block.end && count[block.end] == block.below; };
      do {
        const Index rows = weight(block.end);
        block.entries += trapezoid(rows, count[block.end] - rows);
        block.below = count[block.end] - rows;
        block.columns += rows;
        ++block.end;
      } while (block.end < end && goes_on());
      if (block.end == end && end < n && goes_on()) break;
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
    return k;
  };
  const Index domains = static_cast<Index>(steps.domains.size());
  std::vector<std::vector<Block>> inside(steps.domains.size());
  std::vector<Index> stopped(steps.domains.size());
  for_chunks(domains, 1, [&](Index d, Index) {
    stopped[d] = add_blocks(steps.domains[d].first, steps.domains[d].second, inside[d]);
  });
  std::vector<Block> blocks;
  for (Index k = 0, d = 0; k < n;) {
    // The steps between two domains, one block at a time, because the block that a domain left open goes on here.
    if (d < domains && steps.domains[d].first <= k) {
      blocks.insert(blocks.end(), inside[d].begin(), inside[d].end());
      k = stopped[d++];
      continue;
    }
    k = add_blocks(k, d < domains ? steps.domains[d].first : n, blocks);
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

  // The steps below s: the later neighbours of its own and the steps below its children, without its own. There are at
  // most as many as rows, so they get the same places.
  LargeVector<Index> below(static_cast<std::size_t>(nodes.row_ptr[count_s]));
  std::vector<std::int64_t> below_end(blocks.size());
  const auto find_below = [&](Index s, std::vector<Index>& added) {
    const Index end = blocks[s].end;
    std::int64_t to = nodes.row_ptr[s];
    const auto add = [&](Index k) {
      if (k < end || added[k] == s) return;
      added[k] = s;
      below[to++] = k;
    };
    const std::int64_t last = steps.later_ptr[end];
    for (std::int64_t p = steps.later_ptr[blocks[s].first]; p < last; ++p) add(steps.later[p]);
    for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) {
      const Index child = nodes.child[c];
      for (std::int64_t k = nodes.row_ptr[child]; k < below_end[child]; ++k) add(below[k]);
    }
    std::sort(below.begin() + nodes.row_ptr[s], below.begin() + to);
    below_end[s] = to;
  };
  PerThread<std::vector<Index>> marks;
  const auto marks_of_thread = [&]() -> std::vector<Index>& {
    std::vector<Index>& own = marks.mine();
    if (own.empty()) own.assign(static_cast<std::size_t>(n), kNone);
    return own;
  };
  // Supernodes that lie in a domain have all their children there too.
  std::vector<std::pair<Index, Index>> shared;
  for (const auto& [begin, end] : steps.domains) {
    const Index s = blocks[node_of[begin]].first < begin ? node_of[begin] + 1 : node_of[begin];
    const Index last = node_of[end - 1];
    shared.emplace_back(s, std::max(s, blocks[last].end > end ? last : last + 1));
  }
  for_chunks(domains, 1, [&](Index d, Index) {
    std::vector<Index>& added = marks_of_thread();
    for (Index s = shared[d].first; s < shared[d].second; ++s) find_below(s, added);
  });
  {
    std::vector<Index>& added = marks_of_thread();
    for (Index s = 0, d = 0; s < count_s;) {
      if (d < domains && shared[d].first <= s) {
        s = std::max(s, shared[d++].second);
        continue;
      }
      find_below(s++, added);
    }
  }

  // From steps to rows of L.
  nodes.rows.resize(static_cast<std::size_t>(nodes.row_ptr[count_s]));
  nodes.place.resize(nodes.rows.size());
  for_chunks(count_s, 1024, [&](Index begin, Index end) {
    std::vector<Index>& position = marks_of_thread();  // reused: the position of a step in the front of s
    for (Index s = begin; s < end; ++s) {
      for (Index k = blocks[s].first; k < blocks[s].end; ++k) position[k] = first_row[k] - nodes.start[s];
      Index* const rows = nodes.rows.data() + nodes.row_ptr[s];
      Index row = 0;
      for (std::int64_t k = nodes.row_ptr[s]; k < below_end[s]; ++k) {
        position[below[k]] = nodes.columns(s) + row;
        const Index weight_k = weight(below[k]);
        for (Index i = 0; i < weight_k; ++i) rows[row++] = first_row[below[k]] + i;
      }
      for (std::int64_t c = nodes.child_ptr[s]; c < nodes.child_ptr[s + 1]; ++c) {
        const Index child = nodes.child[c];
        Index* place = nodes.place.data() + nodes.row_ptr[child];
        for (std::int64_t k = nodes.row_ptr[child]; k < below_end[child]; ++k) {
          const Index weight_k = weight(below[k]);
          for (Index i = 0; i < weight_k; ++i) *place++ = position[below[k]] + i;
        }
      }
    }
  });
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
