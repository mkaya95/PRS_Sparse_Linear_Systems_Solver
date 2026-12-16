// Separators are found on several scales (B. Hendrickson, E. Rothberg, SIAM J. Sci. Comput. 20(2), 1998;
// G. Karypis, V. Kumar, SIAM J. Sci. Comput. 20(1), 1998):
//
//   1. coarsen: two or three neighbours become one vertex, again and again, until only tens are left;
//   2. split that small graph: grow one half from several starting vertices and keep the best separator;
//   3. go back: at every scale the separator of the coarser graph is a separator here too, only a thick one.
//      Moving single vertices out of it makes it thin again (the local search of C. Fiduccia, R. Mattheyses).
//
// Written from the papers.
#include "nested_dissection.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <utility>

#include "amd_order.hpp"

namespace ssolve::cholesky {

namespace {

constexpr Index kNone = -1;
constexpr Index kCoarsest = 60;        // vertices at which coarsening stops
constexpr int kGroup = 4;              // vertices that become one, at most
constexpr int kStarts = 10;            // halves grown on the coarsest graph
constexpr Index kTriedSize = 10000;    // vertices up to which a search may be repeated
constexpr int kTries = 10;             // how many times, at most
constexpr double kWorthTrying = 3e4;   // see split_scales
constexpr double kLargestHalf = 0.66;  // of the total weight
constexpr int kSweeps = 6;             // local searches per scale, at most
static const std::int64_t kLeafRows = getenv("LEAF") ? atol(getenv("LEAF")) : 5000;  // pieces up to this size get minimum degree
constexpr int kMaxDepth = 40;          // of the recursion, also when the halves are very uneven
constexpr double kNoLimit = std::numeric_limits<double>::infinity();

// Whether an elimination that starts with a separator of s rows has no chance to stay below squares_to_beat. The
// separator alone, a dense block, has s³/3 squares. The whole graph has many times that: measured, 13 to 24 times on
// cubes, more on flat meshes, and 6 times on random graphs.
//
// On a coarser graph, where a vertex stands for w rows, the separator is still as thick as such a vertex. That is √w
// rows on a flat mesh and ∛w on a solid one, so it can still become √w times smaller.
bool is_hopeless(std::int64_t separator_rows, double rows_per_vertex, double squares_to_beat) {
  const double s = static_cast<double>(separator_rows) / std::sqrt(rows_per_vertex);
  return 2.0 * s * s * s > squares_to_beat;
}

// A linear congruential generator, started the same way every time, so that the ordering is reproducible.
class Random {
 public:
  Index below(Index count) {
    state_ = state_ * 1664525u + 1013904223u;
    return static_cast<Index>((static_cast<std::uint64_t>(state_) * static_cast<std::uint32_t>(count)) >> 32);
  }

 private:
  std::uint32_t state_ = 12345;
};

std::int64_t total_weight(const Graph& g) {
  return std::accumulate(g.weight.begin(), g.weight.end(), std::int64_t{0});
}

struct WeightedGraph {
  Graph graph;
  std::vector<Index> edge_weight;  // how many edges of the original graph each entry of adj stands for
};

// Calls visit(neighbour, weight of the edge) for every neighbour of v. Without edge weights all are 1.
template <class Visit>
void for_neighbours(const Graph& g, const std::vector<Index>& edge_weight, Index v, const Visit& visit) {
  const Index* const adj = g.adj.data();
  const std::int64_t begin = g.ptr[v], end = g.ptr[v + 1];
  if (edge_weight.empty()) {
    for (std::int64_t k = begin; k < end; ++k) visit(adj[k], 1);
  } else {
    const Index* const weight = edge_weight.data();
    for (std::int64_t k = begin; k < end; ++k) visit(adj[k], weight[k]);
  }
}

// ---- 1. Coarsening ---------------------------------------------------------------------------------------------

// Every vertex once, shuffled inside blocks. On a regular mesh the natural order would always join the same
// direction, which makes long thin vertices and poor separators. A shuffle of everything would lose the caches.
std::vector<Index> shuffled_in_blocks(Index n, Random& random) {
  constexpr Index kBlock = 4096;
  std::vector<Index> order(static_cast<std::size_t>(n));
  std::iota(order.begin(), order.end(), 0);
  for (Index begin = 0; begin < n; begin += kBlock) {
    for (Index i = std::min(kBlock, n - begin) - 1; i > 0; --i) {
      std::swap(order[begin + i], order[begin + random.below(i + 1)]);
    }
  }
  return order;
}

struct Groups {
  std::vector<Index> of;       // the group of each vertex: a vertex of the coarser graph
  std::vector<Index> weight;   // of each group

  Index count() const { return static_cast<Index>(weight.size()); }
};

// Small groups of neighbours. Each vertex joins the group, or the single vertex, it has the heaviest edge to.
// Vertices without neighbours join each other: alone they would keep the graph from getting smaller.
Groups group_neighbours(const Graph& g, const std::vector<Index>& edge_weight, Index heaviest,
                        Random& random) {
  const Index n = g.size();
  Groups groups;
  groups.of.assign(static_cast<std::size_t>(n), kNone);
  groups.weight.reserve(static_cast<std::size_t>(n / 2));
  std::vector<signed char> members;
  members.reserve(static_cast<std::size_t>(n / 2));
  std::vector<Index> waiting;  // per vertex, a group next to it that is still one single vertex
  Index loose = kNone;         // the group of vertices without neighbours that still has room
  for (const Index v : shuffled_in_blocks(n, random)) {
    if (groups.of[v] != kNone) continue;
    if (g.ptr[v] == g.ptr[v + 1]) {
      if (loose == kNone || groups.weight[loose] + g.weight[v] > heaviest) {
        loose = groups.count();
        groups.weight.push_back(0);
        members.push_back(0);
      }
      groups.of[v] = loose;
      groups.weight[loose] += g.weight[v];
      continue;
    }
    Index best = kNone, best_edges = 0, best_weight = 0, hub = kNone, hub_edges = 0;
    for_neighbours(g, edge_weight, v, [&](Index u, Index edges) {
      if (edges > hub_edges) {
        hub = u;
        hub_edges = edges;
      }
      if (edges < best_edges) return;
      const Index group = groups.of[u];
      if (group != kNone && members[group] >= kGroup) return;
      const Index weight = group == kNone ? g.weight[u] : groups.weight[group];
      if (weight + g.weight[v] > heaviest || (edges == best_edges && weight >= best_weight)) return;
      best = u;
      best_edges = edges;
      best_weight = weight;
    });
    Index group = best == kNone ? kNone : groups.of[best];
    if (best == kNone && hub != kNone) {
      // Around a vertex with many neighbours most of them find no room. They can also pair up with each other.
      if (waiting.empty()) waiting.assign(static_cast<std::size_t>(n), kNone);
      group = std::exchange(waiting[hub], kNone);
      if (group != kNone && groups.weight[group] + g.weight[v] > heaviest) group = kNone;
      if (group == kNone) waiting[hub] = groups.count();
    }
    if (group == kNone) {
      group = groups.count();
      groups.weight.push_back(0);
      members.push_back(0);
      if (best != kNone) {
        groups.of[best] = group;
        groups.weight[group] = g.weight[best];
        members[group] = 1;
      }
    }
    groups.of[v] = group;
    groups.weight[group] += g.weight[v];
    ++members[group];
  }
  return groups;
}

WeightedGraph contract(const Graph& g, const std::vector<Index>& edge_weight, const Groups& groups) {
  const Index count = groups.count();
  std::vector<Index> member_ptr(static_cast<std::size_t>(count) + 1, 0);
  for (const Index c : groups.of) ++member_ptr[c + 1];
  for (Index c = 0; c < count; ++c) member_ptr[c + 1] += member_ptr[c];
  std::vector<Index> member(groups.of.size());
  {
    std::vector<Index> fill(member_ptr.begin(), member_ptr.end() - 1);
    for (Index v = 0; v < g.size(); ++v) member[fill[groups.of[v]]++] = v;
  }

  WeightedGraph out;
  Graph& small = out.graph;
  small.weight = groups.weight;
  small.ptr.reserve(static_cast<std::size_t>(count) + 1);
  small.ptr.push_back(0);
  small.adj.reserve(g.adj.size() / 2);
  out.edge_weight.reserve(g.adj.size() / 2);
  // The neighbours of the current group, and what its edges to each group add up to so far, 0 if not a neighbour.
  std::vector<Index> edges_to(static_cast<std::size_t>(count), 0);
  // One more than there can be, because an entry is written before it is known whether it is new.
  std::vector<Index> neighbours(static_cast<std::size_t>(count) + 1);
  const Index* const group_of = groups.of.data();
  for (Index c = 0; c < count; ++c) {
    Index found = 0;
    for (Index m = member_ptr[c]; m < member_ptr[c + 1]; ++m) {
      for_neighbours(g, edge_weight, member[m], [&, sum = edges_to.data(), list = neighbours.data()](Index u, Index w) {
        const Index d = group_of[u];
        list[found] = d;  // counted only if it is new, so that there is no branch to mispredict
        found += sum[d] == 0;
        sum[d] += w;
      });
    }
    for (Index i = 0; i < found; ++i) {
      const Index d = neighbours[i];
      const Index sum = std::exchange(edges_to[d], 0);
      if (d == c) continue;
      small.adj.push_back(d);
      out.edge_weight.push_back(sum);
    }
    small.ptr.push_back(static_cast<std::int64_t>(small.adj.size()));
  }
  return out;
}

// ---- 2 and 3. Moving vertices out of the separator -------------------------------------------------------------

// A split of a graph and the moves that improve it. A vertex of the separator can move into one half. Its
// neighbours in the other half must then enter the separator, so the gain of the move is its own weight minus
// theirs.
class Split {
 public:
  Split(const Graph& graph, std::vector<Part> part) : g_(graph), part_(std::move(part)) {
    const std::size_t n = static_cast<std::size_t>(graph.size());
    for (int side : {0, 1}) across_[side].resize(n);
    moved_.assign(n, 0);
    for (Index v = 0; v < graph.size(); ++v) {
      weight_[part_[v]] += graph.weight[v];
      if (part_[v] == kSeparator) separator_.push_back(v);
    }
    total_ = weight_[0] + weight_[1] + weight_[2];
    for (const Index v : separator_) weigh_neighbours(v);
  }

  std::int64_t separator_weight() const { return weight_[kSeparator]; }
  std::vector<Part> take() { return std::move(part_); }

  // Smaller is better. A split that is too uneven is worse than any other.
  double cost() const {
    const double uneven = static_cast<double>(std::max(weight_[0], weight_[1])) / static_cast<double>(total_);
    return static_cast<double>(weight_[kSeparator]) * (1.0 + uneven) +
           (uneven > kLargestHalf ? (uneven - kLargestHalf) * 1e3 * static_cast<double>(total_) : 0.0);
  }

  // From everything on the right: moves the cheapest vertices to the left until it has half of the weight.
  void grow(Index start) {
    pull_into_separator(start, kRight);
    begin_sweep();
    Index next = 0;
    while (weight_[kLeft] < weight_[kRight]) {
      Index v = pop(kLeft);
      if (v == kNone) {  // a connected part is used up: go on with another
        while (next < g_.size() && part_[next] != kRight) ++next;
        if (next == g_.size()) break;
        pull_into_separator(next, kRight);
        v = next;
      }
      move(v, kLeft);
    }
    forget_moves();
  }

  // Local search: the best moves one after the other, also losing ones, then back to the best split seen.
  void improve() {
    for (int sweep = 0; sweep < kSweeps; ++sweep) {
      const double before = cost();
      double best = before;
      std::size_t kept = 0;
      const std::size_t patience = std::clamp<std::size_t>(separator_.size() / 2, 30, 250);
      begin_sweep();
      while (moves_.size() < kept + patience) {
        const int side = choose_side();
        if (side < 0) break;
        move(pop(side), static_cast<Part>(side));
        if (cost() < best) {
          best = cost();
          kept = moves_.size();
        }
      }
      while (moves_.size() > kept) undo();
      forget_moves();
      if (best > before * (1.0 - 1e-3)) break;
    }
  }

 private:
  struct Candidate {
    Index gain;
    Index vertex;
    bool operator<(const Candidate& other) const {
      return gain != other.gain ? gain < other.gain : vertex > other.vertex;
    }
  };
  struct Move {
    Index vertex;
    Part to;
    std::size_t pulled;  // where the vertices it pulled into the separator start in pulled_
  };

  Index gain(Index v, int side) const { return g_.weight[v] - across_[1 - side][v]; }

  // across_[s][v]: the weight of v's neighbours in half s. Kept for the vertices of the separator.
  void weigh_neighbours(Index v) {
    Index weight[3] = {0, 0, 0};
    for (std::int64_t k = g_.ptr[v]; k < g_.ptr[v + 1]; ++k) weight[part_[g_.adj[k]]] += g_.weight[g_.adj[k]];
    across_[0][v] = weight[0];
    across_[1][v] = weight[1];
  }

  void push(Index v, int side) {
    queue_[side].push_back({gain(v, side), v});
    std::push_heap(queue_[side].begin(), queue_[side].end());
  }
  // Removes candidates whose vertex has moved or changed its gain since. It was pushed again then.
  void drop_outdated(int side) {
    std::vector<Candidate>& queue = queue_[side];
    while (!queue.empty()) {
      const Candidate top = queue.front();
      if (part_[top.vertex] == kSeparator && moved_[top.vertex] != sweep_ && gain(top.vertex, side) == top.gain) return;
      std::pop_heap(queue.begin(), queue.end());
      queue.pop_back();
    }
  }
  Index pop(int side) {
    drop_outdated(side);
    std::vector<Candidate>& queue = queue_[side];
    if (queue.empty()) return kNone;
    const Index v = queue.front().vertex;
    std::pop_heap(queue.begin(), queue.end());
    queue.pop_back();
    return v;
  }

  void begin_sweep() {
    ++sweep_;
    std::size_t to = 0;
    for (const Index v : separator_) {
      if (part_[v] == kSeparator && moved_[v] != sweep_) {
        separator_[to++] = v;
        moved_[v] = sweep_;  // only to find duplicates
      }
    }
    separator_.resize(to);
    ++sweep_;
    for (int side : {0, 1}) {
      queue_[side].clear();
      for (const Index v : separator_) queue_[side].push_back({gain(v, side), v});
      std::make_heap(queue_[side].begin(), queue_[side].end());
    }
  }

  // The side with the better first candidate that has room for it, or -1.
  int choose_side() {
    int best = -1;
    Index best_gain = 0;
    for (int side : {0, 1}) {
      drop_outdated(side);
      if (queue_[side].empty()) continue;
      const Candidate& top = queue_[side].front();
      const std::int64_t after = weight_[side] + g_.weight[top.vertex];
      if (after > weight_[1 - side] && static_cast<double>(after) > kLargestHalf * static_cast<double>(total_)) continue;
      const bool better = top.gain > best_gain || (top.gain == best_gain && weight_[side] < weight_[1 - side]);
      if (best < 0 || better) {
        best = side;
        best_gain = top.gain;
      }
    }
    return best;
  }

  void pull_into_separator(Index u, Part from) {
    part_[u] = kSeparator;
    weight_[from] -= g_.weight[u];
    weight_[kSeparator] += g_.weight[u];
    separator_.push_back(u);
    weigh_neighbours(u);
    pulled_.push_back(u);
    for (std::int64_t k = g_.ptr[u]; k < g_.ptr[u + 1]; ++k) {
      const Index x = g_.adj[k];
      if (part_[x] != kSeparator) continue;
      across_[from][x] -= g_.weight[u];
      if (moved_[x] != sweep_) push(x, 1 - from);
    }
    if (moved_[u] != sweep_) {
      push(u, 0);
      push(u, 1);
    }
  }

  void move(Index v, Part to) {
    const Part from = to == kLeft ? kRight : kLeft;
    moves_.push_back({v, to, pulled_.size()});
    moved_[v] = sweep_;
    part_[v] = to;
    weight_[kSeparator] -= g_.weight[v];
    weight_[to] += g_.weight[v];
    for (std::int64_t k = g_.ptr[v]; k < g_.ptr[v + 1]; ++k) {
      const Index u = g_.adj[k];
      if (part_[u] == kSeparator) {
        across_[to][u] += g_.weight[v];
        if (moved_[u] != sweep_) push(u, from);
      } else if (part_[u] == from) {
        pull_into_separator(u, from);
      }
    }
  }

  void undo() {
    const Move last = moves_.back();
    moves_.pop_back();
    const Part from = last.to == kLeft ? kRight : kLeft;
    while (pulled_.size() > last.pulled) {
      const Index u = pulled_.back();
      pulled_.pop_back();
      part_[u] = from;
      weight_[kSeparator] -= g_.weight[u];
      weight_[from] += g_.weight[u];
      for (std::int64_t k = g_.ptr[u]; k < g_.ptr[u + 1]; ++k) {
        if (part_[g_.adj[k]] == kSeparator) across_[from][g_.adj[k]] += g_.weight[u];
      }
    }
    part_[last.vertex] = kSeparator;
    weight_[last.to] -= g_.weight[last.vertex];
    weight_[kSeparator] += g_.weight[last.vertex];
    separator_.push_back(last.vertex);
    weigh_neighbours(last.vertex);
    for (std::int64_t k = g_.ptr[last.vertex]; k < g_.ptr[last.vertex + 1]; ++k) {
      if (part_[g_.adj[k]] == kSeparator) across_[last.to][g_.adj[k]] -= g_.weight[last.vertex];
    }
  }
  void forget_moves() {
    moves_.clear();
    pulled_.clear();
  }

  const Graph& g_;
  std::vector<Part> part_;
  std::int64_t weight_[3] = {0, 0, 0};
  std::int64_t total_ = 0;
  std::vector<Index> across_[2];
  std::vector<Index> separator_;      // may hold vertices that have left it, and duplicates
  std::vector<Candidate> queue_[2];   // heaps of the moves into each half
  std::vector<int> moved_;            // the sweep in which a vertex moved. Each moves once per sweep
  int sweep_ = 0;
  std::vector<Move> moves_;           // of this sweep
  std::vector<Index> pulled_;
};

struct Scored {
  std::vector<Part> part;
  double cost = 0.0;
  std::int64_t rows = 0;  // of the separator
};

Scored split_coarsest(const Graph& g, Random& random) {
  Scored best;
  for (int start = 0; start < std::min<Index>(kStarts, g.size()); ++start) {
    Split split(g, std::vector<Part>(static_cast<std::size_t>(g.size()), kRight));
    split.grow(random.below(g.size()));
    split.improve();
    const double cost = split.cost();
    const std::int64_t rows = split.separator_weight();
    if (best.part.empty() || cost < best.cost) best = {split.take(), cost, rows};
  }
  return best;
}

// Steps 1 to 3 for a graph and, through recursion, all coarser ones. Luck decides much of the result, because the
// first few choices on the coarse graphs cannot be undone later. So once the graph is small enough for it to be
// cheap, the rest may be repeated, and the best separator goes on to the finer graphs. The part is empty if the
// separator is too large to beat squares_to_beat.
Scored split_scales(const Graph& g, const std::vector<Index>& edge_weight, Index heaviest, bool repeat,
                    double squares_to_beat, Random& random) {
  if (g.size() <= kCoarsest) return split_coarsest(g, random);
  if (repeat && g.size() <= kTriedSize) {
    // A separator of s rows costs about s³ operations in the factorization, another search an amount proportional
    // to the graph. So this repeats the searches near the root, and more of them if a vertex stands for many rows.
    Scored best = split_scales(g, edge_weight, heaviest, false, kNoLimit, random);
    const double rows_per_vertex =
        edge_weight.empty() ? 1.0 : static_cast<double>(total_weight(g)) / static_cast<double>(g.size());
    if (is_hopeless(best.rows, rows_per_vertex, squares_to_beat)) return {};
    for (int attempt = 1; attempt < kTries; ++attempt) {
      if (best.cost * best.cost * best.cost < kWorthTrying * static_cast<double>(g.entries())) break;
      Scored next = split_scales(g, edge_weight, heaviest, false, kNoLimit, random);
      if (next.cost < best.cost) best = std::move(next);
    }
    return best;
  }
  const Groups groups = group_neighbours(g, edge_weight, heaviest, random);
  if (groups.count() > 0.95 * g.size()) return split_coarsest(g, random);
  std::vector<Part> part(static_cast<std::size_t>(g.size()));
  {
    const WeightedGraph smaller = contract(g, edge_weight, groups);
    const Scored coarse = split_scales(smaller.graph, smaller.edge_weight, heaviest, repeat, squares_to_beat, random);
    if (coarse.part.empty()) return {};
    for (Index v = 0; v < g.size(); ++v) part[v] = coarse.part[groups.of[v]];
  }
  Split split(g, std::move(part));
  split.improve();
  const double cost = split.cost();
  const std::int64_t rows = split.separator_weight();
  if (edge_weight.empty() && is_hopeless(rows, 1.0, squares_to_beat)) return {};
  return {split.take(), cost, rows};
}

}  // namespace

std::vector<Part> find_separator(const Graph& graph, double squares_to_beat) {
  if (graph.size() == 0) return {};
  // A vertex heavier than this could not be in either half of an even split.
  const Index heaviest = static_cast<Index>(std::max<std::int64_t>(1, 3 * total_weight(graph) / (2 * kCoarsest)));
  Random random;
  return split_scales(graph, {}, heaviest, true, squares_to_beat, random).part;
}

namespace {

// The subgraph of one half. vertex maps its vertices to those of the whole graph.
struct Piece {
  Graph graph;
  std::vector<Index> vertex;
};

Piece extract(const Piece& whole, const std::vector<Part>& part, Part side, std::vector<Index>& number) {
  Piece out;
  const Graph& g = whole.graph;
  std::int64_t entries = 0;
  for (Index v = 0; v < g.size(); ++v) {
    if (part[v] != side) continue;
    number[v] = static_cast<Index>(out.vertex.size());
    out.vertex.push_back(whole.vertex[v]);
    out.graph.weight.push_back(g.weight[v]);
    entries += g.ptr[v + 1] - g.ptr[v];
  }
  out.graph.ptr.reserve(out.vertex.size() + 1);
  out.graph.ptr.push_back(0);
  out.graph.adj.reserve(static_cast<std::size_t>(entries));
  for (Index v = 0; v < g.size(); ++v) {
    if (part[v] != side) continue;
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
      if (part[g.adj[k]] == side) out.graph.adj.push_back(number[g.adj[k]]);
    }
    out.graph.ptr.push_back(static_cast<std::int64_t>(out.graph.adj.size()));
  }
  return out;
}

// What all pieces share.
struct Whole {
  const Graph& graph;
  double squares_to_beat;
  std::vector<char> separates;    // whether a vertex is in a separator. Written before the halves of it start
  std::atomic<bool> out_of_memory;
  bool hopeless;                  // the first separator is too large
};

// Minimum degree on a piece together with its halo, the vertices of the separators around it.
void order_piece(const Piece& piece, const Whole& whole, Index* order) {
  const Index n = piece.graph.size();
  std::vector<Index> halo;
  for (const Index v : piece.vertex) {
    for (std::int64_t k = whole.graph.ptr[v]; k < whole.graph.ptr[v + 1]; ++k) {
      if (whole.separates[whole.graph.adj[k]]) halo.push_back(whole.graph.adj[k]);
    }
  }
  std::sort(halo.begin(), halo.end());
  halo.erase(std::unique(halo.begin(), halo.end()), halo.end());

  // The neighbours of a vertex inside the piece are in piece.graph. Edges between two vertices of the halo do not
  // matter for the order, so they are left out.
  Graph g;
  g.weight = piece.graph.weight;
  for (const Index h : halo) g.weight.push_back(whole.graph.weight[h]);
  g.ptr.reserve(g.weight.size() + 1);
  g.ptr.push_back(0);
  std::vector<std::int64_t> halo_ptr(halo.size() + 1, 0);
  for (Index v = 0; v < n; ++v) {
    const auto inside = piece.graph.adj.begin();
    g.adj.insert(g.adj.end(), inside + piece.graph.ptr[v], inside + piece.graph.ptr[v + 1]);
    for (std::int64_t k = whole.graph.ptr[piece.vertex[v]]; k < whole.graph.ptr[piece.vertex[v] + 1]; ++k) {
      const Index u = whole.graph.adj[k];
      if (!whole.separates[u]) continue;
      const Index h = static_cast<Index>(std::lower_bound(halo.begin(), halo.end(), u) - halo.begin());
      g.adj.push_back(n + h);
      ++halo_ptr[h + 1];
    }
    g.ptr.push_back(static_cast<std::int64_t>(g.adj.size()));
  }
  const std::int64_t inner = g.ptr[n];
  for (std::size_t h = 0; h < halo.size(); ++h) {
    halo_ptr[h + 1] += halo_ptr[h];
    g.ptr.push_back(inner + halo_ptr[h + 1]);
  }
  g.adj.resize(static_cast<std::size_t>(inner + halo_ptr[halo.size()]));
  for (Index v = 0; v < n; ++v) {
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
      if (g.adj[k] >= n) g.adj[inner + halo_ptr[g.adj[k] - n]++] = v;
    }
  }
  const std::vector<Index> local = amd_order(g, static_cast<Index>(halo.size()));
  for (Index k = 0; k < n; ++k) order[k] = piece.vertex[local[k]];
}

// Writes the order of the piece to order[0 .. its size - 1]. A task for one half, the other goes on here.
void dissect(Piece piece, Whole& whole, Index* order, int depth) {
  const Index n = piece.graph.size();
  if (depth == kMaxDepth || piece.graph.entries() == 0 || total_weight(piece.graph) <= kLeafRows) {
    return order_piece(piece, whole, order);
  }
  const std::vector<Part> part = find_separator(piece.graph, depth == 0 ? whole.squares_to_beat : kNoLimit);
  if (part.empty()) {
    whole.hopeless = true;
    return;
  }
  Index count[3] = {0, 0, 0};
  for (const Part p : part) ++count[p];
  if (count[kLeft] == 0 || count[kRight] == 0 || count[kSeparator] > n / 4) {
    return order_piece(piece, whole, order);
  }
  Index* at = order + count[kLeft] + count[kRight];
  for (Index v = 0; v < n; ++v) {
    if (part[v] != kSeparator) continue;
    *at++ = piece.vertex[v];
    whole.separates[piece.vertex[v]] = 1;
  }
  Piece halves[2];
  {
    std::vector<Index> number(static_cast<std::size_t>(n));
    halves[0] = extract(piece, part, kLeft, number);
    halves[1] = extract(piece, part, kRight, number);
  }
  piece = {};
#pragma omp task default(shared)
  try {
    dissect(std::move(halves[0]), whole, order, depth + 1);
  } catch (const std::bad_alloc&) {  // an exception must not leave a task
    whole.out_of_memory.store(true);
  }
  try {
    dissect(std::move(halves[1]), whole, order + count[kLeft], depth + 1);
  } catch (const std::bad_alloc&) {  // nor this function before the task above is done
    whole.out_of_memory.store(true);
  }
#pragma omp taskwait
}

}  // namespace

std::vector<Index> nested_dissection_order(const Graph& graph, int threads, double squares_to_beat) {
  Whole whole{graph, squares_to_beat, std::vector<char>(static_cast<std::size_t>(graph.size()), 0), {false}, false};
  Piece all;
  all.graph = graph;
  all.vertex.resize(static_cast<std::size_t>(graph.size()));
  std::iota(all.vertex.begin(), all.vertex.end(), 0);
  std::vector<Index> order(static_cast<std::size_t>(graph.size()));
#pragma omp parallel num_threads(threads) if (threads > 1)
#pragma omp single
  try {
    dissect(std::move(all), whole, order.data(), 0);
  } catch (const std::bad_alloc&) {
    whole.out_of_memory.store(true);
  }
  if (whole.out_of_memory) throw std::bad_alloc();
  if (whole.hopeless) order.clear();
  return order;
}

}  // namespace ssolve::cholesky
