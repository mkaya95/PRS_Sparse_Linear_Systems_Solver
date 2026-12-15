#include "graph.hpp"

#include <algorithm>
#include <utility>

#include "parallel_buckets.hpp"

namespace ssolve::cholesky {

namespace {

constexpr Index kNone = -1;

// A hash of the set {v} ∪ neighbours of v that does not depend on their order.
std::uint64_t scramble(Index v) {
  std::uint64_t h = (static_cast<std::uint64_t>(v) + 1) * 0x9E3779B97F4A7C15ull;
  h ^= h >> 31;
  h *= 0xBF58476D1CE4E5B9ull;
  return h ^ (h >> 29);
}

// The group of each vertex. Groups are numbered by their first member.
std::vector<Index> find_equal_vertices(const Graph& g, int threads, Index& groups) {
  const Index n = g.size();
  std::vector<std::uint64_t> hash(static_cast<std::size_t>(n));
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
  for (Index v = 0; v < n; ++v) {
    std::uint64_t h = scramble(v);
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) h += scramble(g.adj[k]);
    hash[v] = h;
  }
  std::vector<Index> group(static_cast<std::size_t>(n), kNone), seen(static_cast<std::size_t>(n), kNone);
  groups = 0;
  for (Index v = 0; v < n; ++v) {
    if (group[v] != kNone) continue;
    group[v] = groups;
    bool marked = false;
    // Equal vertices are neighbours, so no others need to be looked at.
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
      const Index u = g.adj[k];
      if (u < v || hash[u] != hash[v] || group[u] != kNone || g.ptr[u + 1] - g.ptr[u] != g.ptr[v + 1] - g.ptr[v]) {
        continue;
      }
      if (!marked) {
        seen[v] = v;
        for (std::int64_t m = g.ptr[v]; m < g.ptr[v + 1]; ++m) seen[g.adj[m]] = v;
        marked = true;
      }
      bool equal = true;
      for (std::int64_t m = g.ptr[u]; equal && m < g.ptr[u + 1]; ++m) equal = seen[g.adj[m]] == v;
      if (equal) group[u] = groups;
    }
    ++groups;
  }
  return group;
}

}  // namespace

Graph graph_of(Index n, const std::int64_t* col_ptr, const Index* row, int threads) {
  Graph g;
  g.weight.assign(static_cast<std::size_t>(n), 1);
  if (n == 0) {
    g.ptr.assign(1, 0);
    return g;
  }
  ParallelBuckets buckets(n, col_ptr, threads);
  g.ptr = buckets.count([&](Index j, const auto& take) {
    for (std::int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
      if (row[k] == j) continue;
      take(j);
      take(row[k]);
    }
  });
  g.adj.resize(static_cast<std::size_t>(g.ptr[n]));
  buckets.fill([&](Index j, const auto& take) {
    for (std::int64_t k = col_ptr[j]; k < col_ptr[j + 1]; ++k) {
      if (row[k] == j) continue;
      g.adj[take(j)] = row[k];
      g.adj[take(row[k])] = j;
    }
  });
  return g;
}

CompressedGraph compress(Graph graph, int threads) {
  const Index n = graph.size();
  CompressedGraph out;
  Index groups = 0;
  const std::vector<Index> group = find_equal_vertices(graph, threads, groups);
  if (groups > 0.9 * n) {
    out.graph = std::move(graph);
    out.member_ptr.resize(static_cast<std::size_t>(n) + 1);
    out.member.resize(static_cast<std::size_t>(n));
    for (Index v = 0; v < n; ++v) out.member_ptr[v] = out.member[v] = v;
    out.member_ptr[n] = n;
    return out;
  }

  out.member_ptr.assign(static_cast<std::size_t>(groups) + 1, 0);
  for (const Index s : group) ++out.member_ptr[s + 1];
  for (Index s = 0; s < groups; ++s) out.member_ptr[s + 1] += out.member_ptr[s];
  std::vector<Index> fill(out.member_ptr.begin(), out.member_ptr.end() - 1);
  out.member.resize(static_cast<std::size_t>(n));
  for (Index v = 0; v < n; ++v) out.member[fill[group[v]]++] = v;

  Graph& small = out.graph;
  small.weight.resize(static_cast<std::size_t>(groups));
  small.ptr.assign(1, 0);
  std::vector<Index> seen(static_cast<std::size_t>(groups), kNone);
  for (Index s = 0; s < groups; ++s) {
    small.weight[s] = out.member_ptr[s + 1] - out.member_ptr[s];
    seen[s] = s;
    const Index v = out.member[out.member_ptr[s]];  // any member: they all have the same neighbours
    for (std::int64_t k = graph.ptr[v]; k < graph.ptr[v + 1]; ++k) {
      const Index t = group[graph.adj[k]];
      if (seen[t] == s) continue;
      seen[t] = s;
      small.adj.push_back(t);
    }
    small.ptr.push_back(static_cast<std::int64_t>(small.adj.size()));
  }
  return out;
}

}  // namespace ssolve::cholesky
