// Places the graph of a matrix in the plane, so that the browser page can show which thread worked on which part of it.
//
// The model is that of Y. Hu, "Efficient, High-Quality Force-Directed Graph Drawing", The Mathematica Journal 10(1),
// 2006: edges are springs, and all vertices repel each other. The graph is first made small by joining neighbours. The
// smallest one is placed from random positions, and every larger one starts from the places of the one before it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "graph.hpp"

namespace ssolve_view {

using ssolve::Index;
using ssolve::cholesky::Graph;

struct Point {
  double x = 0.0, y = 0.0;
};

// A graph whose vertices stand for groups of vertices of a larger one.
struct Level {
  Graph graph;
  std::vector<Index> edge_weight;  // of graph.adj
  std::vector<Index> group;        // of every vertex of the larger graph
};

// Joins every vertex with the neighbour that it shares the heaviest edge with. Those whose neighbours are all taken
// follow one of them, so that stars get small too.
inline std::vector<Index> join_neighbours(const Level& from, Index& groups) {
  const Graph& g = from.graph;
  std::vector<Index> group(static_cast<std::size_t>(g.size()), -1);
  std::vector<Index> by_degree(group.size());
  std::iota(by_degree.begin(), by_degree.end(), 0);
  std::stable_sort(by_degree.begin(), by_degree.end(),
                   [&](Index a, Index b) { return g.ptr[a + 1] - g.ptr[a] < g.ptr[b + 1] - g.ptr[b]; });
  groups = 0;
  const auto heaviest = [&](Index v, bool taken) {
    Index best = -1;
    double most = 0.0;
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
      const Index u = g.adj[k];
      if ((group[u] >= 0) != taken) continue;
      const double weight = static_cast<double>(from.edge_weight[k]) / g.weight[u];
      if (weight > most) {
        most = weight;
        best = u;
      }
    }
    return best;
  };
  for (const bool taken : {false, true}) {
    for (const Index v : by_degree) {
      if (group[v] >= 0) continue;
      const Index mate = heaviest(v, taken);
      if (mate >= 0) {
        if (!taken) group[mate] = groups++;
        group[v] = group[mate];
      } else if (taken) {
        group[v] = groups++;
      }
    }
  }
  return group;
}

// The graph of `count` groups of vertices of `from`.
inline Level join(const Level& from, std::vector<Index> group, Index count) {
  const Graph& g = from.graph;
  Level out;
  out.group = std::move(group);
  out.graph.weight.assign(static_cast<std::size_t>(count), 0);
  std::vector<Index> begin(static_cast<std::size_t>(count) + 1, 0), member(out.group.size());
  for (Index v = 0; v < g.size(); ++v) {
    out.graph.weight[out.group[v]] += g.weight[v];
    ++begin[out.group[v] + 1];
  }
  std::partial_sum(begin.begin(), begin.end(), begin.begin());
  std::vector<Index> next(begin.begin(), begin.end() - 1);
  for (Index v = 0; v < g.size(); ++v) member[next[out.group[v]]++] = v;

  out.graph.ptr.assign(1, 0);
  std::vector<std::int64_t> place(static_cast<std::size_t>(count), -1);  // of the edge to each group
  for (Index c = 0; c < count; ++c) {
    const std::int64_t start = out.graph.ptr.back();
    for (Index m = begin[c]; m < begin[c + 1]; ++m) {
      for (std::int64_t k = g.ptr[member[m]]; k < g.ptr[member[m] + 1]; ++k) {
        const Index d = out.group[g.adj[k]];
        if (d == c) continue;
        if (place[d] < start) {
          place[d] = static_cast<std::int64_t>(out.graph.adj.size());
          out.graph.adj.push_back(d);
          out.edge_weight.push_back(0);
        }
        out.edge_weight[place[d]] += from.edge_weight[k];
      }
    }
    out.graph.ptr.push_back(static_cast<std::int64_t>(out.graph.adj.size()));
  }
  return out;
}

inline Level smaller(const Level& from) {
  Index count = 0;
  std::vector<Index> group = join_neighbours(from, count);
  return join(from, std::move(group), count);
}

// Moves the vertices until the springs and the repulsion are nearly in balance. `at` is where they start.
inline void relax(const Graph& g, std::vector<Point>& at, int most_steps) {
  const std::size_t n = at.size();
  if (n < 2) return;
  constexpr double kRepulsion = 0.2, kGravity = 0.02;
  double spring = 0.0;  // the natural length of an edge
  for (Index v = 0; v < g.size(); ++v) {
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
      spring += std::hypot(at[v].x - at[g.adj[k]].x, at[v].y - at[g.adj[k]].y);
    }
  }
  spring = g.adj.empty() ? 1.0 : std::max(spring / static_cast<double>(g.adj.size()), 1e-9);
  const double mean = std::accumulate(g.weight.begin(), g.weight.end(), 0.0) / static_cast<double>(n);
  std::vector<double> mass(n);
  for (std::size_t v = 0; v < n; ++v) mass[v] = std::sqrt(g.weight[v] / mean);

  std::vector<Point> force(n);
  double step = spring, before = std::numeric_limits<double>::infinity();
  int better = 0;
  for (int round = 0; round < most_steps; ++round) {
    std::fill(force.begin(), force.end(), Point{});
    Point centre;
    for (const Point& p : at) {
      centre.x += p.x / static_cast<double>(n);
      centre.y += p.y / static_cast<double>(n);
    }
    for (std::size_t a = 0; a < n; ++a) {
      for (std::size_t b = a + 1; b < n; ++b) {
        const double dx = at[a].x - at[b].x, dy = at[a].y - at[b].y;
        const double push = kRepulsion * spring * spring * mass[a] * mass[b] / std::max(dx * dx + dy * dy, 1e-12);
        force[a].x += push * dx;
        force[a].y += push * dy;
        force[b].x -= push * dx;
        force[b].y -= push * dy;
      }
    }
    double energy = 0.0;
    for (Index v = 0; v < g.size(); ++v) {
      for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
        const double dx = at[g.adj[k]].x - at[v].x, dy = at[g.adj[k]].y - at[v].y;
        const double pull = std::hypot(dx, dy) / spring;
        force[v].x += pull * dx;
        force[v].y += pull * dy;
      }
      force[v].x += kGravity * (centre.x - at[v].x);  // keeps parts together that no edge connects
      force[v].y += kGravity * (centre.y - at[v].y);
      const double size = std::hypot(force[v].x, force[v].y);
      energy += size * size;
      if (size > 0.0) {
        at[v].x += step * force[v].x / size;
        at[v].y += step * force[v].y / size;
      }
    }
    if (energy < before) {
      if (++better >= 5) {
        better = 0;
        step /= 0.9;
      }
    } else {
      better = 0;
      step *= 0.9;
    }
    before = energy;
    if (step < 2e-3 * spring) break;
  }
}

struct Drawing {
  Level level;            // what is drawn: graph and, as group, the drawn vertex of every vertex
  std::vector<Point> at;  // where, the longer side horizontal
};

// Draws the graph as a smaller one. The places only depend on the graph. Then every group of neighbours is split into
// its parts, part[v] being the one of v, so that a drawn vertex never stands for two of them.
inline Drawing draw(const Graph& graph, const std::vector<Index>& part) {
  constexpr Index kDrawnWhole = 3000, kMostGroups = 1500;
  std::vector<Level> levels(1);
  levels[0].graph = graph;
  levels[0].edge_weight.assign(graph.adj.size(), 1);
  std::size_t placed = 0;  // the largest level that gets places
  std::vector<Index> of(static_cast<std::size_t>(graph.size()));  // the vertex of that level
  std::iota(of.begin(), of.end(), 0);
  while (levels.back().graph.size() > 30) {
    Level next = smaller(levels.back());
    if (next.graph.size() > 0.95 * levels.back().graph.size()) break;
    if (graph.size() > kDrawnWhole && levels.back().graph.size() > kMostGroups) {
      for (Index& group : of) group = next.group[group];
      placed = levels.size();
    }
    levels.push_back(std::move(next));
  }
  std::mt19937 random(1);
  const auto shake = [&] { return static_cast<double>(random()) / 4294967296.0 - 0.5; };
  std::vector<Point> at(static_cast<std::size_t>(levels.back().graph.size()));
  for (Point& p : at) p = {shake(), shake()};
  relax(levels.back().graph, at, 500);
  for (std::size_t l = levels.size() - 1; l > placed; --l) {
    const std::vector<Index>& group = levels[l].group;
    std::vector<Point> larger(group.size());
    double size = 0.0;
    for (const Point& p : at) size = std::max({size, std::abs(p.x), std::abs(p.y)});
    const double near = 1e-2 * size / std::sqrt(static_cast<double>(at.size()));
    for (std::size_t v = 0; v < group.size(); ++v) {
      larger[v] = {at[group[v]].x + near * shake(), at[group[v]].y + near * shake()};
    }
    at = std::move(larger);
    relax(levels[l - 1].graph, at, 300);
  }

  std::vector<std::size_t> sorted(of.size());
  std::iota(sorted.begin(), sorted.end(), std::size_t{0});
  const auto piece = [&](std::size_t v) { return std::pair(of[v], part[v]); };
  std::stable_sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) { return piece(a) < piece(b); });
  std::vector<Index> drawn(of.size());
  Index count = 0;
  for (std::size_t k = 0; k < sorted.size(); ++k) {
    if (k == 0 || piece(sorted[k]) != piece(sorted[k - 1])) ++count;
    drawn[sorted[k]] = count - 1;
  }
  Drawing out;
  // A piece goes to the middle of its neighbours, so that the pieces of one group do not cover each other.
  std::vector<Point> middle(static_cast<std::size_t>(count));
  std::vector<double> links(static_cast<std::size_t>(count), 0.0);
  for (Index v = 0; v < graph.size(); ++v) {
    const auto pull = [&](Index u) {
      middle[drawn[v]].x += at[of[u]].x;
      middle[drawn[v]].y += at[of[u]].y;
      links[drawn[v]] += 1.0;
    };
    pull(v);
    for (std::int64_t k = graph.ptr[v]; k < graph.ptr[v + 1]; ++k) pull(graph.adj[k]);
  }
  if (count != static_cast<Index>(at.size())) {
    at = std::move(middle);
    for (std::size_t c = 0; c < at.size(); ++c) at[c] = {at[c].x / links[c], at[c].y / links[c]};
  }
  out.level = join(levels[0], std::move(drawn), count);

  // Turned so that it is as wide as possible.
  Point mean;
  for (const Point& p : at) {
    mean.x += p.x / static_cast<double>(at.size());
    mean.y += p.y / static_cast<double>(at.size());
  }
  double xx = 0.0, xy = 0.0, yy = 0.0;
  for (const Point& p : at) {
    xx += (p.x - mean.x) * (p.x - mean.x);
    xy += (p.x - mean.x) * (p.y - mean.y);
    yy += (p.y - mean.y) * (p.y - mean.y);
  }
  const double angle = 0.5 * std::atan2(2.0 * xy, xx - yy), c = std::cos(angle), s = std::sin(angle);
  for (Point& p : at) p = {c * (p.x - mean.x) + s * (p.y - mean.y), c * (p.y - mean.y) - s * (p.x - mean.x)};
  out.at = std::move(at);
  return out;
}

}  // namespace ssolve_view
