// The ordering and the symbolic factorization, against a dense elimination that follows the definition.
#include <algorithm>
#include <random>
#include <set>
#include <vector>

#include "../src/cholesky/amd_order.hpp"
#include "../src/cholesky/graph.hpp"
#include "../src/cholesky/nested_dissection.hpp"
#include "../src/cholesky/symbolic.hpp"
#include "../src/cholesky/team.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/lower_csc.hpp"
#include "test_util.hpp"

using namespace ssolve;
using namespace ssolve::cholesky;

namespace {

LowerCsc<double> random_pattern(std::mt19937& rng, Index n, double density) {
  std::uniform_real_distribution<double> chance(0.0, 1.0);
  Triplets<double> a;
  a.n = n;
  for (Index i = 0; i < n; ++i) {
    a.add(i, i, n + 1.0);
    for (Index j = 0; j < i; ++j) {
      if (chance(rng) >= density) continue;
      a.add(i, j, -1.0);
      a.add(j, i, -1.0);
    }
  }
  return lower_from_triplets(a);
}

// Every row of a small random pattern several times, as a mesh with several unknowns per node has it, and
// shuffled, so that equal rows are not next to each other.
LowerCsc<double> with_repeated_rows(const LowerCsc<double>& a, std::mt19937& rng) {
  std::vector<Index> copy_of;
  for (Index i = 0; i < a.n; ++i) copy_of.insert(copy_of.end(), 1 + rng() % 4, i);
  std::shuffle(copy_of.begin(), copy_of.end(), rng);
  std::vector<std::set<Index>> neighbours(static_cast<std::size_t>(a.n));
  for (Index j = 0; j < a.n; ++j) {
    for (std::int64_t k = a.col_ptr[j]; k < a.col_ptr[j + 1]; ++k) {
      neighbours[j].insert(a.row[k]);
      neighbours[a.row[k]].insert(j);
    }
  }
  Triplets<double> out;
  out.n = static_cast<Index>(copy_of.size());
  for (Index r = 0; r < out.n; ++r) {
    for (Index c = 0; c < out.n; ++c) {
      if (neighbours[copy_of[r]].count(copy_of[c]) == 1) out.add(r, c, r == c ? 1000.0 : -1.0);
    }
  }
  return lower_from_triplets(out);
}

Graph graph(const LowerCsc<double>& a, int threads = 1) {
  return graph_of(a.n, a.col_ptr.data(), a.row.data(), threads);
}

bool is_permutation_of_rows(const std::vector<Index>& order, Index n) {
  std::vector<Index> sorted(order);
  std::sort(sorted.begin(), sorted.end());
  if (static_cast<Index>(sorted.size()) != n) return false;
  for (Index i = 0; i < n; ++i) {
    if (sorted[i] != i) return false;
  }
  return true;
}

// The rows of every column of L, by eliminating one column after the other.
std::vector<std::set<Index>> dense_structure(const LowerCsc<double>& a, const std::vector<Index>& order) {
  const std::vector<Index> to = inverse(order);
  std::vector<std::set<Index>> column(static_cast<std::size_t>(a.n));
  for (Index j = 0; j < a.n; ++j) {
    for (std::int64_t k = a.col_ptr[j]; k < a.col_ptr[j + 1]; ++k) {
      column[std::min(to[j], to[a.row[k]])].insert(std::max(to[j], to[a.row[k]]));
    }
  }
  for (Index j = 0; j < a.n; ++j) {
    for (const Index i : column[j]) {
      if (i == j) continue;
      for (const Index r : column[j]) {
        if (r >= i) column[i].insert(r);
      }
    }
  }
  return column;
}

std::int64_t factor_entries(const LowerCsc<double>& a, const std::vector<Index>& order) {
  return static_cast<std::int64_t>(eliminate(graph(a), order).entries);
}

std::vector<Index> natural(Index n) {
  std::vector<Index> order(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) order[i] = i;
  return order;
}

std::vector<Index> amd(const LowerCsc<double>& a) { return amd_order(graph(a)); }

}  // namespace

TEST(amd_returns_a_permutation_for_every_shape) {
  CHECK(amd_order(Graph{}).empty());
  std::mt19937 rng(1);
  for (const double density : {0.0, 0.01, 0.05, 0.2, 0.6, 1.0}) {
    for (const Index n : {1, 2, 3, 10, 57, 200}) {
      const LowerCsc<double> a = random_pattern(rng, n, density);
      CHECK(is_permutation_of_rows(amd(a), n));
    }
  }
}

TEST(amd_finds_the_order_without_fill) {
  // An arrow pointing the wrong way: row 0 is connected to everything, and eliminating it first fills L.
  const Index n = 300;
  Triplets<double> arrow;
  arrow.n = n;
  for (Index i = 0; i < n; ++i) {
    arrow.add(i, i, 1000.0);
    if (i > 0) {
      arrow.add(i, 0, 1.0);
      arrow.add(0, i, 1.0);
    }
  }
  const LowerCsc<double> a = lower_from_triplets(arrow);
  CHECK_EQ(factor_entries(a, natural(n)), static_cast<std::int64_t>(n) * (n + 1) / 2);
  CHECK_EQ(factor_entries(a, amd(a)), a.nnz());
}

TEST(amd_beats_the_natural_order_by_far_on_a_grid) {
  const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Poisson2D, 100));
  // The natural order of an N x N grid gives about N³ entries.
  CHECK(factor_entries(a, amd(a)) < factor_entries(a, natural(a.n)) / 3);
}

TEST(amd_survives_lists_that_need_compacting) {
  // Many eliminations on a 3D grid fill the workspace several times.
  for (const Index side : {8, 12, 16}) {
    const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Point27, side));
    CHECK(is_permutation_of_rows(amd(a), a.n));
  }
}

// The graph with its last `halo` vertices removed.
Graph without_last(const Graph& g, Index halo) {
  Graph out;
  out.ptr.push_back(0);
  for (Index v = 0; v < g.size() - halo; ++v) {
    for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
      if (g.adj[k] < g.size() - halo) out.adj.push_back(g.adj[k]);
    }
    out.ptr.push_back(static_cast<std::int64_t>(out.adj.size()));
    out.weight.push_back(g.weight[v]);
  }
  return out;
}

TEST(amd_leaves_the_halo_out_of_the_order) {
  std::mt19937 rng(8);
  for (int trial = 0; trial < 300; ++trial) {
    const Index n = 1 + rng() % 60, halo = rng() % (n + 1);
    Graph g = graph(random_pattern(rng, n, 0.01 * (rng() % 40)));
    for (Index v = 0; v < n; ++v) g.weight[v] = 1 + rng() % 3;
    CHECK(is_permutation_of_rows(amd_order(g, halo), n - halo));
  }
}

TEST(amd_fills_in_less_when_it_sees_the_halo) {
  // Square grids whose border is eliminated last, as the pieces of a nested dissection are.
  double seen = 0.0, ignored = 0.0;
  for (const Index side : {20, 30, 40, 50}) {
    std::vector<Index> number(static_cast<std::size_t>(side) * side);
    Index inner = 0, last = side * side;
    const Index border = 4 * (side - 1);
    for (Index i = 0; i < side * side; ++i) {
      const Index r = i / side, c = i % side;
      number[i] = r == 0 || c == 0 || r == side - 1 || c == side - 1 ? --last : inner++;
    }
    Triplets<double> t;
    t.n = side * side;
    for (Index i = 0; i < t.n; ++i) {
      t.add(number[i], number[i], 8.0);
      for (const Index j : {i % side + 1 < side ? i + 1 : i, i + side < t.n ? i + side : i}) {
        if (j == i) continue;
        t.add(number[i], number[j], -1.0);
        t.add(number[j], number[i], -1.0);
      }
    }
    const Graph g = graph(lower_from_triplets(t));
    const auto squares = [&](std::vector<Index> order) {
      for (Index v = t.n - border; v < t.n; ++v) order.push_back(v);
      return eliminate(g, order).squares;
    };
    seen += squares(amd_order(g, border));
    ignored += squares(amd_order(without_last(g, border)));
  }
  CHECK(seen < 0.95 * ignored);
}

// The shapes that are awkward to split: no edges, several parts, one vertex next to all others, all edges.
std::vector<LowerCsc<double>> shapes_to_split() {
  std::vector<LowerCsc<double>> all;
  std::mt19937 rng(23);
  for (const double density : {0.0, 0.002, 0.02, 0.3, 1.0}) all.push_back(random_pattern(rng, 300, density));
  all.push_back(lower_from_csr(make_stencil(Stencil::Poisson2D, 90)));
  all.push_back(lower_from_csr(make_stencil(Stencil::Point27, 18)));
  for (const bool hub : {false, true}) {  // a path, and a star
    Triplets<double> a;
    a.n = 5000;
    for (Index i = 0; i < a.n; ++i) {
      a.add(i, i, 1e4);
      if (i == 0) continue;
      a.add(i, hub ? 0 : i - 1, 1.0);
      a.add(hub ? 0 : i - 1, i, 1.0);
    }
    all.push_back(lower_from_triplets(a));
  }
  return all;
}

TEST(a_separator_leaves_no_edge_between_the_halves) {
  for (const LowerCsc<double>& a : shapes_to_split()) {
    Graph g = graph(a);
    for (Index v = 0; v < g.size(); ++v) g.weight[v] = 1 + v % 3;
    const std::vector<Part> part = find_separator(g);
    CHECK_EQ(static_cast<Index>(part.size()), g.size());
    for (Index v = 0; v < g.size(); ++v) {
      for (std::int64_t k = g.ptr[v]; k < g.ptr[v + 1]; ++k) {
        CHECK(part[v] == kSeparator || part[g.adj[k]] == kSeparator || part[v] == part[g.adj[k]]);
      }
    }
  }
  CHECK(find_separator(Graph{}).empty());
}

TEST(the_separator_of_a_grid_is_about_one_line) {
  const Index side = 120;
  const std::vector<Part> part = find_separator(graph(lower_from_csr(make_stencil(Stencil::Poisson2D, side))));
  Index count[3] = {0, 0, 0};
  for (const Part p : part) ++count[p];
  CHECK(count[kSeparator] <= side * 5 / 4);
  CHECK(std::max(count[kLeft], count[kRight]) <= 6 * side * side / 10);
}

TEST(nested_dissection_is_a_permutation_and_does_not_depend_on_the_threads) {
  for (const LowerCsc<double>& a : shapes_to_split()) {
    const Graph g = graph(a);
    const std::vector<Index> order = nested_dissection_order(g, 1);
    CHECK(is_permutation_of_rows(order, a.n));
    for (const int threads : {2, 5}) CHECK(nested_dissection_order(g, threads) == order);
  }
}

// Rows that are connected to nothing must not keep the graph from getting coarser, nor spoil the balance.
TEST(loose_rows_do_not_spoil_the_separators) {
  const Graph cube = graph(lower_from_csr(make_stencil(Stencil::Poisson3D, 20)));
  Graph mixed;  // every vertex of the cube is followed by two loose ones
  mixed.ptr.push_back(0);
  for (Index v = 0; v < cube.size(); ++v) {
    for (std::int64_t k = cube.ptr[v]; k < cube.ptr[v + 1]; ++k) mixed.adj.push_back(3 * cube.adj[k]);
    for (int i = 0; i < 3; ++i) {
      mixed.ptr.push_back(static_cast<std::int64_t>(mixed.adj.size()));
      mixed.weight.push_back(1);
    }
  }
  const double alone = eliminate(cube, nested_dissection_order(cube)).squares;
  const double loose = 2.0 * cube.size();
  CHECK(eliminate(mixed, nested_dissection_order(mixed)).squares - loose < 1.2 * alone);
}

TEST(a_hopeless_dissection_stops_and_the_others_do_not) {
  // Random graphs have no small separators.
  std::mt19937 random(5);
  Triplets<double> a;
  a.n = 8000;
  for (Index i = 0; i < a.n; ++i) a.add(i, i, 1.0);
  for (int k = 0; k < 24000; ++k) {
    const Index i = static_cast<Index>(random() % 8000), j = static_cast<Index>(random() % 8000);
    if (i == j) continue;
    a.add(i, j, 1.0);
    a.add(j, i, 1.0);
  }
  const LowerCsc<double> lower = lower_from_triplets(a);
  const Graph hopeless = graph(lower);
  CHECK(nested_dissection_order(hopeless, 1, eliminate(hopeless, amd_order(hopeless)).squares).empty());
  CHECK_EQ(nested_dissection_order(hopeless).size(), 8000u);
  for (const auto& [stencil, side] : {std::pair(Stencil::Poisson2D, 250), std::pair(Stencil::Poisson2D, 700),
                                      std::pair(Stencil::Poisson3D, 26), std::pair(Stencil::Poisson3D, 70),
                                      std::pair(Stencil::Point27, 26)}) {
    const Graph grid = graph(lower_from_csr(make_stencil(stencil, side)));
    CHECK(!nested_dissection_order(grid, 1, eliminate(grid, amd_order(grid)).squares).empty());
  }
}

TEST(nested_dissection_beats_minimum_degree_on_a_large_3d_mesh) {
  const Graph g = graph(lower_from_csr(make_stencil(Stencil::Point27, 30)));
  CHECK(eliminate(g, nested_dissection_order(g)).squares < 0.8 * eliminate(g, amd_order(g)).squares);
}

TEST(compressing_groups_exactly_the_equal_rows) {
  std::mt19937 rng(3);
  for (int trial = 0; trial < 100; ++trial) {
    const LowerCsc<double> a = with_repeated_rows(random_pattern(rng, 1 + rng() % 15, 0.3), rng);
    const Graph full = graph(a);
    const CompressedGraph small = compress(full);
    CHECK(is_permutation_of_rows(small.member, a.n));
    const bool compressed = small.graph.size() < a.n;
    std::vector<std::set<Index>> closed(static_cast<std::size_t>(a.n));
    for (Index v = 0; v < a.n; ++v) {
      closed[v] = {full.adj.begin() + full.ptr[v], full.adj.begin() + full.ptr[v + 1]};
      closed[v].insert(v);
    }
    std::vector<Index> group(static_cast<std::size_t>(a.n));
    for (Index s = 0; s < small.graph.size(); ++s) {
      CHECK_EQ(small.graph.weight[s], small.member_ptr[s + 1] - small.member_ptr[s]);
      for (Index m = small.member_ptr[s]; m < small.member_ptr[s + 1]; ++m) group[small.member[m]] = s;
    }
    for (Index v = 0; v < a.n; ++v) {
      for (Index u = 0; compressed && u < v; ++u) CHECK_EQ(group[u] == group[v], closed[u] == closed[v]);
      std::set<Index> expected, found = {group[v]};
      for (const Index u : closed[v]) expected.insert(group[u]);
      for (std::int64_t k = small.graph.ptr[group[v]]; k < small.graph.ptr[group[v] + 1]; ++k) {
        CHECK(found.insert(small.graph.adj[k]).second);
      }
      CHECK(found == expected);
    }
  }
}

TEST(a_team_shares_every_chunk_once_and_hands_on_exceptions) {
  for (const int threads : {1, 3}) {
    for (const Index n : {0, 1, 10, 11, 95}) {
      std::vector<int> seen(static_cast<std::size_t>(n), 0);
      with_team(threads, [&] {
        for_chunks(n, 10, [&](Index begin, Index end) {
          for (Index i = begin; i < end; ++i) ++seen[i];
        });
      });
      CHECK(std::all_of(seen.begin(), seen.end(), [](int times) { return times == 1; }));
    }
    bool caught = false;
    try {
      with_team(threads, [] {
        for_chunks(100, 10, [](Index begin, Index) {
          if (begin == 50) throw std::bad_alloc();
        });
      });
    } catch (const std::bad_alloc&) {
      caught = true;
    }
    CHECK(caught);
  }
}

TEST(threads_do_not_change_the_symbolic_factorization) {
  std::mt19937 rng(11);
  std::vector<Graph> graphs;
  for (const double entries : {1.2, 3.0}) {
    graphs.push_back(graph(with_repeated_rows(random_pattern(rng, 1200, entries / 1200), rng)));
  }
  graphs.push_back(graph(lower_from_csr(make_stencil(Stencil::Poisson2D, 90))));
  graphs.push_back(graph(lower_from_csr(make_stencil(Stencil::Point27, 16))));
  for (const Graph& full : graphs) {
    const CompressedGraph small = compress(full);
    for (const std::vector<Index>& order :
         {amd_order(small.graph), nested_dissection_order(small.graph), natural(small.graph.size())}) {
      const Elimination one = eliminate(small.graph, order);
      const Supernodes nodes = find_supernodes(small.graph, one);
      const RowElimination rows = by_rows(small, one);
      CHECK(one.domains.empty());
      for (const int threads : {2, 5}) {
        Elimination many;
        Supernodes other;
        RowElimination other_rows;
        with_team(threads, [&] {
          many = eliminate(small.graph, order);
          other = find_supernodes(small.graph, many);
          other_rows = by_rows(small, many);
        });
        CHECK(!many.domains.empty());
        CHECK(one.order == many.order && one.parent == many.parent && one.count == many.count);
        CHECK(one.later_ptr == many.later_ptr && one.later == many.later);
        CHECK(one.entries == many.entries && one.squares == many.squares);
        CHECK(nodes.start == other.start && nodes.parent == other.parent && nodes.factor_ptr == other.factor_ptr);
        CHECK(nodes.row_ptr == other.row_ptr && nodes.rows == other.rows && nodes.place == other.place);
        CHECK(nodes.child_ptr == other.child_ptr && nodes.child == other.child);
        CHECK(rows.order == other_rows.order && rows.parent == other_rows.parent && rows.count == other_rows.count);
      }
    }
  }
}

TEST(threads_do_not_change_the_graph_or_the_triangles) {
  std::mt19937 rng(5);
  const LowerCsc<double> a = with_repeated_rows(random_pattern(rng, 150, 0.1), rng);
  const CompressedGraph one = compress(graph(a)), many = compress(graph(a, 7), 7);
  CHECK(one.graph.ptr == many.graph.ptr && one.graph.adj == many.graph.adj && one.member == many.member);
  std::vector<Index> order = natural(a.n);
  std::shuffle(order.begin(), order.end(), rng);
  for (const Triangle triangle : {Triangle::Upper, Triangle::Lower}) {
    const PermutedTriangle x = permute_triangle(a.n, a.col_ptr.data(), a.row.data(), order, triangle, 1);
    const PermutedTriangle y = permute_triangle(a.n, a.col_ptr.data(), a.row.data(), order, triangle, 7);
    CHECK(x.ptr == y.ptr && x.index == y.index && x.source == y.source);
  }
}

TEST(tree_and_counts_match_a_dense_elimination) {
  std::mt19937 rng(7);
  for (int trial = 0; trial < 300; ++trial) {
    LowerCsc<double> a = random_pattern(rng, 1 + static_cast<Index>(rng() % 40), 0.01 * (rng() % 30));
    if (trial % 3 == 0) a = with_repeated_rows(a, rng);
    const CompressedGraph small = trial % 2 == 0 ? compress(graph(a)) : CompressedGraph{graph(a), {}, {}};
    std::vector<Index> vertices = natural(small.graph.size());
    std::shuffle(vertices.begin(), vertices.end(), rng);
    const Elimination steps = eliminate(small.graph, vertices);
    CHECK(is_permutation_of_rows(steps.order, small.graph.size()));
    const std::vector<Index> position = inverse(steps.order);
    for (Index k = 0; k < small.graph.size(); ++k) {
      const Index v = steps.order[k];
      std::multiset<Index> later;
      for (std::int64_t p = small.graph.ptr[v]; p < small.graph.ptr[v + 1]; ++p) {
        if (position[small.graph.adj[p]] > k) later.insert(position[small.graph.adj[p]]);
      }
      const auto first = steps.later.begin();
      CHECK(later == std::multiset<Index>(first + steps.later_ptr[k], first + steps.later_ptr[k + 1]));
    }
    if (small.member.empty()) {
      const std::vector<std::set<Index>> before = dense_structure(a, vertices), after = dense_structure(a, steps.order);
      std::size_t fill_before = 0, fill_after = 0;
      for (Index j = 0; j < a.n; ++j) {
        fill_before += before[j].size();
        fill_after += after[j].size();
        CHECK_EQ(steps.count[j], static_cast<Index>(after[j].size()));
        CHECK_EQ(steps.parent[j], after[j].size() > 1 ? *std::next(after[j].begin()) : -1);
      }
      CHECK_EQ(fill_before, fill_after);
      CHECK_EQ(steps.entries, static_cast<double>(fill_after));
      continue;
    }
    const RowElimination rows = by_rows(small, steps);
    CHECK(is_permutation_of_rows(rows.order, a.n));
    const std::vector<std::set<Index>> exact = dense_structure(a, rows.order);
    double entries = 0.0, squares = 0.0;
    for (Index j = 0; j < a.n; ++j) {
      const double size = static_cast<double>(exact[j].size());
      entries += size;
      squares += size * size;
      CHECK_EQ(rows.count[j], static_cast<Index>(exact[j].size()));
      CHECK_EQ(rows.parent[j], exact[j].size() > 1 ? *std::next(exact[j].begin()) : -1);
    }
    CHECK_EQ(steps.entries, entries);
    CHECK_EQ(steps.squares, squares);
  }
}

TEST(supernodes_hold_the_whole_factor) {
  std::mt19937 rng(11);
  for (int trial = 0; trial < 300; ++trial) {
    LowerCsc<double> a = random_pattern(rng, 1 + static_cast<Index>(rng() % 60), 0.01 * (rng() % 25));
    if (trial % 3 == 0) a = with_repeated_rows(a, rng);
    const Index n = a.n;
    const CompressedGraph small = compress(graph(a));
    const Elimination steps = eliminate(small.graph, amd_order(small.graph));
    const Supernodes nodes = find_supernodes(small.graph, steps);
    const std::vector<std::set<Index>> exact = dense_structure(a, by_rows(small, steps).order);

    CHECK_EQ(nodes.start.front(), 0);
    CHECK_EQ(nodes.start.back(), n);
    for (Index s = 0; s < nodes.size(); ++s) {
      CHECK(nodes.columns(s) > 0);
      const std::set<Index> rows(nodes.rows.begin() + nodes.row_ptr[s], nodes.rows.begin() + nodes.row_ptr[s + 1]);
      CHECK_EQ(static_cast<Index>(rows.size()), nodes.below(s));
      for (Index j = nodes.start[s]; j < nodes.start[s + 1]; ++j) {
        for (const Index r : exact[j]) CHECK(r < nodes.start[s + 1] || rows.count(r) == 1);
      }
      // Every row of a child has its place in the parent's front.
      const Index up = nodes.parent[s];
      CHECK_EQ(up == -1, nodes.below(s) == 0);
      if (up == -1) continue;
      CHECK(up > s);
      for (std::int64_t k = nodes.row_ptr[s]; k < nodes.row_ptr[s + 1]; ++k) {
        const Index place = nodes.place[k], columns = nodes.columns(up);
        const Index row = place < columns ? nodes.start[up] + place : nodes.rows[nodes.row_ptr[up] + place - columns];
        CHECK_EQ(row, nodes.rows[k]);
      }
    }
  }
}

TEST_MAIN()
