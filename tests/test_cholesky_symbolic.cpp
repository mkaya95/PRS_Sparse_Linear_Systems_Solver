// The ordering and the symbolic factorization, against a dense elimination that follows the definition.
#include <algorithm>
#include <random>
#include <set>
#include <vector>

#include "../src/cholesky/symbolic.hpp"
#include "ssolve/amd_order.hpp"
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

std::vector<Index> inverse(const std::vector<Index>& order) {
  std::vector<Index> to(order.size());
  for (std::size_t k = 0; k < order.size(); ++k) to[order[k]] = static_cast<Index>(k);
  return to;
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
  const PermutedTriangle upper =
      permute_triangle(a.n, a.col_ptr.data(), a.row.data(), inverse(order), Triangle::Upper);
  std::int64_t total = 0;
  for (const Index c : column_counts(upper, elimination_tree(upper))) total += c;
  return total;
}

std::vector<Index> natural(Index n) {
  std::vector<Index> order(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) order[i] = i;
  return order;
}

std::vector<Index> amd(const LowerCsc<double>& a) { return amd_order(a.n, a.col_ptr.data(), a.row.data()); }

}  // namespace

TEST(amd_returns_a_permutation_for_every_shape) {
  CHECK(amd_order(0, nullptr, nullptr).empty());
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

TEST(tree_and_counts_match_a_dense_elimination) {
  std::mt19937 rng(7);
  for (int trial = 0; trial < 200; ++trial) {
    const Index n = 1 + static_cast<Index>(rng() % 40);
    const LowerCsc<double> a = random_pattern(rng, n, 0.01 * (rng() % 30));
    std::vector<Index> order = natural(n);
    std::shuffle(order.begin(), order.end(), rng);
    const std::vector<std::set<Index>> exact = dense_structure(a, order);
    const PermutedTriangle upper =
        permute_triangle(n, a.col_ptr.data(), a.row.data(), inverse(order), Triangle::Upper);
    const std::vector<Index> parent = elimination_tree(upper);
    const std::vector<Index> count = column_counts(upper, parent);
    for (Index j = 0; j < n; ++j) {
      CHECK_EQ(count[j], static_cast<Index>(exact[j].size()));
      CHECK_EQ(parent[j], exact[j].size() > 1 ? *std::next(exact[j].begin()) : -1);
    }
  }
}

TEST(supernodes_hold_the_whole_factor) {
  std::mt19937 rng(11);
  for (int trial = 0; trial < 200; ++trial) {
    const Index n = 1 + static_cast<Index>(rng() % 60);
    const LowerCsc<double> a = random_pattern(rng, n, 0.01 * (rng() % 25));
    std::vector<Index> order = amd(a);
    {
      const std::vector<Index> post = postorder(elimination_tree(
          permute_triangle(n, a.col_ptr.data(), a.row.data(), inverse(order), Triangle::Upper)));
      CHECK(is_permutation_of_rows(post, n));
      std::vector<Index> composed;
      for (const Index k : post) composed.push_back(order[k]);
      order = composed;
    }
    const std::vector<Index> to = inverse(order);
    const PermutedTriangle upper = permute_triangle(n, a.col_ptr.data(), a.row.data(), to, Triangle::Upper);
    const PermutedTriangle lower = permute_triangle(n, a.col_ptr.data(), a.row.data(), to, Triangle::Lower);
    const std::vector<Index> parent = elimination_tree(upper);
    const Supernodes nodes = find_supernodes(lower, parent, column_counts(upper, parent));
    const std::vector<std::set<Index>> exact = dense_structure(a, order);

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
