// The parallel factorization gives bitwise the sequential result for every thread count.
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include "../src/cholesky/graph.hpp"
#include "../src/cholesky/multifrontal.hpp"
#include "../src/cholesky/symbolic.hpp"
#include "../src/cholesky/trace.hpp"
#include "ssolve/cholesky.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/lower_csc.hpp"
#include "ssolve/threads.hpp"
#include "test_util.hpp"

using namespace ssolve;

namespace {

template <class Scalar>
std::vector<Scalar> solve(const LowerCsc<Scalar>& a, const std::vector<Scalar>& b, int threads) {
  set_threads(threads);
  Cholesky<Scalar> solver;
  solver.analyze(a, {FactorKind::Multifrontal, threads > 1});
  solver.factorize(a);
  std::vector<Scalar> x(b.size());
  solver.solve(b.data(), x.data());
  set_threads(1);
  return x;
}

template <class Scalar>
bool same_bits(const std::vector<Scalar>& a, const std::vector<Scalar>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Scalar)) == 0;
}

template <class Scalar>
void check_thread_counts(const LowerCsc<Scalar>& a) {
  const std::vector<Scalar> expected = known_solution<Scalar>(a.n);
  std::vector<Scalar> b(expected.size());
  multiply(a, expected.data(), b.data());
  const std::vector<Scalar> sequential = solve(a, b, 1);
  CHECK(relative_residual(a, b.data(), sequential.data()) < 1e-13);
  for (const int threads : {2, 3, 4, 8}) CHECK(same_bits(sequential, solve(a, b, threads)));
}

// Many separate grids, so the tree has many independent subtrees.
LowerCsc<Complex> forest(int grids, Index side) {
  const CsrMatrix grid = make_stencil(Stencil::Poisson2D, side);
  Triplets<Complex> a;
  for (int g = 0; g < grids; ++g) {
    for (Index i = 0; i < grid.n_rows; ++i) {
      for (std::int64_t k = grid.row_ptr[i]; k < grid.row_ptr[i + 1]; ++k) {
        const Index j = grid.col[k];
        const Complex phase = i == j ? Complex(1.0) : (i < j ? Complex(0.6, 0.8) : Complex(0.6, -0.8));
        a.add(a.n + i, a.n + j, grid.val[k] * phase);
      }
    }
    a.n += grid.n_rows;
  }
  return lower_from_triplets(a);
}

}  // namespace

TEST(real_results_do_not_depend_on_the_threads) {
  check_thread_counts(lower_from_csr(make_stencil(Stencil::Poisson2D, 120)));
  check_thread_counts(lower_from_csr(make_stencil(Stencil::Point27, 18)));  // fronts large enough for tiles
}

TEST(complex_results_do_not_depend_on_the_threads) {
  check_thread_counts(forest(1, 90));
  check_thread_counts(forest(25, 30));
}

// Two blocks of 250 rows that are each connected to the same 850 rows: fronts with more columns, and more rows below
// them, than the factorization handles at once.
TEST(fronts_wider_than_one_step_work) {
  const Index wide = 250, shared = 850;
  Triplets<double> a;
  Triplets<Complex> b;
  a.n = b.n = 2 * wide + shared;
  for (Index i = 0; i < a.n; ++i) {
    a.add(i, i, 1.0 + a.n);
    b.add(i, i, 1.0 + a.n);
    for (Index j = 0; j < i; ++j) {
      if (i < 2 * wide && j < wide && i >= wide) continue;
      const double re = ((i * 7 + j * 3) % 11 - 5) / 10.0, im = ((i * 5 + j) % 7 - 3) / 10.0;
      a.add(i, j, re);
      a.add(j, i, re);
      b.add(i, j, Complex(re, im));
      b.add(j, i, Complex(re, -im));
    }
  }
  check_thread_counts(lower_from_triplets(a));
  check_thread_counts(lower_from_triplets(b));
}

TEST(a_tree_that_is_one_long_chain_works) {
  // Tridiagonal, and with a few long-range links so that the chain also has side branches.
  Triplets<double> a;
  a.n = 150000;
  for (Index i = 0; i < a.n; ++i) {
    a.add(i, i, 4.0);
    for (const Index step : {Index(1), Index(5000)}) {
      if (i + step >= a.n || (step > 1 && i % 997 != 0)) continue;
      a.add(i, i + step, -1.0);
      a.add(i + step, i, -1.0);
    }
  }
  check_thread_counts(lower_from_triplets(a));
}

// Thousands of rows on their own between the rows of a grid, and thousands of pairs that hang on one dense block: units
// far too small for a task each, next to some that are large.
TEST(many_tiny_subtrees_next_to_large_ones_work) {
  const CsrMatrix grid = make_stencil(Stencil::Point27, 14);
  Triplets<double> a;
  a.n = 2 * grid.n_rows + 40000;
  for (Index i = 0; i < grid.n_rows; ++i) {
    for (std::int64_t k = grid.row_ptr[i]; k < grid.row_ptr[i + 1]; ++k) a.add(2 * i, 2 * grid.col[k], grid.val[k]);
    a.add(2 * i + 1, 2 * i + 1, 3.0 + i);
  }
  const Index hub = a.n - 40, first = 2 * grid.n_rows;
  for (Index i = first; i < a.n; ++i) a.add(i, i, i < hub ? 4.0 : 90000.0);
  const auto link = [&a](Index i, Index j) {
    a.add(i, j, -1.0);
    a.add(j, i, -1.0);
  };
  for (Index i = first; i + 1 < hub; i += 2) {
    link(i, i + 1);
    link(i, hub + (i / 2) % 40);
  }
  for (Index i = hub; i < a.n; ++i) {
    for (Index j = hub; j < i; ++j) link(i, j);
  }
  check_thread_counts(lower_from_triplets(a));
}

TEST(repeated_runs_agree) {
  const LowerCsc<Complex> a = forest(40, 14);
  const std::vector<Complex> b = known_solution<Complex>(a.n);
  const std::vector<Complex> first = solve(a, b, 1);
  for (int run = 0; run < 50; ++run) CHECK(same_bits(first, solve(a, b, 4)));
}

TEST(a_failure_inside_a_task_reaches_the_caller) {
  LowerCsc<Complex> a = forest(30, 20);
  for (const Index bad : {Index(5), a.n / 2, a.n - 3}) a.val[a.col_ptr[bad]] = 1e-3;
  Index expected = -1;
  for (const int threads : {1, 2, 4, 8}) {
    set_threads(threads);
    Cholesky<Complex> solver;
    solver.analyze(a, {FactorKind::Multifrontal, threads > 1});
    Index row = -1;
    try {
      solver.factorize(a);
    } catch (const NotPositiveDefinite& e) {
      row = e.row;
    }
    CHECK(row >= 0);
    if (threads == 1) expected = row;
    CHECK_EQ(row, expected);
  }
  set_threads(1);
}

TEST(a_recording_changes_nothing_and_covers_every_supernode) {
  using namespace ssolve::cholesky;
  const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Point27, 14));
  const CompressedGraph compressed = compress(graph_of(a.n, a.col_ptr.data(), a.row.data()));
  std::vector<Index> order(static_cast<std::size_t>(compressed.graph.size()));
  std::iota(order.begin(), order.end(), 0);
  const Elimination steps = eliminate(compressed.graph, order);
  const Supernodes nodes = find_supernodes(compressed.graph, steps);
  const std::vector<Index> new_index = inverse(by_rows(compressed, steps).order);
  std::vector<double> solutions[2];
  for (const bool recorded : {false, true}) {
    set_threads(4);
    MultifrontalFactor<double> factor;
    factor.analyze(nodes, permute_triangle(a.n, a.col_ptr.data(), a.row.data(), new_index, Triangle::Lower), 4);
    Trace trace(4);
    CHECK_EQ(factor.factorize(a.val.data(), recorded ? &trace : nullptr), -1);
    const double end = trace.now();
    std::set<Index> seen;
    for (const std::vector<TraceEvent>& events : trace.events()) {
      for (const TraceEvent& event : events) {
        CHECK(event.start >= 0.0 && event.start <= event.end && event.end <= end);
        seen.insert(event.node);
      }
    }
    CHECK_EQ(seen.size(), recorded ? static_cast<std::size_t>(nodes.size()) : std::size_t{0});
    std::vector<double>& x = solutions[recorded];
    x.assign(static_cast<std::size_t>(a.n), 1.0);
    factor.solve(x.data());
    set_threads(1);
  }
  CHECK(same_bits(solutions[0], solutions[1]));
}

TEST_MAIN()
