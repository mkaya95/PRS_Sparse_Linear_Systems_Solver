// The parallel factorization gives bitwise the sequential result for every thread count.
#include <cstring>
#include <random>
#include <vector>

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

TEST_MAIN()
