// The Cholesky solver: both factorizations, real and complex, against a dense solver and known solutions.
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "ssolve/cholesky.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/lower_csc.hpp"
#include "ssolve/threads.hpp"
#include "test_util.hpp"

using namespace ssolve;

namespace {

const FactorKind kBoth[] = {FactorKind::Simple, FactorKind::Multifrontal};

double draw(std::mt19937_64& rng, double*) { return std::uniform_real_distribution<double>(-1.0, 1.0)(rng); }
Complex draw(std::mt19937_64& rng, Complex*) {
  const double re = draw(rng, static_cast<double*>(nullptr));
  return {re, draw(rng, static_cast<double*>(nullptr))};
}
double conjugate(double v) { return v; }
Complex conjugate(Complex v) { return std::conj(v); }

// Random pattern and values with a diagonal that dominates each row, hence positive definite.
template <class Scalar>
Triplets<Scalar> random_hpd(std::mt19937_64& rng, Index n, double density) {
  std::uniform_real_distribution<double> chance(0.0, 1.0);
  Triplets<Scalar> a;
  a.n = n;
  std::vector<double> diagonal(static_cast<std::size_t>(n), 0.5);
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < i; ++j) {
      if (chance(rng) >= density) continue;
      const Scalar v = draw(rng, static_cast<Scalar*>(nullptr));
      a.add(i, j, v);
      a.add(j, i, conjugate(v));
      diagonal[i] += std::abs(v);
      diagonal[j] += std::abs(v);
    }
  }
  for (Index i = 0; i < n; ++i) a.add(i, i, diagonal[i]);
  return a;
}

// Gaussian elimination with pivoting on the dense matrix: a different method, to check against.
template <class Scalar>
std::vector<Scalar> dense_solution(const Triplets<Scalar>& a, std::vector<Scalar> b) {
  const std::size_t n = static_cast<std::size_t>(a.n);
  std::vector<std::vector<Scalar>> m(n, std::vector<Scalar>(n));
  for (std::size_t k = 0; k < a.val.size(); ++k) m[a.row[k]][a.col[k]] += a.val[k];
  for (std::size_t j = 0; j < n; ++j) {
    std::size_t pivot = j;
    for (std::size_t i = j + 1; i < n; ++i) {
      if (std::abs(m[i][j]) > std::abs(m[pivot][j])) pivot = i;
    }
    std::swap(m[j], m[pivot]);
    std::swap(b[j], b[pivot]);
    for (std::size_t i = j + 1; i < n; ++i) {
      const Scalar f = m[i][j] / m[j][j];
      for (std::size_t c = j; c < n; ++c) m[i][c] -= f * m[j][c];
      b[i] -= f * b[j];
    }
  }
  for (std::size_t j = n; j-- > 0;) {
    for (std::size_t c = j + 1; c < n; ++c) b[j] -= m[j][c] * b[c];
    b[j] /= m[j][j];
  }
  return b;
}

template <class Scalar>
void check_known_solution(const LowerCsc<Scalar>& a, double tolerance) {
  const std::vector<Scalar> expected = known_solution<Scalar>(a.n);
  std::vector<Scalar> b(expected.size()), x(expected.size());
  multiply(a, expected.data(), b.data());
  for (const FactorKind kind : kBoth) {
    Cholesky<Scalar> solver;
    solver.analyze(a, {kind, false});
    solver.factorize(a);
    solver.solve(b.data(), x.data());
    CHECK(solver.stats().kind == kind);
    CHECK(relative_residual(a, b.data(), x.data()) <= tolerance);
  }
}

template <class Scalar>
void check_random(std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  for (int trial = 0; trial < 120; ++trial) {
    const Index n = 1 + static_cast<Index>(rng() % 60);
    const Triplets<Scalar> a = random_hpd<Scalar>(rng, n, 0.01 * static_cast<double>(rng() % 40));
    const LowerCsc<Scalar> lower = lower_from_triplets(a);
    std::vector<Scalar> b(static_cast<std::size_t>(n)), x(b.size());
    for (Scalar& v : b) v = draw(rng, static_cast<Scalar*>(nullptr));
    const std::vector<Scalar> expected = dense_solution(a, b);
    for (const FactorKind kind : kBoth) {
      Cholesky<Scalar> solver;
      solver.analyze(lower, {kind, false});
      solver.factorize(lower);
      solver.solve(b.data(), x.data());
      CHECK(relative_error(n, x.data(), expected.data()) < 1e-12);
    }
  }
}

}  // namespace

TEST(random_real_systems_match_a_dense_solver) { check_random<double>(1); }
TEST(random_hermitian_systems_match_a_dense_solver) { check_random<Complex>(2); }

TEST(grids_are_solved_to_rounding) {
  check_known_solution(lower_from_csr(make_stencil(Stencil::Poisson2D, 60)), 1e-13);
  check_known_solution(lower_from_csr(make_stencil(Stencil::Poisson3D, 14)), 1e-13);
  check_known_solution(lower_from_csr(make_stencil(Stencil::Point27, 12)), 1e-13);
}

TEST(a_complex_grid_with_phases_is_solved_to_rounding) {
  // A Poisson matrix whose links carry a phase: Hermitian, positive definite and not a real matrix in disguise.
  const CsrMatrix grid = make_stencil(Stencil::Poisson2D, 40);
  Triplets<Complex> a;
  a.n = grid.n_rows;
  for (Index i = 0; i < grid.n_rows; ++i) {
    for (std::int64_t k = grid.row_ptr[i]; k < grid.row_ptr[i + 1]; ++k) {
      const Index j = grid.col[k];
      const double angle = i == j ? 0.0 : (i < j ? 1.0 : -1.0) * 0.1 * (std::min(i, j) % 7);
      a.add(i, j, grid.val[k] * Complex(std::cos(angle), std::sin(angle)));
    }
  }
  check_known_solution(lower_from_triplets(a), 1e-13);
}

TEST(diagonal_and_single_row_matrices_work) {
  Triplets<double> one;
  one.n = 1;
  one.add(0, 0, 4.0);
  check_known_solution(lower_from_triplets(one), 1e-15);
  Triplets<Complex> diagonal;
  diagonal.n = 50;
  for (Index i = 0; i < 50; ++i) diagonal.add(i, i, 1.0 + i);
  check_known_solution(lower_from_triplets(diagonal), 1e-15);
}

TEST(separate_parts_are_solved_together) {
  std::mt19937_64 rng(3);
  Triplets<Complex> all;
  for (int part = 0; part < 6; ++part) {
    const Triplets<Complex> a = random_hpd<Complex>(rng, 20 + 7 * part, 0.2);
    for (std::size_t k = 0; k < a.val.size(); ++k) all.add(all.n + a.row[k], all.n + a.col[k], a.val[k]);
    all.n += a.n;
  }
  check_known_solution(lower_from_triplets(all), 1e-14);
}

TEST(new_values_reuse_the_analysis) {
  LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Poisson2D, 25));
  for (const FactorKind kind : kBoth) {
    Cholesky<double> solver;
    solver.analyze(a, {kind, false});
    solver.factorize(a);
    for (Index j = 0; j < a.n; ++j) a.val[a.col_ptr[j]] += 0.5 + j % 3;
    solver.factorize(a);
    const std::vector<double> expected = known_solution<double>(a.n);
    std::vector<double> x(expected.size());
    multiply(a, expected.data(), x.data());
    solver.solve(x.data(), x.data());  // in place
    CHECK(relative_error(a.n, x.data(), expected.data()) < 1e-12);
  }
}

TEST(a_matrix_that_is_not_positive_definite_is_named) {
  // Two separate 2 x 2 blocks; rows 3 and 4 form the indefinite one.
  Triplets<double> a;
  a.n = 4;
  for (Index i = 0; i < 4; ++i) a.add(i, i, 1.0);
  a.add(0, 1, 0.5);
  a.add(1, 0, 0.5);
  a.add(2, 3, 2.0);
  a.add(3, 2, 2.0);
  const LowerCsc<double> lower = lower_from_triplets(a);
  for (const FactorKind kind : kBoth) {
    Cholesky<double> solver;
    solver.analyze(lower, {kind, false});
    bool thrown = false;
    try {
      solver.factorize(lower);
    } catch (const NotPositiveDefinite& e) {
      thrown = true;
      CHECK(e.row == 2 || e.row == 3);
      CHECK(std::string(e.what()).find("not positive definite") != std::string::npos);
    }
    CHECK(thrown);
    std::vector<double> x(4, 1.0);
    CHECK_THROWS_WITH(solver.solve(x.data(), x.data()), "call factorize()");
  }
}

TEST(a_singular_matrix_is_rejected) {
  // The graph Laplacian of a path: row sums are exactly zero.
  Triplets<double> a;
  a.n = 8;
  for (Index i = 0; i < 8; ++i) {
    a.add(i, i, i == 0 || i == 7 ? 1.0 : 2.0);
    if (i > 0) {
      a.add(i, i - 1, -1.0);
      a.add(i - 1, i, -1.0);
    }
  }
  const LowerCsc<double> lower = lower_from_triplets(a);
  for (const FactorKind kind : kBoth) {
    Cholesky<double> solver;
    solver.analyze(lower, {kind, false});
    CHECK_THROWS_WITH(solver.factorize(lower), "not positive definite");
  }
}

TEST(steps_out_of_order_are_rejected) {
  const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Poisson2D, 4));
  const LowerCsc<double> other = lower_from_csr(make_stencil(Stencil::Poisson2D, 5));
  Cholesky<double> solver;
  std::vector<double> x(16);
  CHECK_THROWS_WITH(solver.factorize(a), "call analyze()");
  solver.analyze(a);
  CHECK_THROWS_WITH(solver.solve(x.data(), x.data()), "call factorize()");
  CHECK_THROWS_WITH(solver.factorize(other), "analyzed pattern");
  CHECK_THROWS_WITH(solver.analyze(LowerCsc<double>()), "empty");
}

TEST(auto_uses_blocks_only_when_the_factor_fills_in) {
  Cholesky<double> solver;
  solver.analyze(lower_from_csr(make_stencil(Stencil::Poisson2D, 10)));
  CHECK(solver.stats().kind == FactorKind::Simple);
  solver.analyze(lower_from_csr(make_stencil(Stencil::Point27, 14)));
  CHECK(solver.stats().kind == FactorKind::Multifrontal);
  CHECK(solver.stats().supernodes > 0);
  CHECK(solver.stats().peak_bytes > solver.stats().factor_bytes);
}

TEST(every_ordering_solves_the_system) {
  const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Point27, 16));
  const std::vector<double> exact(static_cast<std::size_t>(a.n), 1.0);
  std::vector<double> b(exact.size()), x(exact.size());
  multiply(a, exact.data(), b.data());
  for (const OrderingKind ordering : {OrderingKind::MinimumDegree, OrderingKind::NestedDissection}) {
    Cholesky<double> solver;
    solver.analyze(a, {FactorKind::Auto, false, ordering});
    CHECK(solver.stats().ordering == ordering);
    solver.factorize(a);
    solver.solve(b.data(), x.data());
    CHECK(relative_residual(a, b.data(), x.data()) < 1e-13);
  }
  CHECK_EQ(std::string(to_string(OrderingKind::NestedDissection)), std::string("nested-dissection"));
}

TEST(a_matrix_of_separate_blocks_is_ordered_by_minimum_degree) {
  // No order has less work than another here, however large the blocks are.
  Triplets<double> a;
  a.n = 600;
  for (Index i = 0; i < a.n; ++i) {
    for (Index j = i / 200 * 200; j < i / 200 * 200 + 200; ++j) a.add(i, j, i == j ? 300.0 : -1.0);
  }
  Cholesky<double> solver;
  solver.analyze(lower_from_triplets(a));
  CHECK(solver.stats().ordering == OrderingKind::MinimumDegree);
}

TEST(auto_tries_nested_dissection_only_for_expensive_factorizations) {
  const auto analyzed = [](const LowerCsc<double>& a, OrderingKind ordering) {
    Cholesky<double> solver;
    solver.analyze(a, {FactorKind::Auto, false, ordering});
    return solver.stats();
  };
  const LowerCsc<double> plane = lower_from_csr(make_stencil(Stencil::Poisson2D, 60));
  CHECK(analyzed(plane, OrderingKind::Auto).ordering == OrderingKind::MinimumDegree);
  const LowerCsc<double> cube = lower_from_csr(make_stencil(Stencil::Point27, 44));
  const CholeskyStats best = analyzed(cube, OrderingKind::Auto);
  CHECK(best.ordering == OrderingKind::NestedDissection);
  CHECK_EQ(best.flops, analyzed(cube, OrderingKind::NestedDissection).flops);
  CHECK(best.flops < 0.8 * analyzed(cube, OrderingKind::MinimumDegree).flops);
}

TEST_MAIN()
