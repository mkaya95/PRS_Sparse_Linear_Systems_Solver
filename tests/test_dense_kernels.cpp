// The dense kernels against loops written straight from the definitions, for every small size.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "../src/cholesky/dense_kernels.hpp"
#include "test_util.hpp"

using namespace ssolve;
using namespace ssolve::cholesky;

namespace {

std::mt19937_64 rng(5);

double random_value(double*) { return std::uniform_real_distribution<double>(-1.0, 1.0)(rng); }
Complex random_value(Complex*) { return {random_value(static_cast<double*>(nullptr)), random_value(static_cast<double*>(nullptr))}; }

template <class Scalar>
std::vector<Scalar> random_matrix(std::size_t entries) {
  std::vector<Scalar> m(entries);
  for (Scalar& v : m) v = random_value(static_cast<Scalar*>(nullptr));
  return m;
}

template <class Scalar>
void check_product(Index rows, Index columns, Index depth, bool lower_only, bool fresh = false) {
  const Index lda = rows + 3, ldb = columns + 1, ldc = rows + 2;
  const std::vector<Scalar> a = random_matrix<Scalar>(lda * depth), b = random_matrix<Scalar>(ldb * depth);
  const std::vector<Scalar> before = random_matrix<Scalar>(ldc * columns);
  std::vector<Scalar> c = before;
  if (fresh) {  // whatever C held must not matter
    for (Index j = 0; j < columns; ++j) std::fill_n(c.begin() + j * ldc, rows, Scalar(std::nan("")));
  }
  subtract_product(rows, columns, depth, a.data(), lda, b.data(), ldb, c.data(), ldc, lower_only, fresh);
  double worst = 0.0;
  for (Index j = 0; j < columns; ++j) {
    for (Index i = 0; i < ldc; ++i) {
      Scalar expected = before[i + j * ldc];
      if (i < rows) {
        if (lower_only && i < j) continue;
        if (fresh) expected = Scalar(0);
        for (Index p = 0; p < depth; ++p) expected -= a[i + p * lda] * conjugate(b[j + p * ldb]);
      }
      worst = std::fmax(worst, std::abs(c[i + j * ldc] - expected));
    }
  }
  CHECK_NEAR(worst, 0.0, 1e-13 * (depth + 1));
}

template <class Scalar>
void check_factor(Index n, Index below) {
  const Index lda = n + below + 1;
  // L random with a solid diagonal, then A = L Lᴴ on the lower trapezoid.
  std::vector<Scalar> l = random_matrix<Scalar>(lda * n), a(lda * n);
  for (Index j = 0; j < n; ++j) l[j + j * lda] = 2.0 * n + 1.0;
  for (Index j = 0; j < n; ++j) {
    for (Index i = j; i < n + below; ++i) {
      for (Index p = 0; p <= j; ++p) a[i + j * lda] += l[i + p * lda] * conjugate(l[j + p * lda]);
    }
  }
  CHECK_EQ(factor_block(n, a.data(), lda), -1);
  solve_from_right(below, n, a.data(), lda, a.data() + n, lda);
  double worst = 0.0;
  for (Index j = 0; j < n; ++j) {
    for (Index i = j; i < n + below; ++i) worst = std::fmax(worst, std::abs(a[i + j * lda] - l[i + j * lda]));
  }
  CHECK_NEAR(worst, 0.0, 1e-11);
}

template <class Scalar>
void check_triangular_solve(Index columns, Index below) {
  const Index rows = columns + below, ldl = rows + 2;
  std::vector<Scalar> l = random_matrix<Scalar>(ldl * columns);
  for (Index j = 0; j < columns; ++j) l[j + j * ldl] = 2.0 + j % 3;
  const std::vector<Scalar> before = random_matrix<Scalar>(rows);

  // L11·y = x on top, and what is left below.
  std::vector<Scalar> y = before;
  for (Index j = 0; j < columns; ++j) {
    y[j] /= l[j + j * ldl];
    for (Index i = j + 1; i < rows; ++i) y[i] -= l[i + j * ldl] * y[j];
  }
  std::vector<Scalar> x = before;
  solve_forward(rows, columns, l.data(), ldl, x.data());
  double worst = 0.0;
  for (Index i = 0; i < rows; ++i) worst = std::fmax(worst, std::abs(x[i] - y[i]) / (1.0 + std::abs(y[i])));
  CHECK_NEAR(worst, 0.0, 1e-11);

  std::vector<Scalar> z = before;
  for (Index j = columns - 1; j >= 0; --j) {
    for (Index i = j + 1; i < rows; ++i) z[j] -= conjugate(l[i + j * ldl]) * z[i];
    z[j] /= l[j + j * ldl];
  }
  x = before;
  solve_backward(rows, columns, l.data(), ldl, x.data());
  worst = 0.0;
  for (Index i = 0; i < rows; ++i) worst = std::fmax(worst, std::abs(x[i] - z[i]) / (1.0 + std::abs(z[i])));
  CHECK_NEAR(worst, 0.0, 1e-11);
}

}  // namespace

TEST(products_match_the_definition) {
  for (Index size = 1; size <= 70; ++size) {
    check_product<double>(size, 71 - size, 1 + size % 9, false);
    check_product<Complex>(size, 71 - size, 1 + size % 9, false);
    check_product<double>(size, size, 5, true);
    check_product<Complex>(size, size, 5, true);
    check_product<double>(size, 71 - size, 1 + size % 9, false, true);
    check_product<Complex>(size, 71 - size, 1 + size % 9, false, true);
  }
  check_product<double>(401, 130, 520, false);  // more than one copied block in every direction
  check_product<Complex>(401, 130, 520, false);
  check_product<double>(401, 401, 260, true);
  check_product<Complex>(401, 401, 260, true);
  check_product<double>(401, 401, 520, true, true);
  check_product<Complex>(401, 401, 520, true, true);
  check_product<double>(5, 5, 0, false);
}

TEST(factorizations_match_the_factor_they_were_built_from) {
  for (Index n = 1; n <= 70; ++n) {
    check_factor<double>(n, n % 13);
    check_factor<Complex>(n, n % 13);
  }
  check_factor<double>(300, 40);
  check_factor<Complex>(300, 40);
}

TEST(triangular_solves_match_the_definition) {
  for (Index columns = 1; columns <= 13; ++columns) {
    for (const Index below : {0, 1, 3, 8, 50}) {
      check_triangular_solve<double>(columns, below);
      check_triangular_solve<Complex>(columns, below);
    }
  }
}

TEST(the_failing_column_is_reported) {
  for (const Index n : {1, 5, 8, 9, 40, 130}) {
    for (const Index bad : {Index(0), n / 2, n - 1}) {
      std::vector<double> a(static_cast<std::size_t>(n) * n, 0.0);
      for (Index j = 0; j < n; ++j) a[j + j * n] = j == bad ? -1.0 : 4.0;
      CHECK_EQ(factor_block(n, a.data(), n), bad);
      for (Index j = 0; j < n; ++j) a[j + j * n] = j == bad ? std::nan("") : 4.0;
      CHECK_EQ(factor_block(n, a.data(), n), bad);
    }
  }
}

TEST_MAIN()
