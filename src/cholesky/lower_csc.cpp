#include "ssolve/lower_csc.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "ssolve/generators.hpp"

namespace ssolve {

namespace {

double conjugate(double v) { return v; }
Complex conjugate(Complex v) { return std::conj(v); }
double real_part(double v) { return v; }
double real_part(Complex v) { return v.real(); }
double imag_part(double) { return 0.0; }
double imag_part(Complex v) { return v.imag(); }

std::string show(double v) {
  char text[40];
  std::snprintf(text, sizeof text, "%.6g", v);
  return text;
}
std::string show(Complex v) {
  char text[80];
  std::snprintf(text, sizeof text, "%.6g%+.6gi", v.real(), v.imag());
  return text;
}

std::string entry_name(Index i, Index j) {
  return "A(" + std::to_string(i + 1) + ", " + std::to_string(j + 1) + ")";
}

// The rows of the whole matrix, with sorted columns and no duplicates. Row j's part from the diagonal on
// is, conjugated, the lower part of column j, so the triangle is read from there. Every entry left of the
// diagonal is checked against its mirror image on the way: next[j] walks along row j's right part, and
// rows come in increasing order, so each mirror image must be exactly the next one.
template <class Scalar, class Ptr>
LowerCsc<Scalar> lower_from_rows(Index n, const Ptr* row_ptr, const Index* col, const Scalar* val) {
  if (n <= 0) throw std::runtime_error("the matrix is empty");
  double largest = 0.0;
  for (Ptr k = 0; k < row_ptr[n]; ++k) {
    const double size = std::abs(val[k]);
    if (!std::isfinite(size)) throw std::runtime_error("the matrix has a value that is not finite");
    largest = std::fmax(largest, size);
  }
  const double tolerance = 1e-12 * largest;

  LowerCsc<Scalar> lower;
  lower.n = n;
  lower.col_ptr = AlignedArray<std::int64_t>(static_cast<std::size_t>(n) + 1);
  lower.col_ptr[0] = 0;
  std::vector<std::int64_t> next(static_cast<std::size_t>(n));
  for (Index j = 0; j < n; ++j) {
    Ptr k = row_ptr[j];
    while (k < row_ptr[j + 1] && col[k] < j) ++k;
    if (k == row_ptr[j + 1] || col[k] != j) {
      throw std::runtime_error("the diagonal entry " + entry_name(j, j) + " is missing");
    }
    if (std::fabs(imag_part(val[k])) > tolerance || !(real_part(val[k]) > 0.0)) {
      throw std::runtime_error("the diagonal entry " + entry_name(j, j) + " = " + show(val[k]) +
                               " is not real and positive, so the matrix is not positive definite");
    }
    next[j] = k + 1;
    lower.col_ptr[j + 1] = lower.col_ptr[j] + (row_ptr[j + 1] - k);
  }

  const auto not_hermitian = [](const std::string& what) {
    throw std::runtime_error("the matrix is not symmetric (Hermitian): " + what +
                             ". Both triangles must be present");
  };
  lower.row = AlignedArray<Index>(static_cast<std::size_t>(lower.nnz()));
  lower.val = AlignedArray<Scalar>(static_cast<std::size_t>(lower.nnz()));
  for (Index i = 0; i < n; ++i) {
    std::int64_t out = lower.col_ptr[i];
    for (Ptr k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
      const Index j = col[k];
      if (j >= i) {
        lower.row[out] = j;
        lower.val[out] = j == i ? Scalar(real_part(val[k])) : conjugate(val[k]);
        ++out;
        continue;
      }
      const std::int64_t mirror = next[j];
      if (mirror < row_ptr[j + 1] && col[mirror] < i) {
        not_hermitian(entry_name(j, col[mirror]) + " is present but " + entry_name(col[mirror], j) + " is not");
      }
      if (mirror >= row_ptr[j + 1] || col[mirror] != i) {
        not_hermitian(entry_name(i, j) + " is present but " + entry_name(j, i) + " is not");
      }
      if (std::abs(val[k] - conjugate(val[mirror])) > tolerance) {
        not_hermitian(entry_name(i, j) + " = " + show(val[k]) + " but " + entry_name(j, i) + " = " +
                      show(val[mirror]));
      }
      ++next[j];
    }
  }
  for (Index j = 0; j < n; ++j) {
    if (next[j] != static_cast<std::int64_t>(row_ptr[j + 1])) {
      not_hermitian(entry_name(j, col[next[j]]) + " is present but " + entry_name(col[next[j]], j) + " is not");
    }
  }
  return lower;
}

template <class Scalar>
double norm(const std::vector<Scalar>& v) {
  double largest = 0.0;
  for (const Scalar& value : v) {
    const double size = std::abs(value);
    if (!std::isfinite(size)) return std::numeric_limits<double>::quiet_NaN();
    largest = std::fmax(largest, size);
  }
  if (largest == 0.0) return 0.0;
  double sum = 0.0;
  for (const Scalar& value : v) {
    const double ratio = std::abs(value) / largest;
    sum += ratio * ratio;
  }
  return largest * std::sqrt(sum);
}

}  // namespace

template <class Scalar>
LowerCsc<Scalar> lower_from_triplets(const Triplets<Scalar>& a) {
  if (a.row.size() != a.val.size() || a.col.size() != a.val.size()) {
    throw std::runtime_error("triplet arrays must have the same length");
  }
  const std::size_t n = static_cast<std::size_t>(a.n);
  const std::size_t count = a.val.size();
  for (std::size_t k = 0; k < count; ++k) {
    if (a.row[k] < 0 || a.row[k] >= a.n || a.col[k] < 0 || a.col[k] >= a.n) {
      throw std::runtime_error("entry " + entry_name(a.row[k], a.col[k]) + " is outside the matrix");
    }
  }
  // Two stable counting sorts, by column and then by row, leave sorted columns in every row.
  const auto sorted_by = [&](const std::vector<Index>& key, const std::vector<std::size_t>& from) {
    std::vector<std::size_t> start(n + 1, 0);
    for (const std::size_t k : from) ++start[static_cast<std::size_t>(key[k]) + 1];
    for (std::size_t i = 0; i < n; ++i) start[i + 1] += start[i];
    std::vector<std::size_t> to(from.size());
    for (const std::size_t k : from) to[start[static_cast<std::size_t>(key[k])]++] = k;
    return to;
  };
  std::vector<std::size_t> order(count);
  for (std::size_t k = 0; k < count; ++k) order[k] = k;
  order = sorted_by(a.row, sorted_by(a.col, order));

  std::vector<std::int64_t> row_ptr(n + 1, 0);
  std::vector<Index> col;
  std::vector<Scalar> val;
  col.reserve(count);
  val.reserve(count);
  Index last_row = -1;
  for (const std::size_t k : order) {
    if (a.row[k] == last_row && col.back() == a.col[k]) {
      val.back() += a.val[k];
      continue;
    }
    last_row = a.row[k];
    col.push_back(a.col[k]);
    val.push_back(a.val[k]);
    ++row_ptr[static_cast<std::size_t>(last_row) + 1];
  }
  for (std::size_t i = 0; i < n; ++i) row_ptr[i + 1] += row_ptr[i];
  return lower_from_rows(a.n, row_ptr.data(), col.data(), val.data());
}

LowerCsc<double> lower_from_csr(const CsrMatrix& a) {
  if (a.n_rows != a.n_cols) {
    throw std::runtime_error("the matrix is not square: " + std::to_string(a.n_rows) + " x " +
                             std::to_string(a.n_cols));
  }
  return lower_from_rows(a.n_rows, a.row_ptr.data(), a.col.data(), a.val.data());
}

template <class Scalar>
void multiply(const LowerCsc<Scalar>& a, const Scalar* x, Scalar* y) {
  for (Index i = 0; i < a.n; ++i) y[i] = Scalar(0);
  for (Index j = 0; j < a.n; ++j) {
    y[j] += a.val[a.col_ptr[j]] * x[j];
    for (std::int64_t k = a.col_ptr[j] + 1; k < a.col_ptr[j + 1]; ++k) {
      y[a.row[k]] += a.val[k] * x[j];
      y[j] += conjugate(a.val[k]) * x[a.row[k]];
    }
  }
}

template <class Scalar>
double relative_residual(const LowerCsc<Scalar>& a, const Scalar* b, const Scalar* x) {
  const std::size_t n = static_cast<std::size_t>(a.n);
  std::vector<Scalar> residual(n);
  multiply(a, x, residual.data());
  for (std::size_t i = 0; i < n; ++i) residual[i] = b[i] - residual[i];
  const double size = norm(residual);
  const double rhs = norm(std::vector<Scalar>(b, b + n));
  return rhs == 0.0 ? size : size / rhs;
}

template <class Scalar>
double relative_error(Index n, const Scalar* x, const Scalar* reference) {
  std::vector<Scalar> difference(x, x + n);
  for (Index i = 0; i < n; ++i) difference[i] -= reference[i];
  return norm(difference) / norm(std::vector<Scalar>(reference, reference + n));
}

template <>
std::vector<double> known_solution<double>(Index n) {
  const AlignedArray<double> x = random_solution(n);
  return {x.begin(), x.end()};
}

template <>
std::vector<Complex> known_solution<Complex>(Index n) {
  if (n > std::numeric_limits<Index>::max() / 2) throw std::runtime_error("the matrix is too large");
  const AlignedArray<double> parts = random_solution(2 * n);
  std::vector<Complex> x(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) x[i] = {parts[2 * i], parts[2 * i + 1]};
  return x;
}

template LowerCsc<double> lower_from_triplets(const Triplets<double>&);
template LowerCsc<Complex> lower_from_triplets(const Triplets<Complex>&);
template void multiply(const LowerCsc<double>&, const double*, double*);
template void multiply(const LowerCsc<Complex>&, const Complex*, Complex*);
template double relative_residual(const LowerCsc<double>&, const double*, const double*);
template double relative_residual(const LowerCsc<Complex>&, const Complex*, const Complex*);
template double relative_error(Index, const double*, const double*);
template double relative_error(Index, const Complex*, const Complex*);

}  // namespace ssolve
