// Dense kernels for the blocks of L: a matrix product, a Cholesky factorization and a triangular solve.
//
// All matrices are column-major with a leading dimension. The product follows the usual design (K. Goto,
// R. van de Geijn, "Anatomy of High-Performance Matrix Multiplication", ACM TOMS 34(3), 2008): copy blocks of
// both factors into contiguous strips, then update small MR x NR tiles of the result whose sums stay in
// vector registers. The other two are recursive, so nearly all of their work is products too.
//
// The same call always does the same operations in the same order, whichever thread makes it.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include "ssolve/lower_csc.hpp"

namespace ssolve::cholesky {

#if defined(__AVX512F__)
constexpr int kVectorBytes = 64;
#elif defined(__AVX__)
constexpr int kVectorBytes = 32;
#else
constexpr int kVectorBytes = 16;
#endif
constexpr int kLanes = kVectorBytes / 8;

// GCC and Clang vector types: arithmetic on them compiles to single instructions on every architecture.
typedef double Vector __attribute__((vector_size(kVectorBytes)));
typedef double UnalignedVector __attribute__((vector_size(kVectorBytes), aligned(8), may_alias));

inline Vector load(const double* p) { return *reinterpret_cast<const UnalignedVector*>(p); }
inline void store(double* p, Vector v) { *reinterpret_cast<UnalignedVector*>(p) = v; }

// Tile sizes chosen so that all sums, one strip of A and a copy of a B value fit in the registers:
// 32 with AVX-512 and 16 otherwise.
template <class Scalar>
struct Tile;

template <>
struct Tile<double> {
#if defined(__AVX512F__)
  static constexpr int kVectors = 3, kColumns = 8;
#elif defined(__AVX__)
  static constexpr int kVectors = 2, kColumns = 6;
#else
  static constexpr int kVectors = 2, kColumns = 4;
#endif
  static constexpr int kRows = kVectors * kLanes;
  static constexpr int kReals = 1;

  static void copy_rows(const double* a, std::int64_t lda, int rows, Index depth, double* to) {
    for (Index p = 0; p < depth; ++p, to += kRows, a += lda) {
      for (int i = 0; i < rows; ++i) to[i] = a[i];
      for (int i = rows; i < kRows; ++i) to[i] = 0.0;
    }
  }
  static void copy_columns(const double* b, std::int64_t ldb, int columns, Index depth, double* to) {
    for (Index p = 0; p < depth; ++p, to += kColumns, b += ldb) {
      for (int j = 0; j < columns; ++j) to[j] = b[j];
      for (int j = columns; j < kColumns; ++j) to[j] = 0.0;
    }
  }
  // C(0:rows, 0:columns) -= the product of a strip of A and a strip of B. With fresh, C is taken as zero.
  static void update(Index depth, const double* a, const double* b, double* c, std::int64_t ldc, int rows,
                     int columns, bool fresh) {
    Vector sum[kColumns][kVectors] = {};
    for (Index p = 0; p < depth; ++p, a += kRows, b += kColumns) {
      Vector strip[kVectors];
#pragma GCC unroll 8
      for (int v = 0; v < kVectors; ++v) strip[v] = load(a + v * kLanes);
#pragma GCC unroll 8
      for (int j = 0; j < kColumns; ++j) {
#pragma GCC unroll 8
        for (int v = 0; v < kVectors; ++v) sum[j][v] += strip[v] * b[j];
      }
    }
    if (rows == kRows) {
      for (int j = 0; j < columns; ++j, c += ldc) {
        for (int v = 0; v < kVectors; ++v) {
          store(c + v * kLanes, (fresh ? Vector{} : load(c + v * kLanes)) - sum[j][v]);
        }
      }
      return;
    }
    for (int j = 0; j < columns; ++j, c += ldc) {
      double part[kRows];
      for (int v = 0; v < kVectors; ++v) store(part + v * kLanes, sum[j][v]);
      for (int i = 0; i < rows; ++i) c[i] = (fresh ? 0.0 : c[i]) - part[i];
    }
  }
};

// Strips keep real and imaginary parts in separate vectors, so the arithmetic needs no shuffles.
template <>
struct Tile<Complex> {
#if defined(__AVX512F__)
  static constexpr int kVectors = 2, kColumns = 6;
#else
  static constexpr int kVectors = 1, kColumns = 4;
#endif
  static constexpr int kRows = kVectors * kLanes;
  static constexpr int kReals = 2;

  static void copy_rows(const Complex* a, std::int64_t lda, int rows, Index depth, double* to) {
    for (Index p = 0; p < depth; ++p, to += 2 * kRows, a += lda) {
      const double* from = reinterpret_cast<const double*>(a);
      for (int i = 0; i < rows; ++i) {
        to[i] = from[2 * i];
        to[kRows + i] = from[2 * i + 1];
      }
      for (int i = rows; i < kRows; ++i) to[i] = to[kRows + i] = 0.0;
    }
  }
  static void copy_columns(const Complex* b, std::int64_t ldb, int columns, Index depth, double* to) {
    for (Index p = 0; p < depth; ++p, to += 2 * kColumns, b += ldb) {
      for (int j = 0; j < columns; ++j) {
        to[2 * j] = b[j].real();
        to[2 * j + 1] = b[j].imag();
      }
      for (int j = columns; j < kColumns; ++j) to[2 * j] = to[2 * j + 1] = 0.0;
    }
  }
  static void update(Index depth, const double* a, const double* b, Complex* c, std::int64_t ldc, int rows,
                     int columns, bool fresh) {
    Vector re[kColumns][kVectors] = {}, im[kColumns][kVectors] = {};
    for (Index p = 0; p < depth; ++p, a += 2 * kRows, b += 2 * kColumns) {
      Vector a_re[kVectors], a_im[kVectors];
#pragma GCC unroll 8
      for (int v = 0; v < kVectors; ++v) {
        a_re[v] = load(a + v * kLanes);
        a_im[v] = load(a + kRows + v * kLanes);
      }
#pragma GCC unroll 8
      for (int j = 0; j < kColumns; ++j) {
#pragma GCC unroll 8
        for (int v = 0; v < kVectors; ++v) {  // a · conj(b)
          re[j][v] += a_re[v] * b[2 * j];
          im[j][v] += a_im[v] * b[2 * j];
          re[j][v] += a_im[v] * b[2 * j + 1];
          im[j][v] -= a_re[v] * b[2 * j + 1];
        }
      }
    }
    for (int j = 0; j < columns; ++j, c += ldc) {
      double part_re[kRows], part_im[kRows];
      for (int v = 0; v < kVectors; ++v) {
        store(part_re + v * kLanes, re[j][v]);
        store(part_im + v * kLanes, im[j][v]);
      }
      double* to = reinterpret_cast<double*>(c);
      for (int i = 0; i < rows; ++i) {
        to[2 * i] = (fresh ? 0.0 : to[2 * i]) - part_re[i];
        to[2 * i + 1] = (fresh ? 0.0 : to[2 * i + 1]) - part_im[i];
      }
    }
  }
};

constexpr Index kDepth = 256;  // columns of A and B copied at once: a strip of B stays in the L1 cache
constexpr Index kRowsCopied = 192;  // rows of A copied at once: they stay in the L2 cache

// C -= A·Bᴴ, with C of size rows x columns and A and B of `depth` columns. With lower_only, C is the part of a
// matrix whose diagonal starts at C(0, 0), and entries above the diagonal may be left unfinished. With fresh, C has
// no values yet and becomes -A·Bᴴ. That needs depth > 0.
template <class Scalar>
void subtract_product(Index rows, Index columns, Index depth, const Scalar* a, std::int64_t lda, const Scalar* b,
                      std::int64_t ldb, Scalar* c, std::int64_t ldc, bool lower_only = false, bool fresh = false) {
  using T = Tile<Scalar>;
  if (rows <= 0 || columns <= 0 || depth <= 0) return;
  static thread_local std::vector<double> a_copy, b_copy;
  const std::size_t b_size = static_cast<std::size_t>(columns + T::kColumns) * std::min(depth, kDepth) * T::kReals;
  const std::size_t a_size = static_cast<std::size_t>(kRowsCopied + T::kRows) * kDepth * T::kReals;
  if (a_copy.size() < a_size) a_copy.resize(a_size);
  if (b_copy.size() < b_size) b_copy.resize(b_size);

  constexpr Index row_step = kRowsCopied / T::kRows * T::kRows;
  for (Index p = 0; p < depth; p += kDepth) {
    const Index k = std::min(kDepth, depth - p);
    for (Index j = 0; j < columns; j += T::kColumns) {
      T::copy_columns(b + j + p * ldb, ldb, static_cast<int>(std::min<Index>(T::kColumns, columns - j)), k,
                      b_copy.data() + static_cast<std::size_t>(j) * k * T::kReals);
    }
    for (Index i0 = 0; i0 < rows; i0 += row_step) {
      const Index i1 = std::min(rows, i0 + row_step);
      for (Index i = i0; i < i1; i += T::kRows) {
        T::copy_rows(a + i + p * lda, lda, static_cast<int>(std::min<Index>(T::kRows, i1 - i)), k,
                     a_copy.data() + static_cast<std::size_t>(i - i0) * k * T::kReals);
      }
      for (Index j = 0; j < columns; j += T::kColumns) {
        const int width = static_cast<int>(std::min<Index>(T::kColumns, columns - j));
        const double* strip = b_copy.data() + static_cast<std::size_t>(j) * k * T::kReals;
        Index first = i0;
        if (lower_only && j > i0) first = i0 + (j - i0) / T::kRows * T::kRows;  // the tile holding the diagonal
        for (Index i = first; i < i1; i += T::kRows) {
          T::update(k, a_copy.data() + static_cast<std::size_t>(i - i0) * k * T::kReals, strip,
                    c + i + static_cast<std::int64_t>(j) * ldc, ldc,
                    static_cast<int>(std::min<Index>(T::kRows, i1 - i)), width, fresh && p == 0);
        }
      }
    }
  }
}

inline double conjugate(double v) { return v; }
inline Complex conjugate(Complex v) { return std::conj(v); }
inline double real_part(double v) { return v; }
inline double real_part(Complex v) { return v.real(); }
inline double square(double v) { return v * v; }
inline double square(Complex v) { return v.real() * v.real() + v.imag() * v.imag(); }
// std::complex's own product also handles infinities, through a function call. Pivots are checked instead.
inline double times(double a, double b) { return a * b; }
inline Complex times(Complex a, Complex b) {
  return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
}

// y(0:n) -= x(0:n) · f
inline void subtract_scaled(Index n, const double* x, double f, double* y) {
#pragma omp simd
  for (Index i = 0; i < n; ++i) y[i] -= x[i] * f;
}
inline void subtract_scaled(Index n, const Complex* x, Complex f, Complex* y) {
  const double* from = reinterpret_cast<const double*>(x);
  double* to = reinterpret_cast<double*>(y);
  const double re = f.real(), im = f.imag();
#pragma omp simd
  for (Index i = 0; i < n; ++i) {
    to[2 * i] -= from[2 * i] * re - from[2 * i + 1] * im;
    to[2 * i + 1] -= from[2 * i] * im + from[2 * i + 1] * re;
  }
}

// Σ conj(x(i)) · y(i)
inline double dot(Index n, const double* x, const double* y) {
  double sum = 0.0;
#pragma omp simd reduction(+ : sum)
  for (Index i = 0; i < n; ++i) sum += x[i] * y[i];
  return sum;
}
inline Complex dot(Index n, const Complex* x, const Complex* y) {
  const double* a = reinterpret_cast<const double*>(x);
  const double* b = reinterpret_cast<const double*>(y);
  double re = 0.0, im = 0.0;
#pragma omp simd reduction(+ : re, im)
  for (Index i = 0; i < n; ++i) {
    re += a[2 * i] * b[2 * i] + a[2 * i + 1] * b[2 * i + 1];
    im += a[2 * i] * b[2 * i + 1] - a[2 * i + 1] * b[2 * i];
  }
  return {re, im};
}

// The products of a triangular solve: y -= A·x and x -= Aᴴ·y, for A of `rows` x `columns`. Reading the factor from
// memory is most of the time of a solve, so each pass over y uses kAtOnce columns.
constexpr int kAtOnce = 4;

inline void subtract_columns(Index rows, const double* a, std::int64_t lda, const double* x, double* y) {
  const double *a0 = a, *a1 = a + lda, *a2 = a + 2 * lda, *a3 = a + 3 * lda;
  const double x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
#pragma omp simd
  for (Index i = 0; i < rows; ++i) y[i] -= a0[i] * x0 + a1[i] * x1 + a2[i] * x2 + a3[i] * x3;
}
inline void subtract_columns(Index rows, const Complex* a, std::int64_t lda, const Complex* x, Complex* y) {
  for (int j = 0; j < kAtOnce; ++j) subtract_scaled(rows, a + j * lda, x[j], y);
}
inline void subtract_dots(Index rows, const double* a, std::int64_t lda, const double* y, double* x) {
  const double *a0 = a, *a1 = a + lda, *a2 = a + 2 * lda, *a3 = a + 3 * lda;
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
  for (Index i = 0; i < rows; ++i) {
    s0 += a0[i] * y[i];
    s1 += a1[i] * y[i];
    s2 += a2[i] * y[i];
    s3 += a3[i] * y[i];
  }
  x[0] -= s0;
  x[1] -= s1;
  x[2] -= s2;
  x[3] -= s3;
}
inline void subtract_dots(Index rows, const Complex* a, std::int64_t lda, const Complex* y, Complex* x) {
  for (int j = 0; j < kAtOnce; ++j) x[j] -= dot(rows, a + j * lda, y);
}

// For the trapezoid L of `columns` columns, lower triangular on top: x(0:columns) := L11⁻¹·x(0:columns), and the
// rest of x minus L21 times that.
template <class Scalar>
void solve_forward(Index rows, Index columns, const Scalar* l, std::int64_t ldl, Scalar* x) {
  for (Index j = 0; j < columns; j += kAtOnce) {
    const Index end = std::min<Index>(j + kAtOnce, columns);
    for (Index p = j; p < end; ++p) {
      x[p] *= 1.0 / real_part(l[p + p * ldl]);
      for (Index i = p + 1; i < end; ++i) x[i] -= times(l[i + p * ldl], x[p]);
    }
    if (end - j == kAtOnce) {
      subtract_columns(rows - end, l + end + j * ldl, ldl, x + j, x + end);
    } else {
      for (Index p = j; p < end; ++p) subtract_scaled(rows - end, l + end + p * ldl, x[p], x + end);
    }
  }
}
// The other way: x(0:columns) := L11⁻ᴴ·(x(0:columns) - L21ᴴ·x(columns:rows)).
template <class Scalar>
void solve_backward(Index rows, Index columns, const Scalar* l, std::int64_t ldl, Scalar* x) {
  for (Index j = (columns - 1) / kAtOnce * kAtOnce; j >= 0; j -= kAtOnce) {
    const Index end = std::min<Index>(j + kAtOnce, columns);
    if (end - j == kAtOnce) {
      subtract_dots(rows - end, l + end + j * ldl, ldl, x + end, x + j);
    } else {
      for (Index p = j; p < end; ++p) x[p] -= dot(rows - end, l + end + p * ldl, x + end);
    }
    for (Index p = end - 1; p >= j; --p) {
      for (Index i = p + 1; i < end; ++i) x[p] -= times(conjugate(l[i + p * ldl]), x[i]);
      x[p] *= 1.0 / real_part(l[p + p * ldl]);
    }
  }
}

constexpr Index kSmallest = 8;  // blocks of at most this many columns are handled column by column

// About half of n > kSmallest columns, in whole tiles of the product that follows.
template <class Scalar>
Index first_half(Index n) {
  constexpr Index tile = Tile<Scalar>::kColumns;
  static_assert(tile <= kSmallest);
  return (n / 2 + tile / 2) / tile * tile;
}

// B := B · L⁻ᴴ for at most kSmallest columns, with the inverses of the diagonal of L. Every few rows are independent of
// the others and go through all the columns at once, so that the values stay in registers. Several vectors of rows
// together, because each step has to wait for the one before.
template <int kVectors>
void solve_vectors(Index n, const double* l, std::int64_t ldl, const double* inverse, double* b, std::int64_t ldb) {
  Vector x[kSmallest][kVectors];
  for (Index j = 0; j < n; ++j) {
    Vector sum[kVectors];
#pragma GCC unroll 8
    for (int v = 0; v < kVectors; ++v) sum[v] = load(b + v * kLanes + j * ldb);
    for (Index p = 0; p < j; ++p) {
#pragma GCC unroll 8
      for (int v = 0; v < kVectors; ++v) sum[v] -= x[p][v] * l[j + p * ldl];
    }
#pragma GCC unroll 8
    for (int v = 0; v < kVectors; ++v) {
      x[j][v] = sum[v] * inverse[j];
      store(b + v * kLanes + j * ldb, x[j][v]);
    }
  }
}
inline void solve_few_columns(Index rows, Index n, const double* l, std::int64_t ldl, const double* inverse, double* b,
                              std::int64_t ldb) {
  constexpr int kTogether = 4;
  Index i = 0;
  for (; i + kTogether * kLanes <= rows; i += kTogether * kLanes) {
    solve_vectors<kTogether>(n, l, ldl, inverse, b + i, ldb);
  }
  for (; i + 2 * kLanes <= rows; i += 2 * kLanes) solve_vectors<2>(n, l, ldl, inverse, b + i, ldb);
  for (; i + kLanes <= rows; i += kLanes) solve_vectors<1>(n, l, ldl, inverse, b + i, ldb);
  for (; i < rows; ++i) {
    for (Index j = 0; j < n; ++j) {
      double sum = b[i + j * ldb];
      for (Index p = 0; p < j; ++p) sum -= b[i + p * ldb] * l[j + p * ldl];
      b[i + j * ldb] = sum * inverse[j];
    }
  }
}
inline void solve_few_columns(Index rows, Index n, const Complex* l, std::int64_t ldl, const double* inverse, Complex* b,
                              std::int64_t ldb) {
  for (Index i = 0; i < rows; i += kLanes) {
    const int count = static_cast<int>(std::min<Index>(kLanes, rows - i));
    Vector re[kSmallest], im[kSmallest];
    for (Index j = 0; j < n; ++j) {
      double* const at = reinterpret_cast<double*>(b + i + j * ldb);
      double part_re[kLanes] = {}, part_im[kLanes] = {};
      for (int k = 0; k < count; ++k) {
        part_re[k] = at[2 * k];
        part_im[k] = at[2 * k + 1];
      }
      Vector sum_re = load(part_re), sum_im = load(part_im);
      for (Index p = 0; p < j; ++p) {  // x(p) · conj(l)
        const double l_re = l[j + p * ldl].real(), l_im = l[j + p * ldl].imag();
        sum_re -= re[p] * l_re;
        sum_im -= im[p] * l_re;
        sum_re -= im[p] * l_im;
        sum_im += re[p] * l_im;
      }
      re[j] = sum_re * inverse[j];
      im[j] = sum_im * inverse[j];
      store(part_re, re[j]);
      store(part_im, im[j]);
      for (int k = 0; k < count; ++k) {
        at[2 * k] = part_re[k];
        at[2 * k + 1] = part_im[k];
      }
    }
  }
}

// B := B · L⁻ᴴ, with B of size rows x n and L lower triangular.
template <class Scalar>
void solve_from_right(Index rows, Index n, const Scalar* l, std::int64_t ldl, Scalar* b, std::int64_t ldb) {
  if (rows <= 0) return;
  if (n > kSmallest) {
    const Index half = first_half<Scalar>(n);
    solve_from_right(rows, half, l, ldl, b, ldb);
    subtract_product(rows, n - half, half, b, ldb, l + half, ldl, b + half * ldb, ldb);
    solve_from_right(rows, n - half, l + half + half * ldl, ldl, b + half * ldb, ldb);
    return;
  }
  double inverse[kSmallest];
  for (Index j = 0; j < n; ++j) inverse[j] = 1.0 / real_part(l[j + j * ldl]);
  solve_few_columns(rows, n, l, ldl, inverse, b, ldb);
}

// Replaces the lower triangle of A by L with A = L·Lᴴ. Returns -1, or the first column whose pivot is not
// positive, where it stops.
template <class Scalar>
Index factor_block(Index n, Scalar* a, std::int64_t lda) {
  if (n > kSmallest) {
    const Index half = first_half<Scalar>(n);
    Index failed = factor_block(half, a, lda);
    if (failed >= 0) return failed;
    Scalar* below = a + half;
    Scalar* rest = a + half + half * lda;
    solve_from_right(n - half, half, a, lda, below, lda);
    subtract_product(n - half, n - half, half, below, lda, below, lda, rest, lda, true);
    failed = factor_block(n - half, rest, lda);
    return failed < 0 ? -1 : failed + half;
  }
  for (Index j = 0; j < n; ++j) {
    double pivot = real_part(a[j + j * lda]);
    for (Index p = 0; p < j; ++p) pivot -= square(a[j + p * lda]);
    if (!(pivot > 0.0) || !std::isfinite(pivot)) return j;
    pivot = std::sqrt(pivot);
    a[j + j * lda] = pivot;
    Scalar* column = a + j * lda;
    for (Index p = 0; p < j; ++p) {
      subtract_scaled(n - j - 1, a + j + 1 + p * lda, conjugate(a[j + p * lda]), column + j + 1);
    }
    for (Index i = j + 1; i < n; ++i) column[i] *= 1.0 / pivot;
  }
  return -1;
}

}  // namespace ssolve::cholesky
