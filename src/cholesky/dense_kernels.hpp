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
  // C(0:rows, 0:columns) -= the product of a strip of A and a strip of B.
  static void update(Index depth, const double* a, const double* b, double* c, std::int64_t ldc, int rows,
                     int columns) {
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
        for (int v = 0; v < kVectors; ++v) store(c + v * kLanes, load(c + v * kLanes) - sum[j][v]);
      }
      return;
    }
    for (int j = 0; j < columns; ++j, c += ldc) {
      double part[kRows];
      for (int v = 0; v < kVectors; ++v) store(part + v * kLanes, sum[j][v]);
      for (int i = 0; i < rows; ++i) c[i] -= part[i];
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
                     int columns) {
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
        to[2 * i] -= part_re[i];
        to[2 * i + 1] -= part_im[i];
      }
    }
  }
};

constexpr Index kDepth = 256;  // columns of A and B copied at once: a strip of B stays in the L1 cache
constexpr Index kRowsCopied = 192;  // rows of A copied at once: they stay in the L2 cache

// C -= A·Bᴴ, with C of size rows x columns and A and B of `depth` columns. With lower_only, C is the part of a
// matrix whose diagonal starts at C(0, 0), and entries above the diagonal may be left unfinished.
template <class Scalar>
void subtract_product(Index rows, Index columns, Index depth, const Scalar* a, std::int64_t lda, const Scalar* b,
                      std::int64_t ldb, Scalar* c, std::int64_t ldc, bool lower_only = false) {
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
                    static_cast<int>(std::min<Index>(T::kRows, i1 - i)), width);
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

constexpr Index kSmallest = 8;  // blocks of at most this many columns are handled column by column

inline Index first_half(Index n) {
  const Index half = (n / 2 + kSmallest - 1) / kSmallest * kSmallest;
  return half < n ? half : n - kSmallest;
}

// B := B · L⁻ᴴ, with B of size rows x n and L lower triangular.
template <class Scalar>
void solve_from_right(Index rows, Index n, const Scalar* l, std::int64_t ldl, Scalar* b, std::int64_t ldb) {
  if (rows <= 0) return;
  if (n > kSmallest) {
    const Index half = first_half(n);
    solve_from_right(rows, half, l, ldl, b, ldb);
    subtract_product(rows, n - half, half, b, ldb, l + half, ldl, b + half * ldb, ldb);
    solve_from_right(rows, n - half, l + half + half * ldl, ldl, b + half * ldb, ldb);
    return;
  }
  for (Index j = 0; j < n; ++j) {
    Scalar* column = b + j * ldb;
    for (Index p = 0; p < j; ++p) subtract_scaled(rows, b + p * ldb, conjugate(l[j + p * ldl]), column);
    const double inverse = 1.0 / real_part(l[j + j * ldl]);
    for (Index i = 0; i < rows; ++i) column[i] *= inverse;
  }
}

// Replaces the lower triangle of A by L with A = L·Lᴴ. Returns -1, or the first column whose pivot is not
// positive, where it stops.
template <class Scalar>
Index factor_block(Index n, Scalar* a, std::int64_t lda) {
  if (n > kSmallest) {
    const Index half = first_half(n);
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
