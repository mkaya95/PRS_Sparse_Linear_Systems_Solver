// The OpenMP vector kernels shared by the OpenMP storage formats, and the partition they run over
// (ssolve/omp_backend.hpp). A format's backend derives from this class and adds n(), spmv and spmv_dot,
// written with for_chunks and sum_chunks.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ssolve/aligned_array.hpp"
#include "ssolve/backend.hpp"
#include "ssolve/kernels_common.hpp"

namespace ssolve {

// Boundaries 0 = b₀ < b₁ < ... < b_K = units cutting units 0 .. units - 1 into K pieces of nearly equal
// cost, where prefix(u) is the cost of units below u (prefix(0) = 0, non-decreasing). K is
// ceil(total / target), at least 1 and at most one piece per `align` units, and every inner boundary is
// a multiple of align. {0} for no units.
template <class Prefix>
std::vector<std::int64_t> balanced_boundaries(std::int64_t units, Prefix prefix, std::int64_t target,
                                              std::int64_t align) {
  if (target < 1) throw std::runtime_error("the OpenMP chunk cost must be at least 1");
  std::vector<std::int64_t> bounds{0};
  if (units <= 0) return bounds;
  const std::int64_t total = static_cast<std::int64_t>(prefix(units));
  std::int64_t pieces = std::max<std::int64_t>(1, (total + target - 1) / target);
  pieces = std::min(pieces, (units + align - 1) / align);
  for (std::int64_t k = 1; k < pieces; ++k) {
    // The smallest u with prefix(u) >= total · k / pieces, rounded to the nearest multiple of align.
    const double want = static_cast<double>(total) * static_cast<double>(k) / static_cast<double>(pieces);
    std::int64_t lo = 0, hi = units;
    while (lo < hi) {
      const std::int64_t mid = lo + (hi - lo) / 2;
      if (static_cast<double>(prefix(mid)) < want) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const std::int64_t u = (lo + align / 2) / align * align;
    if (u > bounds.back() && u < units) bounds.push_back(u);
  }
  bounds.push_back(units);
  return bounds;
}

class OmpVectorBackend : public Backend {
 public:
  // rows: chunk boundaries as balanced_boundaries returns them, in rows.
  explicit OmpVectorBackend(const std::vector<std::int64_t>& rows)
      : chunks_(rows.size() - 1), rows_(rows.size()), partial_(rows.size() - 1) {
    for (std::size_t c = 0; c < rows.size(); ++c) rows_[c] = static_cast<std::size_t>(rows[c]);
    parallel_ = chunks_ > 1;
  }

  void set_zero(double* SSOLVE_RESTRICT x) const override {
    for_chunks([&](std::size_t, std::size_t begin, std::size_t end) {
#pragma omp simd
      for (std::size_t i = begin; i < end; ++i) x[i] = 0.0;
    });
  }

  void copy(const double* SSOLVE_RESTRICT source, double* SSOLVE_RESTRICT destination) const override {
    for_chunks([&](std::size_t, std::size_t begin, std::size_t end) {
#pragma omp simd
      for (std::size_t i = begin; i < end; ++i) destination[i] = source[i];
    });
  }

  double dot(const double* SSOLVE_RESTRICT x, const double* SSOLVE_RESTRICT y) const override {
    return sum_chunks([&](std::size_t begin, std::size_t end) {
      double sum = 0.0;
#pragma omp simd reduction(+ : sum)
      for (std::size_t i = begin; i < end; ++i) sum += x[i] * y[i];
      return sum;
    });
  }

  void xpby(const double* SSOLVE_RESTRICT x, double beta, double* SSOLVE_RESTRICT y) const override {
    for_chunks([&](std::size_t, std::size_t begin, std::size_t end) {
#pragma omp simd
      for (std::size_t i = begin; i < end; ++i) y[i] = x[i] + beta * y[i];
    });
  }

  double cg_update(double a, const double* SSOLVE_RESTRICT p, const double* SSOLVE_RESTRICT q, double* SSOLVE_RESTRICT x,
                   double* SSOLVE_RESTRICT r) const override {
    return sum_chunks([&](std::size_t begin, std::size_t end) {
      double rr = 0.0;
#pragma omp simd reduction(+ : rr)
      for (std::size_t i = begin; i < end; ++i) {
        x[i] += a * p[i];
        r[i] -= a * q[i];
        rr += r[i] * r[i];
      }
      return rr;
    });
  }

  RrRz jacobi_update(double a, const double* SSOLVE_RESTRICT p, const double* SSOLVE_RESTRICT q,
                     double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT r,
                     const double* SSOLVE_RESTRICT inv_diag) const override {
    return sum_chunk_pairs([&](std::size_t begin, std::size_t end) {
      double rr = 0.0, rz = 0.0;
#pragma omp simd reduction(+ : rr, rz)
      for (std::size_t i = begin; i < end; ++i) {
        x[i] += a * p[i];
        r[i] -= a * q[i];
        const double r_squared = r[i] * r[i];
        rr += r_squared;
        rz += r_squared * inv_diag[i];
      }
      return RrRz{rr, rz};
    });
  }

  void jacobi_direction(const double* SSOLVE_RESTRICT inv_diag, const double* SSOLVE_RESTRICT r, double beta,
                        double* SSOLVE_RESTRICT p) const override {
    for_chunks([&](std::size_t, std::size_t begin, std::size_t end) {
#pragma omp simd
      for (std::size_t i = begin; i < end; ++i) p[i] = inv_diag[i] * r[i] + beta * p[i];
    });
  }

  double weighted_dot(const double* SSOLVE_RESTRICT d, const double* SSOLVE_RESTRICT v) const override {
    return sum_chunks([&](std::size_t begin, std::size_t end) {
      double sum = 0.0;
#pragma omp simd reduction(+ : sum)
      for (std::size_t i = begin; i < end; ++i) sum += d[i] * v[i] * v[i];
      return sum;
    });
  }

  void multiply(const double* SSOLVE_RESTRICT d, const double* SSOLVE_RESTRICT x,
                double* SSOLVE_RESTRICT y) const override {
    for_chunks([&](std::size_t, std::size_t begin, std::size_t end) {
#pragma omp simd
      for (std::size_t i = begin; i < end; ++i) y[i] = d[i] * x[i];
    });
  }

 protected:
  // body(c, begin, end) for every chunk c, rows begin .. end - 1, chunks spread over the threads.
  template <class Body>
  void for_chunks(Body&& body) const {
    const std::size_t chunks = chunks_;
    const std::size_t* const rows = rows_.data();
    const bool parallel = parallel_;
    (void)parallel;
#ifdef _OPENMP
#pragma omp parallel for schedule(runtime) if (parallel)
#endif
    for (std::size_t c = 0; c < chunks; ++c) body(c, rows[c], rows[c + 1]);
  }

  // Σ body(begin, end) over the chunks, added in chunk order whatever thread computed each one.
  template <class Body>
  double sum_chunks(Body&& body) const {
    Partial* const partial = partial_.data();
    for_chunks([&](std::size_t c, std::size_t begin, std::size_t end) { partial[c].first = body(begin, end); });
    double sum = 0.0;
    for (std::size_t c = 0; c < chunks_; ++c) sum += partial[c].first;
    return sum;
  }

  // The same for a pair of sums.
  template <class Body>
  RrRz sum_chunk_pairs(Body&& body) const {
    Partial* const partial = partial_.data();
    for_chunks([&](std::size_t c, std::size_t begin, std::size_t end) {
      const RrRz sums = body(begin, end);
      partial[c].first = sums.rr;
      partial[c].second = sums.rz;
    });
    RrRz total{0.0, 0.0};
    for (std::size_t c = 0; c < chunks_; ++c) {
      total.rr += partial[c].first;
      total.rz += partial[c].second;
    }
    return total;
  }

  std::size_t chunks_;

 private:
  // One cache line per chunk, so threads writing neighbouring partials do not share a line.
  struct alignas(64) Partial {
    double first;
    double second;
  };

  AlignedArray<std::size_t> rows_;
  mutable AlignedArray<Partial> partial_;  // a backend runs one solve at a time
  bool parallel_ = false;
};

}  // namespace ssolve
