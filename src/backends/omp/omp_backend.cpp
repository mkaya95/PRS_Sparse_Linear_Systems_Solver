// The OpenMP CSR backend: the sequential backend's masked rows (seq_backend.cpp), over the chunks of
// omp_vectors.hpp. Chunks hold nearly equal non-zeros plus rows and start on a multiple of 8 rows, one
// cache line of y, so two threads never write the same line.
//
// With more than one thread, y is written with streaming stores, 4 rows at a time. A normal store first
// reads the line it writes into (write-allocate), and y is written without being read, so that read is one
// pass over a vector wasted: 9.8 MB of the 221 MB a Jacobi iteration moves on thermal2. With two or more
// threads memory is the limit, and streaming stores made an iteration 2 to 4% faster (cg_jacobi on 3 and
// 11 threads, cg_ic0_rcm, cg_ic0_rcm_bj). On one thread, which does not saturate memory, they made it 3 to
// 4% slower, so one thread keeps normal stores. Stores do not change any value, so results stay bitwise
// the same either way (apps/roofline.cpp measures the rates).
//
// When every column is within 2^15 - 1 of its row, the columns are stored as 16-bit offsets from the row
// (masked_row_offsets, DA-CSR): 2 bytes per entry instead of 4. RCM ordering gives that on all six matrices
// of the accuracy suite, and natural order on ecology2, apache2 and tmt_sym. It made an iteration of
// cg_ic0_rcm 3% faster on 3 threads, and of cg_ic0_rcm_bj 2% on 2 threads and 4% on 11, with the same
// results bit for bit, since the sums run in the same order.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "omp_vectors.hpp"
#include "ssolve/kernels_common.hpp"
#include "ssolve/masked_row.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/threads.hpp"

#if defined(__AVX__)
#include <immintrin.h>
#define SSOLVE_STREAM_STORES 1
#endif

namespace ssolve {

namespace {

constexpr std::int64_t kRowAlign = 8;

template <class Ptr>
std::vector<std::int64_t> row_chunks(const CsrMatrixT<Ptr>& a, std::int64_t chunk_cost) {
  const Ptr* const row_ptr = a.row_ptr.data();
  return balanced_boundaries(
      a.n_rows, [row_ptr](std::int64_t u) { return static_cast<std::int64_t>(row_ptr[u]) + u; }, chunk_cost,
      kRowAlign);
}

// Whether every column is within 2^15 - 1 of its row, so it fits a 16-bit offset.
bool offsets_fit(const CsrMatrix& a) {
  for (Index i = 0; i < a.n_rows; ++i) {
    for (std::int64_t k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      const std::int64_t offset = static_cast<std::int64_t>(a.col[k]) - i;
      if (offset < -32767 || offset > 32767) return false;
    }
  }
  return true;
}

// Short: columns stored as 16-bit offsets from the row (masked_row_offsets), and the 32-bit columns freed.
template <class Ptr, bool UnitDiagonal, bool Short>
class OmpCsrBackend final : public OmpVectorBackend {
 public:
  OmpCsrBackend(CsrMatrixT<Ptr> a, std::int64_t chunk_cost)
      : OmpVectorBackend(row_chunks(a, chunk_cost)), a_(std::move(a)),
        width_(masked_width(a_.row_ptr.data(), a_.n_rows)) {
    if (Short) {
      // 16 entries of slack: masked_row_offsets reads W offsets from each row's start, whatever its length.
      offset_ = AlignedArray<std::int16_t>(a_.col.size() + 16);
      offset_.fill(0);
      for (Index i = 0; i < a_.n_rows; ++i) {
        for (std::int64_t k = a_.row_ptr[i]; k < a_.row_ptr[i + 1]; ++k) {
          offset_[static_cast<std::size_t>(k)] = static_cast<std::int16_t>(a_.col[k] - i);
        }
      }
      a_.col = AlignedArray<Index>();
    }
  }

  Index n() const override { return a_.n_rows; }

  void spmv(const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT y) const override {
    with_width_and_stores(y, [&](auto w, auto stream) {
      for_chunks([&](std::size_t, std::size_t begin, std::size_t end) {
        rows<decltype(w)::value, false, decltype(stream)::value>(begin, end, x, y);
      });
    });
  }

  double spmv_dot(const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT y) const override {
    double dot = 0.0;
    with_width_and_stores(y, [&](auto w, auto stream) {
      dot = sum_chunks([&](std::size_t begin, std::size_t end) {
        return rows<decltype(w)::value, true, decltype(stream)::value>(begin, end, x, y);
      });
    });
    return dot;
  }

 private:
  template <class Body>
  void with_width(Body&& body) const {
    if (width_ == 4) {
      body(std::integral_constant<int, 4>{});
    } else if (width_ == 8) {
      body(std::integral_constant<int, 8>{});
    } else {
      body(std::integral_constant<int, 16>{});
    }
  }

  // body(width, stream) with the masked width and the store kind as compile-time constants. Streaming
  // stores need y aligned to 32 bytes: the solver's vectors are (AlignedArray), a caller's may not be.
  template <class Body>
  void with_width_and_stores(const double* y, Body&& body) const {
#ifdef SSOLVE_STREAM_STORES
    const bool stream = max_threads() > 1 && reinterpret_cast<std::uintptr_t>(y) % 32 == 0;
#else
    (void)y;
    const bool stream = false;
#endif
    with_width([&](auto w) {
      if (stream) {
        body(w, std::true_type{});
      } else {
        body(w, std::false_type{});
      }
    });
  }

  // Row i of y = A x, and x_i times it into dot when Dot.
  template <int W, bool Dot>
  inline double row(std::size_t i, const double* SSOLVE_RESTRICT x, double& dot) const {
    const std::int64_t start = a_.row_ptr[i];
    const std::int64_t length = a_.row_ptr[i + 1] - start;
    double value = Short ? masked_row_offsets<W>(offset_.data() + start, a_.val.data() + start, x, length,
                                                 static_cast<Index>(i))
                         : masked_row<W>(a_.col.data() + start, a_.val.data() + start, x, length);
    if (UnitDiagonal) value += x[i];
    if (Dot) dot += x[i] * value;
    return value;
  }

  // y = A x for rows begin .. end - 1, and their part of x·y when Dot. With Stream, y is 32-byte aligned and
  // begin is a multiple of 8, so each group of 4 rows is one aligned 32-byte streaming store.
  template <int W, bool Dot, bool Stream>
  double rows(std::size_t begin, std::size_t end, const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT y) const {
    double dot = 0.0;
    std::size_t i = begin;
#ifdef SSOLVE_STREAM_STORES
    if (Stream) {
      for (; i + 4 <= end; i += 4) {
        const double v0 = row<W, Dot>(i, x, dot);
        const double v1 = row<W, Dot>(i + 1, x, dot);
        const double v2 = row<W, Dot>(i + 2, x, dot);
        const double v3 = row<W, Dot>(i + 3, x, dot);
        _mm256_stream_pd(y + i, _mm256_setr_pd(v0, v1, v2, v3));
      }
      _mm_sfence();  // the streamed lines reach memory before the next kernel reads y
    }
#endif
    for (; i < end; ++i) y[i] = row<W, Dot>(i, x, dot);
    return dot;
  }

  CsrMatrixT<Ptr> a_;
  int width_;
  AlignedArray<std::int16_t> offset_;  // Short only
};

template <bool UnitDiagonal, bool Short>
std::unique_ptr<Backend> make_with(CsrMatrix a, std::int64_t chunk_cost) {
  if (fits_row_ptr32(a)) {
    return std::make_unique<OmpCsrBackend<std::int32_t, UnitDiagonal, Short>>(narrow_row_ptr(std::move(a)),
                                                                              chunk_cost);
  }
  return std::make_unique<OmpCsrBackend<std::int64_t, UnitDiagonal, Short>>(std::move(a), chunk_cost);
}

template <bool UnitDiagonal>
std::unique_ptr<Backend> make(CsrMatrix a, std::int64_t chunk_cost) {
  if (a.n_rows != a.n_cols) throw std::runtime_error("the solver backend needs a square matrix");
  if (chunk_cost < 1) throw std::runtime_error("the OpenMP chunk cost must be at least 1");
  if (offsets_fit(a)) {
    return make_with<UnitDiagonal, true>(std::move(a), chunk_cost);
  }
  return make_with<UnitDiagonal, false>(std::move(a), chunk_cost);
}

}  // namespace

std::vector<std::int64_t> omp_row_chunks(const CsrMatrix& a, std::int64_t chunk_cost) {
  return row_chunks(a, chunk_cost);
}

std::unique_ptr<Backend> make_omp_backend(CsrMatrix a, std::int64_t chunk_cost) {
  return make<false>(std::move(a), chunk_cost);
}

std::unique_ptr<Backend> make_omp_backend_unit_diagonal(CsrMatrix off_diagonal, std::int64_t chunk_cost) {
  require_no_diagonal(off_diagonal);
  return make<true>(std::move(off_diagonal), chunk_cost);
}

}  // namespace ssolve
