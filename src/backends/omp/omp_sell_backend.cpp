// The OpenMP SELL-C-σ backend: the sequential chunk loop (sell_backend.cpp), over pieces made of whole
// σ-windows. sell_from_csr sorts rows only inside a window, so window w holds exactly the original rows
// wσ .. (w + 1)σ - 1, and a piece of windows writes one contiguous range of y that no other thread writes.
// With σ = 1 nothing is sorted, and pieces are made of whole chunks of C rows.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

#include "omp_vectors.hpp"
#include "ssolve/kernels_common.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/sell.hpp"

namespace ssolve {

namespace {

// Piece boundaries in rows, from boundaries in SELL chunks.
std::vector<std::int64_t> sell_row_chunks(const SellMatrix& s, std::int64_t chunk_cost) {
  const std::int64_t chunks = static_cast<std::int64_t>(s.chunk_width.size());
  const std::int64_t c_rows = s.chunk;
  const std::int64_t* const start = s.chunk_start.data();
  const std::int64_t align = s.sigma == 1 ? 1 : s.sigma / s.chunk;  // SELL chunks per σ-window
  std::vector<std::int64_t> bounds = balanced_boundaries(
      chunks, [start, c_rows](std::int64_t c) { return start[c] + c * c_rows; }, chunk_cost, align);
  for (std::int64_t& b : bounds) b = std::min<std::int64_t>(b * c_rows, s.n_rows);
  return bounds;
}

template <int C, bool UnitDiagonal>
class OmpSellBackend final : public OmpVectorBackend {
 public:
  OmpSellBackend(SellMatrix s, std::int64_t chunk_cost)
      : OmpVectorBackend(sell_row_chunks(s, chunk_cost)), s_(std::move(s)) {}

  Index n() const override { return s_.n_rows; }

  void spmv(const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT y) const override {
    for_chunks([&](std::size_t, std::size_t begin, std::size_t end) { piece<false>(begin, end, x, y); });
  }

  double spmv_dot(const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT y) const override {
    return sum_chunks([&](std::size_t begin, std::size_t end) { return piece<true>(begin, end, x, y); });
  }

 private:
  // The SELL chunks holding rows begin .. end - 1; their part of x·y when Dot.
  template <bool Dot>
  double piece(std::size_t begin, std::size_t end, const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT y) const {
    const std::size_t first = begin / C, last = (end + C - 1) / C;
    double dot = 0.0;
    for (std::size_t c = first; c < last; ++c) {
      double sum[C];
      chunk_times_vector(c, x, sum);
      const Index* const rows = s_.row_of.data() + c * C;
      for (int r = 0; r < C; ++r) {
        if (rows[r] >= 0) {
          const double xr = x[rows[r]];
          const double value = UnitDiagonal ? sum[r] + xr : sum[r];
          y[rows[r]] = value;
          if (Dot) dot += xr * value;
        }
      }
    }
    return dot;
  }

  inline void chunk_times_vector(std::size_t c, const double* SSOLVE_RESTRICT x, double* SSOLVE_RESTRICT sum) const {
    const double* SSOLVE_RESTRICT const val = s_.val.data() + s_.chunk_start[c];
    const Index* SSOLVE_RESTRICT const col = s_.col.data() + s_.chunk_start[c];
    const Index width = s_.chunk_width[c];
    for (int r = 0; r < C; ++r) sum[r] = 0.0;
    for (Index j = 0; j < width; ++j) {
#pragma omp simd
      for (int r = 0; r < C; ++r) sum[r] += val[j * C + r] * x[col[j * C + r]];
    }
  }

  SellMatrix s_;
};

template <bool UnitDiagonal>
std::unique_ptr<Backend> make(SellMatrix s, std::int64_t chunk_cost) {
  if (s.n_rows != s.n_cols) throw std::runtime_error("the solver backend needs a square matrix");
  if (chunk_cost < 1) throw std::runtime_error("the OpenMP chunk cost must be at least 1");
  switch (s.chunk) {
    case 4:
      return std::make_unique<OmpSellBackend<4, UnitDiagonal>>(std::move(s), chunk_cost);
    case 8:
      return std::make_unique<OmpSellBackend<8, UnitDiagonal>>(std::move(s), chunk_cost);
    case 16:
      return std::make_unique<OmpSellBackend<16, UnitDiagonal>>(std::move(s), chunk_cost);
    case 32:
      return std::make_unique<OmpSellBackend<32, UnitDiagonal>>(std::move(s), chunk_cost);
    default:
      throw std::runtime_error("SELL chunk must be 4, 8, 16 or 32");
  }
}

}  // namespace

std::unique_ptr<Backend> make_omp_sell_backend(const CsrMatrix& a, int chunk, Index sigma, std::int64_t chunk_cost) {
  if (a.n_rows != a.n_cols) throw std::runtime_error("the solver backend needs a square matrix");
  return make<false>(sell_from_csr(a, chunk, sigma), chunk_cost);
}

std::unique_ptr<Backend> make_omp_sell_backend(SellMatrix s, std::int64_t chunk_cost) {
  return make<false>(std::move(s), chunk_cost);
}

std::unique_ptr<Backend> make_omp_sell_backend_unit_diagonal(const CsrMatrix& off_diagonal, int chunk, Index sigma,
                                                             std::int64_t chunk_cost) {
  require_no_diagonal(off_diagonal);
  if (off_diagonal.n_rows != off_diagonal.n_cols) throw std::runtime_error("the solver backend needs a square matrix");
  return make<true>(sell_from_csr(off_diagonal, chunk, sigma), chunk_cost);
}

}  // namespace ssolve
