// The OpenMP backends: the sequential kernels, run by all threads over a fixed partition of the rows.
//
// The rows are cut into chunks of nearly equal work, non-zeros plus rows, about chunk_cost each (thermal2:
// about 150 chunks). The partition depends only on the matrix and chunk_cost, never on the thread count,
// and each chunk's partial sum is kept apart and the partials are added in chunk order. So every
// reduction, and with it every iterate of CG, is bitwise the same for 1 or 12 threads. OpenMP's own
// reduction clause does not promise an order, and on thermal2 rounding alone already moved an iteration
// count by a third (docs/profiling-po-metodama.md, the cg_ic question).
//
// The threads take the chunks with schedule(runtime): dynamic by default (set_threads), which balances the
// fast and slow cores of a hybrid processor, and OMP_SCHEDULE=static to compare without a rebuild. A matrix
// with a single chunk (work below 2 · chunk_cost) runs on the calling thread, as Eigen skips threads below
// 20,000 non-zeros.
//
// The row kernels are the sequential backends' own: masked_row for CSR (masked_row.hpp) and the chunk loop
// of SELL-C-σ. A SELL partition holds whole σ-windows, whose rows are a contiguous range of original rows,
// so no two threads write the same part of any vector.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ssolve/backend.hpp"
#include "ssolve/matrix.hpp"
#include "ssolve/sell.hpp"

namespace ssolve {

constexpr std::int64_t kOmpChunkCost = 65536;  // non-zeros plus rows per chunk

// Each throws as its sequential counterpart in backend.hpp does, and if chunk_cost < 1.
std::unique_ptr<Backend> make_omp_backend(CsrMatrix a, std::int64_t chunk_cost = kOmpChunkCost);
std::unique_ptr<Backend> make_omp_backend_unit_diagonal(CsrMatrix off_diagonal,
                                                        std::int64_t chunk_cost = kOmpChunkCost);
std::unique_ptr<Backend> make_omp_sell_backend(const CsrMatrix& a, int chunk = kSellChunk, Index sigma = kSellSigma,
                                               std::int64_t chunk_cost = kOmpChunkCost);
std::unique_ptr<Backend> make_omp_sell_backend(SellMatrix s, std::int64_t chunk_cost = kOmpChunkCost);
std::unique_ptr<Backend> make_omp_sell_backend_unit_diagonal(const CsrMatrix& off_diagonal, int chunk = kSellChunk,
                                                             Index sigma = kSellSigma,
                                                             std::int64_t chunk_cost = kOmpChunkCost);

// The row boundaries the CSR backend of `a` uses: 0, ..., n, each but the last a multiple of 8.
// {0} for n = 0. For tests and for the partition report.
std::vector<std::int64_t> omp_row_chunks(const CsrMatrix& a, std::int64_t chunk_cost = kOmpChunkCost);

}  // namespace ssolve
