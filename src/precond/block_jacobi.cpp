#include "ssolve/block_jacobi.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include "ssolve/aligned_array.hpp"
#include "ssolve/ic0.hpp"
#include "ssolve/incomplete_cholesky.hpp"
#include "ssolve/kernels_common.hpp"
#include "ssolve/triangular.hpp"

namespace ssolve {

namespace {

constexpr Index kBlockAlign = 8;

TriangularFactor block_factor(Precond kind, const CsrMatrix& block) {
  switch (kind) {
    case Precond::SymGaussSeidel:
      return sgs_triangular_factor(block);
    case Precond::IncompleteCholesky:
      return ic_triangular_factor(incomplete_cholesky(block, 1e-3, EigenBugs::Copied));
    case Precond::IncompleteCholeskyFixed:
      return ic_triangular_factor(incomplete_cholesky(block, 1e-3, EigenBugs::Fixed));
    case Precond::IncompleteCholeskyZero:
      return ic0_triangular_factor(ic0(block));
    default:
      throw std::runtime_error(std::string("block Jacobi has no form for the preconditioner ") + to_string(kind));
  }
}

// Each block's z lives in its own w with n_b + 1 entries: the padded rows of the triangular kernel read
// slot n_b, which must be 0, and in a shared vector that slot would be the next block's first row.
class BlockTriangularPreconditioner final : public Preconditioner {
 public:
  BlockTriangularPreconditioner(Precond kind, const CsrMatrix& a, std::vector<Index> starts)
      : starts_(std::move(starts)), blocks_(starts_.size() - 1), factors_(blocks_), w_(blocks_),
        partial_(blocks_) {
    std::exception_ptr error;
    const int blocks = static_cast<int>(blocks_);
    (void)blocks;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (blocks > 1)
#endif
    for (std::size_t b = 0; b < blocks_; ++b) {
      try {
        factors_[b] = block_factor(kind, diagonal_block(a, starts_[b], starts_[b + 1]));
        w_[b] = AlignedArray<double>(static_cast<std::size_t>(starts_[b + 1] - starts_[b]) + 1);
        w_[b].fill(0.0);  // written first by the thread that builds the block
      } catch (...) {
#ifdef _OPENMP
#pragma omp critical(ssolve_block_jacobi_error)
#endif
        if (!error) error = std::current_exception();
      }
    }
    if (error) std::rethrow_exception(error);
  }

  double start(const Backend&, const double* r, double, double* p) override {
    for_blocks([&](std::size_t b, Index s, std::size_t n_b) {
      double* const w = w_[b].data();
      partial_[b].first = triangular_apply(factors_[b], r + s, w);
      double* const pb = p + s;
#pragma omp simd
      for (std::size_t i = 0; i < n_b; ++i) pb[i] = w[i];
    });
    double rz = 0.0;
    for (std::size_t b = 0; b < blocks_; ++b) rz += partial_[b].first;
    return rz;
  }

  RrRz update(const Backend&, double a, const double* p, const double* q, double* x, double* r) override {
    for_blocks([&](std::size_t b, Index s, std::size_t) {
      const RrRz sums = triangular_update_apply(factors_[b], a, p + s, q + s, x + s, r + s, w_[b].data());
      partial_[b].first = sums.rr;
      partial_[b].second = sums.rz;
    });
    RrRz total{0.0, 0.0};
    for (std::size_t b = 0; b < blocks_; ++b) {
      total.rr += partial_[b].first;
      total.rz += partial_[b].second;
    }
    return total;
  }

  void direction(const Backend&, const double*, double beta, double* p) override {
    for_blocks([&](std::size_t b, Index s, std::size_t n_b) {
      const double* SSOLVE_RESTRICT const w = w_[b].data();
      double* SSOLVE_RESTRICT const pb = p + s;
#pragma omp simd
      for (std::size_t i = 0; i < n_b; ++i) pb[i] = w[i] + beta * pb[i];
    });
  }

  double norm_squared(const Backend& backend, const double* v) override { return backend.dot(v, v); }

 private:
  template <class Body>
  void for_blocks(Body&& body) {
    const std::size_t blocks = blocks_;
    const Index* const starts = starts_.data();
    const bool parallel = blocks > 1;
    (void)parallel;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (parallel)
#endif
    for (std::size_t b = 0; b < blocks; ++b) {
      body(b, starts[b], static_cast<std::size_t>(starts[b + 1] - starts[b]));
    }
  }

  struct alignas(64) Partial {
    double first;
    double second;
  };

  std::vector<Index> starts_;
  std::size_t blocks_;
  std::vector<TriangularFactor> factors_;
  std::vector<AlignedArray<double>> w_;
  AlignedArray<Partial> partial_;
};

}  // namespace

std::vector<Index> block_starts(const CsrMatrix& a, int blocks) {
  if (blocks < 1) throw std::runtime_error("block Jacobi needs at least one block");
  const Index n = a.n_rows;
  std::vector<Index> starts{0};
  if (n == 0) return starts;
  const auto cost = [&](Index i) { return static_cast<double>(a.row_ptr[i]) + static_cast<double>(i); };
  const double total = cost(n);
  const Index align = n >= kBlockAlign * blocks ? kBlockAlign : 1;
  for (int k = 1; k < blocks; ++k) {
    const double want = total * k / blocks;
    Index lo = 0, hi = n;
    while (lo < hi) {
      const Index mid = lo + (hi - lo) / 2;
      if (cost(mid) < want) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const Index s = (lo + align / 2) / align * align;
    if (s > starts.back() && s < n) starts.push_back(s);
  }
  starts.push_back(n);
  return starts;
}

double dropped_share(const CsrMatrix& a, const std::vector<Index>& starts) {
  std::int64_t lower = 0, dropped = 0;
  std::size_t b = 0;
  for (Index i = 0; i < a.n_rows; ++i) {
    while (b + 1 < starts.size() && starts[b + 1] <= i) ++b;
    for (std::int64_t k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      if (a.col[k] >= i) continue;
      ++lower;
      dropped += a.col[k] < starts[b];
    }
  }
  return lower == 0 ? 0.0 : static_cast<double>(dropped) / static_cast<double>(lower);
}

CsrMatrix diagonal_block(const CsrMatrix& a, Index begin, Index end) {
  if (begin < 0 || end < begin || end > a.n_rows || a.n_rows != a.n_cols) {
    throw std::runtime_error("diagonal block out of range");
  }
  const Index n = end - begin;
  CsrMatrix block;
  block.n_rows = block.n_cols = n;
  block.row_ptr = AlignedArray<std::int64_t>(static_cast<std::size_t>(n) + 1);
  block.row_ptr[0] = 0;
  for (Index i = 0; i < n; ++i) {
    std::int64_t count = 0;
    for (std::int64_t k = a.row_ptr[begin + i]; k < a.row_ptr[begin + i + 1]; ++k) {
      count += a.col[k] >= begin && a.col[k] < end;
    }
    block.row_ptr[i + 1] = block.row_ptr[i] + count;
  }
  block.col = AlignedArray<Index>(static_cast<std::size_t>(block.nnz()));
  block.val = AlignedArray<double>(static_cast<std::size_t>(block.nnz()));
  for (Index i = 0; i < n; ++i) {
    std::int64_t at = block.row_ptr[i];
    for (std::int64_t k = a.row_ptr[begin + i]; k < a.row_ptr[begin + i + 1]; ++k) {
      if (a.col[k] < begin || a.col[k] >= end) continue;
      block.col[at] = a.col[k] - begin;
      block.val[at++] = a.val[k];
    }
  }
  return block;
}

std::unique_ptr<Preconditioner> make_block_jacobi_preconditioner(Precond kind, const CsrMatrix& a, int blocks) {
  if (a.n_rows != a.n_cols) throw std::runtime_error("block Jacobi needs a square matrix");
  if (kind != Precond::SymGaussSeidel && kind != Precond::IncompleteCholesky &&
      kind != Precond::IncompleteCholeskyFixed && kind != Precond::IncompleteCholeskyZero) {
    throw std::runtime_error(std::string("block Jacobi has no form for the preconditioner ") + to_string(kind));
  }
  return std::make_unique<BlockTriangularPreconditioner>(kind, a, block_starts(a, blocks));
}

}  // namespace ssolve
