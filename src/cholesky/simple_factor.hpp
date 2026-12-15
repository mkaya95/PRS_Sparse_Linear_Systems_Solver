// The Simple factorization: L row by row ("up-looking"), one sparse triangular solve per row.
//
// With L(k, :) = yᴴ the k-th row satisfies L(0:k, 0:k)·y = A(0:k, k). The entries of y are the nodes on the
// elimination tree paths from the entries of column k of A up to k (T. Davis, "Direct Methods for Sparse
// Linear Systems", SIAM, 2006, chapter 4, describes the method).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "dense_kernels.hpp"
#include "ssolve/aligned_array.hpp"
#include "symbolic.hpp"

namespace ssolve::cholesky {

template <class Scalar>
class SimpleFactor {
 public:
  void analyze(PermutedTriangle upper, std::vector<Index> parent, const std::vector<Index>& count) {
    upper_ = std::move(upper);
    parent_ = std::move(parent);
    ptr_.assign(count.size() + 1, 0);
    for (std::size_t j = 0; j < count.size(); ++j) ptr_[j + 1] = ptr_[j] + count[j];
    row_ = {};
    val_ = {};
  }

  std::int64_t bytes() const {
    return ptr_.back() * static_cast<std::int64_t>(sizeof(Index) + sizeof(Scalar));
  }

  // Returns -1 or the first column without a positive pivot.
  Index factorize(const Scalar* values) {
    const Index n = static_cast<Index>(parent_.size());
    if (val_.size() != static_cast<std::size_t>(ptr_.back())) {
      row_ = AlignedArray<Index>(static_cast<std::size_t>(ptr_.back()));
      val_ = AlignedArray<Scalar>(static_cast<std::size_t>(ptr_.back()));
    }
    std::vector<std::int64_t> end(ptr_.begin(), ptr_.end() - 1);  // past the last entry so far of each column
    std::vector<Scalar> y(static_cast<std::size_t>(n), Scalar(0));
    std::vector<Index> visited(static_cast<std::size_t>(n), -1), order(static_cast<std::size_t>(n)), path(order);
    for (Index k = 0; k < n; ++k) {
      double pivot = 0.0;
      Index top = n;  // order[top:] lists the entries of y, every node before its ancestors
      visited[k] = k;
      for (std::int64_t p = upper_.ptr[k]; p < upper_.ptr[k + 1]; ++p) {
        const std::int64_t source = upper_.source[p];
        const Scalar value = source >= 0 ? values[source] : conjugate(values[-source - 1]);
        Index i = upper_.index[p];
        if (i == k) {
          pivot = real_part(value);
          continue;
        }
        y[i] = value;
        Index length = 0;
        for (; visited[i] != k; i = parent_[i]) {
          visited[i] = k;
          path[length++] = i;
        }
        while (length > 0) order[--top] = path[--length];
      }
      for (; top < n; ++top) {
        const Index i = order[top];
        const std::int64_t first = ptr_[i], last = end[i];
        const Scalar yi = y[i] * (1.0 / real_part(val_[first]));
        y[i] = Scalar(0);
        for (std::int64_t p = first + 1; p < last; ++p) y[row_[p]] -= times(val_[p], yi);
        pivot -= square(yi);
        row_[last] = k;
        val_[last] = conjugate(yi);
        end[i] = last + 1;
      }
      if (!(pivot > 0.0) || !std::isfinite(pivot)) return k;
      row_[end[k]] = k;
      val_[end[k]++] = std::sqrt(pivot);
    }
    return -1;
  }

  void solve(Scalar* x) const {
    const Index n = static_cast<Index>(parent_.size());
    for (Index j = 0; j < n; ++j) {
      const Scalar xj = x[j] * (1.0 / real_part(val_[ptr_[j]]));
      x[j] = xj;
      for (std::int64_t p = ptr_[j] + 1; p < ptr_[j + 1]; ++p) x[row_[p]] -= times(val_[p], xj);
    }
    for (Index j = n - 1; j >= 0; --j) {
      Scalar sum = x[j];
      for (std::int64_t p = ptr_[j] + 1; p < ptr_[j + 1]; ++p) sum -= times(conjugate(val_[p]), x[row_[p]]);
      x[j] = sum * (1.0 / real_part(val_[ptr_[j]]));
    }
  }

 private:
  PermutedTriangle upper_;
  std::vector<Index> parent_;
  std::vector<std::int64_t> ptr_;
  AlignedArray<Index> row_;
  AlignedArray<Scalar> val_;  // the diagonal entry of each column first
};

}  // namespace ssolve::cholesky
