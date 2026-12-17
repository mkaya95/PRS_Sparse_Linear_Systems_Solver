// The Simple factorization: L row by row ("up-looking"), one sparse triangular solve per row.
//
// With L(k, :) = yᴴ the k-th row satisfies L(0:k, 0:k)·y = A(0:k, k). The entries of y are the nodes on the
// elimination tree paths from the entries of column k of A up to k (T. Davis, "Direct Methods for Sparse
// Linear Systems", SIAM, 2006, chapter 4, describes the method).
//
// Row k only needs the rows of its own subtree of the elimination tree. So threads take disjoint subtrees, and the rows
// above all of them come last, one after the other. The result is the same for every number of threads.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include <omp.h>

#include "dense_kernels.hpp"
#include "ssolve/aligned_array.hpp"
#include "symbolic.hpp"

namespace ssolve::cholesky {

template <class Scalar>
class SimpleFactor {
 public:
  void analyze(PermutedTriangle upper, std::vector<Index> parent, const std::vector<Index>& count, int threads = 1) {
    upper_ = std::move(upper);
    parent_ = std::move(parent);
    ptr_.assign(count.size() + 1, 0);
    for (std::size_t j = 0; j < count.size(); ++j) ptr_[j + 1] = ptr_[j] + count[j];
    row_ = {};
    val_ = {};
    share(count, threads);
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
    end_.assign(ptr_.begin(), ptr_.end() - 1);
    for (Scratch& own : scratch_) own.visited.assign(static_cast<std::size_t>(n), -1);
    const int parts = static_cast<int>(subtrees_.size());
    Index failed = n;
    const int threads = static_cast<int>(scratch_.size());
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(min : failed) if (threads > 1)
    for (int p = 0; p < parts; ++p) {
      Scratch& own = scratch_[static_cast<std::size_t>(omp_get_thread_num())];
      for (Index k = subtrees_[p].first; k < subtrees_[p].second; ++k) {
        if (factorize_row(k, values, own)) continue;
        failed = std::min(failed, k);
        break;
      }
    }
    Index next = 0;
    for (int p = 0; p <= parts; ++p) {
      const Index last = std::min(failed, p < parts ? subtrees_[p].first : n);
      for (Index k = next; k < last; ++k) {
        if (!factorize_row(k, values, scratch_[0])) return k;
      }
      if (p < parts) next = subtrees_[p].second;
    }
    return failed < n ? failed : -1;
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
  struct Scratch {
    std::vector<Scalar> y;        // zero between two rows
    std::vector<Index> visited;   // the row that last reached this node
    std::vector<Index> order, path;
  };

  // Subtrees for the threads, each with at most a small part of the work, neighbouring ones together. Their rows are
  // contiguous because the rows are in a postorder.
  void share(const std::vector<Index>& count, int threads) {
    constexpr double kPartsPerThread = 2.0;
    constexpr double kWorthThreads = 1e6;  // multiply-adds, less than a millisecond
    const Index n = static_cast<Index>(count.size());
    std::vector<double> work(count.size());
    std::vector<Index> first(count.size());  // the first row of the subtree
    double total = 0.0;
    for (Index j = 0; j < n; ++j) {
      work[j] = static_cast<double>(count[j]) * (count[j] + 30.0);  // with a share for finding the entries
      total += work[j];
      first[j] = j;
    }
    subtrees_.clear();
    if (total >= kWorthThreads && threads > 1) {
      for (Index j = 0; j < n; ++j) {
        if (parent_[j] < 0) continue;
        work[parent_[j]] += work[j];
        first[parent_[j]] = std::min(first[parent_[j]], first[j]);
      }
      const double limit = total / (kPartsPerThread * threads);
      double last = 0.0;
      for (Index j = n - 1; j >= 0;) {
        if (work[j] > limit) {
          --j;
          continue;
        }
        if (!subtrees_.empty() && subtrees_.back().first == j + 1 && last + work[j] <= limit) {
          subtrees_.back().first = first[j];
          last += work[j];
        } else {
          subtrees_.emplace_back(first[j], j + 1);
          last = work[j];
        }
        j = first[j] - 1;
      }
      std::reverse(subtrees_.begin(), subtrees_.end());
    }
    scratch_.resize(subtrees_.size() > 1 ? static_cast<std::size_t>(threads) : 1);
    for (Scratch& own : scratch_) {
      own.y.assign(count.size(), Scalar(0));
      own.order.resize(count.size());
      own.path.resize(count.size());
    }
  }

  // Returns whether the pivot is positive.
  bool factorize_row(Index k, const Scalar* values, Scratch& own) {
    auto& [y, visited, order, path] = own;
    const Index n = static_cast<Index>(parent_.size());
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
      const std::int64_t first = ptr_[i], last = end_[i];
      const Scalar yi = y[i] * (1.0 / real_part(val_[first]));
      y[i] = Scalar(0);
      for (std::int64_t p = first + 1; p < last; ++p) y[row_[p]] -= times(val_[p], yi);
      pivot -= square(yi);
      row_[last] = k;
      val_[last] = conjugate(yi);
      end_[i] = last + 1;
    }
    if (!(pivot > 0.0) || !std::isfinite(pivot)) return false;
    row_[end_[k]] = k;
    val_[end_[k]++] = std::sqrt(pivot);
    return true;
  }

  PermutedTriangle upper_;
  std::vector<Index> parent_;
  std::vector<std::int64_t> ptr_;
  std::vector<std::int64_t> end_;                     // past the last entry so far of each column
  std::vector<std::pair<Index, Index>> subtrees_;     // rows [first, second) for one thread at a time
  std::vector<Scratch> scratch_;                      // of each thread
  AlignedArray<Index> row_;
  AlignedArray<Scalar> val_;  // the diagonal entry of each column first
};

}  // namespace ssolve::cholesky
