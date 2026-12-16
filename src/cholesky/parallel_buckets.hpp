// Sorts the entries of a matrix given by columns into other columns, by several threads. The result is the one
// that a single thread going through the columns in order would give.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "ssolve/aligned_array.hpp"
#include "ssolve/matrix.hpp"

namespace ssolve::cholesky {

class ParallelBuckets {
 public:
  // Both passes run body(j, take) for every column j. It calls take(bucket) for every entry it sorts, and must
  // do so identically both times.
  ParallelBuckets(Index n, const std::int64_t* col_ptr, int threads) : n_(n) {
    // Each thread counts on its own. More of these counters than entries would cost more than they save.
    const std::int64_t nnz = col_ptr[n];
    const int parts = static_cast<int>(std::clamp<std::int64_t>(n == 0 ? 1 : nnz / n, 1, std::max(threads, 1)));
    threads_ = parts > 1 ? threads : 1;
    first_.resize(static_cast<std::size_t>(parts) + 1, n);
    for (int p = 0; p < parts; ++p) {
      first_[p] = static_cast<Index>(std::lower_bound(col_ptr, col_ptr + n, nnz * p / parts) - col_ptr);
    }
    first_[0] = 0;
    for (int p = 0; p < parts; ++p) used_.emplace_back(static_cast<std::size_t>(n));
  }

  // Returns where each bucket starts.
  template <class Body>
  std::vector<std::int64_t> count(const Body& body) {
    const int parts = static_cast<int>(used_.size());
#pragma omp parallel for num_threads(threads_) schedule(static, 1) if (parts > 1)
    for (int p = 0; p < parts; ++p) {
      Index* const used = used_[p].data();
      std::fill(used, used + n_, 0);
      for (Index j = first_[p]; j < first_[p + 1]; ++j) body(j, [&](Index bucket) { ++used[bucket]; });
    }
    start_.resize(static_cast<std::size_t>(n_) + 1);
    start_[0] = 0;
    for (Index b = 0; b < n_; ++b) {
      Index total = 0;
      for (int p = 0; p < parts; ++p) {
        const Index count = used_[p][b];
        used_[p][b] = total;  // from now on, where part p continues inside bucket b
        total += count;
      }
      start_[b + 1] = start_[b] + total;
    }
    return start_;
  }

  // Here take(bucket) returns the place of the entry.
  template <class Body>
  void fill(const Body& body) {
    const int parts = static_cast<int>(used_.size());
#pragma omp parallel for num_threads(threads_) schedule(static, 1) if (parts > 1)
    for (int p = 0; p < parts; ++p) {
      Index* const used = used_[p].data();
      for (Index j = first_[p]; j < first_[p + 1]; ++j) {
        body(j, [&](Index bucket) { return start_[bucket] + used[bucket]++; });
      }
    }
  }

 private:
  Index n_;
  int threads_;  // the size of the team: changing it from one loop to the next would cost more than idle threads
  std::vector<Index> first_;                // part p has the columns first_[p] .. first_[p + 1] - 1
  std::vector<AlignedArray<Index>> used_;   // of part p, by bucket
  std::vector<std::int64_t> start_;
};

}  // namespace ssolve::cholesky
