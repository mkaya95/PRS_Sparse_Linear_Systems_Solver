// Memory for the update matrices of the multifrontal factorization.
//
// Most of them are small and live briefly, so giving each back to malloc and asking again costs more than the
// arithmetic on it: on thermal2 reuse saves a quarter of the factorization. Every thread keeps the blocks it
// freed, sorted by size class, so there are no locks. Large blocks are rare and go straight to the system.
#pragma once

#include <algorithm>
#include <cstddef>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "huge_pages.hpp"

namespace ssolve::cholesky {

class UpdatePool {
 public:
  explicit UpdatePool(int threads) : free_(static_cast<std::size_t>(threads)) {}
  ~UpdatePool() {
    for (ThreadLists& lists : free_) {
      for (std::vector<void*>& blocks : lists.of_class) {
        for (void* block : blocks) release(block);
      }
    }
  }
  UpdatePool(const UpdatePool&) = delete;
  UpdatePool& operator=(const UpdatePool&) = delete;

  // The contents are not initialized. Throws std::bad_alloc.
  void* take(std::size_t bytes) {
    if (bytes > kLargest) {
      void* block = ::operator new(bytes, std::align_val_t{kAlignment});
      use_huge_pages(block, bytes);
      return block;
    }
    const std::size_t size_class = class_of(bytes);
    std::vector<void*>& blocks = own().of_class[size_class];
    if (!blocks.empty()) {
      void* block = blocks.back();
      blocks.pop_back();
      return block;
    }
    return ::operator new(size_of(size_class), std::align_val_t{kAlignment});
  }

  // bytes must be what take() was asked for.
  void give(void* block, std::size_t bytes) {
    if (block == nullptr) return;
    if (bytes > kLargest) {
      release(block);
    } else {
      own().of_class[class_of(bytes)].push_back(block);
    }
  }

  // For blocks that are still out when a factorization stops early.
  static void release(void* block) { ::operator delete(block, std::align_val_t{kAlignment}); }

 private:
  static constexpr std::size_t kAlignment = 64;
  static constexpr std::size_t kSmallest = 256;
  static constexpr std::size_t kLargest = std::size_t{4} << 20;
  static constexpr std::size_t kClasses = 29;  // 256, 384, 512, 768, ... up to 4 MB

  static std::size_t size_of(std::size_t size_class) {
    const std::size_t power = kSmallest << (size_class / 2);
    return size_class % 2 == 0 ? power : power + power / 2;
  }
  static std::size_t class_of(std::size_t bytes) {
    std::size_t size_class = 0;
    while (size_of(size_class) < bytes) ++size_class;
    return size_class;
  }

  struct alignas(64) ThreadLists {
    std::vector<void*> of_class[kClasses];
  };
  ThreadLists& own() {
#ifdef _OPENMP
    return free_[static_cast<std::size_t>(omp_get_thread_num())];
#else
    return free_[0];
#endif
  }

  std::vector<ThreadLists> free_;
};

}  // namespace ssolve::cholesky
