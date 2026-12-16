// Asks the kernel to back a large array with 2 MB pages instead of 4 KB ones.
//
// The factor is written once, right after it is allocated, so every page of it costs a page fault. On thermal2
// (a 520 MB factor) those faults took about a quarter of the sequential factorization. Only a hint: where it
// is not supported nothing changes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace ssolve::cholesky {

inline void use_huge_pages(void* data, std::size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  constexpr std::uintptr_t kHuge = 2u << 20;
  const std::uintptr_t begin = (reinterpret_cast<std::uintptr_t>(data) + kHuge - 1) & ~(kHuge - 1);
  const std::uintptr_t end = (reinterpret_cast<std::uintptr_t>(data) + bytes) & ~(kHuge - 1);
  if (end > begin) madvise(reinterpret_cast<void*>(begin), end - begin, MADV_HUGEPAGE);
#else
  (void)data;
  (void)bytes;
#endif
}

// A vector for the arrays with an entry per entry of the matrix. It asks for huge pages, and resize() leaves new
// entries uninitialized, so that the memory is not written twice.
template <class T>
struct LargeAllocator {
  using value_type = T;
  static constexpr std::align_val_t kAlignment{64};

  LargeAllocator() = default;
  template <class U>
  LargeAllocator(const LargeAllocator<U>&) {}

  T* allocate(std::size_t count) {
    void* const data = ::operator new(count * sizeof(T), kAlignment);
    use_huge_pages(data, count * sizeof(T));
    return static_cast<T*>(data);
  }
  void deallocate(T* data, std::size_t) { ::operator delete(data, kAlignment); }

  template <class U>
  void construct(U* at) {
    ::new (static_cast<void*>(at)) U;
  }
  template <class U, class... Args>
  void construct(U* at, Args&&... args) {
    ::new (static_cast<void*>(at)) U(std::forward<Args>(args)...);
  }

  friend bool operator==(const LargeAllocator&, const LargeAllocator&) { return true; }
  friend bool operator!=(const LargeAllocator&, const LargeAllocator&) { return false; }
};
template <class T>
using LargeVector = std::vector<T, LargeAllocator<T>>;

}  // namespace ssolve::cholesky
