// Sharing the analysis between threads.
//
// One thread of a team goes through the steps of the analysis. Wherever a step consists of many independent parts, it
// hands them out as tasks, and the threads that have nothing else to do take them. Such steps can be parts of larger
// tasks, as the two halves in nested dissection are. Outside of a team everything runs on the calling thread.
#pragma once

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <new>
#include <vector>

#include "ssolve/matrix.hpp"

namespace ssolve::cholesky {

// Runs body() on one thread of a new team.
template <class Body>
void with_team(int threads, const Body& body) {
  if (threads <= 1) return body();
  std::exception_ptr failure;  // an exception must not leave a parallel region
#pragma omp parallel num_threads(threads)
#pragma omp single
  try {
    body();
  } catch (...) {
    failure = std::current_exception();
  }
  if (failure) std::rethrow_exception(failure);
}

// body(begin, end) for 0 .. n - 1 in chunks, in any order. The chunks are the same for every number of threads.
template <class Body>
void for_chunks(Index n, Index chunk, const Body& body) {
  if (n <= chunk || omp_get_num_threads() == 1) {
    for (Index begin = 0, end = 0; begin < n; begin = end) {
      end = begin + std::min(chunk, n - begin);
      body(begin, end);
    }
    return;
  }
  const Index chunks = n / chunk + (n % chunk != 0);
  std::atomic<bool> out_of_memory{false};  // nor a task. No other exception can happen in one
#pragma omp taskloop default(shared) grainsize(1)
  for (Index c = 0; c < chunks; ++c) {
    try {
      body(c * chunk, c * chunk + std::min(chunk, n - c * chunk));
    } catch (const std::bad_alloc&) {
      out_of_memory.store(true);
    }
  }
  if (out_of_memory) throw std::bad_alloc();
}

// Memory that a part of the work needs but does not hand on: one for each thread of the team, made when it is first
// used. A part may keep it only as long as it starts no tasks itself.
template <class T>
class PerThread {
 public:
  PerThread() : each_(static_cast<std::size_t>(omp_get_num_threads())) {}
  T& mine() { return each_[static_cast<std::size_t>(omp_get_thread_num())]; }

 private:
  std::vector<T> each_;
};

}  // namespace ssolve::cholesky
