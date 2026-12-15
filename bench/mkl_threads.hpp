// Puts Intel MKL on the same OpenMP threads as everything else, for the baselines that call it.
#pragma once

#ifdef SSOLVE_HAVE_MKL
#include <mkl_service.h>
#endif

#include "ssolve/threads.hpp"

namespace ssolve_bench {

inline void use_mkl_threads() {
#ifdef SSOLVE_HAVE_MKL
  // MKL must share GCC's OpenMP runtime: its default, Intel's, would be a second one in this process.
  // Only takes effect before the first other MKL call.
  static const int once = mkl_set_threading_layer(MKL_THREADING_GNU);
  (void)once;
  mkl_set_dynamic(0);
  mkl_set_num_threads(ssolve::max_threads());
#endif
}

}  // namespace ssolve_bench
