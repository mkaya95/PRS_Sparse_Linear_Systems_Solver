#include "ssolve/threads.hpp"

#include <cstdlib>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ssolve {

bool openmp_enabled() {
#ifdef _OPENMP
  return true;
#else
  return false;
#endif
}

void set_threads(int threads) {
  if (threads < 1) throw std::runtime_error("the thread count must be at least 1");
#ifdef _OPENMP
  omp_set_num_threads(threads);
  omp_set_max_active_levels(1);
  // The backends' loops use schedule(runtime). Dynamic chunks were 9 to 19% faster than static ones on the
  // hybrid i5-1335U, whose E-cores are slower (results/i5-1335U-linux/parallel/schedule-thermal2.log).
  // libgomp defaults to that already, other runtimes to static, so set it unless OMP_SCHEDULE asks otherwise.
  if (std::getenv("OMP_SCHEDULE") == nullptr) omp_set_schedule(omp_sched_dynamic, 1);
#else
  if (threads > 1) throw std::runtime_error("this build has no OpenMP, so only 1 thread works");
#endif
}

int max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int thread_id() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

std::string openmp_environment() {
  std::string text;
  for (const char* name : {"OMP_PLACES", "OMP_PROC_BIND", "OMP_SCHEDULE", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT"}) {
    const char* value = std::getenv(name);
    if (value == nullptr) continue;
    if (!text.empty()) text += ";";
    text += std::string(name) + "=" + value;
  }
  return text;
}

}  // namespace ssolve
