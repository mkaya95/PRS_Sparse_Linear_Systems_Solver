// The number of OpenMP threads, set once by each program.
//
// Every program calls set_threads, with 1 unless the user asked for more, so that no parallel loop
// silently runs on all cores because OMP_NUM_THREADS was unset. Without OpenMP the build is sequential and
// only 1 is accepted.
#pragma once

#include <string>

namespace ssolve {

// True if this build was compiled with OpenMP.
bool openmp_enabled();

// Throws if threads < 1, or if threads > 1 in a build without OpenMP. Also turns nested parallelism off,
// and makes schedule(runtime) dynamic with chunks of 1 unless OMP_SCHEDULE is set.
void set_threads(int threads);

// The threads a parallel loop gets now (1 without OpenMP).
int max_threads();

// The number of the calling thread in its parallel region, from 0.
int thread_id();

// The OpenMP settings that change how threads run, from the environment, for the benchmark manifest:
// "OMP_PLACES=...;OMP_PROC_BIND=...;OMP_SCHEDULE=...;OMP_WAIT_POLICY=...", unset ones left out.
std::string openmp_environment();

}  // namespace ssolve
