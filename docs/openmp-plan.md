# OpenMP parallelization plan

How the sequential solver becomes a parallel one with OpenMP, kernel by kernel, and why. Some decisions here depend on measurements, so the structural numbers that drive them were measured first (section 3). Everything stays CG on the same nine methods, plus new block-Jacobi variants of the triangular preconditioners.

## Status (29 November 2026)

Phases 0 to 3 and 5 are done; the results are in [docs/results/openmp-i5-1335U-linux.md](results/openmp-i5-1335U-linux.md), and a presentation guide in Bosnian is in [docs/vodic-prezentacija-paralelizacija.md](vodic-prezentacija-paralelizacija.md). The results add a phase not planned here: a check of how close the iteration runs to the memory ceiling, and two byte-saving changes (results, section 7). Where the implementation differs from this plan:

- **Chunks** are sized by work, about 65,536 non-zeros plus rows each (`kOmpChunkCost`), not by 8,192 rows. That gives about 150 chunks on thermal2.
- **Scheduling** is `schedule(runtime)`, which `set_threads` makes `dynamic,1`. Dynamic beat static by 9 to 19% on the hybrid CPU.
- **Eigen's parallel baseline** is not a separately compiled library. `bench_cg` compiles Eigen once with OpenMP and sets its thread count per solver at run time: 1 for E0 to E4, as before, and all threads for `eigen-E1-omp` and `eigen-E4-omp`. Compiling some files with `EIGEN_DONT_PARALLELIZE` and others without it, in one program, would have given Eigen's inline templates two definitions. The standalone `eigen_e1` and `eigen_e4` executables keep the define.
- **Blocks equal threads**, decided by measurement (results, section 3). Fewer blocks lose fewer iterations, and dynamic scheduling already balances one block per thread. As predicted, the block count, not the dropped share, sets most of the iteration cost: even 2 RCM blocks, dropping 0.03%, cost 12% more iterations.
- **Phase 4 is not done**, for the reasons in the results, section 7. The measured memory roof (1.48 times) caps ABMC and MKL as it caps block Jacobi.
- **The ceilings matched the predictions.** The plan expected about 1.45 times for Jacobi and 1.16 times for the exact triangular methods; measured: 1.38 and 1.13 to 1.17.

## Summary

1. **The ceiling on this laptop is about 1.4 to 1.5 times, not 10.** Every method is memory bound. One core already draws 23 to 26 GB/s (VTune, `docs/profiling-po-metodama.md`), and all cores together reach about 33 to 38 GB/s (STREAM read: 35 GB/s; VTune platform maximum: 38 GB/s). More threads cannot read the 100 MB matrix faster than the memory delivers it. This is the main result to show the professor: the scaling curve flattens where the memory bandwidth runs out. On a machine with more memory channels the same code scales further.
2. **SpMV and the vector kernels are easy.** Partition the rows into chunks with equal non-zeros, use `omp parallel for` over the chunks, and keep the masked AVX2 row loop and the SELL chunk loop as they are. This is what Eigen, HPCG and Kokkos do.
3. **The triangular sweeps (SGS, IC, IC(0)) are the hard part, and level scheduling does not fit our matrices.** thermal2 has 1,239 dependency levels, 7,391 after RCM, and tmt_sym has 726,235. At 5 µs per barrier, a level-scheduled iteration on thermal2 would spend 12 ms in barriers alone, against 17.6 ms for the whole iteration today.
4. **Block Jacobi is the right choice for the triangular preconditioners.** Each block of rows gets its own factor and drops the entries that couple it to other blocks, so the blocks run in parallel with no barriers. On thermal2 after RCM, 16 blocks drop only 0.49% of the lower triangle. This is PETSc's default parallel preconditioner (block Jacobi with ILU/ICC per block) and hypre's hybrid Gauss-Seidel. It changes M, so the new methods are separate (`cg_ic0_bj` and the others), and the exact methods stay as they are for the Eigen comparison.
5. **Reductions are summed in a fixed order.** OpenMP does not say in which order it adds the threads' partial sums. On thermal2, `cg_ic` already took 1,524 iterations against Eigen's 1,133 because of rounding alone. Partial sums per fixed chunk, added in chunk order, make every result bitwise identical for any thread count.

## 1. What limits the speedup

Per iteration on thermal2 today, one P-core:

| Method | ms per iteration | Bandwidth (GB/s) | What dominates |
| --- | ---: | ---: | --- |
| `cg_jacobi` | 9.01 | 24.4 | SpMV and vector updates |
| `cg_sell_jacobi` | 8.54 | 26.0 | SpMV |
| `cg_sgs` | 17.91 | 23.4 | forward and backward sweeps, then SpMV |
| `cg_ic` / `cg_ic_fixed` | 18.0 / 17.9 | 22.9 | the same |
| `cg_ic0` | 17.59 | 23.1 | the same |
| `cg_ic0_rcm` | 13.68 | 26.5 | the same |

The memory roof is `bytes per iteration / bandwidth`. With one core at about 24 GB/s and the whole chip at about 35 GB/s, no algorithm can do better than about 35 / 24 ≈ 1.45 times on this laptop. So the targets are:

- **Jacobi methods:** close to the roof, 6 to 6.5 ms per iteration.
- **Exact triangular methods with sequential sweeps** (only SpMV and vectors parallel): Amdahl's law with about 55% of the time sequential gives 1 / (0.55 + 0.45 / 1.45) ≈ 1.16 times.
- **Block-Jacobi triangular methods:** close to the roof per iteration, times a few percent more iterations.

The STREAM numbers above came from WSL2. Phase 0 measures them again on native Linux, on AC power, for each thread placement (section 5.1). They set the roof that every result is compared to.

## 2. How the reference libraries do it

| Library | SpMV | Vectors and dots | Triangular solves / Gauss-Seidel |
| --- | --- | --- | --- |
| **Eigen** (checked in `third_party/eigen/Eigen/src/SparseCore/SparseDenseProduct.h:47-57`) | `omp parallel for schedule(dynamic, n / (4T))` over rows. Only row-major, only when nnz > 20,000 | sequential | sequential (IncompleteCholesky's solve) |
| **HPCG reference** | `omp parallel for` over rows | `omp parallel for` with `reduction(+)` | SYMGS sequential in the reference. Optimized vendor versions reorder by multicolouring |
| **PETSc** | row blocks, one per process | per process plus a global reduction | **block Jacobi with ILU(0)/ICC(0) per block** is the default parallel preconditioner |
| **hypre** (BoomerAMG relaxation) | row blocks per thread | OpenMP loops | **hybrid Gauss-Seidel**: Gauss-Seidel inside each thread's block, Jacobi between blocks (relax types 3, 4, 6) |
| **Kokkos Kernels / Trilinos** | rows partitioned by non-zeros, team-based | parallel loops | SpTRSV by **level scheduling** (`SEQLVLSCHD_*`) or supernodes. Gauss-Seidel by **multicolouring** or **cluster colouring** |
| **Intel SpMP / MKL inspector-executor** | load-balanced row partition after an analysis call | parallel | SpMP: level schedule with **point-to-point synchronization** instead of barriers (Park et al. 2014). MKL analyses the triangle once (`mkl_sparse_set_sv_hint`, `mkl_sparse_optimize`) and reuses the schedule |
| **Ginkgo** | several CSR strategies (load balance, merge path) | parallel | ParIC/ParILU (Chow and Patel 2015) and approximate triangular solves (ISAI, Jacobi sweeps) |

The papers already in `docs/papers` cover the same ground:

- 01 (SELL-C-σ): the parallel loop is over chunks.
- 06 (Bergmans 2025) and 10 (CSR5): load balance for irregular rows.
- 13 (GrowLocal) and 14 (ElasticDivide): SpTRSV schedules with fewer barriers, compared against SpMP.
- 15 (ABMC vs Leiden): block multicolouring for parallel ICCG.
- 17 (RACE): recursive colouring for symmetric kernels.
- 24 (kernel fusion, pipelined CG): fewer synchronization points per iteration.

Every library parallelizes SpMV and the vector kernels in the same simple way. They differ only in the triangular part, and each picks one of four approaches:

- exact level scheduling (Kokkos, SpMP, MKL)
- a reordering that creates parallelism (multicolouring, ABMC)
- dropping the coupling between blocks (PETSc, hypre)
- approximating the solve (Ginkgo)

Section 3 decides which of them fits our matrices.

## 3. The measurements that decide the triangular sweeps

Measured with a small tool over `libssolve` (levels of the lower triangle's dependency graph, greedy distance-1 colouring, and the share of the strict lower triangle outside B equal blocks of rows):

| Matrix | n | Levels, natural | Levels, RCM | Levels, Eigen IC factor | Colours | Dropped by B = 16 blocks, natural / RCM | B = 64, natural / RCM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| thermal2 | 1,228,045 | 1,239 | 7,391 | 1,092 | 7 | 13.5% / **0.49%** | 22.4% / 2.0% |
| ecology2 | 999,999 | 1,999 | 1,999 | 1,999 | 2 | 0.75% / 1.05% | 3.2% / 4.3% |
| G3_circuit | 1,585,478 | 2,594 | 705 | 2,629 | 4 | 13.4% / 3.2% | 17.4% / 12.8% |
| apache2 | 715,176 | 664 | 358 | 2,382 | 3 | **2.0%** / 6.5% | 8.2% / 26.6% |
| tmt_sym | 726,713 | **726,235** | 2,648 | 726,075 | 5 | 1.2% / 1.3% | 4.8% / 5.1% |
| hood | 220,542 | 604 | 3,808 | 1,267 | 42 | 60.1% / **7.8%** | 65.0% / 32.0% |

OpenMP barrier cost on this laptop (libgomp, `OMP_PROC_BIND=close`, measured on battery): 1.4 µs with 2 threads, 2.2 µs with 3, 4.6 µs with 8, 5.2 µs with 11. A fork and join of a parallel region: 3 to 10 µs.

What follows from it:

- **Level scheduling loses.** Each level needs a barrier, and there are two sweeps per iteration. thermal2 natural: 2 × 1,239 × 5 µs ≈ 12 ms of barriers per iteration, while each level has only about 1,000 rows (0.4 µs of work per thread at 10 threads). After RCM it is six times worse, and tmt_sym in natural order is a chain. RCM is the worst order for level scheduling, because it narrows the band, and a narrow band means a long chain of dependencies. Yet RCM gives our fastest method.
- **Block Jacobi drops almost nothing if the order is right.** Contiguous blocks of an RCM-ordered mesh are slabs that touch only their two neighbours. But no single order is best everywhere: apache2 drops less in natural order (2.0%) than after RCM (6.5%). The plan picks the order per matrix by measuring the dropped share, which costs milliseconds. A graph partitioner such as METIS (what PETSc and hypre use) would do better still, but it is an extra dependency and only worth it if contiguous blocks turn out too weak.
- **Multicolouring needs few colours (7 on thermal2, 2 on ecology2), but it scatters the rows.** Each colour's rows are spread over the whole matrix, so the sequential locality we worked for is lost. IC(0) in multicolour order is also known to need noticeably more iterations than in natural order. ABMC (paper 15) keeps blocks of neighbouring rows together and is the state of the art for parallel ICCG. It is an optional comparison (phase 4), not the first step.
- **Fork and join cost about 0.1% per iteration.** Four parallel regions × 10 µs is 40 µs against 9 to 18 ms. One `omp parallel for` per kernel is fine at these sizes, and a single persistent parallel region around the whole CG loop is not needed.

## 4. The plan, kernel by kernel

| Kernel | Where it is now | Parallel version | Same results? |
| --- | --- | --- | --- |
| `set_zero`, `copy`, `xpby`, `jacobi_direction` | `src/backends/seq/seq_vectors.hpp` | `omp parallel for` over fixed chunks, `omp simd` inside | identical |
| `dot`, `cg_update`, `jacobi_update`, scaled `norm_squared` | the same, `src/solvers/jacobi_scaled.cpp:33` | the same, with partial sums per chunk added in chunk order | identical for any thread count, may differ from seq in the last bits |
| CSR `spmv`, `spmv_dot` | `src/backends/seq/seq_backend.cpp` | row chunks with equal non-zeros, built once in the constructor; `masked_row` unchanged | `spmv` identical, `spmv_dot` as for dots |
| SELL `spmv`, `spmv_dot` | `src/backends/seq/sell_backend.cpp` | chunks of whole σ-windows, balanced by stored entries | as above |
| Jacobi scaling b̂ = S b, x = S x̂ | `src/solvers/jacobi_scaled.cpp:94-100` | `omp parallel for` | identical |
| Triangular sweeps, exact (`cg_sgs`, `cg_ic`, `cg_ic_fixed`, `cg_ic0`, `cg_ic0_rcm`) | `src/precond/triangular.cpp` | **stay sequential**; SpMV and vectors around them parallel | identical M |
| Triangular sweeps, block Jacobi (new methods) | new | one factor per block, blocks in parallel, no barriers inside | new M; iterations measured |
| Factorization (setup, not timed per iteration) | `src/precond/ic0.cpp`, `incomplete_cholesky.cpp` | with block Jacobi, each block is factorized in parallel for free | per block |
| `with_rhs_scaling`, `verify_result` | `include/ssolve/cg_common.hpp`, `src/verify.cpp` | leave sequential: once per solve, outside the iteration time | identical |

### 4.1 Infrastructure (phase 0)

- **CMake.** Add `option(SSOLVE_OPENMP ... ON)`, `find_package(OpenMP REQUIRED)` and link `OpenMP::OpenMP_CXX` to `ssolve`. The sequential code has no `omp parallel`, so linking OpenMP changes none of today's numbers. Keep `EIGEN_DONT_PARALLELIZE` on the existing Eigen baselines; with `-fopenmp` Eigen would otherwise parallelize its SpMV on its own.
- **A new backend, `src/backends/omp/`.** `make_omp_backend` and `make_omp_sell_backend`, plus the unit-diagonal variants, behind the existing `Backend` interface (`include/ssolve/backend.hpp`). `cg_loop` does not change: it was written for this. The sequential backends stay untouched, for the before-and-after comparison and the optimization ladder.
- **Thread count.** A `--threads N` option for `solve`, `bench_cg` and the method executables, applied with `omp_set_num_threads`, and written to the CSV and the manifest together with `OMP_PLACES` and `OMP_PROC_BIND`. Default 1, so that every existing command still measures the sequential code.
- **Partitions are computed once, from the matrix alone.** Row chunks with equal non-zeros come from a binary search in `row_ptr`, as in Kokkos and MKL. There are K chunks with K fixed by the matrix (for example 8,192-row targets, about 150 chunks on thermal2), not by the thread count, and each boundary is aligned to 8 rows, one cache line of `y`. The threads then take the chunks with `schedule(static)`, or with `schedule(dynamic)` on the hybrid CPU (section 5.1).
- **Deterministic reductions.** Each chunk writes its partial sum into `partial[c]`, a member array allocated once. After the loop, one thread adds the partials in chunk order. Because chunks do not depend on the thread count, `dot`, `spmv_dot` and the fused updates give bitwise the same result with 1 or 12 threads. Then the thread count cannot move an iteration count, and tests can compare exactly. The cost is a few hundred extra additions per reduction.
- **First touch.** `AlignedArray` leaves memory untouched (`include/ssolve/aligned_array.hpp`). The CG vectors allocated in `cg_loop` should be first written by the parallel `set_zero` and `copy` with the same chunks the kernels use. This laptop has one memory controller (one NUMA node), so it changes little here, but it matters on any two-socket machine, so do it from the start. The matrix arrays are filled sequentially by `csr_from_coo`; that is also harmless on one node.
- **Small problems run sequentially.** As Eigen does (nnz > 20,000), below a threshold (for example nnz < 100,000) the OpenMP backend runs its kernels on one thread, with `if(...)` on the parallel pragma, so the unit tests and small Poisson problems do not pay 10 µs per kernel for 5 µs of work.

### 4.2 Vector kernels

```cpp
double OmpBackend::dot(const double* x, const double* y) const {
#pragma omp parallel for schedule(static) if (parallel_)
  for (std::size_t c = 0; c < chunks_; ++c) {
    double sum = 0.0;
    const std::size_t begin = chunk_begin_[c], end = chunk_begin_[c + 1];
#pragma omp simd reduction(+ : sum)
    for (std::size_t i = begin; i < end; ++i) sum += x[i] * y[i];
    partial_[c] = sum;
  }
  return sum_in_order(partial_, chunks_);  // c = 0, 1, ..., chunks_ - 1
}
```

`partial_` must be padded to one cache line per entry, or the threads' writes to neighbouring entries share lines (false sharing). With about 150 writes per kernel the effect is small, but padding costs nothing. All fused kernels keep their fusion: `cg_update`, `jacobi_update` and `spmv_dot` remain one sweep each.

### 4.3 CSR SpMV

Keep `masked_row<W>` and the 32-bit row pointers. Only the outer loop changes, to a loop over chunks with `schedule(static)`. thermal2's rows hold 5 to 11 entries, so chunks with equal rows and chunks with equal non-zeros are nearly the same. The balance matters for hood (49 on average, up to 77) and the large matrices, and a matrix with a few very long rows (none in our set) would need merge-path or CSR5 (paper 10), which split inside a row. Check the ratio of the longest row to the average when a backend is built, and warn when one row alone exceeds a chunk.

### 4.4 SELL-C-σ SpMV

The rows of σ-window w are exactly the original rows [wσ, (w + 1)σ), because `sell_from_csr` sorts only inside windows (`src/formats/sell.cpp`). So a thread that owns whole windows writes a contiguous range of `y` that no other thread writes. With σ = 256 and 8-byte values, a window is 2 KB, aligned to cache lines, so there is no false sharing either. Partition by windows, balanced by `chunk_start` (stored entries, padding included). For σ = 1, partition by chunks of C rows: C = 8 is one cache line.

### 4.5 Jacobi (`cg_jacobi`, `cg_sell_jacobi`)

Nothing new beyond 4.2 to 4.4. The scaled preconditioner computes its own `norm_squared` loop and the b̂ = S b and x = S x̂ loops (`src/solvers/jacobi_scaled.cpp`), so it needs a parallel version of those three loops. The cleanest is a backend method `weighted_dot(d, v)` instead of the loop in the preconditioner.

### 4.6 Triangular preconditioners

There are two tracks, and both are worth having.

**Track A, exact (`cg_sgs`, `cg_ic`, `cg_ic_fixed`, `cg_ic0`, `cg_ic0_rcm`).** The sweeps stay as they are, sequential, with all five tricks of `include/ssolve/triangular.hpp`, and the preconditioner gets the parallel backend for SpMV and its `copy` and `xpby`. M is unchanged, so the iteration counts and the `eigen-E4 = ours-ic` gate still hold. There is one catch: `forward<true>` also runs the CG update x += a p, r −= a q and r·r, so that part stays sequential too. That is Amdahl's law in a clean form for the presentation: about 1.16 times at best.

**Track B, block Jacobi (new methods `cg_sgs_bj`, `cg_ic_fixed_bj`, `cg_ic0_bj`, `cg_ic0_rcm_bj`).** Each block has its own factor and its own work vector, so the blocks are independent:

1. Choose the order (natural or RCM) and split the rows into B contiguous blocks with equal non-zeros in the lower triangle. Measure the dropped share for each candidate order and keep the lower one (section 3).
2. For each block b with rows [s_b, e_b), take the diagonal block A_bb with local column indices, dropping the columns outside it, and build the existing factor on it: `sgs_triangular_factor`, `ic0` then `ic0_triangular_factor`, or `incomplete_cholesky` then `ic_triangular_factor`. The blocks are independent, so this setup runs in parallel too, and the 40-shift IC(0) restarts happen per block.
3. Each block keeps its own work vector `w_b` with n_b + 1 entries. The padding columns of the padded rows point at slot n of the vector (`PaddedTriangleT::col`). For a block, local slot n_b would be the first row of the next block, which is not 0. A separate `w_b` per block gives each block its own zero slot. The thread that runs the block writes `w_b` first, so the memory lands near that thread.
4. Apply with one loop over blocks:

    ```cpp
    #pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < blocks; ++b) {
      const Index s = start[b];
      rr_part[b] = forward<true>(f[b], a, p + s, q + s, x + s, r + s, w[b]);
      rz_part[b] = backward(f[b], r + s, w[b]);
    }
    // add rr_part and rz_part in block order
    ```

    `direction` does p[s_b .. e_b) = w_b + β p in the same blocked way. Everything else of the sequential kernel stays: the padded blocks of 8 rows, the neighbour in a register (zeroed at the first row of each block), single-precision K, and the CG update fused into the forward sweep.
5. M is block diagonal with SPD blocks, so it is SPD, and CG stays valid. The mixed form, where a block uses its neighbours' old values (hypre's hybrid Gauss-Seidel in its general form), is not symmetric and must not be used as a CG preconditioner.

**How many blocks.** B = T is simplest. It drops the least (0.35% on thermal2 with RCM at T = 12), but then M, and so the iteration count, depends on the thread count. A B fixed by the matrix (for example 32) gives the same M for every thread count, together with the deterministic reductions, and lets `schedule(dynamic)` balance P-cores against E-cores. It drops more: 1.0% on thermal2 with RCM at B = 32. Phase 3 measures iterations and time for B ∈ {T, 16, 32, 64} and picks one.

**Why not the others, for now.** Level scheduling fails on barriers (section 3). Point-to-point synchronization (SpMP) and coarsened schedules (GrowLocal, paper 13) cut the barriers by about 10 times, but they still face 1,000 tiny levels, with a large implementation effort. Multicolouring and ABMC change M too, and lose locality. Iterative ParIC and Jacobi-sweep solves (Ginkgo) read the factor several times per application, and on a machine that is already short of bandwidth each extra read costs time directly. Phase 4 can add ABMC as one comparison if there is time, because paper 15 is about exactly our case.

### 4.7 The CG loop

The loop does not change. It still makes the same calls per iteration (`spmv_dot`, `update`, `direction`), each one a parallel region, with the scalars computed sequentially in between. Two well-known refinements are not worth it here:

- **One persistent parallel region** (HPCG style) saves the fork and join. That is 0.1% of an iteration at thermal2's size (section 3). It is worth revisiting only if VTune shows overhead on small matrices.
- **Pipelined or single-reduction CG** (Chronopoulos-Gear, Ghysels-Vanroose; paper 24) cuts the global reductions from two to one per iteration. It pays off with thousands of cores or MPI, where a reduction costs milliseconds. Here a reduction costs microseconds, and pipelined CG reads more vectors per iteration, which costs bandwidth.

### 4.8 A fair Eigen baseline

Today `eigen_e1` and `eigen_e4` run with `EIGEN_DONT_PARALLELIZE`. Add `eigen_e1_omp` and `eigen_e4_omp`, built without that define and with OpenMP, using `Eigen::setNbThreads(T)`. Eigen's CG with a row-major matrix and `Lower | Upper` (as in `apps/methods/eigen_cg.hpp`) then runs its SpMV in parallel, while its vector operations and its IC solve stay sequential. That is the honest reference at each thread count: "faster than Eigen" must hold at the same T. Optionally, MKL (`intel-oneapi-mkl`) gives a vendor-tuned SpMV and triangular solve as a second reference. It needs a few GB of the 16 GB free on this disk.

## 5. Cases to handle

### 5.1 This processor

The i5-1335U is hybrid: 2 P-cores with Hyper-Threading (logical CPUs 0 to 3, up to 4.6 GHz) and 8 E-cores in two clusters of 4 that each share an L2 (CPUs 4 to 7 and 8 to 11, up to 3.4 GHz). Logical CPU 2 is outside the current shell's CPU affinity (`taskset -pc $$` lists 0, 1, 3-11), so check the affinity before timing anything.

- **Placements to measure**, through `OMP_PLACES` and `OMP_PROC_BIND=close`:
  - 1 P-core (today's baseline)
  - 2 P-cores `{0},{2}`
  - 2 P-cores with their hyperthreads
  - 8 E-cores
  - 2 P + 8 E
  - all 12
- **Hyper-Threading can help a memory-bound kernel**, because two threads keep more misses in flight per core. Measure it.
- **Static chunks run unevenly on P and E cores**, because an E-core is slower. Measure `schedule(static)` against `schedule(dynamic, k)` on the chunks. The fixed-chunk design (4.1) allows either, with the same results.
- **Power.** It is a 15 W part: with all cores busy the clocks drop, and the laptop already reaches 100 °C on one core. Keep logging the frequency and temperature as in the VTune runs, and run on AC: `run_bench.py` refuses battery for this reason.

### 5.2 Matrices and sizes

- n smaller than the thread count, n = 0, n = 1: the kernels must not index past n. Chunks are computed from n, so an empty chunk is simply skipped.
- Empty rows, rows longer than W in `masked_row` (they take its loop), and the 64-bit row pointer path (`CsrMatrixT<std::int64_t>`): the partition code is a template over `Ptr`.
- SELL slots past n (`row_of = -1`), n not a multiple of C, and σ = 1.
- The unit-diagonal backends (`UnitDiagonal = true`) and `require_no_diagonal`.
- A block of the block-Jacobi preconditioner with 0 rows (B > n), or with a row that has no entries in its own block's lower triangle.
- An IC factor that does not fit in single precision (`f.single = false`): it must work per block, and each block may decide on its own.

### 5.3 Program-level cases

- **Nested parallelism.** `bench_cg` runs Eigen and our solvers in one process. Make sure nothing parallel is called from inside a parallel region, and set `omp_set_max_active_levels(1)`.
- **Oversubscription.** Running several benchmarks in parallel, or the UI server starting a run while another one runs, multiplies the threads. `run_bench.py` should pass `--threads` explicitly and refuse to run two timed jobs at once.
- **Idle threads.** libgomp spins for a while before sleeping (`GOMP_SPINCOUNT`, or `OMP_WAIT_POLICY=active`). The sequential gaps between kernels are microseconds, so the defaults are fine. Record the setting in the manifest anyway.
- **Timing.** `wall_seconds()` is wall time, which is right for parallel code. Never use CPU time, which adds up all the threads.

## 6. Testing

- **The OpenMP backend against the sequential one**, for each kernel, at 1, 2, 3, 5, 12 threads and more threads than rows. Use the existing matrices in `tests/` plus the edge cases of 5.2. With the fixed-chunk reductions, the results must be bitwise identical across thread counts, and within a few ulps of the sequential backend.
- **Solver tests.** CG with each OpenMP backend converges on the generated Poisson problems in the same number of iterations at every thread count. The block-Jacobi preconditioners with B = 1 give exactly today's preconditioner: a direct check of the blocking code.
- **Run ctest with several thread counts.** Set `OMP_NUM_THREADS` per test with CTest's `ENVIRONMENT` property and register the same test at 1 and 4 threads.
- **Sanitizers.** The debug preset's ASan and UBSan work with OpenMP. ThreadSanitizer gives false reports with libgomp, which is not built for it. For race checking use Clang with LLVM's libomp and Archer, or rely on the design: no two threads write the same array range.
- **The accuracy runs (`run_bench.py --solutions`) are repeated with threads.** Exact methods must keep their iteration counts within the existing 1% gate. For block-Jacobi methods, record the extra iterations relative to the exact method, for each B.

## 7. Measuring, and what to show the professor

- **Strong scaling per method:** ms per iteration against threads, for each placement, with the STREAM read bandwidth at the same thread count drawn as the roof. Also total solve time, since block Jacobi trades iterations for time per iteration.
- **VTune, as before, per method executable** (`scripts/profile_method.sh`, with `OMP_PLACES` instead of `taskset -c 0`):
  - **Hotspots → Effective CPU Utilization histogram:** this is the histogram the professor asked to move right, and it does with threads.
  - **Memory Access → bandwidth:** the average should approach the platform maximum (38 GB/s). Once it does, more threads cannot help, and VTune shows it directly.
  - **Threading analysis:** time waiting in barriers and the imbalance between P-cores and E-cores. With libgomp the wait shows as time in `gomp_team_barrier_wait`. Intel's OpenMP runtime (`libiomp5`, which also accepts GCC's OpenMP calls) gives VTune a per-region breakdown if it is installed.
- **CPI** will rise with threads, because each core waits longer for a memory system shared by more cores. Explain this before the professor asks, as was done for the memory-bound share.

## 8. Phases

| Phase | Work | Done when |
| --- | --- | --- |
| 0 | CMake option, `--threads`, manifest fields; STREAM on native Linux on AC for every placement; barrier cost on AC | the roof per placement is in `results/i5-1335U-linux/stream.csv` |
| 1 | `src/backends/omp/`: chunked partition, deterministic reductions, vector kernels, CSR and SELL SpMV, unit diagonal; parallel scaled-Jacobi loops; tests | `cg_jacobi` and `cg_sell_jacobi` at T threads match T = 1 bitwise and run within 10% of the roof |
| 2 | Track A: exact triangular methods on the parallel backend; `eigen_e1_omp`, `eigen_e4_omp`; `run_bench.py --threads` | scaling curves for all nine methods, against parallel Eigen at the same T |
| 3 | Track B: block-Jacobi preconditioner for SGS, IC-fixed, IC(0), IC(0)+RCM; choose the order and B by measurement; parallel setup | iterations and time against the exact methods for B ∈ {T, 16, 32, 64} on the six accuracy matrices |
| 4 (optional) | ABMC for IC(0) (paper 15); MKL as a second reference; persistent region if VTune shows overhead | one comparison table |
| 5 | VTune of the parallel methods, strong-scaling plots, the presentation write-up | as for the sequential profiling |

## 9. Decisions for the team

1. **Are block-Jacobi methods acceptable as new methods?** They change M and so the iteration counts, which is standard practice (PETSc, hypre), but the professor should hear it explained. The recommendation is yes, next to the exact ones.
2. **Should B be fixed or equal to T?** A fixed B gives one M and bitwise-identical runs for every thread count. B = T drops slightly less. Phase 3 decides on numbers, but which matters more for grading?
3. **Is an extra machine available?** On this laptop the roof is about 1.45 times. A lab desktop or server with more memory channels would show the same code scaling further, which makes a stronger presentation.
