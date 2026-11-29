# OpenMP results on the i5-1335U (Linux)

What the parallelization of [the OpenMP plan](../openmp-plan.md) achieved, measured on the same laptop as the sequential profiling: Intel i5-1335U (2 P-cores with Hyper-Threading, 8 E-cores), Ubuntu 24.04, GCC 13.3 with libgomp, on AC power. The process could use logical CPUs 0, 1 and 3 to 11; CPU 2, the second P-core's first hyperthread, was outside its affinity, so "2P" means CPUs 0 and 3. Raw data: `results/i5-1335U-linux/parallel/`. Sections 1 to 6 were measured before the two byte-saving changes of section 7 (streaming stores and 16-bit column offsets), which made the parallel methods a further 2 to 4% faster per iteration.

## Summary

1. **The memory roof is 1.48 times one core.** STREAM read goes from 25.3 GB/s on one P-core to 37.5 GB/s on all cores. No memory-bound method can gain more per iteration, and none did.
2. **Jacobi reaches 93% of the roof.** `cg_jacobi` drops from 8.95 to 6.51 ms per iteration (1.38 times) on the two P-cores with a hyperthread. Our parallel Jacobi solves are 1.7 to 1.9 times faster than Eigen's own OpenMP on five of the six matrices, and 1.18 times on hood, whose long rows make the SpMV, which both parallelize alike, nearly all of the work.
3. **The exact triangular methods gain 1.13 to 1.17 times**, as Amdahl's law predicted: their sweeps stay sequential, which keeps their preconditioner and their iteration counts exactly.
4. **Block Jacobi runs its sweeps in parallel, reaching 1.45 to 1.47 times per iteration, but it pays in iterations**: with 3 blocks, 5 to 56% more in natural order and 13 to 110% more in RCM order (iterations to 1e-7). On this laptop the two effects nearly cancel. The best parallel method on each matrix beats the best sequential one by 1.13 to 1.29 times; it is a block-Jacobi method on two matrices (ecology2, apache2) and an exact one on four.
5. **The results are bitwise reproducible.** With sums added in a fixed chunk order, every solve gives the same bits with 1, 2, 3, 10 or 11 threads. Against the sequential code, which sums in another order, iteration counts differ by 0 to 7 (tmt_sym Jacobi: 2,250 and 2,243).

![speedup per iteration](openmp-i5-1335U-linux/speedup-per-iteration.png)

## 1. The memory roof: STREAM per placement

A placement is a set of logical CPUs with one bound thread each (`OMP_PLACES`, `OMP_PROC_BIND=close`), built by `scripts/thread_sweep.py` from this machine's topology. Best of 10, GB/s:

| Placement | CPUs | Threads | Read | Copy | Triad |
| --- | --- | ---: | ---: | ---: | ---: |
| 1P | 0 | 1 | 25.3 | 20.5 | 24.1 |
| 2P | 0, 3 | 2 | 36.6 | 22.6 | 26.0 |
| 2P+HT | 0, 1, 3 | 3 | 35.4 | 22.4 | 26.0 |
| E | 4-11 | 8 | 36.8 | 23.2 | 26.0 |
| P+E | 0, 3, 4-11 | 10 | 36.8 | 24.8 | 27.6 |
| all | 0, 1, 3-11 | 11 | 37.5 | 25.2 | 27.7 |

Two P-cores already reach 97% of the chip's read bandwidth. Kernels that write gain much less than reads do: triad only 1.15 times, because each written line is first read into the cache and later written back. A CG iteration both reads the matrix and writes vectors, so its own ceiling lies between the two, closer to the read one.

## 2. Speedup per iteration, thermal2

Milliseconds per iteration, median of 3 runs of 300 iterations. `seq` is the sequential code as before, with no `--threads`; `1P` is the OpenMP backend on one thread. For the `_bj` methods the block count equals the thread count, so `seq` and `1P` there mean 1 block, the exact preconditioner.

| Method | seq | 1P | 2P | 2P+HT | E | P+E | all | Best speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cg_jacobi` | 8.95 | 9.11 | 6.75 | **6.51** | 7.59 | 7.01 | 6.99 | 1.38× |
| `cg_sell_jacobi` | 8.57 | 8.74 | 6.68 | **6.55** | 7.13 | 6.77 | 6.74 | 1.31× |
| `cg_sgs` | 17.27 | 17.27 | 14.96 | **14.79** | 21.84 | 14.87 | 15.32 | 1.17× |
| `cg_ic` | 17.32 | 17.37 | 15.06 | 14.94 | 22.01 | **14.82** | 15.37 | 1.17× |
| `cg_ic_fixed` | 17.43 | 17.46 | 15.18 | 15.03 | 22.15 | **14.95** | 15.49 | 1.17× |
| `cg_ic0` | 17.32 | 17.37 | 15.07 | **14.93** | 21.91 | 14.98 | 15.39 | 1.16× |
| `cg_ic0_rcm` | 13.67 | 13.69 | 12.17 | **12.12** | 16.58 | 12.43 | 12.69 | 1.13× |
| `cg_sgs_bj` | 17.32 | 17.35 | 12.49 | 12.53 | 12.68 | 12.03 | **11.94** | 1.45× |
| `cg_ic_fixed_bj` | 17.56 | 17.58 | 12.61 | 12.59 | 12.79 | 12.11 | **12.03** | 1.46× |
| `cg_ic0_bj` | 17.59 | 17.68 | 12.68 | 12.56 | 12.68 | 12.02 | **11.93** | 1.47× |
| `cg_ic0_rcm_bj` | 13.77 | 13.79 | **10.57** | 11.23 | 11.10 | 10.89 | 10.83 | 1.30× |
| `eigen_e1` (its OpenMP) | 15.64 | 15.46 | 12.17 | 11.44 | 13.08 | **10.78** | 10.92 | 1.45× |
| `eigen_e4` (its OpenMP) | 36.72 | 36.87 | 33.36 | 32.91 | 44.80 | **31.85** | 32.89 | 1.15× |

What it shows:

- **The OpenMP backend on one thread costs 1 to 2%**, the price of its chunk loop and its separate partial sums. On two threads it is already ahead.
- **The exact methods are capped by their sequential sweeps.** Only SpMV and the vector kernels run in parallel, about 45% of an iteration, so with the memory roof at 1.48 the best possible is about 1 / (0.55 + 0.45 / 1.48) ≈ 1.17. Measured: 1.13 to 1.17. On E-cores alone they get slower than sequential, because the sequential sweep then runs on a 3.4 GHz E-core instead of a 4.6 GHz P-core.
- **Block Jacobi reaches the roof per iteration**: 1.45 to 1.47 times, because everything in the iteration is parallel. Its RCM form gains less (1.30), because the sequential RCM code already ran at 26.5 GB/s, closer to the roof.
- **Eigen's parallel Jacobi scales as well as ours, but from a slower start.** Eigen parallelizes only its SpMV, so its 1.45 times takes it from 15.6 to 10.8 ms. Ours goes from 8.95 to 6.51 ms. Eigen's IC solves stay sequential, so its E4 gains 1.15 times.
- **E-cores rarely help.** Two P-cores already saturate memory. Adding the E-cores adds threads that compete for the same bandwidth, and on a 15 W processor they take power from the P-cores. The memory-bound Jacobi methods are fastest on the P-cores alone. Only the block-Jacobi methods, whose triangular sweeps also wait on dependencies within a row block, gain a little from more cores.

### Static or dynamic chunks

300 iterations, median of 3, ms per iteration:

| Method | Placement | static | dynamic |
| --- | --- | ---: | ---: |
| `cg_jacobi` | 2P+HT | 7.13 | **6.49** |
| `cg_jacobi` | P+E | 8.84 | **7.15** |
| `cg_jacobi` | all | 8.73 | **7.22** |
| `cg_sell_jacobi` | P+E | 7.64 | **7.04** |
| `cg_ic0_rcm_bj` | P+E | 11.63 | **11.17** |

Dynamic scheduling of the roughly 150 chunks wins everywhere, by up to 19%, because the threads do not run at the same speed: P-cores against E-cores, and two hyperthreads sharing one core. `set_threads` makes `dynamic,1` the default (`src/threads.cpp`). libgomp's default is the same, but LLVM's is static. Because the chunks do not depend on the thread count, dynamic scheduling does not change any result.

## 3. Block Jacobi: how many blocks

thermal2 shows why one iteration count is not enough. The residual hovers just above 1e-8 for hundreds of iterations, so the iteration that first crosses 1e-8 is decided by rounding. With 8 RCM blocks the solve crossed at iteration 665; the exact preconditioner crossed at 751, and 10 blocks at 900. That looks like block Jacobi beating the exact preconditioner, but it is not: the counts at other thresholds tell the real story. IC(0), first iteration below each threshold (2 threads, `solve --history`, tolerance 1e-9):

| Order | Blocks | Dropped | < 1e-6 | < 1e-7 | < 3e-8 | < 1e-8 | < 1e-9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RCM | 1 (exact) | 0% | 90 | 220 | 364 | 750 | 1,070 |
| RCM | 2 | 0.03% | 103 | 247 | 409 | 815 | 1,205 |
| RCM | 4 | 0.09% | 103 | 248 | 410 | 689 | 1,194 |
| RCM | 8 | 0.23% | 104 | 246 | 389 | 665 | 1,236 |
| RCM | 16 | 0.49% | 106 | 256 | 369 | 687 | 1,270 |
| RCM | 32 | 0.99% | 115 | 286 | 417 | 785 | 1,326 |
| natural | 1 (exact) | 0% | 142 | 328 | 487 | 927 | 1,612 |
| natural | 2 | 5.1% | 186 | 459 | 781 | 1,117 | 1,571 |
| natural | 8 | 11.2% | 207 | 477 | 705 | 1,007 | 1,680 |
| natural | 32 | 17.2% | 214 | 523 | 913 | 1,304 | 1,834 |

- **In RCM order, blocks cost 11 to 24% more iterations** at 1e-7 and 1e-9, rising slowly with the number of blocks. Even 2 blocks cost 12%, although they drop only 0.03% of the lower triangle: the factor of a block differs from the matching part of the whole factor, not only in the entries dropped.
- **In natural order they cost 40 to 60%** at 1e-7, as the dropped shares predicted (5 to 17%).
- **IC(0) needed no diagonal shift**, neither on the whole matrix nor on any block, so the shift is not what moves these counts.

The block count therefore stays equal to the thread count, the default: fewer blocks lose fewer iterations, and with dynamic scheduling one block per thread is enough.

## 4. Six matrices to 1e-9, 3 threads

`run_bench.py --threads 3 --pin 0,1,3 --tol 1e-9`, blocks = threads = 3, one run each. Iterations and solve seconds; **bold** marks the fastest solver per matrix and preconditioner family. Everything converged, and the true residual met the tolerance in every run.

| Solver | ecology2 | apache2 | tmt_sym | G3_circuit | thermal2 | hood |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ours-jacobi` (sequential) | 3,078 · 15.0 s | 2,384 · 10.0 s | 2,250 · 9.8 s | 1,581 · 14.8 s | 3,980 · 35.5 s | 3,370 · 20.1 s |
| `ours-omp-jacobi` | 3,078 · **12.7 s** | 2,384 · **7.5 s** | 2,243 · **7.5 s** | 1,581 · **11.3 s** | 3,976 · **25.9 s** | 3,367 · **13.7 s** |
| `eigen-E1` | 3,078 · 25.3 s | 2,384 · 14.9 s | 2,247 · 19.1 s | 1,581 · 21.1 s | 3,977 · 61.3 s | 3,362 · 22.4 s |
| `eigen-E1-omp` | 3,078 · 23.0 s | 2,384 · 13.5 s | 2,247 · 13.9 s | 1,581 · 19.2 s | 3,977 · 45.6 s | 3,362 · 16.2 s |
| `ours-sgs` (sequential) | 1,085 · 9.6 s | 1,081 · 7.4 s | 760 · 6.5 s | 659 · 9.9 s | 1,684 · 29.5 s | 1,664 · 21.0 s |
| `ours-omp-sgs` | 1,085 · 8.6 s | 1,081 · **6.7 s** | 760 · **5.1 s** | 659 · **8.8 s** | 1,684 · **25.2 s** | 1,664 · 18.3 s |
| `ours-bj-sgs` | 1,234 · **8.4 s** | 1,222 · **6.7 s** | 865 · 5.6 s | 846 · 9.6 s | 2,397 · 30.0 s | 2,481 · **18.6 s** |
| `ours-ic-fixed` (sequential) | 915 · 8.1 s | 402 · 2.8 s | 483 · 4.2 s | 393 · 5.9 s | 1,694 · 29.9 s | 677 · 8.9 s |
| `ours-omp-ic-fixed` | 915 · 7.3 s | 402 · 2.5 s | 483 · **3.3 s** | 393 · 5.2 s | 1,691 · 25.5 s | 678 · 7.9 s |
| `ours-bj-ic-fixed` | 1,016 · **6.9 s** | 430 · **2.4 s** | 534 · 3.5 s | 453 · **5.2 s** | 1,606 · **20.3 s** | 814 · **6.3 s** |
| `ours-ic0` (sequential) | 921 · 8.2 s | 508 · 3.5 s | 578 · 5.0 s | 385 · 5.8 s | 1,611 · 28.5 s | 274 · 3.5 s |
| `ours-omp-ic0` | 921 · 7.3 s | 508 · 3.1 s | 577 · **3.9 s** | 385 · **5.1 s** | 1,612 · 24.3 s | 274 · **3.0 s** |
| `ours-bj-ic0` | 1,030 · **7.0 s** | 527 · **2.9 s** | 638 · 4.1 s | 454 · 5.2 s | 1,578 · **19.8 s** | 405 · **3.0 s** |
| `ours-rcm-ic0` (sequential) | 921 · 8.3 s | 391 · 2.8 s | 588 · 5.3 s | 499 · 7.5 s | 1,071 · 14.8 s | 167 · 2.0 s |
| `ours-omp-rcm-ic0` | 921 · **7.5 s** | 391 · **2.6 s** | 588 · **4.2 s** | 499 · **6.8 s** | 1,070 · **13.1 s** | 168 · **1.8 s** |
| `ours-bj-rcm-ic0` | 1,057 · 7.8 s | 547 · 3.3 s | 659 · 4.4 s | 584 · 7.4 s | 1,219 · 13.8 s | 263 · 2.1 s |
| `eigen-E4` | 914 · 18.8 s | 619 · 9.1 s | 727 · 14.0 s | 393 · 12.7 s | 1,965 · 73.3 s | 911 · 14.6 s |
| `eigen-E4-omp` | 914 · 18.2 s | 619 · 8.8 s | 727 · 12.4 s | 393 · 12.2 s | 1,965 · 65.4 s | 911 · 12.4 s |

Fastest overall per matrix, sequential against parallel:

| Matrix | Fastest sequential | Fastest parallel | Speedup |
| --- | --- | --- | ---: |
| ecology2 | `ours-ic-fixed` 8.1 s | `ours-bj-ic-fixed` 6.9 s | 1.18× |
| apache2 | `ours-ic-fixed` 2.75 s | `ours-bj-ic-fixed` 2.41 s | 1.14× |
| tmt_sym | `ours-ic-fixed` 4.24 s | `ours-omp-ic-fixed` 3.29 s | 1.29× |
| G3_circuit | `ours-ic0` 5.79 s | `ours-omp-ic0` 5.11 s | 1.13× |
| thermal2 | `ours-rcm-ic0` 14.81 s | `ours-omp-rcm-ic0` 13.06 s | 1.13× |
| hood | `ours-rcm-ic0` 2.02 s | `ours-omp-rcm-ic0` 1.76 s | 1.15× |

Iterations to each threshold, from the same runs (`scripts/iterations_at.py results/i5-1335U-linux/parallel/solutions-t3`), confirm the cost of 3 blocks: at 1e-7, 5 to 56% more iterations in natural order, and 13% (thermal2) to 110% (apache2: 99 → 208) more in RCM order. RCM's slabs couple little on a 2D mesh like thermal2, but on apache2 (3D) and hood (49 entries per row) a slab of a third of the rows still touches its neighbours across a wide front. On thermal2 at 1e-8 and 1e-9 the counts are again decided by the plateau of section 3.

## 5. VTune: the parallel methods

`scripts/profile_method.sh` with a CPU list, full solves on thermal2: 3 threads on CPUs 0, 1 and 3 (`-t3`), or 11 on every CPU this shell could use (`-t11`). The sequential rows are the optimized profiles of `results/i5-1335U-linux/vtune-methods/optimized`. Reports: `results/i5-1335U-linux/vtune-methods/parallel/`; VTune results to open in the GUI: `~/p08/vtune-methods/parallel/`.

| Profile | ms per iteration | Logical CPUs busy (of 12) | Spin time | CPI | Bad speculation | Memory bound | DRAM GB/s, average | Time DRAM-bandwidth bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cg_jacobi`, sequential | 9.01 | 1.0 | 0 | 0.59 | 0.0% | 39.4% | 24.4 | 99.5% |
| `cg_jacobi-t3` | 6.59 | 2.93 | 0.005 s | 0.84 | 0.4% | 42.5% | **32.8** | 100% |
| `cg_jacobi-t11` | 7.30 | **9.55** | 0.055 s | 2.02 | 0.3% | 65.1% | 33.1 | 99.8% |
| `cg_ic0_rcm`, sequential | 13.68 | 1.0 | 0 | 0.41 | 7.9% | 18.7% | 26.5 | 99.8% |
| `cg_ic0_rcm-t3` (exact) | 12.01 | 1.76 | 0 | 0.60 | 6.8% | 29.3% | 30.2 | 99.8% |
| `cg_ic0_rcm_bj-t3` | 10.91 | 2.77 | 0 | 0.86 | 4.4% | 39.1% | 32.9 | 100% |
| `cg_ic0_rcm_bj-t11` | 10.81 | **9.93** | 0.015 s | 1.92 | 2.0% | 64.1% | **34.0** | 99.8% |

What VTune confirms:

- **The CPU utilization moves right.** Sequential code keeps 1 logical CPU busy. With 11 threads, `cg_jacobi` keeps 9.5 busy and `cg_ic0_rcm_bj` 9.9. The exact `cg_ic0_rcm` keeps only 1.76 of its 3 threads busy: the other threads have nothing to do during the sequential sweeps, which is Amdahl's law seen directly. The utilization histogram itself appears only in the GUI (Hotspots → Summary); the text report gives its average.
- **Memory is the limit, in every profile.** The DRAM bandwidth rises from 24.4 to 32.8 GB/s for Jacobi and from 26.5 to 34.0 GB/s for RCM block Jacobi, close to the 34 to 35 GB/s VTune saw as the observed maximum and to STREAM's 37.5. VTune counts 99.8 to 100% of the time as DRAM-bandwidth bound. VTune's "platform maximum" of 25 GB/s is its own estimate from one core, and the threads exceed it.
- **Threads hardly wait for each other.** Spin time, the time spent in OpenMP barriers, is 0.005 to 0.055 s of a 10 to 17 s solve, under 0.4%. The fixed chunks and dynamic scheduling keep the threads balanced.
- **CPI and memory bound rise with threads, as expected.** At 11 threads each instruction waits longer, because 11 threads share the bandwidth that 3 already use up: CPI 2.0 and memory bound 64 to 65%. The work per instruction has not changed; the waiting has been spread over more cores. This is why 3 threads are as fast as 11, or faster, for Jacobi.
- **Bad speculation stays low**: 0.3 to 0.4% for Jacobi (0.0% sequential) and 2.0 to 4.4% for RCM block Jacobi (7.9% sequential). These are shares of pipeline slots: as memory stalls take a larger share with more threads, every other share, bad speculation included, gets smaller.

## 6. What it means

- **On this laptop, memory decides.** Every method is within reach of a 1.48 times roof, the parallel Jacobi methods come within 7 to 12% of it, and the best total speedups are 1.13 to 1.29 times.
- **Exact or block Jacobi: neither wins everywhere here.** Block Jacobi's iterations are 1.2 to 1.25 times faster than the exact parallel method's, and are paid for with 5 to 110% more of them. In natural order, block Jacobi was the faster form on five of the six matrices for the corrected IC and on three for IC(0); with RCM the exact form won on all six, and the exact RCM form is the fastest method overall on thermal2 and hood.
- **On a machine with more memory bandwidth, block Jacobi pulls ahead.** The exact methods are capped near 1.17 times by their sequential sweeps, on any machine. Block Jacobi parallelizes everything, so its per-iteration speedup grows with the roof, while its iteration cost depends only on the number of blocks. With 4 or more times the bandwidth, a typical server, it would win clearly.
- **Our methods stay well ahead of Eigen's at the same thread count.** Our Jacobi is 1.7 to 1.9 times faster than Eigen's parallel E1 (1.18 times on hood), and our fastest IC-family solve is 2.4 to 7 times faster than Eigen's parallel E4.

## 7. Did we hit the ceiling?

`build/release/roofline` (`apps/roofline.cpp`) counts the bytes each kernel of a Jacobi iteration must move and times it, next to simple streams over arrays of the same size. The bytes count each array once, plus the extra read the processor makes of a line before writing into it, unless it is written with streaming stores. Full output: `results/i5-1335U-linux/parallel/roofline-thermal2.log`.

What memory delivers with 3 or more threads, in real traffic (GB/s):

| Stream | 3 threads | 11 threads |
| --- | ---: | ---: |
| read | 34.3 | 34.2 |
| copy, normal stores (read + write-allocate read + write) | 33.7 | 36.7 |
| copy, streaming stores (read + write) | 33.1 | 33.4 |

**Yes, the ceiling is reached.** A Jacobi iteration on thermal2 moves 211 MB. At 6.41 ms on 3 threads that is 32.9 GB/s, 96% of the read rate; VTune measured 32.8 GB/s of actual DRAM traffic. The SpMV alone runs at 30 to 33 GB/s.

What one iteration's 211 MB are:

| | MB | Share |
| --- | ---: | ---: |
| matrix values | 58.8 | 28% |
| column indices | 29.4 | 14% |
| row pointers | 4.9 | 2% |
| vectors: 12 passes over 9.8 MB | 117.8 | 56% |

So the only room left is fewer bytes. Two changes did that, and both are in the OpenMP backend now:

| Change | What it saves | Measured, interleaved runs on thermal2 |
| --- | --- | --- |
| **Streaming stores for the SpMV output** q, on 2 or more threads | the write-allocate read of q: 1 of 13 vector passes, 9.8 MB | `cg_jacobi` 6.42 → 6.25 ms on 3 threads (2.6%), 6.84 → 6.61 ms on 11 (3.4%); `cg_ic0_rcm` 3 threads 2.6%; `cg_ic0_rcm_bj` 2 threads 2.0%. On 1 thread 3 to 4% slower, so 1 thread keeps normal stores. |
| **16-bit column offsets** (DA-CSR, paper 04) when every \|column − row\| < 2^15 | half of the column bytes: 17 MB per SpMV of thermal2's A | `cg_ic0_rcm` 3 threads 3.0%; `cg_ic0_rcm_bj` 2.1% on 2 threads, 4.4% on 11. RCM order fits on all six matrices; natural order on ecology2, apache2 and tmt_sym, not on thermal2, G3_circuit or hood (bandwidth up to 1.2 million). |

Neither changes a single result bit: stores do not change values, and the offset kernel sums in the same order. A re-run of the scaling sweep with both (`scaling-thermal2-v2.csv`) gives `cg_jacobi` 6.41 ms (was 6.51), `cg_ic0_rcm` 11.77 (was 12.12) and `cg_ic0_rcm_bj` 10.49 (was 10.57) at their best placements. The interleaved A/B runs above measure the gain more reliably, because the two sweeps ran hours apart.

What could still move fewer bytes, by estimate, none done yet:

| Idea | Saves per iteration | Cost |
| --- | --- | --- |
| 16-bit offsets in the triangular factor too (RCM methods) | about 14 MB of about 330 MB, ~4% | the padded-block kernel and its zero slot need rewriting |
| Fold `p = r + βp` into the next SpMV, through q = A r + β q | 1 vector pass and one sweep, ~4% for Jacobi | changes CG's arithmetic: q drifts from A p by rounding, so iteration counts move |
| Read Jacobi's weights d only near convergence | 1 vector pass, ~4% for Jacobi | the stopping test then needs bounds from min and max of d |
| Matrix powers or s-step CG (paper 16) | the matrix read once for several iterations | a different solver, with its own stability problems |

Together the first three might give 10% more, after which the vectors (10 passes left) and the matrix itself are the floor. Past that, only a machine with more memory bandwidth goes faster.

## 8. Not done, and why

- **Level scheduling** (an exact parallel sweep): thermal2 has 1,239 levels, and 7,391 in RCM order. At 1.4 to 5 µs per barrier, it would spend 3.5 to 12 ms per iteration in barriers. The [plan](../openmp-plan.md), section 3, has the numbers.
- **ABMC and multicolouring** (plan, phase 4): they change M and scatter rows, and on this machine they hit the same memory roof as block Jacobi. They could only add iterations.
- **MKL as a second reference**: it needs several GB of a nearly full disk, and its SpMV is capped by the same roof. Eigen's OpenMP is the reference.
- **A persistent parallel region**: a fork and join costs 3 to 10 µs, against 6 to 18 ms per iteration, so about 0.1%.

## 9. Reproduce

```bash
cmake --preset release -DCMAKE_CXX_COMPILER=g++ && cmake --build build/release
R=results/my-machine/parallel; T=~/p08/data/thermal2.mtx
python3 scripts/thread_sweep.py placements
python3 scripts/thread_sweep.py stream --out $R/stream-placements.csv
python3 scripts/thread_sweep.py methods --matrix $T --maxit 300 --repeat 3 --out $R/scaling-thermal2.csv \
    --methods cg_jacobi,cg_sell_jacobi,cg_sgs,cg_ic,cg_ic_fixed,cg_ic0,cg_ic0_rcm,cg_sgs_bj,cg_ic_fixed_bj,cg_ic0_bj,cg_ic0_rcm_bj,eigen_e1,eigen_e1_omp,eigen_e4,eigen_e4_omp
python3 scripts/thread_sweep.py methods --matrix $T --methods cg_jacobi,cg_sell_jacobi,cg_ic0_rcm_bj \
    --placements 2P+HT,P+E,all --schedule static,dynamic --out $R/schedule-thermal2.csv
python3 scripts/thread_sweep.py methods --matrix $T --methods cg_ic0_rcm_bj,cg_ic0_bj --placements 2P \
    --blocks 2,4,8,16,32 --maxit 0 --repeat 1 --out $R/blocks-thermal2.csv
python3 scripts/run_bench.py --build build/release --data-dir ~/p08/data --maxit 30000 --tol 1e-9 --repeat 1 --warmup 0 \
    --threads 3 --pin 0,1,3 --matrices ecology2,apache2,tmt_sym,G3_circuit,thermal2,hood \
    --solvers ours-jacobi,ours-omp-jacobi,eigen-E1,eigen-E1-omp,ours-sgs,ours-omp-sgs,ours-bj-sgs,ours-ic-fixed,ours-omp-ic-fixed,ours-bj-ic-fixed,ours-ic0,ours-omp-ic0,ours-bj-ic0,ours-rcm-ic0,ours-omp-rcm-ic0,ours-bj-rcm-ic0,eigen-E4,eigen-E4-omp \
    --solutions $R/solutions-t3 --compare same-precond --out $R/accuracy-t3.csv
python3 scripts/iterations_at.py $R/solutions-t3
python3 scripts/plot_scaling.py $R/scaling-thermal2.csv $R/stream-placements.csv speedup-per-iteration.png
OMP_PLACES="{0},{1},{3}" OMP_PROC_BIND=close taskset -c 0,1,3 build/release/roofline --matrix $T --threads 3
source /opt/intel/oneapi/setvars.sh
scripts/profile_method.sh cg_jacobi $T results/my-machine/vtune-parallel ~/p08/vtune-methods/parallel 0,1,3
BLOCKS=11 scripts/profile_method.sh cg_ic0_rcm_bj $T results/my-machine/vtune-parallel ~/p08/vtune-methods/parallel 0,1,3-11
```
