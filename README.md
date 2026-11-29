# P08: Sparse Linear Systems Solver

An FP64 conjugate gradient solver with CSR or SELL-C-σ storage and Jacobi, symmetric Gauss-Seidel or incomplete Cholesky preconditioning, sequential or parallel with OpenMP, benchmarked against Eigen. How it is parallelized, and why: [the OpenMP plan](docs/openmp-plan.md). How it works: [solver flow](docs/solver-flow.md) and [benchmark flow](docs/benchmark-flow.md). Measurements: [docs/results](docs/results).

## Install

Clone with the Eigen submodule:

```bash
git clone --recurse-submodules <repo-url>
```

If you already cloned without it, run `git submodule update --init`.

Install the tools on Linux or WSL2:

```bash
sudo apt install g++ cmake ninja-build python3
```

Without `sudo`, use a private virtual environment:

```bash
python3 -m venv ~/.local/share/p08-tools
~/.local/share/p08-tools/bin/pip install cmake ninja
export PATH="$HOME/.local/share/p08-tools/bin:$PATH"
```

## Build and test

```bash
cmake --preset debug             # address and undefined-behaviour sanitizers
cmake --build build/debug
ctest --test-dir build/debug --output-on-failure

cmake --preset release -DCMAKE_CXX_COMPILER=g++  # use the actual GCC binary, e.g. g++-14 on macOS
cmake --build build/release
```

On WSL2, keep the build tree and matrices in the Linux filesystem, because `/mnt/c` file access is slow. Add `-B ~/p08/build/debug` to the preset command and use that path in the next two commands.

To build only the solver, without Eigen and the benchmarks, run `cmake --build build/release --target solve`.

For a profiler such as Intel VTune or `perf`, use the `profile` preset: the release flags plus symbols and frame pointers, so the profiler can name functions and source lines.

```bash
cmake --preset profile -DCMAKE_CXX_COMPILER=g++
cmake --build build/profile --target solve bench_cg
```

Each method (the nine sequential ones and the six parallel ones added with OpenMP) has its own executable with its own `main` (`apps/methods`), so VTune profiles one method at a time and sees none of the others' code. They are built into `build/profile/methods`:

| Executable | Method |
| --- | --- |
| `cg_jacobi` | CG + Jacobi, CSR |
| `cg_sell_jacobi` | CG + Jacobi, SELL-8-256 |
| `cg_sgs` | CG + symmetric Gauss-Seidel |
| `cg_ic` | CG + incomplete Cholesky as Eigen computes it |
| `cg_ic_fixed` | the same with Eigen's two bugs corrected |
| `cg_ic0` | CG + IC(0) |
| `cg_ic0_rcm` | CG + IC(0) on the RCM-reordered matrix |
| `eigen_e1` | Eigen's CG + Jacobi |
| `eigen_e4` | Eigen's CG + incomplete Cholesky |
| `cg_sgs_bj` | CG + block-Jacobi symmetric Gauss-Seidel |
| `cg_ic_fixed_bj` | CG + block-Jacobi incomplete Cholesky, bugs corrected |
| `cg_ic0_bj` | CG + block-Jacobi IC(0) |
| `cg_ic0_rcm_bj` | CG + block-Jacobi IC(0) on the RCM-reordered matrix |
| `eigen_e1_omp` | Eigen's CG + Jacobi with Eigen's OpenMP |
| `eigen_e4_omp` | Eigen's CG + incomplete Cholesky with Eigen's OpenMP |

Without `--threads`, each of our methods runs the sequential code. `--threads N` runs it on the OpenMP backend with N threads; the triangular sweeps of `cg_sgs`, `cg_ic`, `cg_ic_fixed`, `cg_ic0` and `cg_ic0_rcm` stay sequential, so their preconditioner is unchanged. The `_bj` methods cut the rows into `--blocks` blocks (by default the thread count), each with its own preconditioner, and run the blocks in parallel; the coupling between blocks is dropped, which costs some iterations. `eigen_e1` and `eigen_e4` stay sequential; their `_omp` counterparts run Eigen's own parallel SpMV on `--threads` threads.

VTune starts paused and each executable resumes it only for its iterations, through VTune's ITT library, so reading the matrix and building the preconditioner stay out of the numbers. The kernel must first let VTune read the processor's counters, and Intel's sampling driver must be loaded; `boot-script --install` loads it at every boot:

```bash
source /opt/intel/oneapi/setvars.sh
sudo sysctl kernel.perf_event_paranoid=0 kernel.kptr_restrict=0 kernel.yama.ptrace_scope=0
sudo /opt/intel/oneapi/vtune/latest/sepdk/src/insmod-sep -g "$(id -gn)"   # Intel's sampling driver
cmake --build build/profile --target methods
scripts/profile_method.sh cg_ic0 ~/p08/data/thermal2.mtx results/my-machine/vtune   # one method
scripts/profile_vtune.sh ~/p08/data/thermal2.mtx results/my-machine/vtune           # the nine sequential ones, one by one
python3 scripts/vtune_table.py results/before results/after                           # before -> after
```

The VTune result folders go to `~/p08/vtune-methods`; open one from `vtune-gui` with **Open Result…** and its `.vtune` file (VTune 2026.6 ignores a result path given on the command line). Screenshots of every method's views, before and after, are in `results/i5-1335U-linux/vtune-methods/screenshots`. What the per-method profiles showed, and what was optimized because of them, is in [profiling po metodama](docs/profiling-po-metodama.md) (in Bosnian). The earlier profile of the shared `solve` binary is in [the VTune results](docs/results/vtune-i5-1335U-linux.md).

## Run in parallel

Bind one OpenMP thread to each logical CPU you choose. `scripts/thread_sweep.py placements` lists this machine's P-cores and E-cores and the placements built from them:

```bash
OMP_PLACES="{0},{2}" OMP_PROC_BIND=close build/release/methods/cg_jacobi --matrix ~/p08/data/thermal2.mtx --threads 2
build/release/solve --matrix ~/p08/data/thermal2.mtx --precond ic0 --order rcm --threads 4 --blocks 4
python3 scripts/thread_sweep.py stream --build build/release --out results/my-machine/stream-placements.csv
python3 scripts/thread_sweep.py methods --build build/release --matrix ~/p08/data/thermal2.mtx \
    --methods cg_jacobi,cg_ic0_rcm_bj --maxit 300 --repeat 3 --out results/my-machine/scaling-thermal2.csv
```

Every sum is added in a fixed order of row chunks, so a solve gives bitwise the same answer with any number of threads. `build/release/roofline --matrix M --threads N` shows how close each kernel of an iteration runs to what the memory can deliver. `run_bench.py --threads N --pin 0,2,4-11` runs the parallel benchmark solvers (`ours-omp-*`, `ours-bj-*`, `eigen-E1-omp`, `eigen-E4-omp`), and `profile_method.sh METHOD MATRIX DIR RAW 0,2,4-11` profiles a method on those CPUs. Results and explanations: [docs/results/openmp-i5-1335U-linux.md](docs/results/openmp-i5-1335U-linux.md); a guide for presenting them, in Bosnian: [docs/vodic-prezentacija-paralelizacija.md](docs/vodic-prezentacija-paralelizacija.md).

## Run the solver

```bash
build/release/solve --matrix poisson3d:100 --precond jacobi
build/release/solve --matrix poisson3d:100 --precond ic
build/release/solve --matrix path/to/ldoor.mtx --tol 1e-8 --maxit 5000 --out x.txt
build/release/solve --matrix path/to/A.mtx --rhs b.txt --out x.txt
build/release/solve --matrix poisson3d:100 --format sell --chunk 8 --sigma 256
build/release/solve --matrix path/to/ldoor.mtx --precond ic0 --order rcm
```

The matrix must be symmetric positive definite. `--precond` is `none` (the default), `jacobi`, `sgs` (symmetric Gauss-Seidel), `ic` (incomplete Cholesky, Eigen's operation for operation), `ic-fixed` (the same with Eigen's two bugs corrected) or `ic0` (incomplete Cholesky that keeps exactly the matrix's own pattern). Without `--rhs`, the solver uses b = A·1. A `--rhs` file holds exactly n numbers separated by whitespace. `--problem random` instead uses the right-hand side the benchmarks use. `--history h.txt` writes ‖r‖ / ‖b‖ before the first iteration and after each one, one value per line. `--format sell` stores the matrix as SELL-C-σ instead of CSR: chunks of C rows (4, 8, 16 or 32), sorted by length inside windows of σ rows; the output shows how much padding that adds. `--order rcm` first renumbers the unknowns by reverse Cuthill-McKee, which pulls the non-zeros towards the diagonal; the answer is written in the file's original order. `--threads N` solves on the OpenMP backend with N threads, and `--blocks B` uses the block-Jacobi form of `sgs`, `ic`, `ic-fixed` or `ic0` with B blocks.

The exit status is 0 if the solve converged and its true residual was verified, 2 if it did not converge, and 1 for invalid input.

## Run everything from the browser

Start the page where the solver builds, on Linux, WSL2 or macOS, and open the address it prints, http://localhost:8008/ by default. On WSL2, open it in your Windows browser.

```bash
python3 ui/server.py
```

The Run tab runs the steps below with your settings and shows each exact command. Its One matrix box runs the speed or accuracy step on a single matrix and saves the CSV as `results/NAME/one-MATRIX-TEST.csv`, apart from the full results, and an accuracy run also saves its solution pictures in `results/NAME/one-solutions/`. The Results tab charts every machine in `results/`, the Matrices tab draws the non-zero pattern of each test matrix, and the Demo tab solves one problem with our solver and with Eigen. Use `--port` to pick another port. The page answers only on this computer.

## Run the benchmarks

Plug in the charger and close other applications first. `run_bench.py` refuses to run on battery unless you pass `--allow-battery`.

1. Download the test matrices. If this prints `FAILED`, download the Matrix Market file from the printed page by browser and save it as `~/p08/data/NAME.mtx`:

    ```bash
    python3 scripts/download_matrices.py --data-dir ~/p08/data
    ```

2. Set the output folder, replacing `my-machine` with a short name for your computer:

    ```bash
    R=results/my-machine
    ```

3. Measure speed, which takes about 20 minutes. Each solver runs 100 iterations, and every matrix must come in at 1.05 times Eigen's time or less:

    ```bash
    python3 scripts/run_bench.py --build build/release --data-dir ~/p08/data --mode fixed --maxit 100 --repeat 11 \
        --solvers eigen-E0,ours,eigen-E1,ours-jacobi --out $R/g1-real.csv
    python3 scripts/summarize.py $R/g1-real.csv --metric iteration --gate eigen-E0=ours --gate eigen-E1=ours-jacobi
    ```

4. Measure accuracy, which takes about an hour. Each solver runs until it converges or reaches the limit, on the six smaller matrices, with every preconditioner. Each of ours that has an Eigen counterpart must meet the tolerance in Eigen's iteration count within 1%, or fewer:

    ```bash
    python3 scripts/run_bench.py --build build/release --data-dir ~/p08/data --maxit 30000 --repeat 3 --warmup 0 \
        --matrices ecology2,apache2,tmt_sym,G3_circuit,thermal2,hood \
        --solvers eigen-E1,ours-jacobi,ours-sell-jacobi,ours-sgs,eigen-E4,ours-ic,ours-ic-fixed,ours-ic0 \
        --solutions $R/solutions --compare same-precond --out $R/g1-real-solve.csv
    python3 scripts/summarize.py $R/g1-real-solve.csv --solutions $R/solutions \
        --gate eigen-E1=ours-jacobi --gate eigen-E1=ours-sell-jacobi --gate eigen-E4=ours-ic
    ```

    `--solutions` saves, for each matrix, how far our answer is from its Eigen counterpart's and from the true answer, and how the residual fell iteration by iteration, as `$R/solutions/MATRIX.json`. The Results tab draws the differences. The gate reads the residuals: more iterations than Eigen still pass as `VERIFIED (plateau)` when our residual at Eigen's stopping iteration was within 5% of the tolerance, because rounding then decides who crosses the line first.

5. Check the answers against SciPy, which needs `pip install scipy`:

    ```bash
    python3 scripts/check_against_scipy.py --build build/release --matrix ~/p08/data/apache2.mtx
    ```

6. Sweep the SELL-C-σ settings, which takes about 15 minutes. It times the matrix-vector product for each chunk size C and sorting window σ against CSR, and prints the padding, the time ratio and the number of products after which converting to SELL has paid off:

    ```bash
    python3 scripts/sweep_sell.py --build build/release --data-dir ~/p08/data --out $R/sell-sweep.csv
    ```

Use a new CSV file for each measurement, because a CSV from a different commit or machine is rejected rather than pooled. The full set of commands is in [the results document](docs/results/g1-i5-1335U-wsl2.md).
