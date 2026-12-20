#!/usr/bin/env python3
"""Compares our Cholesky with Eigen on every matrix in a folder, sequentially and in parallel.

  Eigen, one thread      every sparse Cholesky it offers here: its own SimplicialLLT and SimplicialLDLT, and
                         through its interfaces, if the build has them, CHOLMOD (CholmodDecomposition) and
                         Intel MKL (PardisoLLT), both with their own ordering and with minimum degree
  Eigen, more threads    the libraries, MKL also with its parallel ordering. Eigen's own two have no parallel
                         version
  ours                   the same solver with 1, 2, 4, ... threads up to the physical cores

With --cg it compares the iterative method of the earlier phases instead, into cg.csv: Eigen's ConjugateGradient
with the Jacobi preconditioner and with its IncompleteCholesky, ours with the same Jacobi preconditioner, and ours
with IC(0) after reverse Cuthill-McKee, the preconditioner that solves the most of these matrices, once whole and
once as one block per thread. All of them go to a relative residual of 1e-10, with the same thread counts.

How it measures:
  - Every combination runs in its own process, so a crash or a solver's memory cannot affect another.
  - All get the same matrix, right-hand side, number type and compiler flags. Time is split into analysis,
    factorization and solve. Each solver finds the matrix in its own format, so no time goes into copying it.
  - The repeats are split into two passes over the solvers, the second in reverse order. A machine that slows
    down during the run shows as a difference between the passes, and the table marks it.
  - Threads are bound to cores, one per physical core as long as there are enough.
  - The C library gives all of them 2 MB memory pages and keeps freed memory for the next repeat (MEMORY). Our
    solver asks for such pages itself and the libraries do not, so without this a part of the difference would
    come from the operating system.
  - A solver expected not to fit in memory is skipped, and its row says how much it needs.
  - On a processor that is not Intel's, CHOLMOD also runs with the BLAS that comes with Eigen, in case MKL is slow
    there.

--full is the measurement for the report. It repeats small matrices more often, leaves out solvers that would take
hours on the largest ones, and can be stopped: started again, it continues with the matrices that are missing.
With --cg it leaves out the matrices with more than 20 million non-zeros, where a solve takes minutes and the
whole comparison hours; --matrices measures them anyway.

Every repeat is one row of the CSV, appended. scripts/comparison_table.py prints the table again at any time.

Example:
  python3 scripts/compare.py --build build/release --data-dir data --quick
"""
import argparse
import collections
import csv
import io
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import comparison_table  # noqa: E402
import run_bench  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIRECT_SOLVERS = ["eigen-simplicial", "eigen-ldlt", "eigen-cholmod", "eigen-cholmod-md", "eigen-pardiso",
                  "eigen-pardiso-md", "eigen-pardiso-pnd", "ours-cholesky"]
# The same solver with its dense kernels from the BLAS that comes with Eigen instead of MKL's, which Intel writes for
# its own processors. The build makes that library, and the benchmark gets it preloaded.
EIGEN_BLAS = {"eigen-cholmod-eb": "eigen-cholmod", "eigen-cholmod-md-eb": "eigen-cholmod-md"}
EIGEN_BLAS_LIBRARY = "libeigen_blas.so"
CG_SOLVERS = ["eigen-cg", "eigen-cg-ic", "ours-cg", "ours-cg-ic0", "ours-cg-bj"]
# With --cg --full: repeats, and the time above which a solve is not repeated more than LONG_REPEATS times in all.
CG_REPEATS = 4
CG_LONG_RUN_S = 10
CG_MAX_NNZ = 20_000_000
ONE_THREAD_ONLY = {"eigen-simplicial", "eigen-ldlt"}
MORE_THREADS_ONLY = {"eigen-pardiso-pnd"}  # with one thread it does what eigen-pardiso does
MEMORY = ("glibc.malloc.hugetlb=1:glibc.malloc.trim_threshold=4000000000:"
          "glibc.malloc.mmap_threshold=2000000000")
PASSES = 2
LONG_RUN_S = 60  # a solve longer than this is repeated LONG_REPEATS times instead of --repeat
LONG_REPEATS = 3
# A direct solver's memory is estimated from an analysis, plus this margin. On the suite our own estimate was
# at most 10% low. It also stands for Eigen's own two, which use the same kind of ordering and took less than
# ours everywhere. The libraries order in their own way, so they are asked themselves.
MEMORY_MARGIN = 1.2
LIBRARIES = {"eigen-pardiso": "mkl_version", "eigen-pardiso-md": "mkl_version", "eigen-pardiso-pnd": "mkl_version",
             "eigen-cholmod": "cholmod_version", "eigen-cholmod-md": "cholmod_version",
             "eigen-cholmod-eb": "cholmod_version", "eigen-cholmod-md-eb": "cholmod_version"}
# With --full: {operations in our factorization up to which: repeats}, and the rest of the limits. A solver that only
# has minimum degree needs several times as many on a matrix as large as that, and Eigen's own two do about 2 billion
# a second, so a single solve with them could take hours.
FULL_REPEATS = ((1e9, 40), (1e12, 4), (float("inf"), 2))
HUGE = 1e12
NOT_FOR_HUGE = {"eigen-simplicial", "eigen-ldlt", "eigen-cholmod-md", "eigen-cholmod-md-eb", "eigen-pardiso-md"}


def read_text(path):
    try:
        return pathlib.Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return ""


def cpu_order(allowed, base="/sys/devices/system/cpu"):
    """(CPUs in the order threads should take them, number of physical cores): one CPU of every core first,
    the fastest cores before the slower ones of a hybrid processor, then the cores' second CPUs."""
    cores = {}
    for cpu in sorted(allowed):
        siblings = read_text(f"{base}/cpu{cpu}/topology/thread_siblings_list") or str(cpu)
        cores.setdefault(siblings, []).append(cpu)

    def speed(cpus):
        text = read_text(f"{base}/cpu{cpus[0]}/cpufreq/cpuinfo_max_freq")
        return int(text) if text.isdigit() else 0

    ordered = sorted(cores.values(), key=lambda cpus: (-speed(cpus), cpus[0]))
    depth = max(len(cpus) for cpus in ordered)
    return [cpus[level] for level in range(depth) for cpus in ordered if level < len(cpus)], len(ordered)


def default_threads(cores):
    counts = [1]
    while counts[-1] * 2 < cores:
        counts.append(counts[-1] * 2)
    return counts if cores == 1 else counts + [cores]


def machine_name(cpu_model):
    """'13th Gen Intel(R) Core(TM) i5-1335U' -> 'i5-1335U'."""
    name = re.sub(r"\((R|TM)\)|@.*|\bwith Radeon\b.*|\b\d+th Gen\b|\b\d+-Core\b|\b(Intel|AMD|Core|CPU|Processor)\b",
                  " ", cpu_model)
    return re.sub(r"[^A-Za-z0-9.-]+", "-", name).strip("-") or "masina"


def matrix_files(data_dir):
    """{name: path} of every matrix in the folder, the smallest file first."""
    paths = [p for p in pathlib.Path(data_dir).glob("*") if p.suffix in (".mtx", ".txt") and p.is_file()]
    return {display_name(p): str(p) for p in sorted(paths, key=lambda p: (p.stat().st_size, p.name))}


def display_name(path):
    """As hpd_display_name in C++: the file's name without its ending and without '_complex'."""
    return pathlib.Path(path).stem.removesuffix("_complex")


def available_bytes():
    """Memory that can be used without swapping, or None if it cannot be read."""
    match = re.search(r"^MemAvailable:\s+(\d+) kB", read_text("/proc/meminfo"), re.MULTILINE)
    return int(match.group(1)) * 1024 if match else None


def name_values(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


def exit_reason(returncode, stderr):
    message = stderr.strip().splitlines()[-1] if stderr.strip() else ""
    if returncode < 0:
        name = signal.Signals(-returncode).name
        hint = ", vjerovatno nedostatak memorije" if name == "SIGKILL" else ""
        return f"program je pao ({name}{hint})"
    return message or f"izlazni kod {returncode}"


class Runner:
    def __init__(self, args, cpus):
        self.binary = os.path.join(args.build, "bench_direct")
        self.eigen_blas = os.path.abspath(os.path.join(args.build, EIGEN_BLAS_LIBRARY))
        self.cpus = cpus
        self.bind = not args.no_pin
        self.timeout = args.timeout

    def run(self, *options, solver=None, threads=1, binary=None):
        """Runs bench_direct, or another program of the build. Returns (stdout, None), or (what it printed so
        far, why it stopped)."""
        command = [binary or self.binary, *map(str, options), "--threads", str(threads)]
        if solver is not None:
            command += ["--solver", EIGEN_BLAS.get(solver, solver)]
        env = dict(os.environ)
        if self.bind and threads <= len(self.cpus):
            cpus = ",".join(map(str, self.cpus[:threads]))
            env = run_bench.thread_environment(cpus, threads)
            command = [*run_bench.pin_prefix(cpus), *command]
        env.setdefault("GLIBC_TUNABLES", MEMORY)
        if solver in EIGEN_BLAS:
            env["LD_PRELOAD"] = self.eigen_blas
        try:
            done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=self.timeout)
        except subprocess.TimeoutExpired as error:
            partial = error.stdout or ""
            if isinstance(partial, bytes):
                partial = partial.decode(errors="replace")
            return partial, f"prekinuto nakon {self.timeout:g} s"
        # 2 means the solver gave up, and its row says why.
        return done.stdout, None if done.returncode in (0, 2) else exit_reason(done.returncode, done.stderr)


def skip_reason(solver, peak_bytes, input_mb, available):
    """Why the solver should not be started on this matrix, or None."""
    if solver in CG_SOLVERS or available is None:
        return None
    need = float(peak_bytes) * MEMORY_MARGIN + float(input_mb) * 1e6
    if need <= available:
        return None
    return f"treba oko {need / 1e9:.1f} GB memorije, slobodno je {available / 1e9:.1f} GB"


def default_solvers(cpu_model, cg):
    if cg:
        return list(CG_SOLVERS)
    return DIRECT_SOLVERS + ([] if "Intel" in cpu_model else list(EIGEN_BLAS))


def full_repeats(flops):
    return next(count for limit, count in FULL_REPEATS if flops <= limit)


def finished_matrices(out, commit, jobs):
    """The matrices that a single run of this version of the code has measured with every solver and thread count in
    jobs, ours with as many repeats as --full asks for. A short comparison made earlier does not count."""
    runs = {}
    for row in comparison_table.load(out) if out.exists() else ():
        if row["git_commit"] == commit:
            runs.setdefault((row["matrix"], row["run_id"]), []).append(row)
    finished = set()
    for (matrix, _), rows in runs.items():
        repeats = collections.Counter((row["solver"], int(row["threads"])) for row in rows)
        flops = max(float(row["flops"] or 0) if row["solver"] == "ours-cholesky" else 0.0 for row in rows)
        if all(repeats[job] >= (full_repeats(flops) if job[0] == "ours-cholesky" else 1) for job in jobs):
            finished.add(matrix)
    return finished


def parse_arguments():
    known_solvers = DIRECT_SOLVERS + list(EIGEN_BLAS) + CG_SOLVERS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default=str(ROOT / "build" / "release"), help="folder holding bench_direct")
    parser.add_argument("--data-dir", default=str(ROOT / "data"), help="every .mtx and .txt file in it is a matrix")
    parser.add_argument("--out", default=None,
                        help="CSV to append to; default results/<machine>/poredjenje.csv, with --cg cg.csv")
    parser.add_argument("--quick", action="store_true", help="only the matrices of the assignment, pegase_* (suite.json)")
    parser.add_argument("--matrices", default=None,
                        help="comma-separated: names from the folder, file paths, or specs such as poisson3d:40")
    parser.add_argument("--full", action="store_true", help="the measurement for the report (see above)")
    parser.add_argument("--solvers", default=None, help=f"comma-separated, from {', '.join(known_solvers)}")
    parser.add_argument("--cg", action="store_true", help="compare the conjugate gradients instead (see above)")
    parser.add_argument("--threads", default=None, help="comma-separated; default 1, 2, 4, ... physical cores")
    parser.add_argument("--repeat", type=int, default=8, help="repeats of every combination, over both passes")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds one process may take")
    parser.add_argument("--machine", default=None, help="name of this machine; default from its processor")
    parser.add_argument("--where", action="store_true", help="only print the folder of this machine's results")
    parser.add_argument("--stream", action="store_true",
                        help="only measure the memory bandwidth with each thread count (apps/stream.cpp), into "
                             "propusnost.csv in this machine's folder; CG is held against it")
    parser.add_argument("--no-pin", action="store_true", help="do not bind threads to cores")
    parser.add_argument("--allow-battery", action="store_true", help="measure even on battery")
    args = parser.parse_args()
    if args.repeat < PASSES:
        parser.error(f"--repeat must be at least {PASSES}")
    args.solvers = args.solvers.split(",") if args.solvers else None  # chosen once the processor is known
    unknown = [s for s in args.solvers or [] if s not in known_solvers]
    if unknown:
        parser.error(f"unknown solver {unknown[0]}: use {', '.join(known_solvers)}")
    if args.threads is not None:
        try:
            args.threads = sorted({int(t) for t in args.threads.split(",")})
        except ValueError:
            parser.error("--threads must be numbers, such as 1,2,4")
        if args.threads[0] < 1:
            parser.error("--threads must be positive")
    return args


def measure_bandwidth(runner, threads, out):
    """STREAM with each thread count, with the threads bound to cores as the solvers' are, into out, which it
    replaces: the rates of one machine at one time."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    stream = os.path.join(os.path.dirname(runner.binary), "stream")
    for count in threads:
        text, problem = runner.run("--csv", out, threads=count, binary=stream)
        if problem:
            print(f"Propusnost memorije sa {count} niti: {problem}", file=sys.stderr)
            return 1
        print(text, flush=True)
    print(f"Sačuvano u {out}")
    return 0


def choose_matrices(args):
    """{name: path or spec, or None if there is no such file}"""
    files = matrix_files(args.data_dir) if os.path.isdir(args.data_dir) else {}
    if args.matrices:
        chosen = {}
        for item in args.matrices.split(","):
            if item in files:
                chosen[item] = files[item]
            elif os.path.isfile(item):
                chosen[display_name(item)] = item
            else:
                chosen[item] = item if re.match(r"^(poisson2d|poisson3d|point27):", item) else None
        return chosen
    if args.quick:
        suite = json.loads((ROOT / "scripts" / "suite.json").read_text(encoding="utf-8"))
        return {name: files.get(name) for name in (display_name(m["file"]) for m in suite["professor"])}
    return files


def main():
    args = parse_arguments()
    sys.stdout.reconfigure(encoding="utf-8")
    if not os.path.isfile(os.path.join(args.build, "bench_direct")):
        print(f"Nema programa bench_direct u {args.build}. Prvo: cmake --preset release && cmake --build build/release",
              file=sys.stderr)
        return 1
    if run_bench.detect_power() == "battery" and not (args.allow_battery or args.where):
        print("Laptop radi na bateriji, pa bi mjerenja bila pogrešna. Uključite punjač ili dodajte --allow-battery.",
              file=sys.stderr)
        return 3
    matrices = choose_matrices(args)
    if not matrices and not (args.where or args.stream):
        print(f"U {args.data_dir} nema matrica (.mtx ili .txt). Preuzmite ih sa scripts/download_matrices.py",
              file=sys.stderr)
        return 1

    allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
    cpus, cores = cpu_order(allowed)
    threads = args.threads or default_threads(cores)
    runner = Runner(args, cpus)
    described, problem = runner.run("--describe", 1)
    if problem:
        print(f"bench_direct ne radi: {problem}", file=sys.stderr)
        return 1
    about = name_values(described)
    machine = {
        "run_id": time.strftime("%Y%m%dT%H%M%S"),
        "machine": args.machine or machine_name(about["cpu_model"]),
        "cpu": about["cpu_model"],
        "physical_cores": cores,
        "logical_cpus": len(allowed),
        "ram_gb": round(int(about["mem_bytes"]) / 2**30, 1),
        **{key: about[key] for key in ("compiler", "flags", "git_commit", "eigen_version", "mkl_version",
                                     "cholmod_version")},
    }
    out = pathlib.Path(args.out or ROOT / "results" / machine["machine"] / ("cg.csv" if args.cg else "poredjenje.csv"))
    if args.where:
        print(out.parent)
        return 0
    if args.stream:
        return measure_bandwidth(runner, threads, out.parent / "propusnost.csv")
    args.solvers = args.solvers or default_solvers(about["cpu_model"], args.cg)
    for solver in [s for s in args.solvers if s in LIBRARIES and not about[LIBRARIES[s]]
                   or s in EIGEN_BLAS and not os.path.exists(runner.eigen_blas)]:
        print(f"Preskačem {comparison_table.SOLVER_LABELS[solver]}: ovaj build nema tu biblioteku "
              "(./run.sh setup je preuzima).")
        args.solvers.remove(solver)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_new = not out.exists() or out.stat().st_size == 0
    if not is_new:
        try:
            comparison_table.load(out)  # do not append to some other CSV
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    jobs = [(solver, count) for solver in args.solvers for count in threads
            if solver not in (MORE_THREADS_ONLY if count == 1 else ONE_THREAD_ONLY)]
    if args.full:
        done = finished_matrices(out, machine["git_commit"], jobs).intersection(matrices)
        if done:
            print(f"Već izmjereno u {out}: {', '.join(m for m in matrices if m in done)}.")
        matrices = {name: spec for name, spec in matrices.items() if name not in done}
    print(f"{machine['cpu']}: {cores} fizičkih jezgara, {len(allowed)} logičkih, {machine['ram_gb']} GB. "
          f"Niti: {', '.join(map(str, threads))}. Matrica: {len(matrices)}.\n")

    rows, failures = [], 0
    with open(out, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, comparison_table.COLUMNS, restval="", lineterminator="\n")
        if is_new:
            writer.writeheader()

        def record(row):
            row = {**machine, **row}
            rows.append({key: str(row.get(key, "")) for key in comparison_table.COLUMNS})

        for matrix, spec in matrices.items():
            first_row = len(rows)
            problem, plan = None, {}
            if spec is None:
                problem, status = f"nema je u {args.data_dir}", "skipped"
            else:
                text, problem = runner.run("--matrix", spec, "--plan", 1)
                status, plan = "failed", name_values(text)
            size = {"matrix": matrix, **{key: plan.get(key, "") for key in ("n", "nnz", "scalar")}}
            if args.cg and args.full and not args.matrices and float(plan.get("nnz", 0)) > CG_MAX_NNZ:
                print(f"{matrix}: preskačem, CG bi na njoj trajao satima (--matrices {matrix} ga ipak mjeri)\n")
                continue
            flops = float(plan.get("flops", 0))
            repeats = (CG_REPEATS if args.cg else full_repeats(flops)) if args.full else args.repeat
            long_run = CG_LONG_RUN_S if args.cg else LONG_RUN_S
            peaks = {solver: plan.get("peak_bytes", 0) for solver in args.solvers}
            for solver in set(LIBRARIES).intersection(args.solvers) if not problem else ():
                text, failed = runner.run("--matrix", spec, "--plan", 1, solver=solver, threads=max(threads))
                # If even the analysis fails, the run itself will show why.
                peaks[solver] = 0 if failed else name_values(text).get("peak_bytes", 0)
            stopped = set()
            for number in range(1, PASSES + 1):
                for solver, count in jobs if number == 1 else reversed(jobs):
                    if (solver, count) in stopped:
                        continue
                    label = f"{matrix}, {comparison_table.SOLVER_LABELS[solver]}, niti {count}, prolaz {number}"
                    row = {**size, "solver": solver, "threads": count, "pass": number, "repeat": 0}
                    reason = problem or skip_reason(solver, peaks[solver], plan.get("input_mb", 0), available_bytes())
                    if not reason and args.full and flops > HUGE and solver in NOT_FOR_HUGE:
                        reason = "na ovako velikoj matrici bi trajalo satima"
                    if reason:
                        stopped.add((solver, count))
                        failures += problem is not None
                        record({**row, "status": status if problem else "skipped", "reason": reason})
                        print(f"{label}: {reason}", flush=True)
                        continue
                    # The first pass takes the odd one out.
                    share = [(total + PASSES - number) // PASSES for total in (repeats, LONG_REPEATS)]
                    text, reason = runner.run("--matrix", spec, "--repeat", share[0], "--warmup", 1, "--long-run",
                                              long_run, "--long-repeat", share[1], solver=solver, threads=count)
                    # A process killed while printing leaves half a line, which has no last column.
                    done = [r for r in csv.DictReader(io.StringIO(text)) if r.get("fwd_error")]
                    for result in done:
                        record({**result, **size, "solver": solver, "pass": number})
                    if reason or not done:
                        reason = reason or "nema rezultata"
                        record({**row, "repeat": len(done), "status": "failed", "reason": reason})
                        failures += 1
                    elif done[-1]["status"] != "ok":
                        reason = done[-1]["reason"]
                    if reason:  # it would end the same way in the second pass
                        stopped.add((solver, count))
                        print(f"{label}: {reason}", flush=True)
                        continue
                    middle = sorted(float(r["total_s"]) for r in done)[(len(done) - 1) // 2]
                    print(f"{label}: {comparison_table.format_time(middle)}", flush=True)
            # A matrix is written when it is complete, so the file never holds half of one.
            writer.writerows(rows[first_row:])
            f.flush()

    shown = comparison_table.load(out) if args.full else rows
    print("\n" + comparison_table.format_table(comparison_table.summarize(shown)))
    print(f"\nSačuvano u {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nPrekinuto. Matrice koje su završene su sačuvane.", file=sys.stderr)
        sys.exit(130)
