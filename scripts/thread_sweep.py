#!/usr/bin/env python3
"""Strong scaling: STREAM and the method executables at each thread placement, one CSV row per run.

A placement is a set of logical CPUs, one OpenMP thread on each (OMP_PLACES lists them, OMP_PROC_BIND=close
keeps each thread on its own). They are built from this machine's topology, from the CPUs this process may
use, so a hybrid processor gets its performance and efficiency cores apart:

    seq       the sequential code, no --threads, on the first P-core (today's baseline)
    1P        1 thread on the first P-core, the OpenMP backend
    2P        one thread on each P-core
    2P+HT     every logical CPU of the P-cores
    E         every E-core
    P+E       one thread on every core
    all       every logical CPU

Usage:
    scripts/thread_sweep.py stream --build build/release --out results/M/stream-placements.csv
    scripts/thread_sweep.py methods --build build/release --matrix ~/p08/data/thermal2.mtx \\
        --methods cg_jacobi,cg_ic0 --maxit 300 --repeat 3 --out results/M/scaling-thermal2.csv
    scripts/thread_sweep.py methods ... --placements P+E --blocks 11,16,32,64 --maxit 0   # full solves

--maxit 0 runs each solve to convergence, for iteration counts; a positive --maxit times that many
iterations. --schedule static,dynamic repeats each run under each OMP_SCHEDULE. Refuses to run on battery,
as run_bench.py does, unless --allow-battery.
"""
import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bench  # noqa: E402  (detect_power)

SEQUENTIAL_ONLY = {"eigen_e1", "eigen_e4"}
NEEDS_THREADS = {"eigen_e1_omp", "eigen_e4_omp"}
BLOCK_METHODS = {"cg_sgs_bj", "cg_ic_fixed_bj", "cg_ic0_bj", "cg_ic0_rcm_bj"}


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def topology():
    """Returns (p_cores, e_cores), each a list of cores, each core a list of usable logical CPUs."""
    usable = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in usable:
        base = f"/sys/devices/system/cpu/cpu{cpu}"
        key = (read(f"{base}/topology/physical_package_id"), read(f"{base}/topology/core_id"))
        frequency = int(read(f"{base}/cpufreq/cpuinfo_max_freq") or 0)
        cores.setdefault(key, {"cpus": [], "frequency": frequency})["cpus"].append(cpu)
    ordered = sorted(cores.values(), key=lambda c: c["cpus"][0])
    fastest = max(c["frequency"] for c in ordered)
    p_cores = [c["cpus"] for c in ordered if c["frequency"] == fastest]
    e_cores = [c["cpus"] for c in ordered if c["frequency"] != fastest]
    return p_cores, e_cores


def placements():
    p_cores, e_cores = topology()
    first = [core[0] for core in p_cores]
    result = {"seq": [first[0]], "1P": [first[0]]}
    if len(p_cores) > 1:
        result["2P"] = first[:2]
    if any(len(core) > 1 for core in p_cores):
        result["2P+HT"] = [cpu for core in p_cores for cpu in core]
    if e_cores:
        result["E"] = [core[0] for core in e_cores]
        result["P+E"] = first + [core[0] for core in e_cores]
    result["all"] = sorted(cpu for core in p_cores + e_cores for cpu in core)
    return result


def environment(cpus, schedule):
    env = dict(os.environ)
    env["OMP_PLACES"] = ",".join(f"{{{cpu}}}" for cpu in cpus)
    env["OMP_PROC_BIND"] = "close"
    if schedule:
        env["OMP_SCHEDULE"] = schedule
    return env


RUN_LINE = re.compile(r"^run \d+\s+(\w+), (\d+) iterations, setup ([\d.]+) s, solve ([\d.]+) s, ([\d.]+) ms per iteration, "
                      r"residual ([\deE.+-]+) \(true ([\deE.+-]+)\)")
BLOCK_LINE = re.compile(r"^blocks\s+(\d+), dropping ([\d.]+)%")


def run_method(build, method, matrix, maxit, threads, blocks, cpus, schedule):
    command = ["taskset", "-c", ",".join(map(str, cpus)), str(Path(build) / "methods" / method), "--matrix", matrix,
               "--maxit", str(maxit)]
    if threads:
        command += ["--threads", str(threads)]
    if blocks:
        command += ["--blocks", str(blocks)]
    done = subprocess.run(command, capture_output=True, text=True, env=environment(cpus, schedule))
    row = {"status": "error", "blocks": "", "dropped_percent": ""}
    for line in done.stdout.splitlines():
        match = RUN_LINE.match(line)
        if match:
            row.update(status=match[1], iterations=int(match[2]), setup_s=float(match[3]), solve_s=float(match[4]),
                       ms_per_iteration=float(match[5]), residual=match[6], true_residual=match[7])
        match = BLOCK_LINE.match(line)
        if match:
            row.update(blocks=int(match[1]), dropped_percent=float(match[2]))
    if row["status"] == "error":
        row["detail"] = (done.stderr.strip() or done.stdout.strip())[-300:]
    return row


def frequency_note():
    values = []
    for cpu in os.sched_getaffinity(0):
        text = read(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        if text:
            values.append(int(text) // 1000)
    return f"{min(values)}-{max(values)}" if values else ""


def package_temperature():
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        if read(zone / "type") == "x86_pkg_temp":
            return int(read(zone / "temp") or 0) // 1000
    return ""


def sweep_methods(args, chosen):
    fields = ["matrix", "method", "placement", "cpus", "threads", "schedule", "blocks_asked", "blocks",
              "dropped_percent", "maxit", "repeat", "status", "iterations", "setup_s", "solve_s", "ms_per_iteration",
              "residual", "true_residual", "mhz_after", "celsius_after", "detail"]
    out = open_csv(args.out, fields)
    matrix_name = Path(args.matrix).stem
    for method in args.methods.split(","):
        for placement, cpus in chosen.items():
            if placement == "seq" and method in NEEDS_THREADS:
                continue
            if placement != "seq" and method in SEQUENTIAL_ONLY:
                continue
            threads = 0 if placement == "seq" else len(cpus)
            block_list = args.blocks.split(",") if (method in BLOCK_METHODS and args.blocks) else [""]
            schedules = args.schedule.split(",") if (args.schedule and threads) else [""]
            for blocks_asked in block_list:
                for schedule in schedules:
                    times = []
                    for repeat in range(args.repeat):
                        row = run_method(args.build, method, args.matrix, args.maxit, threads,
                                         int(blocks_asked) if blocks_asked else 0, cpus, schedule)
                        row.update(matrix=matrix_name, method=method, placement=placement,
                                   cpus=" ".join(map(str, cpus)), threads=threads or 1, schedule=schedule,
                                   blocks_asked=blocks_asked, maxit=args.maxit, repeat=repeat,
                                   mhz_after=frequency_note(), celsius_after=package_temperature())
                        out.writerow(row)
                        if "ms_per_iteration" in row:
                            times.append(row["ms_per_iteration"])
                    median = f"{statistics.median(times):.3f} ms" if times else "FAILED"
                    extra = f" blocks {blocks_asked}" if blocks_asked else ""
                    extra += f" {schedule}" if schedule else ""
                    iterations = row.get("iterations", "")
                    print(f"{method:16s} {placement:6s} {threads or 1:2d} threads{extra}: {median}, {iterations} iterations",
                          flush=True)


def sweep_stream(args, chosen):
    for placement, cpus in chosen.items():
        if placement == "seq":
            continue
        command = ["taskset", "-c", ",".join(map(str, cpus)), str(Path(args.build) / "stream"), "--threads",
                   str(len(cpus)), "--csv", args.out]
        done = subprocess.run(command, capture_output=True, text=True, env=environment(cpus, ""))
        lines = [line for line in done.stdout.splitlines() if line.startswith(("read", "copy", "triad"))]
        print(f"{placement:6s} {len(cpus):2d} threads: " + "; ".join(" ".join(line.split()) for line in lines),
              flush=True)
        if done.returncode != 0:
            print(done.stderr, file=sys.stderr)


def open_csv(path, fields):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    handle = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
    if new:
        writer.writeheader()
    return _Flushing(writer, handle)


class _Flushing:
    def __init__(self, writer, handle):
        self.writer, self.handle = writer, handle

    def writerow(self, row):
        self.writer.writerow(row)
        self.handle.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("stream", "methods", "placements"))
    parser.add_argument("--build", default="build/release")
    parser.add_argument("--matrix")
    parser.add_argument("--methods", default="cg_jacobi")
    parser.add_argument("--placements", default=None, help="comma-separated names; default all")
    parser.add_argument("--maxit", default="300")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--blocks", default="", help="comma-separated block counts for the *_bj methods")
    parser.add_argument("--schedule", default="", help="comma-separated OMP_SCHEDULE values, e.g. static,dynamic")
    parser.add_argument("--out")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()

    available = placements()
    if args.what == "placements":
        for name, cpus in available.items():
            print(f"{name:6s} {cpus}")
        return 0
    chosen = available if not args.placements else {name: available[name] for name in args.placements.split(",")}
    if args.out is None:
        parser.error("--out is needed")
    if run_bench.detect_power() == "battery" and not args.allow_battery:
        print("REFUSED: this machine is on battery. Plug in the charger, or pass --allow-battery.")
        return 3
    if args.what == "stream":
        sweep_stream(args, chosen)
    else:
        if not args.matrix:
            parser.error("methods needs --matrix")
        sweep_methods(args, chosen)
    return 0


if __name__ == "__main__":
    sys.exit(main())
