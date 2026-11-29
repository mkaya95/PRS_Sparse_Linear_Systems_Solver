#!/usr/bin/env python3
"""Runs bench_cg across the matrix suite and appends every repeat to one CSV.

Solvers run interleaved inside one process per matrix (A, B, A, B, ...), so a machine
that slows down mid-run affects them equally. A missing matrix file prints SKIP and a
failed or killed run prints FAILED. Either way the remaining matrices still run. The
exit status is non-zero if any run failed or nothing ran.

It refuses to run on battery, because that once made timings about twice as slow and far
noisier. Pass --allow-battery to measure anyway. The power source is recorded in the CSV.

Example:
  python3 scripts/run_bench.py --build ~/p08/build/release --solvers eigen-E0,ours \\
      --data-dir ~/p08/data --maxit 200 --out results/my-laptop/g1.csv

The parallel solvers (ours-omp-*, ours-bj-*, eigen-E1-omp, eigen-E4-omp) run on --threads threads. With
more than one thread, --pin must list at least that many logical CPUs (taskset syntax, e.g. 0,2,4-11), and
each thread is bound to one of them through OMP_PLACES and OMP_PROC_BIND=close.
"""
import argparse
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def safe_name(name):
    """A matrix name as a file name: poisson3d:llc=4 becomes poisson3d_llc_4."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def matrix_specs(suite, data_dir):
    """Yields (name, spec) for each suite entry, with spec None if the file is missing."""
    for entry in suite.get("generated", []):
        for factor in entry.get("llc", []):
            spec = f"{entry['stencil']}:llc={factor}"
            yield spec, spec
        for side in entry.get("n", []):
            spec = f"{entry['stencil']}:{side}"
            yield spec, spec
    for entry in suite.get("files", []):
        path = os.path.join(data_dir, entry["name"] + ".mtx")
        yield entry["name"], (path if os.path.exists(path) else None)


def pin_prefix(pin):
    if pin == "none":
        return []
    if shutil.which("taskset") is None:
        print("NOTE: taskset is not available, so runs are not pinned to a core")
        return []
    return ["taskset", "-c", pin]


def expand_cpus(text):
    """'0,2,4-6' -> [0, 2, 4, 5, 6]."""
    cpus = []
    for part in text.split(","):
        if "-" in part:
            low, high = part.split("-")
            cpus.extend(range(int(low), int(high) + 1))
        else:
            cpus.append(int(part))
    return cpus


def thread_environment(pin, threads):
    """The environment for bench_cg: one OpenMP place per pinned CPU, threads bound to them."""
    env = dict(os.environ)
    if threads > 1 and pin != "none":
        cpus = expand_cpus(pin)
        if len(cpus) < threads:
            raise ValueError(f"--pin {pin} lists {len(cpus)} CPUs for {threads} threads")
        env["OMP_PLACES"] = ",".join(f"{{{cpu}}}" for cpu in cpus[:threads])
        env["OMP_PROC_BIND"] = "close"
    return env


def power_from_windows(text):
    """Maps Win32_Battery.BatteryStatus output to a power source. No output means no battery."""
    words = text.split()
    if not words:
        return "ac"
    return "battery" if words[0] in ("1", "4", "5") else "ac"


def power_from_pmset(text):
    if "AC Power" in text:
        return "ac"
    return "battery" if "Battery Power" in text else "unknown"


def read_supply_file(path):
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError:
        return ""


def power_from_sysfs(base):
    """Reads Linux's power supply directories: a mains supply decides, otherwise a discharging battery."""
    base = pathlib.Path(base)
    if not base.is_dir():
        return "unknown"
    supplies = list(base.iterdir())
    online = [read_supply_file(s / "online") for s in supplies if read_supply_file(s / "type") == "Mains"]
    status = [read_supply_file(s / "status") for s in supplies if read_supply_file(s / "type") == "Battery"]
    if "1" in online:
        return "ac"
    return "battery" if "0" in online or "Discharging" in status else "unknown"


def command_output(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def detect_power():
    if platform.system() == "Darwin":
        output = command_output(["pmset", "-g", "ps"])
        return "unknown" if output is None else power_from_pmset(output)
    if "microsoft" in platform.release().lower():
        windows = shutil.which("powershell.exe") or "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
        output = command_output([windows, "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"])
        return "unknown" if output is None else power_from_windows(output)
    return power_from_sysfs("/sys/class/power_supply")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", required=True, help="build directory holding bench_cg")
    parser.add_argument("--solvers", required=True, help="comma-separated solver names")
    parser.add_argument("--out", required=True, help="CSV file to append to")
    parser.add_argument("--suite", default=str(ROOT / "scripts" / "suite.json"))
    parser.add_argument("--data-dir", default=str(ROOT / "data"), help="directory holding NAME.mtx files")
    parser.add_argument("--pin", default="2", help="logical CPU for taskset, or 'none'")
    parser.add_argument("--threads", type=int, default=1, help="OpenMP threads of the parallel solvers")
    parser.add_argument("--blocks", type=int, default=0, help="blocks of ours-bj-*; 0 means the thread count")
    parser.add_argument("--repeat", default="10")
    parser.add_argument("--warmup", default="1")
    parser.add_argument("--mode", choices=("solve", "fixed"), default="solve")
    parser.add_argument("--problem", choices=("random", "a1", "unit"), default=None,
                        help="right-hand side, passed to bench_cg, which defaults to random")
    parser.add_argument("--power", choices=("auto", "ac", "battery", "unknown"), default="auto",
                        help="power source to record; auto detects it")
    parser.add_argument("--allow-battery", action="store_true", help="measure even on battery")
    parser.add_argument("--maxit", default=None)
    parser.add_argument("--tol", default=None)
    parser.add_argument("--matrices", default=None, help="comma-separated names; default is the whole suite")
    parser.add_argument("--timeout", type=float, default=None, help="seconds per matrix")
    parser.add_argument("--label", default=None)
    parser.add_argument("--solutions", default=None,
                        help="folder for each matrix's solution pictures, written by bench_cg as NAME.json")
    parser.add_argument("--compare", choices=("all", "same-precond"), default=None,
                        help="which pairs of solvers --solutions draws, passed to bench_cg, which defaults to all")
    args = parser.parse_args()
    if args.compare is not None and args.solutions is None:
        parser.error("--compare needs --solutions")
    if args.threads < 1 or args.blocks < 0:
        parser.error("--threads must be at least 1 and --blocks not negative")
    try:
        env = thread_environment(args.pin, args.threads)
    except ValueError as error:
        parser.error(str(error))

    power = detect_power() if args.power == "auto" else args.power
    if power == "battery" and not args.allow_battery:
        print("REFUSED: this machine is on battery. Plug in the charger, or pass --allow-battery.")
        return 3
    if power == "unknown":
        print("NOTE: could not read the power source, so check that the charger is connected")

    with open(args.suite, encoding="utf-8") as f:
        suite = json.load(f)
    binary = os.path.join(args.build, "bench_cg")
    wanted = set(args.matrices.split(",")) if args.matrices else None
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    prefix = pin_prefix(args.pin)

    ran = skipped = failed = 0
    for name, spec in matrix_specs(suite, args.data_dir):
        if wanted is not None and name not in wanted:
            continue
        if spec is None:
            print(f"SKIP {name}: no {name}.mtx in {args.data_dir}. Run scripts/download_matrices.py")
            skipped += 1
            continue
        command = [*prefix, binary, "--matrix", spec, "--solver", args.solvers, "--repeat", args.repeat, "--csv", args.out]
        command += ["--warmup", args.warmup, "--mode", args.mode, "--power", power]
        command += ["--threads", str(args.threads), "--blocks", str(args.blocks)]
        if args.problem is not None:
            command += ["--problem", args.problem]
        if args.maxit is not None:
            command += ["--maxit", args.maxit]
        if args.tol is not None:
            command += ["--tol", args.tol]
        if args.label is not None:
            command += ["--label", args.label]
        if args.solutions is not None:
            os.makedirs(args.solutions, exist_ok=True)
            command += ["--solutions", os.path.join(args.solutions, f"{safe_name(name)}.json")]
        if args.compare is not None:
            command += ["--compare", args.compare]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout, env=env)
        except subprocess.TimeoutExpired as error:
            # Finished rows are already in the CSV, because bench_cg flushes after each one.
            output = error.stdout.decode(errors="replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            ran += len(output.strip().splitlines())
            print(f"FAILED {name}: timed out after {args.timeout} s")
            failed += 1
            continue
        lines = done.stdout.strip().splitlines()
        ran += len(lines)
        for line in lines[-len(args.solvers.split(",")):]:
            print(line, flush=True)
        if done.returncode != 0:
            reason = done.stderr.strip() or f"exit status {done.returncode}, possibly out of memory"
            print(f"FAILED {name}: {reason}", flush=True)
            failed += 1

    print(f"Finished: {ran} ran, {skipped} skipped, {failed} failed. Results: {args.out}")
    return 0 if ran > 0 and failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
