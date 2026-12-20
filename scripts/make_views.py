#!/usr/bin/env python3
"""Draws what our solver does with each matrix, for the browser page: runs cholesky_view on every matrix of a
folder and stores results/<machine>/prikaz/NAME.json. A matrix whose factor does not fit in memory is drawn
without the recording of the threads.

Example: python3 scripts/make_views.py --build build/release --data-dir data --quick
"""
import argparse
import os
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare  # noqa: E402
import run_bench  # noqa: E402

MESHES = ["poisson2d:255"]  # on a regular mesh one can see where the separators go


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default=str(compare.ROOT / "build" / "release"))
    parser.add_argument("--data-dir", default=str(compare.ROOT / "data"))
    parser.add_argument("--matrices", default=None, help="comma-separated names; default all and a regular mesh")
    parser.add_argument("--quick", action="store_true", help="only the matrices of the assignment, pegase_*")
    parser.add_argument("--threads", default=None, help="counts to record, like 1,2,4; default as in compare.py")
    parser.add_argument("--machine", default=None, help="name of this machine; default from its processor")
    parser.add_argument("--out", default=None, help="folder for the files, instead of the one of the machine")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    programs = {name: os.path.join(args.build, name) for name in ("cholesky_view", "bench_direct")}
    for name, path in programs.items():
        if not os.path.isfile(path):
            print(f"Nema programa {name} u {args.build}. Prvo: ./run.sh bench --quick", file=sys.stderr)
            return 1

    def run(name, *options, env=None, prefix=()):
        return subprocess.run([*prefix, programs[name], *map(str, options)], capture_output=True, text=True, env=env)

    specs = dict(compare.choose_matrices(args))
    if args.matrices is None:
        specs.update({mesh: mesh for mesh in MESHES})
    if args.out:
        out = pathlib.Path(args.out)
    else:
        about = compare.name_values(run("bench_direct", "--describe", 1).stdout)
        out = compare.ROOT / "results" / (args.machine or compare.machine_name(about["cpu_model"])) / "prikaz"
    out.mkdir(parents=True, exist_ok=True)
    cpus, cores = compare.cpu_order(os.sched_getaffinity(0))
    threads = args.threads or ",".join(map(str, compare.default_threads(cores)))
    most = max(int(count) for count in threads.split(","))
    env, prefix = None, ()
    if most <= len(cpus):
        pinned = ",".join(map(str, cpus[:most]))
        env, prefix = run_bench.thread_environment(pinned, most), run_bench.pin_prefix(pinned)
    failures = 0
    for name, spec in specs.items():
        if spec is None:
            print(f"{name}: nema je u {args.data_dir}", file=sys.stderr)
            failures += 1
            continue
        plan = compare.name_values(run("bench_direct", "--matrix", spec, "--plan", 1, "--threads", most).stdout)
        too_big = compare.skip_reason("ours-cholesky", plan.get("peak_bytes", 0), plan.get("input_mb", 0),
                                      compare.available_bytes())
        done = run("cholesky_view", "--matrix", spec, "--threads", threads, "--trace", 0 if too_big else 1,
                   "--out", out / f"{name.replace(':', '-')}.json", env=env, prefix=prefix)
        if done.returncode != 0:
            print(f"{name}: {done.stderr.strip()}", file=sys.stderr)
            failures += 1
        else:
            print(f"{name}: nacrtano" + (f", bez snimka niti ({too_big})" if too_big else ""), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
