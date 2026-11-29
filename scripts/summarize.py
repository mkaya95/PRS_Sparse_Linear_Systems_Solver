#!/usr/bin/env python3
"""Summarizes bench_cg CSV files as Markdown tables and checks gates.

Examples:
  python3 scripts/summarize.py results/my-laptop/fixed.csv --metric iteration --gate eigen-E0=ours
  python3 scripts/summarize.py results/my-laptop/solve.csv --gate eigen-E0=ours --gate eigen-E1=ours-jacobi
  python3 scripts/summarize.py results/my-laptop/solve.csv --solutions results/my-laptop/solutions --gate eigen-E4=ours-ic
  python3 scripts/summarize.py results/my-laptop/kernels.csv --kernel-baseline eigen

G1 has two gates, because a complete solve on every real matrix with many repeats takes days:
  Speed (--metric iteration): fixed-iteration runs, at most 1.05x the base time per iteration
      and the same iteration count within 1% or 1 iteration. --time-ratio changes the limit.
  Accuracy (the default metric): complete solves, with every true residual within the
      tolerance. Our iteration count must then be within 1% or 1 iteration of the base's, or lower,
      or higher only because the residual lingered at the stopping line: with --solutions DIR (the
      folder bench_cg --solutions wrote), our recorded residual at the base's stopping iteration
      must be within 5% of the tolerance. --time-ratio adds a limit on solve time.
Medians and 95% nonparametric confidence intervals follow Hoefler and Belli (SC15).
"""
import argparse
import collections
import csv
import json
import math
import pathlib
import sys

TIME_RATIO_LIMIT = 1.05
NOISY_CI_FRACTION = 0.10
PLATEAU_LIMIT = 1.05  # our residual at the base's stopping iteration, as a multiple of the tolerance


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def ci_ranks(n):
    """1-based order statistics giving at least 95% coverage of the median.

    The largest k with P(Binomial(n, 1/2) < k) <= 0.025, and its mirror n + 1 - k.
    Below 6 samples no interval reaches 95%, so the full range is returned.
    """
    tail = 0.0
    lower = 0
    for k in range(1, n // 2 + 1):
        tail += math.comb(n, k - 1) / 2**n
        if tail > 0.025:
            break
        lower = k
    if lower == 0:
        return 1, n
    return lower, n + 1 - lower


def ci_bounds(values):
    low, high = ci_ranks(len(values))
    ordered = sorted(values)
    return ordered[low - 1], ordered[high - 1]


def time_passes(ratio):
    return ratio <= TIME_RATIO_LIMIT


def spmv_passes(base, ours):
    return abs(ours - base) <= max(1, 0.01 * base)


def load_histories(folder):
    """Returns {matrix: {solver: [residual before iteration 1, after iteration 1, ...]}} from the
    solution files bench_cg --solutions wrote into folder. A file that cannot be read is skipped."""
    histories = {}
    for path in sorted(pathlib.Path(folder).glob("*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                entry = json.load(f)
            matrix = entry["matrix"]
            found = {h["solver"]: h["residuals"] for h in entry.get("histories", [])}
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(matrix, str):
            histories[matrix] = found
    return histories


def iterations_verdict(base_spmv, our_spmv, tol, history):
    """How an accuracy gate judges the two iteration counts: (passes, note).

    The counts agree within 1% or 1 iteration, or ours is lower. Ours may be higher only when the
    residual lingered at the stopping line, so that rounding decided who crossed first: our recorded
    residual at the base's stopping iteration is then within PLATEAU_LIMIT of the tolerance.
    """
    if spmv_passes(base_spmv, our_spmv):
        return True, ""
    if our_spmv < base_spmv:
        return True, "fewer iterations"
    at = int(base_spmv)
    if history is not None and tol is not None and at < len(history):
        residual = history[at]
        if isinstance(residual, (int, float)) and math.isfinite(residual) and residual <= PLATEAU_LIMIT * tol:
            return True, "plateau"
    return False, ""


def paired_ratios(base, ours):
    """Ratio ours/base within each round both ran. Each argument maps a round to a time.

    Solvers take turns, so a round's two measurements are adjacent in time. Comparing them
    cancels slow drift in machine speed, which a ratio of overall medians does not.
    """
    return [ours[key] / base[key] for key in base if key in ours and base[key] > 0]


def record_round(entry, row, value):
    """Stores a time under (repeat, occurrence), so appended runs do not overwrite each other."""
    if "repeat" not in row:
        return
    round_key = (row.get("run_id", ""), row["repeat"])
    occurrence = entry["seen"][round_key]
    entry["seen"][round_key] += 1
    entry["rounds"][(*round_key, occurrence)] = value


def new_entry():
    return {"times": [], "spmv": [], "status": set(), "rounds": {}, "seen": collections.Counter(),
            "verified": [], "fixed_ok": [], "precond": set(), "power": set(), "tol": set()}


def load_groups(paths, metric="solve_s"):
    """Returns {(matrix, maxit): {solver: entry}}."""
    groups = collections.defaultdict(lambda: collections.defaultdict(new_entry))
    configurations = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                check_configuration(configurations, ("platform", row["matrix"], row.get("maxit", "")), row,
                                    ("n", "nnz", "matrix_id", "input", "problem", "tol", "mode", "cpu_model",
                                     "hostname", "affinity", "mem_bytes", "logical_cpus", "l3_bytes"))
                check_configuration(configurations, ("build", row["matrix"], row.get("maxit", ""), row.get("label", "")), row)
                # A label separates the same solver measured from different builds, as solver@label.
                solver = row["solver"] + (f"@{row['label']}" if row.get("label") else "")
                entry = groups[(row["matrix"], row.get("maxit", ""))][solver]
                # Legacy CSVs remain readable, but cannot pass an accuracy gate without residual evidence.
                time = float(row[metric] if metric in row else row["per_spmv_s"])
                if not math.isfinite(time) or time < 0:
                    raise ValueError(f"{path}: invalid timing")
                entry["times"].append(time)
                entry["spmv"].append(int(row["spmv_count"]))
                entry["status"].add(row["status"])
                entry["precond"].add(row.get("precond", "unknown"))
                residual = float(row.get("rel_res_true", "nan"))
                tolerance = float(row.get("tol", "nan"))
                entry["verified"].append(
                    row["status"] == "Converged" and row.get("mode", "solve") == "solve"
                    and metric in row and math.isfinite(residual) and math.isfinite(tolerance)
                    and tolerance > 0 and 0 <= residual <= tolerance
                )
                entry["fixed_ok"].append(
                    row.get("mode", "solve") == "fixed" and row["status"] in ("Converged", "MaxIterations")
                    and math.isfinite(residual)
                )
                entry["power"].add(row.get("power", "unknown"))
                if math.isfinite(tolerance):
                    entry["tol"].add(tolerance)
                record_round(entry, row, time)
    return groups


def ratio_with_ci(base_entry, our_entry):
    """Returns (ratio, ci_low, ci_high), with the interval None when rounds cannot be paired."""
    ratios = paired_ratios(base_entry["rounds"], our_entry["rounds"])
    if ratios:
        low, high = ci_bounds(ratios)
        return median(ratios), low, high
    reference = median(base_entry["times"])
    return (median(our_entry["times"]) / reference if reference > 0 else math.inf), None, None


def check_configuration(configurations, key, row, fields=None):
    if fields is None:
        fields = ("n", "nnz", "matrix_id", "input", "problem", "tol", "mode", "cpu_model", "compiler", "flags",
                  "git_commit", "eigen_commit", "eigen_version", "affinity", "warmup", "repeats",
                  "logical_cpus", "physical_cores", "l3_bytes", "mem_bytes", "hostname", "threads", "openmp_env")
    signature = tuple(row.get(field, "") for field in fields)
    if key in configurations and configurations[key] != signature:
        raise ValueError(f"incompatible benchmark configurations for {key}; summarize separately")
    configurations[key] = signature


def evaluate_gate(groups, base, ours, time_ratio=None, speed=False, histories=None):
    """Returns one dict per matrix, with "ok" saying whether it passes, and the limit applied.

    A speed gate reads fixed-iteration runs and always has a limit. An accuracy gate reads complete solves
    and judges the iteration counts with iterations_verdict, using histories (from load_histories) if given;
    its "note" is then "", "fewer iterations" or "plateau".
    A row whose "missing" is True has only one of the two solvers.
    """
    if speed and time_ratio is None:
        time_ratio = TIME_RATIO_LIMIT
    evidence = "fixed_ok" if speed else "verified"
    rows = []
    for (matrix, maxit), solvers in sorted(groups.items()):
        limit = maxit if maxit not in ("", "0") else "default"
        if base not in solvers or ours not in solvers:
            if base in solvers or ours in solvers:
                rows.append(dict(matrix=matrix, maxit=maxit, limit=limit, missing=True, ok=False))
            continue
        ratio, low, high = ratio_with_ci(solvers[base], solvers[ours])
        base_spmv = median(solvers[base]["spmv"])
        our_spmv = median(solvers[ours]["spmv"])
        note = ""
        if speed:
            counts_ok = spmv_passes(base_spmv, our_spmv)
        else:
            tolerances = solvers[ours]["tol"]
            history = (histories or {}).get(matrix, {}).get(ours.split("@")[0])
            counts_ok, note = iterations_verdict(base_spmv, our_spmv,
                                                 next(iter(tolerances)) if len(tolerances) == 1 else None, history)
        ok = (all(solvers[base][evidence]) and all(solvers[ours][evidence])
              and solvers[base]["precond"] == solvers[ours]["precond"]
              and counts_ok)
        if time_ratio is not None:
            ok = ok and ratio <= time_ratio
        rows.append(dict(matrix=matrix, maxit=maxit, limit=limit, missing=False, ok=ok,
                         base_time=median(solvers[base]["times"]), our_time=median(solvers[ours]["times"]),
                         ratio=ratio, ci_low=low, ci_high=high, base_spmv=base_spmv, our_spmv=our_spmv,
                         note=note if ok else "",
                         noisy=low is not None and high - low > NOISY_CI_FRACTION))
    return rows, time_ratio


def print_gate(groups, base, ours, time_ratio=None, speed=False, histories=None):
    print(f"\n### {'Speed' if speed else 'Accuracy'} gate: {ours} against {base}\n")
    rows, time_ratio = evaluate_gate(groups, base, ours, time_ratio, speed, histories)
    print("| Matrix | Limit | Base (us) | Ours (us) | Ratio | Ratio 95% CI | Base iterations | Our iterations | Result |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        if row["missing"]:
            print(f"| {row['matrix']} | {row['maxit'] or 'default'} | - | - | - | - | - | - | FAIL (missing solver) |")
            continue
        interval = f"{row['ci_low']:.3f} to {row['ci_high']:.3f}" if row["ci_low"] is not None else "not paired"
        print(
            f"| {row['matrix']} | {row['limit']} | {row['base_time'] * 1e6:.2f} | {row['our_time'] * 1e6:.2f} | "
            f"{row['ratio']:.3f} | {interval} | {row['base_spmv']:g} | {row['our_spmv']:g} | "
            f"{('PASS' if time_ratio is not None else 'VERIFIED') if row['ok'] else 'FAIL'}"
            f"{' (' + row['note'] + ')' if row['note'] else ''} |"
        )
    passed = sum(row["ok"] for row in rows)
    print(f"\n{passed} of {len(rows)} matrices pass.")
    noisy = sorted({row["matrix"] for row in rows if row.get("noisy")})
    if noisy:
        print(f"WARNING: ratio interval wider than 0.10 on: {', '.join(noisy)}. Rerun on a quiet machine.")
    return len(rows) > 0 and passed == len(rows)


def geometric_mean_ratio(groups, base, ours):
    """Geometric mean across matrices of the time ratio ours/base, or None if never compared."""
    ratios = [
        ratio_with_ci(solvers[base], solvers[ours])[0]
        for solvers in groups.values()
        if base in solvers and ours in solvers
    ]
    if not ratios:
        return None, 0
    return math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios)), len(ratios)


def print_ladder(groups, rungs):
    """One row per rung: time per SpMV against the first rung and against the previous one."""
    print(f"| Rung | Time / {rungs[0]} | Time / previous rung | Matrices |")
    print("| --- | --- | --- | --- |")
    print(f"| {rungs[0]} | 1.000 | | |")
    for previous, rung in zip(rungs, rungs[1:]):
        to_first, count = geometric_mean_ratio(groups, rungs[0], rung)
        to_previous, _ = geometric_mean_ratio(groups, previous, rung)
        first_text = f"{to_first:.3f}" if to_first else "no data"
        previous_text = f"{to_previous:.3f}" if to_previous else "no data"
        print(f"| {rung} | {first_text} | {previous_text} | {count} |")


def print_all(groups):
    print("| Matrix | Limit | Solver | Median us | 95% CI | Iterations | Status | Runs |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for (matrix, maxit), solvers in sorted(groups.items()):
        limit = maxit if maxit not in ("", "0") else "default"
        for solver, entry in sorted(solvers.items()):
            low, high = ci_bounds(entry["times"])
            print(
                f"| {matrix} | {limit} | {solver} | {median(entry['times']) * 1e6:.2f} | "
                f"{low * 1e6:.2f} to {high * 1e6:.2f} | {median(entry['spmv']):g} | "
                f"{'/'.join(sorted(entry['status']))} | {len(entry['times'])} |"
            )


def print_kernels(paths, baseline):
    """Prints median time per kernel and the ratio to the baseline implementation."""
    groups = collections.defaultdict(lambda: collections.defaultdict(new_entry))
    configurations = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                check_configuration(configurations, (row["matrix"], row["kernel"]), row)
                entry = groups[(row["matrix"], row["kernel"])][row["impl"]]
                time = float(row["seconds"])
                entry["times"].append(time)
                record_round(entry, row, time)
    print(f"| Matrix | Kernel | Implementation | Median us | Time / {baseline} | Ratio 95% CI |")
    print("| --- | --- | --- | --- | --- | --- |")
    for (matrix, kernel), implementations in sorted(groups.items()):
        for impl, entry in sorted(implementations.items()):
            if baseline in implementations:
                ratio, low, high = ratio_with_ci(implementations[baseline], entry)
                ratio_text = f"{ratio:.3f}"
                interval = f"{low:.3f} to {high:.3f}" if low is not None else "not paired"
            else:
                ratio_text, interval = "no baseline", ""
            print(f"| {matrix} | {kernel} | {impl} | {median(entry['times']) * 1e6:.2f} | {ratio_text} | {interval} |")


def print_noise_warnings(groups):
    for (matrix, _), solvers in sorted(groups.items()):
        for solver, entry in sorted(solvers.items()):
            middle = median(entry["times"])
            low, high = ci_bounds(entry["times"])
            if middle > 0 and (high - low) / middle > NOISY_CI_FRACTION:
                print(
                    f"WARNING: {matrix} {solver}: confidence interval is {100 * (high - low) / middle:.0f}% "
                    "of the median, so this comparison is noisy"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="CSV files from bench_cg")
    parser.add_argument("--gate", action="append", default=[], metavar="BASE=OURS")
    parser.add_argument("--kernel-baseline", metavar="IMPL", help="treat the files as bench_kernels output")
    parser.add_argument("--ladder", metavar="A,B,C", help="print one row per rung of the optimization ladder")
    parser.add_argument("--metric", choices=("solve", "end-to-end", "iteration"), default="solve")
    parser.add_argument("--time-ratio", type=float, help="explicit maximum ours/base ratio for gates")
    parser.add_argument("--solutions", metavar="DIR",
                        help="folder of bench_cg --solutions files, whose histories the accuracy gate reads")
    args = parser.parse_args()

    if args.kernel_baseline:
        print_kernels(args.files, args.kernel_baseline)
        return 0

    if args.time_ratio is not None and (not math.isfinite(args.time_ratio) or args.time_ratio <= 0):
        parser.error("--time-ratio must be finite and positive")
    metric = {"solve": "solve_s", "end-to-end": "end_to_end_s", "iteration": "per_spmv_s"}[args.metric]
    try:
        groups = load_groups(args.files, metric)
    except ValueError as error:
        parser.error(str(error))
    print(f"Timing metric: {args.metric} (legacy CSVs fall back to time per iteration).")
    if not groups:
        print("No benchmark rows found.")
        return 1
    if any("battery" in entry["power"] for solvers in groups.values() for entry in solvers.values()):
        print("WARNING: some of these results were measured on battery, so their timings are not reliable.")
    histories = load_histories(args.solutions) if args.solutions else None
    if args.ladder:
        print_ladder(groups, args.ladder.split(","))
    elif args.gate:
        passed = True
        for gate in args.gate:
            if "=" not in gate:
                parser.error(f"--gate needs BASE=OURS, got '{gate}'")
            base, ours = gate.split("=", 1)
            passed = print_gate(groups, base, ours, args.time_ratio, speed=args.metric == "iteration",
                                histories=histories) and passed
        return 0 if passed else 2
    else:
        print_all(groups)
        print()
        print_noise_warnings(groups)
    return 0


if __name__ == "__main__":
    sys.exit(main())
