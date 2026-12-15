#!/usr/bin/env python3
"""The results of the comparison with Eigen: the CSV format, medians, and the table.

scripts/compare.py writes the CSV, one row per repeat. Everything that shows results reads it through load()
and summarize() here, so a table, a chart and the report cannot disagree.

Example: python3 scripts/comparison_table.py results/i5-1335U/poredjenje.csv
"""
import csv
import statistics
import sys

MACHINE_COLUMNS = ["run_id", "machine", "cpu", "physical_cores", "logical_cpus", "ram_gb", "compiler", "flags",
                   "git_commit", "eigen_version", "mkl_version"]
RESULT_COLUMNS = ["matrix", "n", "nnz", "scalar", "solver", "threads", "pass", "repeat", "status", "reason",
                  "analyze_s", "factor_s", "solve_s", "total_s", "nnz_l", "flops", "iterations", "peak_mb",
                  "rel_residual", "fwd_error"]
COLUMNS = MACHINE_COLUMNS + RESULT_COLUMNS

TIMES = ["analyze_s", "factor_s", "solve_s", "total_s"]
UNSTABLE = 0.10  # the two passes' medians differ by more than this

SOLVER_LABELS = {
    "eigen-simplicial": "Eigen SimplicialLLT",
    "eigen-pardiso": "Eigen PardisoLLT (MKL)",
    "eigen-pardiso-md": "PardisoLLT, min. stepen",
    "ours-cholesky": "naš Cholesky",
    "eigen-cg": "Eigen CG",
    "ours-cg": "naš CG",
}
STATUS_LABELS = {
    "ok": "",
    "not_positive_definite": "nije pozitivno definitna",
    "not_converged": "nije konvergiralo",
    "skipped": "preskočeno",
    "failed": "greška",
}


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} nije rezultat scripts/compare.py: nema kolona {', '.join(missing)}")
        return list(reader)


def summarize(rows):
    """One entry per matrix, solver and thread count, from its latest run, in the order first seen."""
    groups = {}
    for row in rows:
        groups.setdefault((row["matrix"], row["solver"], int(row["threads"])), []).append(row)
    entries = []
    for (matrix, solver, threads), group in groups.items():
        latest = max(row["run_id"] for row in group)
        group = [row for row in group if row["run_id"] == latest]
        bad = [row for row in group if row["status"] != "ok"]
        first = bad[0] if bad else group[0]
        entry = {key: first[key] for key in MACHINE_COLUMNS + ["n", "nnz", "scalar", "status", "reason"]}
        entry.update(matrix=matrix, solver=solver, threads=threads, repeats=len(group), unstable=False)
        # Only failures of the same solve carry times worth showing, as for a CG that did not converge.
        timed = [row for row in group if row["total_s"] and row["status"] in ("ok", "not_converged")]
        if timed:
            # The phases shown are those of one real run, the median one, so they add up to its total.
            middle = sorted(timed, key=lambda row: float(row["total_s"]))[(len(timed) - 1) // 2]
            for key in TIMES + ["peak_mb", "rel_residual", "fwd_error", "flops"]:
                entry[key] = float(middle[key])
            for key in ("nnz_l", "iterations"):
                entry[key] = int(middle[key])
            totals = [float(row["total_s"]) for row in timed]
            entry["min_s"], entry["max_s"] = min(totals), max(totals)
            passes = [statistics.median(float(row["total_s"]) for row in timed if row["pass"] == number)
                      for number in sorted({row["pass"] for row in timed})]
            entry["unstable"] = max(passes) > (1.0 + UNSTABLE) * min(passes)
        entries.append(entry)
    return entries


def find(entries, matrix, solver, threads):
    for entry in entries:
        if (entry["matrix"], entry["solver"], entry["threads"]) == (matrix, solver, threads):
            return entry
    return None


def ratio(entries, entry, reference):
    """How many times faster `entry` is than `reference` with the same threads, or None."""
    other = find(entries, entry["matrix"], reference, entry["threads"])
    if entry["status"] != "ok" or other is None or other["status"] != "ok":
        return None
    return other["total_s"] / entry["total_s"]


def format_time(seconds):
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"


def format_table(entries):
    """A text table per matrix. Ratios above 1 mean that our solver is faster."""
    lines = []
    for matrix in dict.fromkeys(entry["matrix"] for entry in entries):
        own = [entry for entry in entries if entry["matrix"] == matrix]
        sized = next((entry for entry in own if entry["n"]), None)
        title = matrix
        if sized is not None:
            kind = "kompleksna" if sized["scalar"] == "complex" else "realna"
            title += f": {int(sized['n'])} redova, {int(sized['nnz'])} nenula, {kind}"
        lines += ["", title]
        lines.append(f"  {'solver':<24}{'niti':>4}  {'analiza':>10} {'faktoriz.':>10} {'rješavanje':>10} "
                     f"{'UKUPNO':>10}  {'min - max':<23} {'rezidual':>8}  odnos")
        for entry in own:
            start = f"  {SOLVER_LABELS.get(entry['solver'], entry['solver']):<24}{entry['threads']:>4}  "
            status = STATUS_LABELS.get(entry["status"], entry["status"])
            if "total_s" not in entry:
                lines.append(start + status + (f": {entry['reason']}" if entry["reason"] else ""))
                continue
            spread = f"{format_time(entry['min_s'])} - {format_time(entry['max_s'])}"
            notes = []
            if entry["solver"] == "ours-cholesky":
                for reference, name in (("eigen-simplicial", "SimplicialLLT"), ("eigen-pardiso", "PardisoLLT")):
                    value = ratio(own, entry, reference)
                    if value is not None:
                        notes.append(f"{value:.2f}x {name}")
            if entry["unstable"]:
                notes.append("nestabilno")
            if status:
                notes.append(status)
            lines.append(start + " ".join(f"{format_time(entry[key]):>10}" for key in TIMES) +
                         f"  {spread:<23} {entry['rel_residual']:>8.1e}  {', '.join(notes)}".rstrip())
    lines += ["", "Vremena su medijan ponavljanja. Odnos: koliko puta je naš solver brži od navedenog sa istim brojem "
                  "niti (ispod 1 je sporiji)."]
    return "\n".join(lines).lstrip("\n")


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        print(__doc__)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(format_table(summarize(load(sys.argv[1]))))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
