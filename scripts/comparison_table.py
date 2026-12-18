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
                   "git_commit", "eigen_version", "mkl_version", "cholmod_version"]
RESULT_COLUMNS = ["matrix", "n", "nnz", "scalar", "solver", "threads", "pass", "repeat", "status", "reason",
                  "analyze_s", "factor_s", "solve_s", "total_s", "nnz_l", "flops", "iterations", "peak_mb",
                  "rel_residual", "fwd_error"]
COLUMNS = MACHINE_COLUMNS + RESULT_COLUMNS

TIMES = ["analyze_s", "factor_s", "solve_s", "total_s"]
UNSTABLE = 0.10  # the two passes' medians differ by more than this

SOLVER_LABELS = {
    "eigen-simplicial": "Eigen SimplicialLLT",
    "eigen-ldlt": "Eigen SimplicialLDLT",
    "eigen-cholmod": "Eigen Cholmod",
    "eigen-cholmod-md": "Eigen Cholmod, min. st.",
    "eigen-cholmod-eb": "Eigen Cholmod, Eigen BLAS",
    "eigen-cholmod-md-eb": "Eigen Cholmod, min. st., Eigen BLAS",
    "eigen-pardiso": "Eigen Pardiso (MKL)",
    "eigen-pardiso-md": "Eigen Pardiso, min. st.",
    "eigen-pardiso-pnd": "Eigen Pardiso, par. ND",
    "ours-cholesky": "naš Cholesky",
    "eigen-cg": "Eigen CG, Jacobi",
    "eigen-cg-ic": "Eigen CG, IC",
    "ours-cg": "naš CG, Jacobi",
    "ours-cg-ic0": "naš CG, IC(0)",
    "ours-cg-bj": "naš CG, blok IC(0)",
}
# Eigen's direct solvers. Our solver is compared with whichever of them is the fastest on each matrix.
EIGEN_DIRECT = ("eigen-simplicial", "eigen-ldlt", "eigen-cholmod", "eigen-cholmod-md", "eigen-cholmod-eb",
                "eigen-cholmod-md-eb", "eigen-pardiso", "eigen-pardiso-md", "eigen-pardiso-pnd")
# Our CG with the Jacobi preconditioner is compared with Eigen's with the same one, the IC(0) ones with the
# faster of Eigen's two.
EIGEN_CG = ("eigen-cg", "eigen-cg-ic")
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


def best_eigen(entries, matrix, threads, solvers=EIGEN_DIRECT):
    """The fastest of Eigen's direct solvers (or of `solvers`) on the matrix with at most that many threads, or
    None. At most, because a parallel run that is slower than the sequential one is nobody's best."""
    done = [entry for entry in entries if entry["matrix"] == matrix and entry["solver"] in solvers
            and entry["threads"] <= threads and entry["status"] == "ok"]
    return min(done, key=lambda entry: entry["total_s"], default=None)


def ratio(entry, other):
    """How many times faster `entry` is than `other`, or None."""
    if entry is None or other is None or entry["status"] != "ok" or other["status"] != "ok":
        return None
    return other["total_s"] / entry["total_s"]


def format_time(seconds):
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"


def format_table(entries):
    """A text table per matrix. Ratios above 1 mean that our solver is faster."""
    lines = []
    width = max([24] + [len(SOLVER_LABELS.get(entry["solver"], entry["solver"])) + 1 for entry in entries])
    for matrix in dict.fromkeys(entry["matrix"] for entry in entries):
        own = [entry for entry in entries if entry["matrix"] == matrix]
        sized = next((entry for entry in own if entry["n"]), None)
        title = matrix
        if sized is not None:
            kind = "kompleksna" if sized["scalar"] == "complex" else "realna"
            title += f": {int(sized['n'])} redova, {int(sized['nnz'])} nenula, {kind}"
        lines += ["", title]
        lines.append(f"  {'solver':<{width}}{'niti':>4}  {'analiza':>10} {'faktoriz.':>10} {'rješavanje':>10} "
                     f"{'UKUPNO':>10}  {'min - max':<23} {'rezidual':>8}  odnos")
        for entry in own:
            start = f"  {SOLVER_LABELS.get(entry['solver'], entry['solver']):<{width}}{entry['threads']:>4}  "
            status = STATUS_LABELS.get(entry["status"], entry["status"])
            if "total_s" not in entry:
                lines.append(start + status + (f": {entry['reason']}" if entry["reason"] else ""))
                continue
            spread = f"{format_time(entry['min_s'])} - {format_time(entry['max_s'])}"
            notes = []
            if entry["solver"] in ("ours-cholesky", "ours-cg", "ours-cg-ic0", "ours-cg-bj"):
                rivals = {"ours-cholesky": EIGEN_DIRECT, "ours-cg": ("eigen-cg",)}.get(entry["solver"], EIGEN_CG)
                best = best_eigen(own, matrix, entry["threads"], rivals)
                if best is not None and entry["status"] == "ok":
                    notes.append(f"{ratio(entry, best):.2f}x {SOLVER_LABELS[best['solver']]}, niti {best['threads']}")
            if entry["iterations"]:
                notes.append(f"{entry['iterations']} iteracija")
            if entry["unstable"]:
                notes.append("nestabilno")
            if status:
                notes.append(status)
            lines.append(start + " ".join(f"{format_time(entry[key]):>10}" for key in TIMES) +
                         f"  {spread:<23} {entry['rel_residual']:>8.1e}  {', '.join(notes)}".rstrip())
    lines += ["", "Vremena su medijan ponavljanja. Odnos: koliko puta je naš solver brži od najbržeg Eigenovog iste "
                  "vrste (direktnog ili CG-a) na toj matrici sa najviše toliko niti (ispod 1 je sporiji)."]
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
