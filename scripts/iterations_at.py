#!/usr/bin/env python3
"""Iterations each of our solvers needed to bring ‖r‖ / ‖b‖ below each threshold, from bench_cg's
--solutions files, as a Markdown table per matrix.

Why: on some matrices (thermal2) the residual hovers just above the tolerance for hundreds of iterations,
so which iteration first crosses 1e-8 is decided by rounding, and a count at that one tolerance can move by
a third between two equally good preconditioners. Counts at several thresholds show the real difference.
Run the solvers to a tighter tolerance than the thresholds (e.g. --tol 1e-9) so every history reaches them.

Usage: scripts/iterations_at.py SOLUTIONS_DIR [--thresholds 1e-6,1e-7,1e-8,1e-9] [--solvers a,b,...]
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("solutions")
    parser.add_argument("--thresholds", default="1e-6,1e-7,1e-8,1e-9")
    parser.add_argument("--solvers", default=None, help="comma-separated, in this order; default all")
    args = parser.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]
    for path in sorted(Path(args.solutions).glob("*.json")):
        data = json.loads(path.read_text())
        histories = {h["solver"]: h["residuals"] for h in data.get("histories", [])}
        names = args.solvers.split(",") if args.solvers else list(histories)
        print(f"\n{data['matrix']}\n")
        print("| Solver | " + " | ".join(f"< {t:g}" for t in thresholds) + " |")
        print("| --- |" + " ---: |" * len(thresholds))
        for name in names:
            if name not in histories:
                continue
            residuals = histories[name]
            cells = []
            for t in thresholds:
                first = next((i for i, r in enumerate(residuals) if r < t), None)
                cells.append(str(first) if first is not None else "-")
            print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
