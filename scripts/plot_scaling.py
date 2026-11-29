#!/usr/bin/env python3
"""Draws each method's best speedup per iteration over its sequential run, against the memory roof.

The roof is STREAM's read bandwidth with every thread over its bandwidth with one: no memory-bound
method can beat it. Reads thread_sweep.py's CSVs.

Usage: scripts/plot_scaling.py SCALING.csv STREAM.csv OUT.png
"""
import csv
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"

ORDER = [
    ("cg_jacobi", "cg_jacobi"),
    ("cg_sell_jacobi", "cg_sell_jacobi"),
    ("cg_sgs", "cg_sgs (exact)"),
    ("cg_ic", "cg_ic (exact)"),
    ("cg_ic_fixed", "cg_ic_fixed (exact)"),
    ("cg_ic0", "cg_ic0 (exact)"),
    ("cg_ic0_rcm", "cg_ic0_rcm (exact)"),
    ("cg_sgs_bj", "cg_sgs_bj"),
    ("cg_ic_fixed_bj", "cg_ic_fixed_bj"),
    ("cg_ic0_bj", "cg_ic0_bj"),
    ("cg_ic0_rcm_bj", "cg_ic0_rcm_bj"),
    ("eigen_e1", "Eigen E1 (its OpenMP)"),
    ("eigen_e4", "Eigen E4 (its OpenMP)"),
]


def main():
    scaling, stream, out = sys.argv[1:4]
    times = defaultdict(list)
    for row in csv.DictReader(open(scaling, encoding="utf-8")):
        if row.get("ms_per_iteration"):
            method = row["method"].removesuffix("_omp")
            times[(method, row["placement"])].append(float(row["ms_per_iteration"]))
    medians = {key: statistics.median(values) for key, values in times.items()}

    reads = {}
    for row in csv.DictReader(open(stream, encoding="utf-8")):
        if row["kernel"] == "read":
            reads[int(row["threads"])] = max(reads.get(int(row["threads"]), 0), float(row["best_gb_per_s"]))
    roof = max(reads.values()) / reads[1]

    labels, speedups, notes = [], [], []
    for method, label in ORDER:
        base = medians.get((method, "seq"))
        parallel = {p: t for (m, p), t in medians.items() if m == method and p not in ("seq", "1P")}
        if base is None or not parallel:
            continue
        placement, best = min(parallel.items(), key=lambda item: item[1])
        labels.append(label)
        speedups.append(base / best)
        notes.append(f"{base / best:.2f}×  {base:.1f} → {best:.1f} ms, {placement}")

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(labels) + 1.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    positions = list(range(len(labels)))[::-1]
    ax.barh(positions, [s - 1 for s in speedups], left=1, height=0.55, color=SERIES, edgecolor=SURFACE, linewidth=2)
    column = roof + 0.04  # the values sit in one column right of the roof, clear of the bars and the line
    for y, note in zip(positions, notes):
        ax.text(column, y, note, va="center", ha="left", fontsize=8.5, color=TEXT)
    ax.axvline(roof, color=TEXT_SECONDARY, linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(roof - 0.01, len(labels) - 0.4, f"memory roof {roof:.2f}×\nSTREAM read, all threads / one", ha="right",
            va="bottom", fontsize=8.5, color=TEXT_SECONDARY)
    ax.set_yticks(positions, labels, fontsize=9, color=TEXT)
    ax.set_xlim(1.0, roof + 0.62)
    ax.set_ylim(-0.6, len(labels) + 0.7)
    ax.set_xticks([1.0, 1.1, 1.2, 1.3, 1.4, 1.5])
    ax.set_xlabel("speedup per iteration over the sequential run, thermal2, best placement\n"
                  "(_bj methods also need 10-25% more iterations; exact methods keep their sweeps sequential)",
                  fontsize=9, color=TEXT_SECONDARY)
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("OpenMP on the i5-1335U: no method can pass the memory roof", loc="left", fontsize=11,
                 color=TEXT)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE)


if __name__ == "__main__":
    main()
