"""Everything the page shows, read from results/.

results/<machine>/poredjenje.csv    the comparison with Eigen, read through scripts/comparison_table.py, so the
                                    page and the table in the terminal cannot disagree
results/<machine>/cg.csv            conjugate gradients on the same matrices, Eigen's and ours, 1 to 8 threads
results/<machine>/propusnost.csv    the memory bandwidth of the machine (STREAM), which bounds the conjugate gradients
results/<machine>/rast.csv          CG and the direct solver on ever larger 3D meshes (./run.sh rast)
results/<machine>/prikaz/NAME.json  what cholesky_view found inside a matrix (scripts/make_views.py)
The CG measurements of the earlier phases come from their own CSV files, see cg_history().
"""
import csv
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

sys.path.insert(0, str(ROOT / "scripts"))
import comparison_table  # noqa: E402

COMPARISON = "poredjenje.csv"
ITERATIVE = "cg.csv"
BANDWIDTH = "propusnost.csv"
GROWTH = "rast.csv"
VIEWS = "prikaz"

# What each SuiteSparse matrix models.
KINDS = {
    "ecology2": "ekologija, strujno kolo na 2D mreži",
    "apache2": "3D konstrukcija",
    "tmt_sym": "elektromagnetika",
    "G3_circuit": "simulacija kola",
    "thermal2": "toplota na nepravilnoj mreži",
    "hood": "konstrukcija (hauba automobila)",
    "inline_1": "konstrukcija",
    "Emilia_923": "geomehanika",
    "ldoor": "konstrukcija (vrata)",
    "audikw_1": "konstrukcija (radilica)",
}
ENTRY_KEYS = ["matrix", "solver", "threads", "status", "reason", "repeats", "unstable", "analyze_s", "factor_s",
              "solve_s", "total_s", "min_s", "max_s", "peak_mb", "rel_residual", "fwd_error", "nnz_l", "flops",
              "iterations"]


def suite():
    with open(ROOT / "scripts" / "suite.json", encoding="utf-8") as f:
        return json.load(f)


def matrix_facts():
    """{name: where the matrix is from}, for those of suite.json."""
    listed = suite()
    facts = {pathlib.Path(entry["file"]).stem.removesuffix("_complex"): {"professor": True, "kind": "elektroenergetska mreža"}
             for entry in listed["professor"]}
    for entry in listed["files"]:
        facts[entry["name"]] = {"professor": False, "kind": KINDS.get(entry["name"], ""),
                                "page": f"https://sparse.tamu.edu/{entry['group']}/{entry['name']}"}
    return facts


def comparison(path):
    """The medians of one CSV. Each of our entries also says which Eigen it is compared with and the ratio."""
    entries = comparison_table.summarize(comparison_table.load(path))
    if not entries:
        raise ValueError(f"{path.name} nema nijedan red")
    sizes, out = {}, []
    for entry in entries:
        if entry["n"]:
            sizes[entry["matrix"]] = {"n": int(entry["n"]), "nnz": int(entry["nnz"]),
                                      "complex": entry["scalar"] == "complex"}
        kept = {key: entry[key] for key in ENTRY_KEYS if key in entry}
        if entry["solver"] == "ours-cholesky":
            best = comparison_table.best_eigen(entries, entry["matrix"], entry["threads"])
            value = comparison_table.ratio(entry, best)
            if value is not None:
                kept["versus"] = {"solver": best["solver"], "threads": best["threads"], "ratio": value}
        out.append(kept)
    last = max(entries, key=lambda entry: entry["run_id"])
    about = {key: last[key] for key in comparison_table.MACHINE_COLUMNS}
    order = list(dict.fromkeys(entry["matrix"] for entry in entries))
    return {"about": about, "entries": out,
            "matrices": [{"name": name, **sizes.get(name, {})} for name in order]}


def thumbnail(path, side=20):
    """The picture of A in a view (Picture::text in apps/cholesky_view.cpp) with at most `side` blocks in a row."""
    with open(path, encoding="utf-8") as f:
        view = json.load(f)
    cells, grid = view.get("a", ""), view.get("grid", 0)
    size = min(side, grid)
    out = ["0"] * (size * (size + 1) // 2)
    place = 0
    for row in range(grid):
        for col in range(row + 1):
            r, c = row * size // grid, col * size // grid
            small = r * (r + 1) // 2 + c
            out[small] = max(out[small], cells[place])
            place += 1
    return "".join(out)


def bandwidth(path):
    """{kernel: {threads: GB/s}} of a STREAM file, the best of its repeats."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            kinds = out.setdefault(row["kernel"], {})
            threads = int(row["threads"])
            kinds[threads] = max(kinds.get(threads, 0.0), float(row["best_gb_per_s"]))
    return out


def views_in(folder):
    return sorted(path.stem for path in (folder / VIEWS).glob("*.json"))


def machines(results_dir=None):
    """Every folder of results/ with a comparison, or only with views. A file that cannot be read says why."""
    out = []
    base = pathlib.Path(results_dir or RESULTS)
    for folder in sorted(path for path in base.glob("*") if path.is_dir()):
        path, views = folder / COMPARISON, views_in(folder)
        if not path.exists() and not views:
            continue
        machine = {"name": folder.name, "views": views, "entries": [], "matrices": [], "about": None, "iterative": [],
                   "iterative_matrices": [], "iterative_about": None, "bandwidth": {}, "growth": [], "growth_matrices": [],
                   "thumbs": {name: thumbnail(folder / VIEWS / f"{name}.json") for name in views}}
        if path.exists():
            try:
                machine.update(comparison(path))
                if (folder / ITERATIVE).exists():
                    found = comparison(folder / ITERATIVE)
                    machine.update(iterative=found["entries"], iterative_matrices=found["matrices"], iterative_about=found["about"])
                if (folder / BANDWIDTH).exists():
                    machine["bandwidth"] = bandwidth(folder / BANDWIDTH)
                if (folder / GROWTH).exists():
                    found = comparison(folder / GROWTH)
                    machine.update(growth=found["entries"], growth_matrices=found["matrices"])
            except (ValueError, KeyError, OSError) as error:
                machine["error"] = str(error)
        out.append(machine)
    return out


def view_path(machine, name, results_dir=None):
    """The file of a listed view, or None. Looking it up in the list keeps every other path out of reach."""
    base = pathlib.Path(results_dir or RESULTS)
    for folder in base.glob("*"):
        if folder.name == machine and name in views_in(folder):
            return folder / VIEWS / f"{name}.json"
    return None


# ---------- the conjugate gradient phases ----------

CG_SOURCES = [
    {"cpu": "AMD EPYC 9V74, 9 virtuelnih jezgara", "file": "OpenMP_AMD/OpenMP_ostalo/Podaci/iteracije.csv",
     "placements": ("T1", "T2", "T3", "T4", "T6", "T8", "T9"), "series": "standard",
     "note": "Mjerenja sa više od 9 niti su u dokumentu results/OpenMP_AMD/OpenMP_mjerenja.pdf."},
    {"cpu": "Intel i5-1335U, laptop", "file": "i5-1335U-linux/parallel/scaling-thermal2.csv",
     "placements": ("1P", "2P", "2P+HT", "E", "P+E", "all"), "series": None,
     "note": "Jezgre nisu jednake: do 3 niti rade brze, a 8 niti su samo spore jezgre."},
]


def cg_history(results_dir=None):
    """Time per CG iteration on thermal2: without threads and with every thread count, medians of the repeats."""
    out = []
    for source in CG_SOURCES:
        path = pathlib.Path(results_dir or RESULTS) / source["file"]
        if not path.exists():
            continue
        groups = {}
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if source["series"] and row["series"] != source["series"]:
                    continue
                key = (row["method"], row["placement"], int(row["threads"]))
                groups.setdefault(key, []).append(float(row["ms_per_iteration"]))
        methods = {}
        for (method, placement, threads), times in groups.items():
            entry = methods.setdefault(method, {"method": method, "sequential": None, "points": []})
            if placement == "seq":
                entry["sequential"] = statistics.median(times)
            elif placement in source["placements"]:
                entry["points"].append([threads, statistics.median(times)])
        for entry in methods.values():
            entry["points"].sort()
        out.append({"cpu": source["cpu"], "note": source["note"], "source": f"results/{source['file']}",
                    "methods": sorted(methods.values(), key=lambda entry: entry["method"])})
    return out


def everything(results_dir=None):
    return {"machines": machines(results_dir), "facts": matrix_facts(), "labels": comparison_table.SOLVER_LABELS,
            "statuses": comparison_table.STATUS_LABELS, "eigen": list(comparison_table.EIGEN_DIRECT),
            "cg": cg_history(results_dir)}
