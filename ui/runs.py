"""The Pokreni tab: which matrices there are, and the run.sh commands for what the page asks.

The page never sends a command. It sends choices, every one is checked here, and commands are argument lists.
"""
import os
import pathlib
import re
import sys

import data
from jobs import ROOT, Job

import compare  # scripts/, which data.py put on the path

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MAX_UPLOAD = 2 * 2**30
MAX_REPEAT = 50
DEFAULT_MACHINE = "moja-pokretanja"  # apart from the measurements that are in the repository


class InputError(ValueError):
    pass


def folder(variable, default):
    """A folder run.sh uses."""
    path = pathlib.Path(os.path.expanduser(os.environ.get(variable, default)))
    return path if path.is_absolute() else ROOT / path


def data_dir():
    return folder("P08_DATA", "data")


def why_not():
    """Why nothing can be run here, or an empty string."""
    if sys.platform == "win32":
        return ("Pokretanje radi na Linuxu i WSL2. Na Windowsu se vide sačuvani rezultati. "
                "Za pokretanje otvorite WSL i u folderu projekta upišite ./run.sh ui")
    return ""


def options():
    facts = data.matrix_facts()
    matrices = [{"name": name, "megabytes": round(os.path.getsize(path) / 1e6, 1), "known": name in facts}
                for name, path in compare.matrix_files(data_dir()).items()]
    allowed = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
    _, cores = compare.cpu_order(allowed)
    return {"why_not": why_not(), "matrices": matrices, "data_dir": str(data_dir()), "cores": cores,
            "threads": compare.default_threads(cores), "solvers": compare.DIRECT_SOLVERS,
            "machine": DEFAULT_MACHINE}


def name_from(value, what):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise InputError(f"{what} smije imati samo slova, brojeve, tačku, crticu i donju crtu")
    return value


def job_for(request):
    """The job for {"matrices": [...], "threads": [...], "solvers": [...], "repeat": n, "machine": name}."""
    if why_not():
        raise InputError(why_not())
    chosen, available = request.get("matrices"), compare.matrix_files(data_dir())
    if not isinstance(chosen, list) or not chosen:
        raise InputError("Izaberite bar jednu matricu.")
    for name in chosen:
        if name not in available:
            raise InputError(f"Matrice {name} nema u folderu {data_dir()}.")
        name_from(name, "Ime matrice")
    threads, cpus = request.get("threads"), os.cpu_count() or 1
    if not isinstance(threads, list) or not threads or not all(type(t) is int and 1 <= t <= cpus for t in threads):
        raise InputError(f"Broj niti mora biti od 1 do {cpus}.")
    solvers = request.get("solvers")
    if not isinstance(solvers, list) or not solvers or any(s not in compare.DIRECT_SOLVERS for s in solvers):
        raise InputError("Izaberite bar jedan solver.")
    repeat = request.get("repeat")
    if type(repeat) is not int or not 2 <= repeat <= MAX_REPEAT:
        raise InputError(f"Broj ponavljanja mora biti od 2 do {MAX_REPEAT}.")
    machine = name_from(request.get("machine", DEFAULT_MACHINE), "Naziv rezultata")

    matrices, counts = ",".join(chosen), ",".join(map(str, sorted(set(threads))))
    commands = [["./run.sh", "bench", "--matrices", matrices, "--threads", counts, "--solvers", ",".join(solvers),
                 "--repeat", str(repeat), "--machine", machine, "--allow-battery"]]
    if "ours-cholesky" in solvers:
        commands.append(["./run.sh", "prikaz", "--matrices", matrices, "--threads", str(max(threads)),
                         "--machine", machine])
    return Job(", ".join(chosen), commands)


def save_upload(name, length, stream):
    """Stores the user's own matrix in the data folder. It appears whole or not at all."""
    if why_not():
        raise InputError(why_not())
    name_from(name, "Ime fajla")
    if not name.endswith((".mtx", ".txt")):
        raise InputError("Matrica mora biti .mtx ili .txt fajl.")
    if not 0 < length <= MAX_UPLOAD:
        raise InputError("Fajl je prazan ili veći od 2 GB.")
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target, part = folder / name, folder / (name + ".part")
    if compare.display_name(target) in compare.matrix_files(folder):
        raise InputError(f"Matrica {compare.display_name(target)} već postoji. Preimenujte fajl.")
    try:
        with open(part, "wb") as f:
            while length > 0:
                block = stream.read(min(length, 1 << 20))
                if not block:
                    raise InputError("Slanje fajla je prekinuto.")
                f.write(block)
                length -= len(block)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return compare.display_name(target)
