#!/usr/bin/env python3
"""Records the heating of the flat (tab Grijanje) for the page without a server: ui/static/heat-data.js.

  python3 scripts/record_heat.py --build build/release

The flat, its heaters and the model are the same as live (ui/static/flat.js, apps/heat_model.hpp). Only every 4th cell
in both directions is kept, in steps of 0.05 °C, as differences between pictures: first the low bytes of all of them,
then the high bytes, which compress to almost nothing.
"""
import argparse
import array
import base64
import gzip
import json
import pathlib
import platform
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ui"))

import heat  # noqa: E402

STATIC = ROOT / "ui" / "static"
EVERY, DEGREE = 4, 0.05
STEPS = 18  # of 20 s between two pictures: 6 minutes
# Hours from the start, what is said about it, and what changes.
STORY = [
    (0, "Grijalice se pale u stanu od 10 °C, a napolju je −5 °C.", {}),
    (9, "Otvoren je prozor u dnevnom boravku. Matrica se promijenila, pa treba nova faktorizacija.", {"open": "dnevni-prozor"}),
    (10, "Prozor je zatvoren.", {"close": "dnevni-prozor"}),
    (13, "Vanjski zidovi su dobili izolaciju. Grijanju treba mnogo manje struje.", {"insulated": True}),
]
HOURS = 18


def read_flat():
    text = (STATIC / "flat.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("const FLAT = ") + len("const FLAT = "):].rstrip().rstrip(";"))


def letters(flat, opened):
    """The plan, one letter per cell, as in ui/static/heat.js."""
    nx, ny = round(flat["width"] / flat["cell"]), round(flat["height"] / flat["cell"])
    cells = bytearray(b"." * (nx * ny))

    def put(area, letter):
        x0, y0, x1, y1 = (round(v / flat["cell"]) for v in (area[0], area[1], area[0] + area[2], area[1] + area[3]))
        for row in range(y0, y1):
            cells[row * nx + x0:row * nx + x1] = letter * (x1 - x0)

    for group, letter in (("shell", b"w"), ("inside", b"a"), ("walls", b"i")):
        for area in flat[group]:
            put(area, letter)
    for o in flat["openings"]:
        is_open = o["id"] in opened
        put(o["area"], (b"G" if is_open else b"g") if o["kind"] == "window" else (b"a" if is_open else b"d"))
    return nx, ny, cells.decode("ascii")


def split(answer):
    end = answer.index(b"\n") + 1
    return json.loads(answer[:end]), answer[end:]


def record(program):
    flat = read_flat()
    opened, insulated = {o["id"] for o in flat["openings"] if o["open"]}, False
    heaters = [{key: r[key] for key in ("x", "y", "width", "height", "watts")} for r in flat["heaters"]]
    runner = heat.Flat(program)
    pictures, numbers, events, factor, solve = [], [], [], [], []
    for picture in range(HOURS * 3600 // (STEPS * 20)):
        hour = picture * STEPS * 20 / 3600
        changes = [event for event in STORY if event[0] == hour]
        for _, said, change in changes:
            opened |= {change["open"]} if "open" in change else set()
            opened -= {change["close"]} if "close" in change else set()
            insulated = change.get("insulated", insulated)
            nx, ny, plan = letters(flat, opened)
            wall = flat["outer_wall"]["insulated" if insulated else "bare"]
            made, _ = split(runner.ask({"do": "plan", "nx": nx, "ny": ny, "cell": flat["cell"], "wall": wall, "plan": plan}))
            if picture == 0:
                first = made
                runner.ask({"do": "reset", "celsius": flat["start"]})
            factor.append(made["factor_s"])
            events.append({"picture": picture, "said": said, "open": sorted(opened), "insulated": insulated})
        said, field = split(runner.ask({"do": "step", "steps": STEPS, **flat["climate"], "heaters": heaters}))
        solve.append(said["solve_s"])
        numbers.append([round(said["mean"], 2), round(said["comfortable"], 3), round(said["watts"])])
        values = array.array("h", field)
        if sys.byteorder == "big":
            values.byteswap()
        pictures.append([round(values[y * nx + x] / 100 / DEGREE)
                         for y in range(EVERY // 2, ny, EVERY) for x in range(EVERY // 2, nx, EVERY)])
    runner.close()
    changes = pictures[0] + [b - a for before, after in zip(pictures, pictures[1:]) for a, b in zip(before, after)]
    changes = bytes(v & 255 for v in changes) + bytes(v >> 8 & 255 for v in changes)
    return {"every": EVERY, "degree": DEGREE, "minutes": STEPS * 20 / 60, "pictures": len(pictures),
            "events": events, "numbers": numbers, "unknowns": first["unknowns"], "threads": first["threads"],
            "analyze_s": first["analyze_s"], "factor_s": statistics.median(factor), "solve_s": statistics.median(solve),
            "steps": STEPS * len(pictures), "factorizations": len(factor),
            "field": base64.b64encode(gzip.compress(changes, 9, mtime=0)).decode("ascii")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=pathlib.Path, default=ROOT / "build" / "release")
    parser.add_argument("--out", type=pathlib.Path, default=STATIC / "heat-data.js")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if platform.system() == "Windows":
        return "Snimanje radi na Linuxu i WSL2."
    saved = record(args.build / "heat")
    args.out.write_text("// Made by scripts/record_heat.py.\nconst HEAT_DATA = " + json.dumps(saved, ensure_ascii=False) + ";\n",
                        encoding="utf-8", newline="\n")
    print(f"Sačuvano: {args.out}, {args.out.stat().st_size / 1000:.0f} kB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
