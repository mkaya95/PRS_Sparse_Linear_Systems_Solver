#!/usr/bin/env python3
"""Writes two matrices whose graphs have no small separator, so the comparison also covers what our solver does not suit.

Matrices from meshes and power grids can be split in two by removing a few rows. In these two graphs every split cuts
through a large part of the edges, so nested dissection does not help and most of the factor becomes dense:

  slucajni_graf    8,000 vertices and 24,000 edges between random pairs
  mreza_cvorista   40,000 vertices that join one by one, each with 2 edges, more likely to vertices that already have
                   many (A.-L. Barabasi, R. Albert, Science 286, 1999). Social networks and the web look like this

The values are the Laplacian of the graph plus the identity. The same files come out every time.

Usage: python3 scripts/make_graphs.py [FOLDER]    (default: data)
"""
import pathlib
import random
import sys


def random_graph(vertices, count, rng):
    edges = set()
    while len(edges) < count:
        a, b = rng.randrange(vertices), rng.randrange(vertices)
        if a != b:
            edges.add((max(a, b), min(a, b)))
    return edges


def network_with_hubs(vertices, rng):
    edges = {(1, 0)}
    ends = [0, 1]  # every vertex once per edge it has
    for v in range(2, vertices):
        for u in {rng.choice(ends), rng.choice(ends)}:
            edges.add((v, u))
            ends += (v, u)
    return edges


def write_matrix(path, vertices, edges):
    diagonal = [1] * vertices
    for a, b in edges:
        diagonal[a] += 1
        diagonal[b] += 1
    with open(path, "w", encoding="ascii", newline="\n") as out:
        out.write(f"%%MatrixMarket matrix coordinate real symmetric\n{vertices} {vertices} {vertices + len(edges)}\n")
        out.writelines(f"{v + 1} {v + 1} {value}\n" for v, value in enumerate(diagonal))
        out.writelines(f"{a + 1} {b + 1} -1\n" for a, b in sorted(edges))


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    write_matrix(folder / "slucajni_graf.mtx", 8000, random_graph(8000, 24000, random.Random(1)))
    write_matrix(folder / "mreza_cvorista.mtx", 40000, network_with_hubs(40000, random.Random(1)))
    print(f"slucajni_graf.mtx i mreza_cvorista.mtx su u folderu {folder}")


if __name__ == "__main__":
    if len(sys.argv) > 2 or sys.argv[1:2] in (["-h"], ["--help"]):
        sys.exit(__doc__.strip())
    main(pathlib.Path(sys.argv[1] if len(sys.argv) == 2 else "data"))
