#!/usr/bin/env python3
"""Downloads the benchmark matrices: those of the assignment from Google Drive, the rest from SuiteSparse.

scripts/suite.json lists them. The assignment's files keep their names and are checked against the SHA-256
recorded there. --professor downloads only those three, 27 MB.

A SuiteSparse matrix ends up as DATA_DIR/NAME.mtx. The main host may refuse scripted downloads, so
each file is tried there and then on the collection's University of Florida mirror. If neither
sends the whole file, this prints a FAILED line with the page to download it from by browser.

Example: python3 scripts/download_matrices.py --data-dir ~/p08/data --only thermal2,G3_circuit
"""
import argparse
import hashlib
import http.client
import json
import os
import pathlib
import shutil
import sys
import tarfile
import tempfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE_URLS = [
    "https://sparse.tamu.edu/MM/{group}/{name}.tar.gz",
    "https://www.cise.ufl.edu/research/sparse/MM/{group}/{name}.tar.gz",
]
DRIVE_URL = "https://drive.usercontent.google.com/download?id={drive_id}&export=download"


def open_url(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "p08-matrix-download/1.0"}),
                                  timeout=300)


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_professor(entry, data_dir):
    """Downloads one of the professor's files. Returns False if a correct copy is already there."""
    target = os.path.join(data_dir, entry["file"])
    if os.path.exists(target) and sha256_of(target) == entry["sha256"]:
        return False
    with tempfile.TemporaryDirectory(dir=data_dir) as work:
        part = os.path.join(work, "download")
        with open_url(DRIVE_URL.format(**entry)) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out)
        # Drive answers a file it will not serve with a web page, which this catches too.
        if sha256_of(part) != entry["sha256"]:
            raise ValueError("the downloaded file is not the expected one (SHA-256 differs)")
        os.replace(part, target)
    return True


def declared_rows(path):
    """Reads the row count from a Matrix Market size line."""
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("%") or not line.strip():
                continue
            return int(line.split()[0])
    return None


def download_archive(entry, archive):
    """Saves the archive from the first host that sends all of it, or raises the last host's error."""
    last_error = None
    for template in BASE_URLS:
        url = template.format(group=entry["group"], name=entry["name"])
        try:
            with open_url(url) as response, open(archive, "wb") as out:
                shutil.copyfileobj(response, out)
                size, expected = out.tell(), int(response.headers.get("Content-Length") or 0)
            # A connection that breaks off looks like the end of the file.
            if size < expected:
                raise OSError(f"the connection broke off after {size} of {expected} bytes")
            return
        except (OSError, http.client.HTTPException) as error:
            last_error = error
    raise last_error


def fetch(entry, data_dir):
    name = entry["name"]
    target = os.path.join(data_dir, name + ".mtx")
    with tempfile.TemporaryDirectory(dir=data_dir) as work:
        archive = os.path.join(work, name + ".tar.gz")
        download_archive(entry, archive)
        # Copy the one expected member by name, so paths inside the archive are never used.
        member_name = f"{name}/{name}.mtx"
        extracted = os.path.join(work, name + ".mtx")
        with tarfile.open(archive, "r:gz") as tar:
            source = tar.extractfile(member_name)
            if source is None:
                raise ValueError(f"{member_name} is not a regular file in the archive")
            with source, open(extracted, "wb") as out:
                shutil.copyfileobj(source, out)
        rows = declared_rows(extracted)
        if rows != entry["rows"]:
            raise ValueError(f"size line says {rows} rows, expected {entry['rows']}")
        os.replace(extracted, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--suite", default=str(ROOT / "scripts" / "suite.json"))
    parser.add_argument("--only", default=None, help="comma-separated matrix names")
    parser.add_argument("--professor", action="store_true", help="only the three matrices of the assignment (pegase_*)")
    args = parser.parse_args()

    with open(args.suite, encoding="utf-8") as f:
        suite = json.load(f)
    entries = [] if args.professor else suite.get("files", [])
    wanted = set(args.only.split(",")) if args.only else None
    os.makedirs(args.data_dir, exist_ok=True)

    failures = 0
    for entry in suite.get("professor", []):
        name = pathlib.Path(entry["file"]).stem.removesuffix("_complex")
        if wanted is not None and name not in wanted:
            continue
        try:
            print(f"OK {name}" if fetch_professor(entry, args.data_dir) else f"OK {name}: already downloaded", flush=True)
        except (OSError, ValueError) as error:
            failures += 1
            print(f"FAILED {name}: {error}\n  Download by browser from https://drive.google.com/file/d/"
                  f"{entry['drive_id']}/view and save it as {os.path.join(args.data_dir, entry['file'])}", flush=True)
    for entry in entries:
        name = entry["name"]
        if wanted is not None and name not in wanted:
            continue
        if os.path.exists(os.path.join(args.data_dir, name + ".mtx")):
            print(f"OK {name}: already downloaded")
            continue
        try:
            fetch(entry, args.data_dir)
            print(f"OK {name}", flush=True)
        except (OSError, EOFError, ValueError, KeyError, http.client.HTTPException, tarfile.TarError) as error:
            failures += 1
            print(
                f"FAILED {name}: {error}\n"
                f"  Download by browser from https://sparse.tamu.edu/{entry['group']}/{name} (Matrix Market format),\n"
                f"  extract it, and save the file as {os.path.join(args.data_dir, name + '.mtx')}",
                flush=True,
            )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
