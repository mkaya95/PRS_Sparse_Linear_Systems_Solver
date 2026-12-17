#!/usr/bin/env python3
"""Prikaz rezultata u browseru: svaka matrica, rad niti, poređenje sa Eigenom i mjerenje svojih matrica.

  python3 ui/server.py [--port 8008]      pa otvoriti ispisanu adresu
  python3 ui/server.py --izvoz FAJL.html  isti prikaz kao jedan HTML fajl, koji se otvara i bez servera

Ne trebaju dodatni paketi. Sačuvani rezultati se vide i bez kompajliranja, i na Windowsu. Pokretanje radi na
Linuxu i WSL2. Server odgovara samo ovom računaru, a zahtjevi koji nešto pokreću moraju nositi zaglavlje X-P08
koje šalje naša stranica, pa ih druge stranice ne mogu izazvati.
"""
import argparse
import json
import mimetypes
import pathlib
import re
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import data  # noqa: E402
import heat  # noqa: E402
import runs  # noqa: E402
from jobs import Busy, Runner  # noqa: E402

STATIC = pathlib.Path(__file__).resolve().parent / "static"
LOOPBACK = ("127.0.0.1", "localhost", "[::1]")
RUNNER = Runner()
FLAT = heat.Flat()


class Handler(BaseHTTPRequestHandler):
    server_version = "p08-ui"

    def log_message(self, fmt, *args):
        pass  # the terminal shows the address, not every request

    def host_ok(self):
        """Refuses names other than localhost, so a site that rebinds its DNS to 127.0.0.1 gets nothing."""
        host = self.headers.get("Host") or ""
        name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0]
        return name in LOOPBACK

    def send(self, body, kind, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload, status=HTTPStatus.OK):
        self.send(json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8", status)

    def send_problem(self, message, status):
        self.send_json({"error": message}, status)

    def do_GET(self):
        if not self.host_ok():
            return self.send_problem("Server odgovara samo na localhost.", HTTPStatus.FORBIDDEN)
        url = urllib.parse.urlsplit(self.path)
        query = {key: values[0] for key, values in urllib.parse.parse_qs(url.query).items()}
        if url.path == "/api/data":
            return self.send_json(data.everything())
        if url.path == "/api/view":
            path = data.view_path(query.get("machine"), query.get("matrix"))
            if path is None:
                return self.send_problem("Za ovu matricu još nema prikaza.", HTTPStatus.NOT_FOUND)
            return self.send(path.read_bytes(), "application/json; charset=utf-8")
        if url.path == "/api/run":
            offset = query.get("offset", "0")
            job = RUNNER.job
            return self.send_json({"options": runs.options() if "options" in query else None,
                                   "job": job.snapshot(int(offset) if offset.isdigit() else 0) if job else None})
        return self.send_static(url.path)

    def do_POST(self):
        # The connection is closed after a refusal, because the body was not read.
        self.close_connection = True
        if not self.host_ok() or self.headers.get("X-P08") != "1":
            return self.send_problem("Zahtjev je odbijen.", HTTPStatus.FORBIDDEN)
        url = urllib.parse.urlsplit(self.path)
        length = self.headers.get("Content-Length") or "0"
        length = int(length) if length.isdigit() else 0
        try:
            if url.path == "/api/run":
                request = json.loads(self.rfile.read(min(length, 100_000)) or b"{}")
                if not isinstance(request, dict):
                    raise runs.InputError("Neispravan zahtjev.")
                return self.send_json({"job": RUNNER.start(runs.job_for(request)).snapshot()})
            if url.path == "/api/heat":
                return self.send(FLAT.ask(json.loads(self.rfile.read(min(length, heat.MAX_REQUEST)) or b"null")),
                                 "application/octet-stream")
            if url.path == "/api/stop":
                return self.send_json({"stopping": RUNNER.stop()})
            if url.path == "/api/upload":
                name = urllib.parse.parse_qs(url.query).get("name", [""])[0]
                return self.send_json({"matrix": runs.save_upload(name, length, self.rfile)})
        except Busy as error:
            return self.send_problem(str(error), HTTPStatus.CONFLICT)
        except heat.Unavailable as error:
            return self.send_problem(str(error), HTTPStatus.SERVICE_UNAVAILABLE)
        except (runs.InputError, heat.BadRequest, json.JSONDecodeError) as error:
            return self.send_problem(str(error), HTTPStatus.BAD_REQUEST)
        except OSError as error:
            return self.send_problem(f"Fajl se ne može sačuvati: {error.strerror}", HTTPStatus.INTERNAL_SERVER_ERROR)
        return self.send_problem("Nema te adrese.", HTTPStatus.NOT_FOUND)

    def send_static(self, path):
        relative = "index.html" if path in ("", "/") else urllib.parse.unquote(path).lstrip("/")
        target = (STATIC / relative).resolve()
        if STATIC.resolve() not in target.parents or not target.is_file():
            return self.send_problem("Nema te adrese.", HTTPStatus.NOT_FOUND)
        # Windows may have .js registered as text/plain, and then the browser would refuse to run it.
        kind = "text/javascript" if target.suffix == ".js" else mimetypes.guess_type(target.name)[0] or "text/plain"
        return self.send(target.read_bytes(), kind + "; charset=utf-8")


def embed(value):
    """JSON that is safe inside a <script> element."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def standalone():
    """The page with its styles, scripts and all data inside."""
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    page = re.sub(r'<link rel="stylesheet" href="([\w.-]+)">',
                  lambda m: f"<style>\n{(STATIC / m[1]).read_text(encoding='utf-8')}</style>", page)
    everything = data.everything()
    views = {f"{machine['name']}/{name}": json.loads(data.view_path(machine["name"], name).read_text(encoding="utf-8"))
             for machine in everything["machines"] for name in machine["views"]}
    saved = f"<script>window.P08_SAVED = {embed({'data': everything, 'views': views})};</script>\n"
    page = re.sub(r'<script src="([\w.-]+)"></script>',
                  lambda m: f"<script>\n{(STATIC / m[1]).read_text(encoding='utf-8')}</script>", page)
    return page.replace("<script>", saved + "<script>", 1)


def make_server(port):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--tab", default="", help="dio prikaza u ispisanoj adresi, npr. grijanje")
    parser.add_argument("--izvoz", metavar="FAJL.html", help="sačuva prikaz u jedan fajl i završi")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.izvoz:
        pathlib.Path(args.izvoz).write_text(standalone(), encoding="utf-8", newline="\n")
        print(f"Sačuvano: {args.izvoz}")
        return 0
    try:
        server = make_server(args.port)
    except OSError as error:
        print(f"Port {args.port} se ne može koristiti: {error.strerror}. Probajte --port {args.port + 1}.")
        return 1
    address = f"http://localhost:{server.server_address[1]}/" + (f"#{args.tab}" if args.tab else "")
    print(f"Otvorite {address} u browseru. Ctrl+C zaustavlja server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer je zaustavljen.")
        RUNNER.stop()
    finally:
        FLAT.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
