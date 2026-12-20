"""Tests for the browser page: its data, the pictures of a matrix, jobs and the server. Usage: test_ui.py BUILD_DIR"""
import base64
import csv
import gzip
import http.client
import io
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ui"))
sys.path.insert(0, str(ROOT / "scripts"))

import comparison_table  # noqa: E402
import data  # noqa: E402
import heat  # noqa: E402
import jobs  # noqa: E402
import record_heat  # noqa: E402
import runs  # noqa: E402
import server  # noqa: E402

BUILD_DIR = None  # set in __main__
STATIC = ROOT / "ui" / "static"


class InFolder(unittest.TestCase):
    """A test with a temporary folder of its own."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)

    def write_comparison(self, machine, rows):
        path = self.folder / machine / "poredjenje.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, comparison_table.COLUMNS, lineterminator="\n")
            writer.writeheader()
            for solver, threads, seconds, status in rows:
                writer.writerow({**dict.fromkeys(comparison_table.COLUMNS, "0"), "run_id": "1", "cpu": "Test CPU",
                                 "matrix": "m", "n": "10", "nnz": "28", "scalar": "complex", "solver": solver,
                                 "threads": threads, "status": status, "reason": "", "pass": 1,
                                 "total_s": seconds})

    def write_view(self, machine, name, text="{}"):
        path = self.folder / machine / "prikaz" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


class Data(InFolder):
    def test_our_entries_carry_the_ratio_of_the_table_in_the_terminal(self):
        self.write_comparison("stroj", [("ours-cholesky", 1, 2.0, "ok"), ("ours-cholesky", 4, 1.0, "ok"),
                                        ("eigen-cholmod", 1, 3.0, "ok"), ("eigen-simplicial", 1, 6.0, "ok"),
                                        ("eigen-pardiso", 4, 0.5, "failed")])
        machine, = data.machines(self.folder)
        self.assertEqual((machine["name"], machine["about"]["cpu"], machine["views"]), ("stroj", "Test CPU", []))
        self.assertEqual(machine["matrices"], [{"name": "m", "n": 10, "nnz": 28, "complex": True}])
        ours = {e["threads"]: e["versus"] for e in machine["entries"] if e["solver"] == "ours-cholesky"}
        self.assertEqual(ours, {1: {"solver": "eigen-cholmod", "threads": 1, "ratio": 1.5},
                                4: {"solver": "eigen-cholmod", "threads": 1, "ratio": 3.0}})
        self.assertFalse([e for e in machine["entries"] if "versus" in e and e["solver"] != "ours-cholesky"])

    def test_conjugate_gradients_stay_apart_from_the_comparison(self):
        self.write_comparison("stroj", [("ours-cholesky", 1, 2.0, "ok")])
        self.write_comparison("drugi", [("ours-cg", 1, 9.0, "not_converged")])
        (self.folder / "drugi" / "poredjenje.csv").rename(self.folder / "stroj" / "cg.csv")
        machine, = data.machines(self.folder)
        self.assertEqual([e["solver"] for e in machine["entries"]], ["ours-cholesky"])
        self.assertEqual([(e["solver"], e["status"], e["total_s"]) for e in machine["iterative"]],
                         [("ours-cg", "not_converged", 9.0)])

    def test_the_bandwidth_and_the_growth_come_with_the_machine(self):
        self.write_comparison("stroj", [("ours-cholesky", 1, 2.0, "ok")])
        (self.folder / "stroj" / "propusnost.csv").write_text(
            "threads,kernel,best_gb_per_s\n1,read,20.5\n1,read,27.0\n8,read,45.0\n8,copy,30.0\n", encoding="utf-8")
        self.write_comparison("drugi", [("ours-cg", 8, 3.0, "ok")])
        (self.folder / "drugi" / "poredjenje.csv").rename(self.folder / "stroj" / "rast.csv")
        machine, = data.machines(self.folder)
        self.assertEqual(machine["bandwidth"], {"read": {1: 27.0, 8: 45.0}, "copy": {8: 30.0}})
        self.assertEqual([(e["solver"], e["threads"]) for e in machine["growth"]], [("ours-cg", 8)])
        self.assertEqual(machine["iterative"], [])

    def test_a_broken_file_says_so_and_does_not_hide_the_others(self):
        self.write_comparison("a", [("ours-cholesky", 1, 2.0, "ok")])
        self.write_comparison("b", [])
        self.write_comparison("c", [])
        (self.folder / "c" / "poredjenje.csv").write_text("x,y\n1,2\n")
        self.write_view("d", "hood")
        (self.folder / "prazan").mkdir()
        machines = {m["name"]: m for m in data.machines(self.folder)}
        self.assertEqual(set(machines), {"a", "b", "c", "d"})
        self.assertNotIn("error", machines["a"])
        self.assertTrue(machines["b"]["error"] and machines["c"]["error"])
        self.assertEqual((machines["d"]["views"], machines["d"]["entries"]), (["hood"], []))

    def test_a_thumbnail_keeps_the_strongest_block(self):
        path = self.folder / "slika.json"
        path.write_text(json.dumps({"grid": 4, "a": "9" + "01" + "200" + "0003"}))
        self.assertEqual(data.thumbnail(path, 2), "923")
        self.assertEqual(data.thumbnail(path), "9" + "01" + "200" + "0003")
        path.write_text("{}")
        self.assertEqual(data.thumbnail(path), "")

    def test_only_listed_views_are_found(self):
        self.write_view("stroj", "hood")
        (self.folder / "tajna.json").write_text("{}")
        self.assertEqual(data.view_path("stroj", "hood", self.folder), self.folder / "stroj" / "prikaz" / "hood.json")
        for machine, name in (("stroj", "nema"), ("stroj", "../../tajna"), ("..", "hood"), (None, None)):
            with self.subTest(machine=machine, name=name):
                self.assertIsNone(data.view_path(machine, name, self.folder))

    def test_what_is_in_the_repository_can_be_shown(self):
        everything = json.loads(json.dumps(data.everything(), allow_nan=False))
        self.assertFalse([m["error"] for m in everything["machines"] if "error" in m])
        self.assertTrue(everything["facts"]["pegase_8"]["professor"])
        self.assertEqual(everything["facts"]["hood"]["page"], "https://sparse.tamu.edu/GHS_psdef/hood")
        self.assertEqual(len(everything["cg"]), 2)
        for source in everything["cg"]:
            methods = {m["method"]: m for m in source["methods"]}
            self.assertGreater(methods["cg_jacobi"]["sequential"], 1.0)
            self.assertGreaterEqual(len(methods["cg_jacobi"]["points"]), 5)


class View(InFolder):
    """cholesky_view against a count by hand."""

    # 1 is connected with everything, so eliminating it first would fill L.
    ARROW = [(0, 0, 9.0)] + [(i, i, 4.0) for i in range(1, 6)] + [(i, 0, 1.0) for i in range(1, 6)]

    def view(self, spec, *options):
        out = self.folder / "view.json"
        done = subprocess.run([os.path.join(BUILD_DIR, "cholesky_view"), "--matrix", str(spec), "--out", str(out),
                               *map(str, options)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(out.read_text())

    def arrow(self):
        path = self.folder / "strelica.txt"
        path.write_text("".join(f"{i + 1} {j + 1} {v}\n" + (f"{j + 1} {i + 1} {v}\n" if i != j else "")
                                for i, j, v in self.ARROW))
        return path

    def test_a_small_matrix_is_drawn_entry_by_entry(self):
        view = self.view(self.arrow(), "--threads", 2)
        self.assertEqual((view["matrix"], view["n"], view["nnz"], view["grid"]), ("strelica", 6, 16, 6))
        self.assertEqual((view["complex"], view["row_nnz"]), (False, [2, 6]))
        rows = [view["a"][r * (r + 1) // 2:(r + 1) * (r + 2) // 2] for r in range(6)]
        self.assertEqual(rows, ["9", "99", "909", "9009", "90009", "900009"])
        sizes = {o["name"]: o for o in view["orderings"]}
        self.assertEqual(sizes["natural"]["nnz_l"], 21)  # full
        self.assertEqual(sizes["minimum-degree"]["nnz_l"], 11)  # as in A
        self.assertEqual(sizes["minimum-degree"]["flops"], 5 * 2**2 + 1)
        self.assertEqual(view["ordered"].count("9"), 11)
        self.assertEqual(view["factor"], "9" * 21)  # so small that L is stored as one dense block

    def test_the_pictures_of_a_mesh_agree_with_each_other(self):
        view = self.view("poisson2d:40", "--grid", 50, "--threads", 3, "--repeat", 2)
        cells = 50 * 51 // 2
        self.assertEqual([len(view[key]) for key in ("a", "ordered", "factor")], [cells] * 3)
        for ordered, factor in zip(view["ordered"], view["factor"]):
            self.assertLessEqual(ordered, factor)  # L has every entry of P A P^T
        used = next(o for o in view["orderings"] if o["name"] == view["ordering"])
        self.assertEqual(used["nnz_l"], min(o["nnz_l"] for o in view["orderings"]))
        self.assertEqual(view["mesh"]["side"], 40)
        self.assertEqual(len(view["mesh"]["nested-dissection"]), 1600)

    def test_the_units_are_a_tree_and_the_recordings_fit_it(self):
        view = self.view("poisson2d:60", "--threads", "1,3", "--repeat", 2)
        self.assertEqual([run["threads"] for run in view["runs"]], [1, 3])
        for run in view["runs"]:
            units, columns = run["units"], 0
            for index, (first, own, end, parent, work) in enumerate(units):
                self.assertTrue(0 <= first <= own < end <= 3600 and work > 0)
                columns += end - own
                if parent >= 0:
                    self.assertLess(parent, index)
                    self.assertTrue(units[parent][0] <= first and end <= units[parent][1])
            self.assertEqual(columns, 3600)  # every column of L belongs to one unit
            self.assertEqual(len(run["busy"]), run["threads"])
            self.assertLessEqual(max(run["busy"]), run["seconds"] + 1e-6)
            ended = [0] * run["threads"]
            for thread, unit, kind, start, duration in run["spans"]:  # times in 1e-5 of the whole run
                self.assertTrue(0 <= unit < len(units) and 0 <= kind <= 3)
                self.assertGreaterEqual(start, ended[thread] - 2)
                ended[thread] = start + duration
                self.assertLessEqual(ended[thread], 10**5 + 2)

    def test_the_limits_of_the_speed_up_are_ordered(self):
        view = self.view("poisson2d:60", "--threads", 2)
        ours = {o["name"]: o for o in view["orderings"] if "work" in o}
        self.assertEqual(set(ours), {"minimum-degree", "nested-dissection"})
        for o in ours.values():
            self.assertTrue(0 < o["chain_tiles"] <= o["chain_fronts"] <= o["work"])
        self.assertLess(2 * ours["nested-dissection"]["chain_fronts"], ours["nested-dissection"]["work"])

    def test_the_graph_covers_the_matrix(self):
        view = self.view("poisson2d:60", "--threads", 2)
        graph = view["graph"]
        self.assertEqual(sum(rows for _, _, rows, _ in graph["vertices"]) + graph["alone"], 3600)
        for x, y, _, column in graph["vertices"]:
            self.assertTrue(0 <= x <= 1000 and 0 <= y <= 1000 and 0 <= column < 3600)
        self.assertEqual(len(graph["edges"]), len(graph["vertices"]))
        for vertex, neighbours in enumerate(graph["edges"]):
            self.assertTrue(all(vertex < other < len(graph["vertices"]) for other in neighbours))

    def test_the_recordings_can_be_left_out(self):
        self.assertNotIn("runs", self.view(self.arrow(), "--trace", 0))

    def test_an_indefinite_matrix_is_refused_and_leaves_no_file(self):
        bad, out = self.folder / "losa.txt", self.folder / "losa.json"
        bad.write_text("1 1 1\n1 2 2\n2 1 2\n2 2 1\n")
        done = subprocess.run([os.path.join(BUILD_DIR, "cholesky_view"), "--matrix", str(bad), "--out", str(out)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn("cholesky_view:", done.stderr)
        self.assertFalse(out.exists())

    def test_the_script_draws_every_matrix_of_a_folder_and_a_mesh(self):
        self.arrow()
        out = self.folder / "prikaz"
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_views.py"), "--build", str(BUILD_DIR),
                               "--data-dir", str(self.folder), "--threads", "2", "--out", str(out)],
                              capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["poisson2d-255.json", "strelica.json"])


def finished(job, timeout=30):
    deadline = time.time() + timeout
    while job.state == "running" and time.time() < deadline:
        time.sleep(0.01)
    return job


def python(code):
    return [sys.executable, "-c", code]


class Jobs(unittest.TestCase):
    def test_commands_run_in_order_and_their_output_is_kept(self):
        job = finished(jobs.Runner().start(jobs.Job("t", [python("print('prvi')"), python("print('drugi č')")])))
        self.assertEqual(job.state, "done")
        self.assertEqual([line for line in job.lines if not line.startswith("$")], ["prvi", "drugi č"])

    def test_a_failure_ends_the_job(self):
        job = finished(jobs.Runner().start(jobs.Job("t", [python("raise SystemExit(3)"), python("print('ne')")])))
        self.assertEqual(job.state, "failed")
        self.assertIn("izlazni kod 3", job.lines[-1])
        self.assertNotIn("ne", job.lines)
        missing = finished(jobs.Runner().start(jobs.Job("t", [["./nema-ove-komande"]])))
        self.assertEqual(missing.state, "failed")
        self.assertIn("se ne može pokrenuti", missing.lines[1])

    def test_one_job_at_a_time_and_stopping_also_ends_what_it_started(self):
        with tempfile.TemporaryDirectory() as d:
            alive = pathlib.Path(d, "ziv")
            child = f"import time\nwhile True: open({str(alive)!r}, 'a').write('x'); time.sleep(0.05)"
            runner = jobs.Runner()
            job = runner.start(jobs.Job("t", [python(f"import subprocess, sys\n"
                                                     f"subprocess.run([sys.executable, '-c', {child!r}])")]))
            with self.assertRaises(jobs.Busy):
                runner.start(jobs.Job("t", []))
            deadline = time.time() + 20
            while not alive.exists() and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(runner.stop())
            self.assertEqual(finished(job).state, "stopped")
            size = alive.stat().st_size
            time.sleep(0.3)
            self.assertEqual(alive.stat().st_size, size)
            self.assertFalse(runner.stop())

    def test_the_output_can_be_followed_after_old_lines_are_dropped(self):
        job = jobs.Job("t", [])
        with mock.patch.object(jobs, "MAX_LINES", 3):
            job.say("a\nb")
            first = job.snapshot()
            self.assertEqual((first["lines"], first["offset"]), (["a", "b"], 2))
            job.say("c\nd\ne")
            self.assertEqual(job.snapshot(2)["lines"], ["c", "d", "e"])
            self.assertEqual(job.snapshot(4)["lines"], ["e"])
            self.assertEqual((job.snapshot(5)["lines"], job.snapshot(99)["lines"]), ([], []))


class Runs(InFolder):
    def setUp(self):
        super().setUp()
        (self.folder / "mala.txt").write_text("1 1 1\n")
        for patch in (mock.patch.dict(os.environ, {"P08_DATA": str(self.folder)}),
                      mock.patch.object(runs, "why_not", lambda: "")):
            patch.start()
            self.addCleanup(patch.stop)
        self.request = {"matrices": ["mala"], "threads": [1], "solvers": ["ours-cholesky", "eigen-simplicial"],
                        "repeat": 4, "machine": "proba"}

    def test_the_choices_become_the_commands_of_run_sh(self):
        bench, views = runs.job_for(self.request).commands
        self.assertEqual(bench, ["./run.sh", "bench", "--matrices", "mala", "--threads", "1", "--solvers",
                                 "ours-cholesky,eigen-simplicial", "--repeat", "4", "--machine", "proba",
                                 "--allow-battery"])
        self.assertEqual(views, ["./run.sh", "prikaz", "--matrices", "mala", "--threads", "1", "--machine", "proba"])
        self.assertEqual(len(runs.job_for({**self.request, "solvers": ["eigen-simplicial"]}).commands), 1)

    def test_anything_else_is_refused(self):
        for key, value in (("matrices", []), ("matrices", ["nema"]), ("matrices", "mala"), ("threads", [0]),
                           ("threads", ["1"]), ("threads", [True]), ("threads", [10**6]), ("solvers", ["rm"]),
                           ("solvers", []), ("repeat", 1), ("repeat", 51), ("repeat", "4"), ("machine", "../van"),
                           ("machine", "--out"), ("machine", "")):
            with self.subTest(key=key, value=value), self.assertRaises(runs.InputError):
                runs.job_for({**self.request, key: value})

    def test_the_page_offers_the_matrices_of_the_folder(self):
        options = runs.options()
        self.assertEqual([(m["name"], m["known"]) for m in options["matrices"]], [("mala", False)])
        self.assertIn("ours-cholesky", options["solvers"])

    def test_an_upload_is_stored_whole_or_not_at_all(self):
        self.assertEqual(runs.save_upload("nova_complex.txt", 4, io.BytesIO(b"1 1 ostalo")), "nova")
        self.assertEqual((self.folder / "nova_complex.txt").read_bytes(), b"1 1 ")
        for name, length, body in (("prekid.mtx", 10, b"abc"), ("mala.mtx", 3, b"abc"), ("a.exe", 3, b"abc"),
                                   ("../van.mtx", 3, b"abc"), (".mtx", 3, b"abc"), ("prazna.mtx", 0, b""),
                                   ("velika.mtx", 2**40, b"")):
            with self.subTest(name=name), self.assertRaises(runs.InputError):
                runs.save_upload(name, length, io.BytesIO(body))
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["mala.txt", "nova_complex.txt"])


class Server(InFolder):
    def setUp(self):
        super().setUp()
        self.write_comparison("stroj", [("ours-cholesky", 1, 2.0, "ok")])
        self.write_view("stroj", "hood", '{"matrix": "</script>"}')
        patch = mock.patch.object(data, "RESULTS", self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def request(self, method, path, body=None, headers=None):
        httpd = server.make_server(0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, response.read(), response.getheader("Content-Type")
        finally:
            connection.close()
            httpd.shutdown()
            httpd.server_close()

    def test_data_and_views_are_served(self):
        status, body, _ = self.request("GET", "/api/data")
        self.assertEqual((status, [m["name"] for m in json.loads(body)["machines"]]), (200, ["stroj"]))
        self.assertEqual(self.request("GET", "/api/view?machine=stroj&matrix=hood")[0], 200)
        self.assertEqual(self.request("GET", "/api/view?machine=stroj&matrix=../hood")[0], 404)
        self.assertEqual(self.request("GET", "/api/view")[0], 404)
        status, body, _ = self.request("GET", "/api/run?options=1&offset=x")
        self.assertEqual((status, json.loads(body)["job"]), (200, None))

    def test_only_the_static_folder_is_served(self):
        self.assertIn("javascript", self.request("GET", "/app.js")[2])
        self.assertIn("text/html", self.request("GET", "/")[2])
        for path in ("/../server.py", "/%2e%2e/server.py", "/..%5cserver.py", "/nema.js", "//etc/passwd"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)

    def test_other_pages_cannot_use_it(self):
        self.assertEqual(self.request("GET", "/api/data", headers={"Host": "zla.example"})[0], 403)
        for path in ("/api/run", "/api/stop", "/api/heat", "/api/upload?name=a.mtx"):
            with self.subTest(path=path):
                self.assertEqual(self.request("POST", path, "{}")[0], 403)
        self.assertEqual(self.request("POST", "/api/stop", "{}", {"X-P08": "1"})[0], 200)

    def test_a_bad_request_is_explained(self):
        for body in ("[]", "{", '{"matrices": ["nema"]}'):
            with self.subTest(body=body):
                status, answer, _ = self.request("POST", "/api/run", body, {"X-P08": "1"})
                self.assertEqual(status, 400)
                self.assertTrue(json.loads(answer)["error"])

    def test_the_flat_is_heated_over_the_server(self):
        def ask(request):
            status, body, _ = self.request("POST", "/api/heat", json.dumps(request), {"X-P08": "1"})
            return status, body

        plan = "." * 8 + ".wwwwww." + ".waaaaw." * 4 + ".wwwwww." + "." * 8
        self.addCleanup(server.FLAT.close)
        with mock.patch.object(server.FLAT, "program", pathlib.Path(BUILD_DIR) / "heat"):
            status, body = ask({"do": "plan", "nx": 8, "ny": 8, "cell": 0.5, "wall": 0.45, "plan": plan})
            self.assertEqual((status, json.loads(body)["unknowns"]), (200, 64))
            self.assertEqual(ask({"do": "reset", "celsius": 10})[0], 200)
            heater = {"x": 1.0, "y": 1.0, "width": 0.5, "height": 1.0, "watts": 500}
            status, body = ask({"do": "step", "steps": 5, "outside": 0, "target": 21, "heaters": [heater]})
            said, field = body.split(b"\n", 1)
            self.assertEqual((status, len(field)), (200, 2 * 64))
            self.assertGreater(json.loads(said)["mean"], 10)
            wall = {**heater, "x": 0.0}
            status, body = ask({"do": "try", "outside": 0, "target": 21, "heaters": [], "places": [heater, wall]})
            scores = json.loads(body)["scores"]
            self.assertAlmostEqual(scores[0]["mean"], 21, places=3)
            self.assertIsNone(scores[1])
            # What the program refuses is explained, and the next request works.
            self.assertEqual(ask({"do": "plan", "nx": 8, "ny": 8, "cell": 0.5, "wall": 0.45, "plan": "a" * 64})[0], 400)
            self.assertEqual(ask({"do": "settle", "outside": 0, "target": 21, "heaters": [heater]})[0], 200)

    def test_nothing_but_numbers_and_plans_reaches_the_heating_program(self):
        step = {"do": "step", "steps": 1, "outside": 0, "target": 21, "heaters": []}
        for request in (None, [], {}, {"do": "quit"}, {**step, "outside": "0\nreset 5"}, {**step, "target": float("nan")},
                        {**step, "heaters": {}}, {**step, "heaters": ["x"]}, {**step, "heaters": [{"x": 1}]}, {**step, "steps": True},
                        {"do": "plan", "nx": 3, "ny": 3, "cell": 1, "wall": 1, "plan": "a"},
                        {"do": "plan", "nx": 3.0, "ny": 3, "cell": 1, "wall": 1, "plan": "." * 9},
                        {"do": "plan", "nx": 3, "ny": 3, "cell": 1, "wall": 1, "plan": "č" * 9}):
            with self.subTest(request=request), self.assertRaises(heat.BadRequest):
                heat.command(request)

    def test_without_the_heating_program_the_page_is_told(self):
        with mock.patch.object(server.FLAT, "program", self.folder / "nema"):
            status, answer, _ = self.request("POST", "/api/heat", '{"do": "reset", "celsius": 1}', {"X-P08": "1"})
        self.assertEqual(status, 503)
        self.assertIn("run.sh", json.loads(answer)["error"])

    def test_the_recorded_flat_is_the_one_on_the_page(self):
        saved = (STATIC / "heat-data.js").read_text(encoding="utf-8")
        saved = json.loads(saved[saved.index("HEAT_DATA = ") + len("HEAT_DATA = "):].rstrip().rstrip(";"))
        flat = record_heat.read_flat()
        nx, ny, plan = record_heat.letters(flat, set())
        self.assertEqual((saved["unknowns"], len(plan)), (nx * ny, nx * ny))
        field = gzip.decompress(base64.b64decode(saved["field"]))
        self.assertEqual(len(field), 2 * saved["pictures"] * (nx // saved["every"]) * (ny // saved["every"]))
        self.assertEqual(len(saved["numbers"]), saved["pictures"])
        known = {o["id"] for o in flat["openings"]}
        self.assertTrue(all(set(event["open"]) <= known for event in saved["events"]))

    def test_the_exported_page_needs_no_other_file(self):
        page = server.standalone()
        self.assertNotRegex(page, r'<script src|<link rel="stylesheet"')
        self.assertEqual(page.count("<script>"), page.count("</script>"))
        saved = json.loads(re.search(r"window\.P08_SAVED = (.*);</script>", page)[1])
        self.assertEqual(saved["views"], {"stroj/hood": {"matrix": "</script>"}})
        self.assertEqual([m["name"] for m in saved["data"]["machines"]], ["stroj"])


class Page(unittest.TestCase):
    def test_every_file_is_used_and_every_used_file_exists(self):
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        used = set(re.findall(r'(?:src|href)="([\w.-]+)"', page)) | {"index.html"}
        self.assertEqual(used, {path.name for path in STATIC.iterdir()})

    def test_every_colour_has_a_light_and_a_dark_value(self):
        style = (STATIC / "app.css").read_text(encoding="utf-8")
        light, dark = style.split("prefers-color-scheme: dark", 1)
        scripts = "".join(path.read_text(encoding="utf-8") for path in STATIC.glob("*.js"))
        names = set(re.findall(r'(?:colour|ramp)\("([\w-]+)"', scripts)) | set(re.findall(r"var\(--([\w-]+)\)", scripts))
        self.assertGreater(len(names), 10)
        for name in sorted(names - {"dot"}):  # --dot is set by the scripts
            with self.subTest(name=name):
                self.assertIn(f"--{name}:", light)
                self.assertIn(f"--{name}:", dark)


if __name__ == "__main__":
    BUILD_DIR = sys.argv.pop(1)
    unittest.main()
