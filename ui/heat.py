"""The flat that the page heats: one running `heat` program (apps/heat.cpp) and the requests of the page to it."""
import json
import math
import os
import subprocess
import threading

import runs

MAX_REQUEST = 4_000_000  # bytes; a plan of the largest size is 1 MB
THREADS = 4


class Unavailable(RuntimeError):
    """The program is not built on this computer, or it stopped."""


class BadRequest(ValueError):
    pass


def numbers(request, *names):
    values = [request.get(name) for name in names]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
        raise BadRequest("Neispravan zahtjev: očekuju se brojevi.")
    return values


def rectangles(request, name, most):
    """The lines for heaters or places: X Y WIDTH HEIGHT WATTS."""
    items = request.get(name)
    if not isinstance(items, list) or len(items) > most or not all(isinstance(item, dict) for item in items):
        raise BadRequest("Neispravan zahtjev: očekuje se spisak grijalica.")
    return [" ".join(f"{v:.6g}" for v in numbers(item, "x", "y", "width", "height", "watts")) for item in items]


def command(request):
    """What the program reads for a request of the page. Only numbers and letters of a plan get through."""
    if not isinstance(request, dict):
        raise BadRequest("Neispravan zahtjev.")
    kind = request.get("do")
    if kind == "plan":
        nx, ny, cell, wall = numbers(request, "nx", "ny", "cell", "wall")
        plan = request.get("plan")
        if type(nx) is not int or type(ny) is not int or not isinstance(plan, str) or not plan.isascii() \
                or nx < 3 or ny < 3 or len(plan) != nx * ny or len(plan) > 1 << 20:
            raise BadRequest("Neispravan tlocrt.")
        return f"plan {nx} {ny} {cell:.9g} {wall:.9g}\n{plan}"
    if kind == "reset":
        return "reset {:.6g}\n".format(*numbers(request, "celsius"))
    if kind in ("step", "settle", "try"):
        climate = "{:.6g} {:.6g}".format(*numbers(request, "outside", "target"))
        heaters = rectangles(request, "heaters", 100)
        places = rectangles(request, "places", 2000) if kind == "try" else []
        steps = f"{int(min(max(numbers(request, 'steps')[0], 1), 1000))} " if kind == "step" else ""
        counts = f"{len(heaters)} {len(places)}" if kind == "try" else str(len(heaters))
        return "\n".join([f"{kind} {steps}{climate} {counts}", *heaters, *places]) + "\n"
    raise BadRequest("Neispravan zahtjev.")


class Flat:
    def __init__(self, program=None):
        self.program = program
        self.lock = threading.Lock()
        self.process = None

    def start(self):
        program = self.program or runs.folder("P08_BUILD", "build") / "release" / "heat"
        if not program.is_file():
            raise Unavailable("Simulacija uživo traži program koji pravi ./run.sh ui na Linuxu ili WSL2.")
        threads = max(1, min(THREADS, (os.cpu_count() or 2) // 2))
        # Between two frames the threads should sleep, not spin.
        self.process = subprocess.Popen([str(program), str(threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        env={**os.environ, "OMP_WAIT_POLICY": "passive"})

    def ask(self, request):
        """One line of JSON, then the temperatures if the request has any."""
        said = command(request).encode("ascii")
        with self.lock:
            if self.process is None or self.process.poll() is not None:
                self.stop()
                self.start()
            try:
                self.process.stdin.write(said)
                self.process.stdin.flush()
                head = self.process.stdout.readline()
                answer = json.loads(head)
                body = self.process.stdout.read(answer["bytes"])
            except (OSError, ValueError) as error:
                self.stop()
                raise Unavailable("Program za grijanje je stao. Osvježite stranicu.") from error
        if "error" in answer:
            raise BadRequest(f"Program za grijanje: {answer['error']}")
        return head + body

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process.communicate()
            self.process = None

    def close(self):
        with self.lock:
            self.stop()
