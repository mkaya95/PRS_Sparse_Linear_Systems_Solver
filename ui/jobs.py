"""Runs one job at a time: a list of commands, one after the other, with their output kept for the page."""
import os
import pathlib
import shlex
import signal
import subprocess
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAX_LINES = 20000


class Busy(RuntimeError):
    pass


class Job:
    def __init__(self, title, commands):
        """commands: argument lists. The first one that fails ends the job."""
        self.id = str(time.time_ns())
        self.title = title
        self.commands = commands
        self.state = "running"  # then done, failed or stopped
        self.started = time.time()
        self.finished = None
        self.lines = []
        self.dropped = 0
        self.stop_requested = False
        self.process = None
        self.lock = threading.Lock()

    def say(self, text):
        with self.lock:
            self.lines.extend(text.splitlines() or [""])
            extra = len(self.lines) - MAX_LINES
            if extra > 0:
                del self.lines[:extra]
                self.dropped += extra

    def snapshot(self, offset=0):
        """The state and the lines of output from number `offset` on."""
        with self.lock:
            return {"id": self.id, "title": self.title, "state": self.state,
                    "elapsed": (self.finished or time.time()) - self.started,
                    "lines": self.lines[max(offset - self.dropped, 0):], "offset": self.dropped + len(self.lines)}


class Runner:
    def __init__(self):
        self.lock = threading.Lock()
        self.job = None

    def start(self, job):
        with self.lock:
            if self.job is not None and self.job.state == "running":
                raise Busy("Jedno pokretanje već traje. Sačekajte ga ili ga zaustavite.")
            self.job = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def stop(self):
        job = self.job
        if job is None or job.state != "running":
            return False
        job.stop_requested = True
        process = job.process
        if process is not None and process.poll() is None:
            kill_tree(process, signal.SIGTERM)
            threading.Thread(target=_kill_later, args=(process,), daemon=True).start()
        return True

    def _run(self, job):
        state = "failed"
        try:
            for command in job.commands:
                if job.stop_requested:
                    break
                job.say("$ " + shlex.join(command))
                code = self._run_command(job, command)
                if job.stop_requested:
                    break
                if code != 0:
                    job.say(f"Komanda nije uspjela, izlazni kod {code}.")
                    return
            state = "stopped" if job.stop_requested else "done"
        except Exception as error:  # a broken job must still end, and say why
            job.say(f"Greška: {error}")
        finally:
            if job.stop_requested:
                state = "stopped"
                job.say("Zaustavljeno.")
            job.finished = time.time()
            job.state = state

    def _run_command(self, job, command):
        try:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                       bufsize=1, env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True)
        except OSError as error:
            job.say(f"{command[0]} se ne može pokrenuti: {error.strerror or error}")
            return 127
        job.process = process
        with process.stdout:
            for line in process.stdout:
                job.say(line.rstrip("\n"))
        process.wait()
        job.process = None
        return process.returncode


def kill_tree(process, sig):
    """Signals the command and everything it started, which share its session."""
    try:
        os.killpg(process.pid, sig)
    except (AttributeError, ProcessLookupError, PermissionError):
        try:
            process.send_signal(sig)
        except ProcessLookupError:
            pass


def _kill_later(process):
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        kill_tree(process, signal.SIGKILL)
