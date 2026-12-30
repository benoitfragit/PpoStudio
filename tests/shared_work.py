# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Evaluations, sweeps and searches shared with two ppokit-worker on 127.0.0.1: the files of one computer.

    python3 tests/shared_work.py PPOKIT_RUN PPOKIT_WORKER PROJECT [eval | trials]

PROJECT is examples/duel/project, whose libraries are built.
"""
from pathlib import Path
import contextlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

runner, worker, example = (Path(argument).resolve() for argument in sys.argv[1:4])
part = sys.argv[4] if len(sys.argv) > 4 else ""


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def await_that(condition, what, seconds=30):
    end = time.monotonic() + seconds
    while not condition():
        check(time.monotonic() < end, "waited too long: " + what)
        time.sleep(0.02)


class Computers:
    """Two workers, added on this one."""

    def __init__(self, folder):
        self.folder = folder
        # Ports of its own, so that several of these tests may run at the same time.
        port = 20000 + 4 * random.SystemRandom().randrange(2500)
        self.environment = dict(os.environ, PPOKIT_COMPUTERS_LOOPBACK=str(port), PPOKIT_COMPUTERS_DIR=str(folder / "computers"))
        self.workers = {}
        for name in ("PC-Salon", "PC-Bureau"):
            self.start(name)
            self.run("computers", "add", json.loads((folder / name / "worker.json").read_text())["code"])

    def start(self, name):
        home = self.folder / name
        with open(self.folder / (name + ".log"), "ab") as log:
            self.workers[name] = subprocess.Popen(
                [worker, "--no-window", "--allow-project", "always", "--threads", "2", "--name", name, "--config", home],
                env=self.environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        await_that(lambda: (home / "worker.json").exists() and b'"code"' in (home / "worker.json").read_bytes(), name + " draws a code")

    def kill(self, name):
        self.workers[name].kill()
        self.workers[name].wait()

    def run(self, *arguments, expected_exit=0):
        result = subprocess.run([runner, *arguments], env=self.environment, capture_output=True, encoding="utf-8", errors="replace")
        check(result.returncode == expected_exit, f"{arguments} ended with {result.returncode}:\n{result.stdout}{result.stderr}")
        return result.stdout + result.stderr

    def open(self, *arguments):
        return subprocess.Popen([runner, *arguments], env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")

    def close(self):
        for process in self.workers.values():
            process.kill()
            process.wait()


@contextlib.contextmanager
def computers():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        shared = Computers(Path(folder))
        try:
            yield shared, Path(folder)
        finally:
            shared.close()


def write_suite(project, name, seeds, **more):
    suite = {"schema": "ppokit.eval/1", "suite": name, "seeds": {"first": 50001, "count": seeds}, "episodes": 2,
             "policy": "deterministic", "gates": {"win.rate": ">= 0"}}
    (project / "eval" / (name + ".json")).write_text(json.dumps(dict(suite, **more)))


def evaluations(shared, folder):
    project = folder / "duel"
    shutil.copytree(example, project, ignore=shutil.ignore_patterns("checkpoints"))
    write_suite(project, "many", 400)
    write_suite(project, "together", 4, environment_scope="campaign")
    train = ("train", "--project", project, "--updates", "2", "--competition", "competition.json")
    shared.run(*train)
    checkpoints = project / "checkpoints"

    def evaluate(*more, report, shared_with=(), alone=False):
        """The report, and what was printed."""
        text = shared.run("eval", "--project", project, "--computers", *more)
        for name in shared_with:
            check(name + " helps with 2 threads." in text, f"{name} does not help:\n{text}")
        check(("This computer alone plays the suite" in text) == alone, "who plays the suite:\n" + text)
        return (checkpoints / report).read_bytes(), text

    both = ("PC-Salon", "PC-Bureau")
    many = ("--suite", "many")
    shared.run("eval", "--project", project, *many)
    expected = (checkpoints / "evaluation_many.json").read_bytes()
    check(len(json.loads(expected)["episodes"]) == 800, "every episode is in the report")
    report, text = evaluate(*many, "--threads", "1", report="evaluation_many.json", shared_with=both)
    check(report == expected, "two computers changed the report")
    check("plays no more" not in text, text)

    opponent = many + ("--opponent", "checkpoints/policy.ppokit")
    shared.run("eval", "--project", project, *opponent)
    expected_match = (checkpoints / "match_many.json").read_bytes()
    report, _ = evaluate(*opponent, "--threads", "1", report="match_many.json", shared_with=both)
    check(report == expected_match, "two computers changed the report of the matches")

    shared.run("eval", "--project", project, "--suite", "together")
    expected_together = (checkpoints / "evaluation_together.json").read_bytes()
    report, _ = evaluate("--suite", "together", report="evaluation_together.json", shared_with=both, alone=True)
    check(report == expected_together, "a suite of one environment stays here")

    # A computer that goes away in the middle: its seeds are played by the others.
    write_suite(project, "long", 60000)
    shared.run("eval", "--project", project, "--suite", "long")
    expected_long = (checkpoints / "evaluation_long.json").read_bytes()
    process = shared.open("eval", "--project", project, "--computers", "--suite", "long", "--threads", "1")
    lines = []
    for line in process.stdout:
        lines.append(line)
        if "PC-Bureau helps" in line or "PC-Salon helps" in line:
            if sum("helps with" in known for known in lines) == 2:
                time.sleep(0.2)
                shared.kill("PC-Bureau")
    text = "".join(lines)
    check(process.wait() == 0, text)
    check("PC-Bureau plays no more of this evaluation" in text, "the test killed it too late:\n" + text)
    check((checkpoints / "evaluation_long.json").read_bytes() == expected_long, "a lost computer changed the report")

    report, text = evaluate(*many, report="evaluation_many.json", shared_with=both[:1])
    check(report == expected and "PC-Bureau does not help." in text, text)
    shared.run("computers", "disable", "PC-Salon")
    shared.run("computers", "disable", "PC-Bureau")
    report, text = evaluate(*many, report="evaluation_many.json")
    check(report == expected and "works alone" in text, text)


with computers() as (shared, folder):
    if part in ("", "eval"):
        evaluations(shared, folder)
print("shared work: the files of one computer")
