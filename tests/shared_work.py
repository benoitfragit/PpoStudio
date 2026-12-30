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


# What two runs of the same trial do not share: the time, and the folder they were made in.
TIMES = ("train_seconds", "transitions_per_second")


def results(output):
    """The figures of each run of a sweep or of a search, by its name."""
    found = {}
    for file in sorted(output.glob("**/result.json")):
        result = json.loads(file.read_text())
        found[file.parent.name] = {key: value for key, value in result.items() if key not in TIMES}
    return found


def without_times(value):
    if isinstance(value, dict):
        return {key: without_times(entry) for key, entry in value.items() if "second" not in key}
    return [without_times(entry) for entry in value] if isinstance(value, list) else value


def policy(run):
    """The weights of the last policy of a run: its first line also holds the date."""
    return (next(run.glob("project/**/checkpoints/policy.ppokit"))).read_bytes().split(b"\n", 1)[1]


def copy_example(folder, name):
    project = folder / name / "duel"
    shutil.copytree(example, project, ignore=shutil.ignore_patterns("checkpoints"))
    # A folder beside the project that it reads: the trials need it too.
    (folder / name / "Rules").mkdir()
    (folder / name / "Rules/notes.json").write_text("{}")
    manifest = json.loads((project / "project.json").read_text())
    (project / "project.json").write_text(json.dumps(dict(manifest, companions=["../Rules"])))
    write_suite(project, "many", 20)
    return project


def trials(shared, folder):
    here, elsewhere = copy_example(folder, "here"), copy_example(folder, "elsewhere")
    spec = {"schema": "ppokit.sweep/1", "updates": 6, "seeds": [1, 2, 3], "suite": "many", "rank_by": "win.rate",
            "settings": [{"name": "current"}, {"name": "slow", "ppo": {"actor_learning_rate": 0.0001}},
                         {"name": "wide", "ppo": {"entropy_coefficient": 0.123456789012345678}}]}
    for project in (here, elsewhere):
        (project.parent / "sweep.json").write_text(json.dumps(spec))
    shared.run("sweep", "--project", here, "--spec", here.parent / "sweep.json", "--parallel", "2")
    text = shared.run("sweep", "--project", elsewhere, "--spec", elsewhere.parent / "sweep.json", "--computers")
    check("on PC-Salon" in text and "on PC-Bureau" in text, "two computers take their part of a sweep:\n" + text)
    expected, given = here.parent / "sweep.sweep", elsewhere.parent / "sweep.sweep"
    check(results(expected) == results(given) and len(results(given)) == 9, "other computers changed the results of a sweep")
    summaries = [without_times(json.loads((output / "summary.json").read_text())) for output in (expected, given)]
    check(summaries[0] == summaries[1], "other computers changed the ranking of a sweep")
    for run in sorted(results(given)):
        check(policy(expected / run) == policy(given / run), "other weights for " + run)
        check("$ " in (given / run / "run.log").read_text(encoding="utf-8", errors="replace"), "the log comes back")
        files = [sorted(path.relative_to(output / run).as_posix() for path in (output / run).rglob("*") if path.is_file())
                 for output in (expected, given)]
        check(files[0] == files[1], f"other files for {run}: {set(files[0]) ^ set(files[1])}")

    search = ("--budget-updates", "9", "--seeds", "2", "--suite", "many", "--rank-by", "win.rate")
    tune = subprocess.Popen([runner, "tune", "--project", here, *search, "--parallel", "2"], env=shared.environment,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    process = shared.open("tune", "--project", elsewhere, *search, "--computers")
    lines = []
    for line in process.stdout:
        lines.append(line)
        # In the middle of its second trial at least: those it had not finished start again elsewhere.
        if "on PC-Bureau" in line and shared.workers["PC-Bureau"].poll() is None:
            shared.kill("PC-Bureau")
    text = "".join(lines)
    # 1: the search ended, and no candidate did better than the current settings.
    check(process.wait() in (0, 1) and process.returncode == tune.wait(), text)
    check("PC-Bureau carries out no other trial" in text and "on PC-Salon" in text, text)
    rungs = [index for index, line in enumerate(lines) if line.lower().startswith("rung ")]
    check(len(rungs) > 1 and any("on PC-Salon" in line for line in lines[rungs[1]:]), "a trial goes on elsewhere from its folder:\n" + text)
    summaries = [without_times(json.loads((project / "checkpoints/tune/summary.json").read_text())) for project in (here, elsewhere)]
    check(summaries[0]["state"] == "complete" and summaries[0] == summaries[1], "other computers changed the search")


for name, work in (("eval", evaluations), ("trials", trials)):
    if part in ("", name):
        with computers() as (shared, folder):
            work(shared, folder)
print("shared work: the files of one computer")
