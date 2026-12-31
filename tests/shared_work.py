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
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from loopback_computers import LoopbackComputers, await_that

runner, worker, example = (Path(argument).resolve() for argument in sys.argv[1:4])
part = sys.argv[4] if len(sys.argv) > 4 else ""


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


class Computers(LoopbackComputers):
    """Two workers, added on this one."""

    def __init__(self, folder):
        super().__init__("shared_work " + (part or "eval"), runner, worker, folder, threads=2, names=("PC-Salon", "PC-Bureau"))

    def run(self, *arguments, expected_exit=0):
        result = subprocess.run([runner, *arguments], env=self.environment, capture_output=True, encoding="utf-8", errors="replace")
        check(result.returncode == expected_exit, f"{arguments} ended with {result.returncode}:\n{result.stdout}{result.stderr}")
        return result.stdout + result.stderr

    def open(self, *arguments):
        return subprocess.Popen([runner, *arguments], env=self.environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace")


@contextlib.contextmanager
def computers():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, Computers(Path(folder)) as shared:
        yield shared, Path(folder)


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
    report, text = evaluate("--suite", "together", report="evaluation_together.json", alone=True)
    check(report == expected_together, "a suite of one environment stays here")
    check(not any(name in text for name in both), "nobody is looked for when no suite can be shared:\n" + text)
    # Its three seeds are not all won by a policy that hardly learned.
    (project / "eval/qualification.json").unlink()
    text = shared.run("eval", "--project", project, "--computers")
    check((checkpoints / "evaluation_many.json").read_bytes() == expected and (checkpoints / "evaluation_together.json").read_bytes() == expected_together,
          "every suite, shared or not, gives the report of one computer")
    check(all(text.count(name + " helps with 2 threads.") == 1 for name in both), "the suites that can be shared are, by the same computers:\n" + text)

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
    check("PC-Bureau: " not in text, "a sentence names it twice:\n" + text)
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


def programs(home):
    """The processes of serve-trial whose files are in `home`."""
    found = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            command = (process / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"serve-trial" in command and any(str(home).encode() in word for word in command):
            found.append(int(process.name))
    return found


def a_program_that_hangs(shared, folder, project):
    """Its computer answers and it says nothing: its trials start again elsewhere. One that only takes long is left alone."""
    for name in ("alone", "hangs"):
        (folder / (name + ".json")).write_text(json.dumps({"schema": "ppokit.sweep/1", "updates": 1500, "seeds": [1, 2, 3, 4, 5], "suite": "many",
                                                           "rank_by": "win.rate", "settings": [{"name": "current"}]}))
    shared.run("sweep", "--project", project, "--spec", folder / "alone.json", "--parallel", "4")
    log = folder / "hangs.log"
    with open(log, "w", encoding="utf-8") as output:
        sweep = subprocess.Popen([runner, "sweep", "--project", project, "--spec", folder / "hangs.json", "--computers"],
                                 env=dict(shared.environment, PPOKIT_COMPUTERS_SILENCE="3"), stdout=output, stderr=subprocess.STDOUT)
    try:
        await_that(lambda: "on PC-Salon" in log.read_text(encoding="utf-8"), "PC-Salon has a trial")
        # Its computer says so a little before the program is there.
        for program in await_that(lambda: programs(folder / "PC-Salon"), "the program of PC-Salon runs"):
            os.kill(program, signal.SIGSTOP)
        code = sweep.wait(timeout=90)
    except subprocess.TimeoutExpired:
        raise RuntimeError("the sweep waits for a program that hangs:\n" + log.read_text(encoding="utf-8")) from None
    finally:
        sweep.kill()
        sweep.wait()
    text = log.read_text(encoding="utf-8")
    check(code == 0 and "PC-Salon carries out no other trial" in text and "it has said nothing for 3 s" in text, text)
    check("PC-Bureau carries out no other trial" not in text and "on PC-Bureau" in text, "a trial longer than that is no silence:\n" + text)
    expected, given = results(folder / "alone.sweep"), results(folder / "hangs.sweep")
    check(expected == given and len(given) == 5, "the trials given back give the same results")
    await_that(lambda: not programs(folder / "PC-Salon"), "a program that hangs is ended")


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
        # The libraries that the build of this computer knows went to the other ones with the project.
        others = {path for path in set(files[0]) ^ set(files[1]) if Path(path).suffix not in (".so", ".dll")}
        check(not others, f"other files for {run}: {others}")

    if os.name != "nt":
        # Ctrl+C ends a sweep at once, and leaves no copy of the project among the temporary files.
        (folder / "temporary").mkdir()
        spec_file = elsewhere.parent / "stopped.json"
        spec_file.write_text(json.dumps(spec))
        stopped = subprocess.Popen([runner, "sweep", "--project", elsewhere, "--spec", spec_file, "--computers"], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, env=dict(shared.environment, TMPDIR=str(folder / "temporary")))
        copies = lambda: list((folder / "temporary").glob("ppokit-computers-*/project/*"))
        await_that(copies, "the project is copied")
        stopped.send_signal(signal.SIGINT)
        check(stopped.wait(timeout=30) == -signal.SIGINT, "Ctrl+C ends a sweep")
        check(not list((folder / "temporary").iterdir()), "a sweep that was stopped leaves its copy of the project")
        a_program_that_hangs(shared, folder, here)

    search = ("--budget-updates", "9", "--seeds", "2", "--suite", "many", "--rank-by", "win.rate")
    tune = subprocess.Popen([runner, "tune", "--project", here, *search, "--parallel", "2"], env=shared.environment,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    process = shared.open("tune", "--project", elsewhere, *search, "--computers")
    lines = []
    for line in process.stdout:
        lines.append(line)
        # In the middle of its second trial at least: those it had not finished start again elsewhere.
        if "on PC-Bureau" in line and shared.processes["PC-Bureau"].poll() is None:
            shared.kill("PC-Bureau")
    text = "".join(lines)
    # 1: the search ended, and no candidate did better than the current settings.
    check(process.wait() in (0, 1) and process.returncode == tune.wait(), text)
    check("PC-Bureau carries out no other trial" in text and "on PC-Salon" in text, text)
    check("PC-Bureau: " not in text, "a sentence names it twice:\n" + text)
    rungs = [index for index, line in enumerate(lines) if line.lower().startswith("rung ")]
    check(len(rungs) > 1 and any("on PC-Salon" in line for line in lines[rungs[1]:]), "a trial goes on elsewhere from its folder:\n" + text)
    summaries = [without_times(json.loads((project / "checkpoints/tune/summary.json").read_text())) for project in (here, elsewhere)]
    check(summaries[0]["state"] == "complete" and summaries[0] == summaries[1], "other computers changed the search")


for name, work in (("eval", evaluations), ("trials", trials)):
    if part in ("", name):
        with computers() as (shared, folder):
            work(shared, folder)
print("shared work: the files of one computer")
