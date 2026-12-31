# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One training, whoever plays its environments: the threads of this computer or several computers.

collection.py PPOKIT_RUN PONG DUEL TEAM MEMORY [PPOKIT_WORKER]

Every project gets "random": "per_environment"; the checkpoints, the states and the journals (their times apart) are then
compared bit for bit. With ppokit-worker, real ones are paired on the loopback, killed and frozen.
"""
from pathlib import Path
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from loopback_computers import LoopbackComputers, await_that

RUN = Path(sys.argv[1])
PONG, DUEL, TEAM, MEMORY = (Path(argument) for argument in sys.argv[2:6])
WORKER = Path(sys.argv[6]) if len(sys.argv) > 6 else None


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def edit(file, change):
    document = json.loads(file.read_text())
    change(document)
    file.write_text(json.dumps(document))


def stages(windows):
    """Stages that training episodes pass quickly: the metric is a flag most episodes have."""
    speeds = ([0.015, 0.02], [0.02, 0.025], [0.02, 0.035])
    return [{"name": f"s{index}", "payload": {"ball_speed": speeds[index]},
             "promotion": {"source": "episode", "metric": "success", "window": window, "threshold": 0.0}}
            for index, window in enumerate(windows)]


def curriculum(project):
    plan = {"schema": "ppokit.curriculum/1", "id": "quick", "stages": stages([3, 5, 1000]),
            "block_updates": 1, "rehearsal_every_blocks": 2}
    edit(project / "project.json", lambda document: document.update(curriculumEnabled=True))
    (project / "curriculum.json").write_text(json.dumps(plan))


class Case:
    def __init__(self, name, source, ppo, updates=6, options=(), prepare=None):
        self.name, self.source, self.ppo, self.updates, self.options, self.prepare = name, source, ppo, updates, options, prepare

    def project(self, root, label, key=True):
        folder = root / f"{self.name}-{label}"
        shutil.copytree(self.source, folder, ignore=shutil.ignore_patterns("checkpoints", "build"))

        def settings(document):
            document["ppo"].update(self.ppo)
            if key:
                document["random"] = "per_environment"
        edit(folder / "training.json", settings)
        if self.prepare:
            self.prepare(folder)
        return folder

    def command(self, project, updates, *more):
        return [str(RUN), "train", "--project", str(project), "--updates", str(updates), "--save-every", "3", *self.options, *more]

    def train(self, project, updates, *more, **settings):
        result = subprocess.run(self.command(project, updates, *more), capture_output=True, text=True, timeout=120, **settings)
        check(result.returncode == 0, f"{self.name}: exit {result.returncode}\n{result.stdout}{result.stderr}")
        return result.stdout + result.stderr


CASES = [
    Case("pong", PONG, dict(environments=8, rollout_steps=1024, minibatch=64, epochs=2)),
    Case("team", TEAM, dict(environments=5, rollout_steps=320, minibatch=64, epochs=2)),
    Case("memory", MEMORY, dict(environments=4, rollout_steps=512, minibatch=64, epochs=2)),
    Case("duel", DUEL, dict(environments=6, rollout_steps=384, minibatch=64, epochs=2), options=("--competition", "competition.json"),
         prepare=lambda project: edit(project / "competition.json", lambda document: document.update(every=2, keep=2))),
    Case("curriculum", PONG, dict(environments=4, rollout_steps=1024, minibatch=64, epochs=1), updates=8, prepare=curriculum),
]


def artifact(file):
    # The date of the file is not part of the training.
    header, data = file.read_bytes().split(b"\n", 1)
    identity = json.loads(header)
    del identity["created"]
    return identity, data


def without_times(line):
    event = json.loads(line)
    for key in ("elapsed_s", "timing", "computers"):
        event.pop(key, None)
    return event


def outcome(project):
    folder = project / "checkpoints"
    state = json.loads(json.loads((folder / "generation.json").read_text())["state"])
    # The frozen policies are named by files that hold their date.
    for policy in state.get("competition", {}).get("history", []):
        del policy["sha256"]
    return {"latest": artifact(folder / "latest.ppokit"), "policy": artifact(folder / "policy.ppokit"), "state": state,
            "journal": [without_times(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]}


def same(expected, found, message):
    for part, value in expected.items():
        check(value == found[part], f"{message}: another {part}")


def threads_change_nothing(root):
    expected = {}
    for case in CASES:
        reference = case.project(root, "one")
        case.train(reference, case.updates, "--threads", "1")
        expected[case.name] = outcome(reference)
        for threads in (2, 4):
            project = case.project(root, f"threads{threads}")
            case.train(project, case.updates, "--threads", str(threads))
            same(expected[case.name], outcome(project), f"{case.name} on {threads} threads")
        # Resumed: other episodes than without the stop, and the same whoever plays them.
        resumed = []
        for threads in ("1", "3"):
            project = root / f"{case.name}-resumed{threads}"
            shutil.copytree(reference, project)
            case.train(project, 3, "--threads", threads, "--resume")
            resumed.append(outcome(project))
        same(resumed[0], resumed[1], f"{case.name} resumed")
    seen = [event.get("stage") for event in expected["curriculum"]["journal"] if event["event"] == "update"]
    check(seen[0] == "s0" and "s2" in seen and "s0" in seen[seen.index("s2"):], f"promotions, then a rehearsal: {seen}")
    check(sum(expected["duel"]["state"]["competition"]["total"].values()) > 0, "matches were played")
    return expected


def opponents_kept(others):
    """How many frozen policies of self-play the other computers hold."""
    return [len(list((others.folder / name / "projects").glob("*/work/opponents/*"))) for name in others.names]


def computers_change_nothing(root, count):
    """Every case with `count` computers beside this one, against one thread of this one."""
    with LoopbackComputers("collection", RUN, WORKER, root / f"computers{count}", count, PPOKIT_COMPUTERS_EVEN_SHARES="1") as others:
        for case in CASES:
            reference = case.project(root, f"alone{count}")
            case.train(reference, case.updates, "--threads", "1")
            project = case.project(root, f"shared{count}")
            log = case.train(project, case.updates, "--threads", "1", "--computers", env=others.environment)
            for name in others.names:
                check(f"{name} helps with 1 thread." in log, f"{case.name}: {name} does not help:\n{log}")
            same(outcome(reference), outcome(project), f"{case.name} with {count} computers")
            status = json.loads((project / "checkpoints" / "computers.json").read_text())
            check(status["update"] == case.updates and len(status["computers"]) == count + 1, f"the status tells it: {status}")
            check(sum(computer["environments"] for computer in status["computers"]) == case.ppo["environments"], f"shared: {status}")
            if case.name == "duel":
                kept = opponents_kept(others)
                case.train(case.project(root, f"again{count}"), case.updates, "--threads", "1", "--computers", env=others.environment)
                check(min(kept) > 0 and opponents_kept(others) == kept, f"the policies of a former training go: {kept}, then {opponents_kept(others)}")
            # The saved training goes on alone, as the other one does.
            for folder in (reference, project):
                case.train(folder, 2, "--threads", "1", "--resume")
            same(outcome(reference), outcome(project), f"{case.name} resumed after {count} computers")
            check(not (project / "checkpoints" / "computers.json").exists(), "a training alone leaves no status")


# Rollouts long enough for something to happen during one.
LONG = Case("long", PONG, dict(environments=6, rollout_steps=150000, minibatch=50000, epochs=1, target_kl=0))


def programs(folder):
    """The processes of serve-collection whose files are in `folder`."""
    if os.name == "nt":
        ask = "Get-CimInstance Win32_Process -Filter \"Name='ppokit-run.exe'\" | ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }"
        told = subprocess.run(["powershell", "-NoProfile", "-Command", ask], capture_output=True, encoding="utf-8", errors="replace", check=True).stdout
        return [int(line.split(" ", 1)[0]) for line in told.splitlines() if "serve-collection" in line and folder.name in line]
    found = []
    for process in Path("/proc").glob("[0-9]*"):
        try:
            command = (process / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"serve-collection" in command and any(str(folder).encode() in word for word in command):
            found.append(int(process.name))
    return found


def sockets(process):
    """How many the process `process` holds."""
    count = 0
    for file in Path(f"/proc/{process}/fd").iterdir():
        try:
            count += os.readlink(file).startswith("socket:")
        except OSError:
            continue  # Closed meanwhile.
    return count


def updates_made(project):
    journal = project / "checkpoints" / "metrics.jsonl"
    if not journal.exists():
        return []
    lines = journal.read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event"] == "update"]


def interrupted(root, others, label, accident, updates=4, save_every=3):
    """A long training to which `accident` happens after its first update. @return its project, exit code and output"""
    project = LONG.project(root, label)
    command = LONG.command(project, updates, "--threads", "1", "--computers", "--save-every", str(save_every))
    with open(root / f"{label}.log", "w+") as output:
        process = subprocess.Popen(command, env=others.environment, stdout=output, stderr=output)
        try:
            await_that(lambda: updates_made(project) or process.poll() is not None, "the first update")
            check(process.poll() is None, "the training ended before the accident")
            # Past the update, into the next collection.
            time.sleep(0.1)
            accident(process)
            code = process.wait(timeout=60)
        finally:
            process.kill()
            process.wait()
        output.seek(0)
        return project, code, output.read()


def accidents(root):
    home = root / "accidents"
    with LoopbackComputers("collection", RUN, WORKER, home, 2, PPOKIT_COMPUTERS_EVEN_SHARES="1", PPOKIT_COMPUTERS_SILENCE="2") as others:
        def goes_on(label, name, reason, accident, updates=3, save_every=3):
            project, code, output = interrupted(root, others, label, accident, updates, save_every)
            check(code == 0 and f"{name} no longer helps: " in output and reason in output, f"{label}: exit {code}\n{output}")
            made = updates_made(project)
            check([event["update"] for event in made] == list(range(1, updates + 1)), f"{label}: every update is made once")
            told = [line for event in made for line in event.get("computers", [])]
            check(told and told[0].startswith(f"{name} no longer helps"), f"{label}: the journal tells it: {told}")
            check(all(event["steps"] == LONG.ppo["rollout_steps"] for event in made), f"{label}: nothing of a lost collection is read")
            LONG.train(project, 1, "--resume")
            return output, project

        output, _ = goes_on("killed", "PC-2", "", lambda _: others.kill("PC-2"))
        check("PC-1" in output.split("no longer helps")[1], "the other computer still plays")
        # It connects again: the next training finds it.
        others.start("PC-2")

        # A game that hangs: its program says nothing more, its computer does. Windows has no signal that freezes a program.
        if os.name != "nt":
            goes_on("frozen", "PC-1", "it has said nothing for 2 s", lambda _: os.kill(programs(home / "PC-1")[0], signal.SIGSTOP))
            await_that(lambda: not programs(home), "a frozen program is ended with the training")

        # It comes back during the training, which is then stopped during a collection: it ends with its update, saved.
        def back_then_stopped(process):
            before = sockets(process.pid)
            others.kill("PC-2")
            others.start("PC-2")
            await_that(lambda: "PC-2 helps from now on" in (root / "back.log").read_text() or process.poll() is not None, "PC-2 helps again", 40)
            await_that(lambda: sockets(process.pid) <= before, "nothing is kept of the connection that was lost")
            time.sleep(0.2)
            process.send_signal(signal.SIGINT)
        # On Windows, Ctrl+C reaches every program of the console, this one too.
        if os.name != "nt":
            project, code, output = interrupted(root, others, "back", back_then_stopped, updates=500, save_every=1)
            check("PC-2 no longer helps" in output and "PC-2 helps from now on" in output, f"back: a computer that came back is used after a save:\n{output}")
            check(code == 0 and "Stopped on request at update" in output and "checkpoint saved" in output, f"back: exit {code}\n{output}")
            made = updates_made(project)
            check([event["update"] for event in made] == list(range(1, len(made) + 1)) and len(made) < 500, "every update is made once, until the stop")
            await_that(lambda: not programs(home), "nothing runs elsewhere after a stop")

        # The main program dies: its workers end what they were doing.
        project, _, _ = interrupted(root, others, "dead", lambda process: process.kill(), updates=500)
        await_that(lambda: not programs(home), "nothing runs elsewhere once the main program is dead", 20)
        LONG.train(project, 1)


def measures(root):
    """What the other computers would bring: foreseen, then timed, without a trace in the project."""
    def run(project, *command):
        result = subprocess.run([str(RUN), *command, "--project", str(project), "--threads", "1"], env=environment, capture_output=True, text=True, timeout=60)
        check(result.returncode == 0 and not (project / "checkpoints").exists(), f"{command}: exit {result.returncode}\n{result.stdout}{result.stderr}")
        return result.stdout

    def estimate(project):
        lines = run(project, "computers", "estimate", "--json").splitlines()
        check(len(lines) == 1, f"one line and nothing else: {lines}")
        return json.loads(lines[0])
    project = CASES[0].project(root, "measured", key=False)
    before = (project / "training.json").read_bytes()
    with LoopbackComputers("collection", RUN, WORKER, root / "measures", 1) as others:
        environment = others.environment
        found = estimate(project)
        check(found["schema"] == "ppokit.computers-estimate/1" and found["needs_random_key"] and found["refused"] == "" and found["sentence"], f"{found}")
        check(found["speedup"] > 0 and [computer["name"] for computer in found["computers"]] == ["This computer", "PC-1"], f"{found}")
        check(sum(computer["environments"] for computer in found["computers"]) == CASES[0].ppo["environments"], f"{found}")
        check((project / "training.json").read_bytes() == before, "the key is not added for the user")
        measured = root / "bench.json"
        run(CASES[0].project(root, "timed"), "bench", "--computers", "--updates", "1", "--json", str(measured))
        rows = json.loads(measured.read_text())["measures"]
        check(len(rows) == 2 and rows[0]["speedup"] == 1 and rows[0]["received_bytes"] == 0, f"alone, then with PC-1: {rows}")
        # Without other computers, a bench times the same collectors when the project has the key, and the steps of the learner otherwise.
        for case, key in ((CASES[1], True), (CASES[1], False), (CASES[0], True)):
            said = run(case.project(root, f"bench{key}", key=key), "bench", "--updates", "1", "--json", str(measured))
            found = json.loads(measured.read_text())
            check(("each with its own random generator" in said) == key, f"a bench plays as train does:\n{said}")
            check(found["collection"]["steps"] == case.ppo["rollout_steps"] and found["update"]["rows"] > 0 and found["inference"]["single"]["median_us"] > 0,
                  f"steps, rows and decisions are timed: {found}")
        (project / "training.json").write_text(json.dumps({"schema": "ppokit.train/1", "algorithm": "sac"}))
        check("PPO and MAPPO are" in estimate(project)["refused"], "an algorithm that is not shared is refused")


def refusals(root):
    def refused(project, words):
        result = subprocess.run([str(RUN), "train", "--project", str(project), "--computers"], capture_output=True, text=True, timeout=60)
        check(result.returncode != 0 and words in result.stdout + result.stderr, f"{words}:\n{result.stdout}{result.stderr}")
        check(not (project / "checkpoints" / "metrics.jsonl").exists(), "a training that is refused writes nothing")
    refused(CASES[0].project(root, "keyless", key=False), 'Add "random": "per_environment"')
    other = CASES[0].project(root, "dqn", key=False)
    (other / "training.json").write_text(json.dumps({"schema": "ppokit.train/1", "algorithm": "sac"}))
    refused(other, "PPO and MAPPO are")


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        if WORKER is None:
            threads_change_nothing(root)
            return
        started = time.monotonic()

        def step(name):
            print(f"{time.monotonic() - started:.1f} s: {name}", flush=True)
        refusals(root)
        measures(root)
        step("what other computers bring is foreseen and timed")
        for count in (1, 3):
            computers_change_nothing(root, count)
            step(f"{count + 1} computers give the bits of one")
        if os.name == "nt" or Path("/proc").is_dir():
            accidents(root)
            step("computers killed, frozen, back; a stop; no program left" if os.name != "nt" else "a computer killed; no program left")


if __name__ == "__main__":
    main()
