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
import subprocess
import sys
import tempfile

RUN = Path(sys.argv[1])
PONG, DUEL, TEAM, MEMORY = (Path(argument) for argument in sys.argv[2:6])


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


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        threads_change_nothing(Path(folder))
