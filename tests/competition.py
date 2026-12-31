# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Frozen opponents, reference qualification, deterministic resume and refused corruption."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile

runner, example = map(Path, sys.argv[1:3])


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(project, command, *args, failure=None, expected_exit=0):
    result = subprocess.run([runner, command, "--project", project, *args], capture_output=True, text=True)
    log = result.stdout + result.stderr
    if failure:
        check(result.returncode and failure in log, log)
    else:
        check(result.returncode == expected_exit, log)


def train(project, updates, threads, **options):
    run(project, "train", "--competition", "competition.json", "--updates", str(updates),
        "--threads", str(threads), **options)


def matches(project):
    folder = project / "checkpoints"
    manifest = json.loads((folder / "generation.json").read_text())
    return json.loads(manifest["state"])["competition"]


def payload(file):
    # The wall-clock creation date is part of the file digest.
    header, data = file.read_bytes().split(b"\n", 1)
    identity = json.loads(header)
    del identity["created"]
    return identity, data


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    first, second = root / "first", root / "second"
    shutil.copytree(example, first, ignore=shutil.ignore_patterns("checkpoints"))
    config = first / "competition.json"
    run(first, "train", "--competition", "--resume", failure="supply one file for --competition")
    run(first, "eval", "--opponent", "--best", failure="supply one file for --opponent")
    settings = json.loads(config.read_text())
    settings.update(every=2, keep=3)
    config.write_text(json.dumps(settings))
    # A start killed while it made the folder of the opponents leaves it empty, or with a marker that is cut.
    killed = root / "killed"
    shutil.copytree(first, killed)
    pool = killed / "checkpoints" / "opponents"
    for left in (None, "", "ppo"):
        shutil.rmtree(killed / "checkpoints", ignore_errors=True)
        pool.mkdir(parents=True)
        if left is not None:
            (pool / ".ppokit-pool").write_text(left)
        train(killed, 1, 1)
        check(matches(killed)["starts"] == 32 and len(list(pool.glob("*.ppokit"))) == 1, "the new run has no pool")
    # A folder that holds anything else is not ours.
    shutil.rmtree(killed / "checkpoints")
    pool.mkdir(parents=True)
    (pool / "notes.txt").write_text("mine")
    train(killed, 1, 1, failure="unmanaged opponents directory")
    check([path.name for path in pool.iterdir()] == ["notes.txt"], "a refused run touched a foreign folder")
    continuous = root / "continuous"
    shutil.copytree(first, continuous)
    train(continuous, 8, 1)
    train(first, 4, 1)
    state = matches(first)
    check(state["starts"] == 128 and sum(state["total"].values()) == 128, "expected 128 matches")
    check(0 < sum(state["script"].values()) < 128, "expected both opponents")
    shutil.copytree(first, second)
    train(first, 4, 1)
    train(second, 4, 2)
    a, b = first / "checkpoints", second / "checkpoints"
    for artifact in ("latest.ppokit", "policy.ppokit"):
        check(payload(a / artifact) == payload(b / artifact), "different resumed " + artifact)
        check(payload(a / artifact) == payload(continuous / "checkpoints" / artifact),
              "splitting the run changed " + artifact)
    for field in ("starts", "total", "script"):
        check(matches(first)[field] == matches(second)[field], "draw order changed")
        check(matches(first)[field] == matches(continuous)[field], "splitting the run changed " + field)
    for row in matches(first)["history"]:
        digest = row["sha256"]
        path = a / "opponents" / (digest + ".ppokit")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "opponent bytes changed")
    check(len(list((a / "opponents").glob("*.ppokit"))) == 3, "pool grew beyond keep")
    before = (a / "generation.json").read_bytes()
    # A mirror is a symmetry check. With no wins it must not pass qualification.
    run(first, "eval", "--opponent", "checkpoints/policy.ppokit", expected_exit=3)
    result = json.loads((a / "match_qualification.json").read_text())
    check(result["passed"] is False and result["aggregates"]["win.rate"] == 0,
          "a zero-win actor qualified")
    check(result["opponent"]["draws"] == len(result["episodes"]) == 3,
          "identical actors should always draw on the three qualification seeds")
    check(not (a / "evaluation_qualification.json").exists(), "match replaced qualification")
    # Each thread plays with its own opponent: the report of the matches does not depend on their number.
    reports = []
    for threads in ("1", "4", "auto"):
        run(first, "eval", "--opponent", "checkpoints/policy.ppokit", "--threads", threads, expected_exit=3)
        reports.append((a / "match_qualification.json").read_bytes())
    check(reports[0] == reports[1] == reports[2], "the threads changed the match report")
    # Each refusal ends with the way out: Studio reads it there and offers it.
    run(first, "train", "--updates", "1",
        failure="this agent trains with self-play: turn it on (--competition FILE) or start from scratch (--fresh)\n")
    plain = root / "plain"
    shutil.copytree(example, plain, ignore=shutil.ignore_patterns("checkpoints"))
    run(plain, "train", "--updates", "1")
    train(plain, 1, 1, failure="this agent trained without self-play: start from scratch (--fresh)\n")
    # A bad script must fail before --fresh archives the working generation or opens a new journal.
    saved = {path.relative_to(a): path.read_bytes() for path in a.rglob("*") if path.is_file()}
    config.write_text(json.dumps(dict(settings, scripted=1.0, script="unknown")))
    run(first, "train", "--competition", "competition.json", "--fresh", "--updates", "1",
        failure="use script default")
    check(saved == {path.relative_to(a): path.read_bytes() for path in a.rglob("*") if path.is_file()},
          "rejected script displaced the current run")
    config.write_text(json.dumps(dict(settings, scripted=1.0)))
    train(first, 1, 1, failure="the self-play settings, the task, the network, the seed or the parallel environments "
        "changed: start from scratch (--fresh)\n")
    config.write_text(json.dumps(settings))
    path.write_bytes(path.read_bytes() + b"x")
    train(first, 1, 1, failure="opponent policy changed")
    check((a / "generation.json").read_bytes() == before, "rejected run changed publication")
    run(first, "train", "--competition", "competition.json", "--fresh", "--updates", "1")
    check(matches(first)["starts"] == 32, "fresh run kept earlier matches")
    check(any((a / "archive").glob("*/opponents/*.ppokit")), "pool missing from archived run")

    command = json.loads((example / "project.json").read_text())["program"]["train"]
    check(command[:3] == ["train", "--project", "{project}"], "unexpected Duel command")
    # Keep the shipped run intact. Seed 39 also reproduced a constant move on Linux.
    for seed in (None, 39):
        demo = root / ("demo" if seed is None else f"seed-{seed}")
        shutil.copytree(example, demo, ignore=shutil.ignore_patterns("checkpoints"))
        if seed is not None:
            training = demo / "training.json"
            settings = json.loads(training.read_text())
            settings["ppo"]["seed"] = seed
            training.write_text(json.dumps(settings))
        run(demo, "train", *command[3:])
        state = matches(demo)
        scripted = sum(state["script"].values())
        check(0 < scripted < state["starts"] and len(state["history"]) > 1, "Duel needs both kinds of opponents")
        run(demo, "eval")
        result = json.loads((demo / "checkpoints/evaluation_qualification.json").read_text())
        episodes = result["episodes"]
        gate, = result["gates"]
        check((gate["metric"], gate["comparison"], gate["threshold"]) == ("win.rate", ">=", 1),
              "a partial win rate must not qualify")
        check(sorted(e["seed"] % 3 for e in episodes) == [0, 1, 2], "test each script opening exactly once")
        check(result["passed"] and all(e["return"] > 0 for e in episodes), "Duel must beat all three openings")
