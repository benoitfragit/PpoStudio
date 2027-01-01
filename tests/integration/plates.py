# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Exercise the installed plates example, its optional training and one-step rewards offline."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def bank(path, labels):
    # The same image gives a deterministic policy the same seven choices, whatever the labels.
    with path.open("wb") as stream:
        stream.write(b"PLATES1\n")
        for label in labels:
            stream.write(bytes(range(256)) * 130)
            stream.write(bytes(label))


def run(project, runner, command, *args, failure=None):
    result = subprocess.run(
        [runner, command, "--project", project, *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    log = result.stdout + result.stderr
    if failure:
        check(result.returncode != 0 and failure in log, log)
    else:
        # A well-formed evaluation below the accuracy target returns 3.
        check(result.returncode == 0 or (command == "eval" and result.returncode == 3), log)


def scores(project, suite, count, photo):
    report = project / "checkpoints" / ("evaluation_plates_" + suite + ".json")
    return check_episodes(json.loads(report.read_text())["episodes"], count, photo)


def check_episodes(episodes, count, photo):
    check(len(episodes) == count, "Wrong number of plates")
    hits = []
    for row in episodes:
        n = round(row["return"] * 7)
        check(row["length"] == 1 and row["terminated"], "One decision must terminate the episode")
        check(0 <= n <= 7 and row["return"] == n / 7, "Unexpected reward")
        check(row["metrics"] == [n / 7, int(n == 7), photo], "Inconsistent metrics")
        hits.append(n)
    return hits


def snapshot(root):
    return {
        path: hashlib.sha256(path.read_bytes()).digest()
        for path in root.rglob("*")
        if root / "build" not in path.parents and path.is_file()
    }


def refuse(train, reason):
    result = subprocess.run(train, capture_output=True, text=True)
    log = result.stdout + result.stderr
    check(result.returncode != 0 and reason in log, log)


def practice(project, train):
    before = snapshot(project)
    learning = project / "build" / "learning"
    data = project / "data"
    data.mkdir()
    refuse(train, "data")
    check(not learning.exists(), "Photo mode must be refused before writing files")
    data.rmdir()
    subprocess.run(train, check=True)
    leftovers = sorted(path.name for path in learning.glob("*.ppokit.tmp"))
    check(not leftovers, f"Temporary policies left in build/learning: {leftovers}")

    demos = learning / "demonstrations"
    teacher = json.loads((demos / "teacher.json").read_text())
    check(teacher["episodes"] == teacher["lines"] == 32, "Expected one step per demonstration")
    check(teacher["source"] == "teacher" and teacher["mean_return"] == 1, "Incorrect teacher answers")
    with (demos / "teacher.csv").open() as stream:
        # Only the full image precedes the seven actions, reward and end flag.
        inputs = next(stream).split(",")[1:-9]
        check(inputs == [f"observation.plate[{i}]" for i in range(320 * 104)], "Unexpected teacher inputs")
        check(sum(1 for _ in stream) == 32, "Missing demonstrations")

    # Check that PPO really ran, even though its first update only trains the critic.
    with (learning / "checkpoints/metrics.jsonl").open() as stream:
        settings = json.loads(next(stream))["settings"]
        update = json.loads(next(stream))
    check(settings["improve_policy"] == 1 and settings["improve_critic_updates"] == 3, "Missing PPO transfer")
    check("ppo" in update and update["episodes"] == 128, "Expected a PPO rollout on full plates")
    initial = (learning / "imitation.ppokit").read_bytes()
    check(initial == (demos / "copy.ppokit").read_bytes(), "PPO did not start from the imitation policy")
    final = (learning / "imitation-ppo.ppokit").read_bytes()
    check(initial.split(b"\n", 1)[1] == final.split(b"\n", 1)[1], "Actor changed on a critic-only update")
    for name, policy in (("imitation", initial), ("imitation-ppo", final)):
        report = json.loads((learning / (name + ".json")).read_text())
        check(report["policy_sha256"] == hashlib.sha256(policy).hexdigest(), "Scored the wrong policy")
        check(report["suite"] == "plates_generated" and report["update"] == 1, "Unexpected evaluation")
        check(report["seeds"] == list(range(96001, 96033)), "Unexpected evaluation seeds")
        check(teacher["seed"] not in report["seeds"] and settings["environment_seed"] not in report["seeds"],
              "Use held-out seeds for both evaluations")
        check_episodes(report["episodes"], 4096, 0)

    saved = snapshot(learning)
    refuse(train, "already exists")
    check(snapshot(learning) == saved, "A second run changed the saved training")
    check(snapshot(project) == before, "Training changed the original project or its checkpoints")


def exercise(project, runner, train):
    run(project, runner, "train", "--updates", "1", "--threads", "1")
    run(project, runner, "eval", "--suite", "plates_validation")
    scores(project, "validation", 12, 0)
    run(project, runner, "play", "--episodes", "1")
    practice(project, train)

    data = project / "data"
    data.symlink_to(project / "missing", target_is_directory=True)
    run(project, runner, "play", "--episodes", "1", failure="data folder")
    data.unlink()
    data.mkdir()
    os.mkfifo(data / "validation.bin")
    run(project, runner, "play", "--episodes", "1", failure="regular file")
    (data / "validation.bin").unlink()
    bank(data / "train.bin", [[0] * 7] * 74)
    bank(data / "validation.bin", [[0] * 3 + [i % 10] * 4 for i in range(12)])
    run(project, runner, "demonstrate", "--episodes", "1", "--seed", "110007", failure="generated plates")
    check(not (project / "demonstrations/teacher.csv").exists(), "A photo escaped into demonstrations")
    # Training and validation must not need the confirmation file.
    run(project, runner, "train", "--updates", "1", "--fresh", "--threads", "1")
    run(project, runner, "eval", "--suite", "plates_validation")
    digits = scores(project, "validation", 12, 1)
    # Over ten readings each of the four digit positions matches once.
    # A correct letter contributes ten hits, regardless of the choice of the policy.
    check(sum(digits[:10]) % 10 == 4, "Expected four correct digits across ten labels")
    bank(data / "test.bin", [[i % 26] * 3 + [0] * 4 for i in range(28)])
    run(project, runner, "eval", "--suite", "plates_confirmation", "--replay")
    letters = scores(project, "confirmation", 28, 1)
    check(sum(letters[:26]) % 26 == 3, "Expected three correct letters across 26 labels")
    (data / "test.bin").write_bytes(b"PLATES1\n")
    run(project, runner, "eval", "--suite", "plates_confirmation", failure="invalid test.bin")
    bank(data / "validation.bin", [[0] * 6 + [10]] * 12)
    run(project, runner, "play", "--episodes", "1", failure="Invalid plate character")


def main():
    prefix, dataroot, watch, cmake, config, shared, module = sys.argv[1:]
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "plate reader"
        shutil.copytree(Path(prefix) / dataroot / "PPOStudio/examples/plates", project)
        check(not (project / "data").exists() and not list(project.rglob("*.ppokit")), "Local data installed")
        build = project / "build"
        subprocess.run(
            [
                cmake,
                "-S",
                project,
                "-B",
                build,
                "-DCMAKE_BUILD_TYPE=" + config,
                "-DCMAKE_PREFIX_PATH=" + prefix,
                "-DPLATES_DEMOS=32",
                "-DPLATES_IMITATION_UPDATES=1",
                "-DPLATES_PPO_UPDATES=1",
            ],
            check=True,
        )
        command = [cmake, "--build", build, "--config", config]
        subprocess.run(command, check=True)
        check(not (build / "learning").exists(), "The default build started training")
        subprocess.run(
            [
                watch,
                project,
                project / ("plates_environment" + shared),
                project / ("plates_visualiser" + module),
            ],
            check=True,
        )
        exercise(project, Path(prefix) / "bin/ppokit-run", [*command, "--target", "plates_train"])


if __name__ == "__main__":
    main()
