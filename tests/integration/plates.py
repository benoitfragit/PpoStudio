# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Build a copy of the SDK example and check the one-step reward on independent, offline fixtures."""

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
    episodes = json.loads(report.read_text())["episodes"]
    check(len(episodes) == count, "Wrong number of plates")
    hits = []
    for row in episodes:
        n = round(row["return"] * 7)
        check(row["length"] == 1 and row["terminated"], "One decision must terminate the episode")
        check(0 <= n <= 7 and row["return"] == n / 7, "Unexpected reward")
        check(row["metrics"] == [n / 7, int(n == 7), photo], "Inconsistent metrics")
        hits.append(n)
    return hits


def exercise(project, runner):
    run(project, runner, "train", "--updates", "1", "--threads", "1")
    run(project, runner, "eval", "--suite", "plates_validation")
    scores(project, "validation", 12, 0)
    run(project, runner, "play", "--episodes", "1")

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
            ],
            check=True,
        )
        subprocess.run([cmake, "--build", build, "--config", config], check=True)
        subprocess.run(
            [
                watch,
                project,
                project / ("plates_environment" + shared),
                project / ("plates_visualiser" + module),
            ],
            check=True,
        )
        exercise(project, Path(prefix) / "bin/ppokit-run")


if __name__ == "__main__":
    main()
