# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Check the installed photo augmenter offline using only invented pixel data."""

import csv
import importlib
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock

PIXELS = 320 * 104
ROWS = 24
LABEL = (0, 25, 16, 0, 9, 2, 6)


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def guard_holdouts(event, args):
    # Catch even a read whose result is discarded, which comparing two CSVs alone would miss.
    if event != "open" or isinstance(args[0], int):
        return
    if Path(os.fsdecode(args[0])).name.lower() in ("validation.bin", "test.bin"):
        raise RuntimeError(f"Augmentation opened a held-out split: {args[0]}")


def generate(project, output, *extra, seed=73, missing=False, recording=None):
    args = ["augment.py", "--rows", str(ROWS), "--seed", str(seed), "--output", output, *extra]
    result = subprocess.run(
        [sys.executable, Path(__file__).resolve(), "--guard", *args],
        cwd=project,
        input=recording,
        capture_output=True,
        text=True,
        timeout=60,
    )
    log = result.stdout + result.stderr
    if missing:
        check(result.returncode != 0 and "data" in log.lower(), f"Expected a missing data error. {log}")
        check(not (project / output).exists(), "Created a CSV without training data")
    else:
        check(result.returncode == 0, log)


def check_csv(path):
    header = ["episode"] + [f"observation.plate[{i}]" for i in range(PIXELS)]
    header += [f"action.letters.l{i}" for i in range(1, 4)]
    header += [f"action.digits.d{i}" for i in range(1, 5)] + ["reward", "end"]
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        check(next(reader) == header, "Unexpected demonstration columns")
        labels = []
        for episode, row in enumerate(reader, 1):
            check(len(row) == len(header) and int(row[0]) == episode, "Expected one complete record per episode")
            check(all(0 <= float(value) <= 1 for value in row[1:-9]), "Pixel outside [0, 1]")
            label = tuple(map(int, row[-9:-2]))
            check(all(0 <= x < (26 if i < 3 else 10) for i, x in enumerate(label)), "Invalid character")
            check(row[-2:] == ["1", "1"], "Each demonstration must earn one and end the episode")
            labels.append(label)
        check(len(labels) == ROWS and LABEL in labels, "Expected the requested rows and the training label")


def check_refusal(cmake, project, message):
    result = subprocess.run(
        [cmake, "-DSEED=7", "-DROWS=24", "-DUPDATES=1", "-P", "train_photos.cmake"],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=30,
    )
    check(result.returncode != 0 and message in " ".join(result.stderr.split()), result.stdout + result.stderr)


def check_recombination(script):
    import numpy as np

    sample = runpy.run_path(str(script))["sample"]
    # Each invented photograph has its own number in both its pixels and its labels.
    ids = np.arange(74, dtype=np.uint8) % 10
    photos = np.broadcast_to(ids[:, None, None], (74, 104, 320))
    labels = np.broadcast_to(ids[:, None], (74, 7))
    rng = Mock()
    rng.integers.side_effect = [1, 0, 1, 2, 3, 4]  # Recombine photo 0 with four donors.
    rng.random.side_effect = [0.59, 0.6, 0.59, 0.6, 0.59, 0.6, 0.59]
    plate, answer = sample(rng, photos, labels, None)
    expected = np.zeros_like(plate)
    for donor, left, right in [(1, 12, 52), (2, 92, 140), (3, 188, 228), (4, 268, 308)]:
        expected[30:100, left:right] = donor
    check(np.array_equal(plate, expected), "Incorrect donor pixels or character boundaries")
    check(answer.tolist() == [1, 0, 2, 0, 3, 0, 4], "Donor labels do not match the pixels")


def main(script, cmake):
    for package in ("numpy", "cv2", "PIL"):
        try:
            importlib.import_module(package)
        except ImportError as error:
            print(f"Skipping photo augmentation. {error}")
            return 77

    check_recombination(script)
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "plate reader"
        project.mkdir()
        shutil.copyfile(script, project / "augment.py")
        shutil.copyfile(script.with_name("train_photos.cmake"), project / "train_photos.cmake")
        generate(project, "missing.csv", missing=True)
        check_refusal(cmake, project, "data/train.bin")

        data = project / "data"
        data.mkdir()
        record = bytes(range(256)) * (PIXELS // 256) + bytes(LABEL)
        (data / "train.bin").write_bytes(b"PLATES1\n" + record * 74)
        work = project / "learning-photos"
        work.mkdir()
        (work / "previous").write_bytes(b"keep")
        check_refusal(cmake, project, "already exists")
        check((work / "previous").read_bytes() == b"keep", "Previous photo run was overwritten")
        generate(project, "first.csv")
        check_csv(project / "first.csv")

        for split in ("validation.bin", "test.bin"):
            (data / split).write_bytes(b"held out")
        generate(project, "second.csv")
        original = (project / "first.csv").read_bytes()
        check((project / "second.csv").read_bytes() == original, "Same seed must give identical bytes")
        generate(project, "other.csv", seed=74)
        check((project / "other.csv").read_bytes() != original, "Augmentation ignored the seed")

        generate(project, "pass.csv", "--shard-rows", "7")
        parts = sorted(project.glob("pass*.csv"))
        check([p.name for p in parts] == [f"pass-{i:05}.csv" for i in range(4)], "Unexpected CSV shards")
        lines = original.splitlines(keepends=True)
        for i, part in enumerate(parts):
            rows = part.read_bytes().splitlines(keepends=True)
            start = 1 + i * 7
            check(rows == lines[:1] + lines[start : start + 7], f"Sharding changed {part.name}")

        # Feed the optional synthetic stream a different label. Photo rows must remain identical.
        marker = "25,24,23,9,8,7,6,1,1"
        recording = lines[0].decode("ascii") + "1," + "0,1," * (PIXELS // 2) + marker + "\n"
        generate(project, "mixed.csv", "--mix-generated", recording=recording)
        mixed = (project / "mixed.csv").read_bytes().splitlines(keepends=True)
        changed = [i for i, row in enumerate(mixed) if row != lines[i]]
        check(len(mixed) == len(lines) and len(changed) == 1, "One supplied drawing must replace one row")
        check(mixed[changed[0]].strip().endswith(marker.encode("ascii")), "Drawing lost its label")
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "--guard":
        sys.argv = sys.argv[2:]
        sys.addaudithook(guard_holdouts)
        runpy.run_path(sys.argv[0], run_name="__main__")
    else:
        sys.exit(main(Path(sys.argv[1]), sys.argv[2]))
