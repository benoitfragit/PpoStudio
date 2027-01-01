# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Prepare the optional OpenALPR BR photographs once. No Python is needed at run time."""

import argparse
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

REPOSITORY = "https://github.com/openalpr/benchmarks.git"
REVISION = "9790ed20d475be1e940a7e2a3f492a97c2ebed9b"
# Ordered annotation fields and SHA-256 of each original image. Ignore checkout line endings.
SOURCE_HASH = "784c8261fefd1be139624f08b957b18001b2306501649f126b4d7a4603a2720c"


def download(root):
    subprocess.run(["git", "init", "--quiet", str(root)], check=True)
    git = ["git", "-C", str(root)]
    subprocess.run(git + ["fetch", "--depth=1", REPOSITORY, REVISION], check=True)
    subprocess.run(git + ["checkout", REVISION, "--", "endtoend/br", "LICENSE"], check=True)
    return root / "endtoend/br"


def records(root):
    rows = []
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.txt")):
        fields = path.read_text(encoding="ascii").split()
        name, x, y, w, h, text = fields
        if not re.fullmatch(r"[A-Z]{3}[0-9]{4}", text) or name not in (text + ".jpg", text + ".png"):
            raise ValueError(f"Unexpected image name or plate in {path.name}")
        image = root / name
        digest.update((" ".join(fields) + "\n").encode("ascii"))
        digest.update(hashlib.sha256(image.read_bytes()).digest())
        rows.append((image, int(x), int(y), int(w), int(h), text))
    if len(rows) != 114 or digest.hexdigest() != SOURCE_HASH:
        raise ValueError(f"Expected the 114 original BR annotations and images at {REVISION}")
    order = np.random.default_rng(2027).permutation(len(rows))
    return [rows[i] for i in order]


def encode(row):
    path, x, y, w, h, text = row
    photo = cv.imdecode(
        np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION
    )
    if photo is None:
        raise ValueError(f"Cannot decode {path.name}")
    # One original annotation starts at x = -1. Clip it at the image boundary.
    crop = photo[max(0, y) : y + h, max(0, x) : x + w]
    gray = cv.resize(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), (320, 104), interpolation=cv.INTER_LINEAR)
    low, high = np.percentile(gray, [4, 85])
    pixels = np.clip((high - gray.astype(np.float32)) * 255 / max(1.0, high - low), 0, 255)
    labels = bytes(ord(c) - ord("A") for c in text[:3]) + bytes(int(c) for c in text[3:])
    return pixels.astype(np.uint8).tobytes() + labels


def prepare(root, destination):
    rows = records(root)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "data"
        staged.mkdir()
        for split, images in (("train", rows[:74]), ("validation", rows[74:86]), ("test", rows[86:])):
            with (staged / (split + ".bin")).open("wb") as stream:
                stream.write(b"PLATES1\n")
                for row in images:
                    stream.write(encode(row))
        staged.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Fetch the pinned benchmark with Git")
    source.add_argument("--source", type=Path, help="Local benchmarks/endtoend/br directory")
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent / "data"
    if destination.exists() or destination.is_symlink():
        parser.error("data already exists. Move it out of this project before importing again.")
    try:
        if args.download:
            with tempfile.TemporaryDirectory() as tmp:
                prepare(download(Path(tmp)), destination)
        else:
            prepare(args.source, destination)
    except (OSError, ValueError, cv.error, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print("OpenALPR BR ready in", destination)
    print("74 training photos, 12 for validation, 28 for confirmation.")


if __name__ == "__main__":
    main()
