# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Stream labelled 320 x 104 demonstrations from the local OpenALPR BR training split."""

import argparse
import os
import string
import sys
from functools import lru_cache
from itertools import count
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import ImageFont

WIDTH, HEIGHT, COUNT = 320, 104, 74
LIMITS = (26, 26, 26, 10, 10, 10, 10)
EDGES = (12, 52, 92, 140, 188, 228, 268, 308)
CENTRES = (32, 72, 112, 168, 208, 248, 288)
SYMBOLS = string.ascii_uppercase + string.digits
HEADER = (
    "episode,"
    + "".join(f"observation.plate[{i}]," for i in range(WIDTH * HEIGHT))
    + "action.letters.l1,action.letters.l2,action.letters.l3,"
    + "action.digits.d1,action.digits.d2,action.digits.d3,action.digits.d4,reward,end\n"
).encode("ascii")
# Three decimals distinguish all 256 intensities. Format once instead of once per pixel.
PIXELS = np.array([f"{i / 255:.3f},".encode("ascii") for i in range(256)])
PIXELS[0], PIXELS[255] = b"0,", b"1,"
LIGHT = np.linspace(-1, 1, WIDTH, dtype=np.float32)


def training_data(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing data/train.bin. Run prepare.py to import the training photos first.")
    size = WIDTH * HEIGHT + len(LIMITS)
    with path.open("rb") as stream:
        if stream.read(8) != b"PLATES1\n" or path.stat().st_size != 8 + COUNT * size:
            raise ValueError("Invalid data/train.bin. Expected 74 PLATES1 records.")
        records = np.frombuffer(stream.read(), dtype=np.uint8).reshape(COUNT, size)
    labels = records[:, -len(LIMITS) :]
    if np.any(labels >= LIMITS):
        raise ValueError("Invalid character index in data/train.bin.")
    return records[:, : WIDTH * HEIGHT].reshape(COUNT, HEIGHT, WIDTH), labels


def fonts():
    """Find upright bold sans faces with all the plate characters, in a stable order."""
    roots = [
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".fonts",
        Path.home() / ".local/share/fonts",
        Path("/Library/Fonts"),
        Path("/System/Library/Fonts"),
        Path.home() / "Library/Fonts",
    ]
    if os.name == "nt":
        roots = [
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
            Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Microsoft/Windows/Fonts",
        ]
    families = (
        "sans",
        "arial",
        "helvetica",
        "verdana",
        "tahoma",
        "calibri",
        "aptos",
        "segoe ui",
        "roboto",
        "lato",
        "inter",
        "montserrat",
        "oswald",
        "barlow",
        "carlito",
        "manrope",
        "nunito",
        "poppins",
        "raleway",
        "jost",
        "grotesk",
        "din ",
        "impact",
        "franklin gothic",
    )
    faces = {}
    paths = sorted(p for root in roots for p in root.rglob("*") if p.suffix.lower() in {".ttf", ".otf", ".ttc"})
    for path in paths:
        try:
            face = ImageFont.truetype(str(path), 48)
            family, style = (s.lower() for s in face.getname())
            if not any(token in family for token in families) or "serif" in family or "comic" in family:
                continue
            if not any(s in style for s in ("bold", "black", "heavy")) or "italic" in style or "oblique" in style:
                continue
            masks = {bytes(face.getmask(c, mode="L")) for c in SYMBOLS}
            if len(masks) == len(SYMBOLS) and all(any(mask) for mask in masks):
                faces.setdefault((family, style), path)
        except (OSError, ValueError):
            continue
    if not faces:
        raise ValueError("No usable bold sans-serif font. Install a font such as DejaVu Sans Bold or Arial Bold.")
    return [faces[key] for key in sorted(faces)]


@lru_cache(maxsize=64)
def font(path, size):
    return ImageFont.truetype(str(path), size)


@lru_cache(maxsize=8192)
def glyph(path, size, character):
    mask = font(path, size).getmask(character, mode="L")
    return np.asarray(mask, dtype=np.uint8).reshape(mask.size[::-1])


def draw(rng, faces):
    path = faces[rng.integers(len(faces))]
    size = int(rng.integers(46, 62))
    width = rng.uniform(0.72, 1.05)
    labels = rng.integers(LIMITS)
    plate = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv.rectangle(plate, (4, 5), (315, 98), 210, 2)
    cv.line(plate, (136, 64), (144, 64), 255, 5)
    for i, centre in enumerate(CENTRES):
        mask = glyph(path, size, SYMBOLS[labels[i] + (0 if i < 3 else 26)])
        h, w = mask.shape
        if h == 0 or w == 0 or h > 2 * (HEIGHT - 64):
            raise ValueError(f"Unusable plate glyph in {path.name} at size {size}.")
        w = min(38, max(1, round(width * w)))
        x, y = centre - w // 2, 64 - h // 2
        plate[y : y + h, x : x + w] = cv.resize(mask, (w, h), interpolation=cv.INTER_AREA)
    return plate, labels


def generated_plates(stream):
    """Read only the isolated generator's one-step demonstrations from standard input."""
    if stream.readline().rstrip() != HEADER.rstrip():
        raise ValueError("Unexpected ppokit-run demonstration header.")
    for line in stream:
        row = np.fromstring(line, dtype=np.float32, sep=",")
        if row.size != WIDTH * HEIGHT + 10 or not np.all(row[-2:] == 1):
            raise ValueError("Expected one correct synthetic reading per line.")
        pixels, labels = row[1:-9], row[-9:-2]
        if not (
            np.all((0 <= pixels) & (pixels <= 1))
            and np.all((0 <= labels) & (labels < LIMITS))
            and np.all(labels == np.floor(labels))
        ):
            raise ValueError("Invalid generated plate.")
        yield (pixels * 255).astype(np.uint8).reshape(HEIGHT, WIDTH), labels.astype(int)


def drawings(rng, faces, generated):
    for index in count(1):
        # Consume the same random draws in both modes to keep the photographs and distortions paired.
        plate = draw(rng, faces)
        yield next(generated, plate) if index % 4 == 0 else plate


def sample(rng, photos, labels, drawn):
    kind = rng.integers(4)
    if kind >= 2:
        return next(drawn)
    base = rng.integers(COUNT)
    if kind == 0:
        return photos[base], labels[base]
    plate, answer = photos[base].copy(), labels[base].copy()
    for i, (left, right) in enumerate(zip(EDGES, EDGES[1:])):
        if rng.random() < 0.6:
            donor = (base + rng.integers(1, COUNT)) % COUNT
            plate[30:100, left:right] = photos[donor, 30:100, left:right]
            answer[i] = labels[donor, i]
    return plate, answer


def distort(rng, plate):
    # Training variation only. Keep the same polarity as prepare.py, with bright ink.
    transform = cv.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), rng.uniform(-3, 3), rng.uniform(0.93, 1.07))
    shear = rng.uniform(-0.12, 0.12)
    transform[0, 1] += shear
    transform[0, 2] += rng.uniform(-7, 7) - shear * HEIGHT / 2
    transform[1, 2] += rng.uniform(-6, 6)
    image = cv.warpAffine(plate, transform, (WIDTH, HEIGHT), borderMode=cv.BORDER_REPLICATE)
    if rng.random() < 0.5:
        image = cv.GaussianBlur(image, (5, 5), rng.uniform(0.4, 1.5))
    if rng.random() < 0.4:
        scale = rng.uniform(0.35, 0.8)
        small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        image = cv.resize(small, (WIDTH, HEIGHT), interpolation=cv.INTER_LINEAR)
    values = image * (1 + LIGHT * rng.uniform(-0.25, 0.25))
    values += rng.standard_normal(image.shape, dtype=np.float32) * rng.uniform(0, 14)
    low, high = np.percentile(values, [rng.uniform(8, 25), rng.uniform(93, 98)])
    return np.clip((values - low) * (255 / max(high - low, 1)), 0, 255).astype(np.uint8)


def write(rows, seed, output, shard_rows, mix=False):
    photos, labels = training_data(Path(__file__).resolve().parent / "data/train.bin")
    faces = fonts()
    print(f"Generating {rows} demonstrations with {len(faces)} local fonts and seed {seed}.", flush=True)
    rng = np.random.default_rng(seed)
    drawn = drawings(rng, faces, generated_plates(sys.stdin.buffer) if mix else iter(()))
    block = shard_rows or rows
    for part, start in enumerate(range(0, rows, block)):
        path = output.with_name(f"{output.stem}-{part:05d}.csv") if shard_rows else output
        with path.open("xb") as stream:
            stream.write(HEADER)
            for index in range(start, min(start + block, rows)):
                plate, answer = sample(rng, photos, labels, drawn)
                pixels = distort(rng, plate)
                # Remove the NUL padding on the shorter entries in the fixed-width table.
                line = np.take(PIXELS, pixels).tobytes().translate(None, b"\0")
                stream.write(f"{index + 1},".encode("ascii"))
                stream.write(line)
                stream.write((",".join(map(str, answer)) + ",1,1\n").encode("ascii"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--shard-rows", type=int, help="Split the stream into numbered CSV files of this many rows."
    )
    parser.add_argument("--mix-generated", action="store_true", help="Mix in synthetic.hpp recordings from stdin.")
    args = parser.parse_args()
    if args.rows < 1 or args.seed < 0 or (args.shard_rows is not None and args.shard_rows < 1):
        parser.error("Use positive row counts and a non-negative seed.")
    cv.setNumThreads(1)
    try:
        write(args.rows, args.seed, args.output, args.shard_rows, args.mix_generated)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
