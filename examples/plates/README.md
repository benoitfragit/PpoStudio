# Plates

Read three letters and four digits from a **320 × 104** image on the CPU. Each episode lasts one decision.
PPO sees the entire grey image through three Conv2D layers. It earns one seventh per correct character
in the right position. Five right means a reward of 5/7. Only seven right counts as an exact plate.

## Start offline

Copy the installed `share/PPOStudio/examples/plates` folder somewhere writable. In that copy,
with the SDK installed under `$HOME/ppostudio` and its `bin` on your path, run the following in a shell
or Developer PowerShell.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
```

Open `project.json` in Studio. Choose **Train**, then play the policy with the viewer.
Each frame shows the plate, the network's reading and the reference. Red cells mark wrong positions.
For the same exercise at the command line, run the viewer in another terminal before `play`.

```sh
ppokit-run train --project . --updates 100 --history-every 20
ppokit-run eval --project . --suite plates_validation
ppokit-viewer --view ./plates_visualiser
ppokit-run play --project . --episodes 12 --realtime --step-seconds 1.5
```

The example draws new plates in C++ when the project has no `data` folder. This exercise runs without a
download, Python, OpenCV or a GPU. The training command starts a small experiment. Learning all seven
positions from scratch is difficult and 100 updates do not guarantee a particular score.

## Use photographs instead

Start in a second clean copy to keep synthetic checkpoints and reports separate. If you have prepared
data, place the folder containing `train.bin`, `validation.bin` and `test.bin` at `data/` beside
`project.json`. Otherwise the following one-time import uses Git, Python 3, NumPy and OpenCV.
On Windows use `python` for `python3`.

```sh
python3 -m pip install "numpy>=2,<3" "opencv-python-headless>=4.10,<5"
python3 prepare.py --download
```

For an existing checkout, use `python3 prepare.py --source /path/to/benchmarks/endtoend/br` in place
of the download. The script checks the original annotations and images before writing anything
to the project. It refuses to overwrite an existing `data` folder. The C++ environment uses the
three files directly. Move the entire folder out of the project to return to generated plates.

The photographs and annotations come from the [OpenALPR BR benchmark](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend/br).
See its [licence](https://github.com/openalpr/benchmarks/blob/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/LICENSE).
The SDK ships only the importer and the example sources. No photos or trained weights are installed.

The annotation supplies the rectangle. The importer clips it at the image boundary, converts it to grey,
resizes it and inverts the contrast using percentiles 4 and 85. It never rotates, aligns or separates the
characters. This task measures reading a supplied crop. Finding plates within a scene is a separate task.

| Use | File | Photos | How the example selects them |
|---|---|---:|---|
| Train | `train.bin` | 74 | Random draws, only from this split |
| Play and validation | `validation.bin` | 12 | In order, with seed 2001 for the suite |
| Final evaluation | `test.bin` | 28 | Once each, seed 7001 for the suite |

The split uses sorted annotation files and a NumPy permutation seeded with 2027. Validation runs during
training. While tuning, select `--suite plates_validation` explicitly. Running `eval` without a suite
also runs confirmation. Keep the confirmation suite for a frozen policy. Its 28 photos have already been used to measure
the V3 model. They are useful for regression checks. An independent accuracy estimate needs new photos.

## Evaluate a saved policy

For an existing compatible V3 policy, copy its `plaque/policy.ppokit` to `v3.ppokit` beside `project.json`
and use the prepared photographs. The task identifier `placa` and the actor and critic shapes preserve
the original model contract. There is no need to change the weights or train first.
In Studio, open the advanced launch settings and select **Custom file** for **Play with** or
**Evaluate with**, then enter `v3.ppokit`. If your local `models.json` already lists V3, choose that entry.

```sh
ppokit-run eval --project . --suite plates_confirmation --policy v3.ppokit --replay
ppokit-viewer --view ./plates_visualiser --replay checkpoints/evaluation_plates_confirmation.ppkr --replay-rate 1
```

Omit `--policy v3.ppokit` to evaluate your own latest policy. Read
`checkpoints/evaluation_plates_confirmation.json` for the scores. Confirmation requires photographs and at
least 95% of characters. Generated plates can pass validation only.
An evaluation below this target exits with code 3 and still writes the report and requested replay.

| Metric | Meaning |
|---|---|
| `characters.mean` | Fraction of the 196 test positions read correctly |
| `exact.rate` | Fraction of the 28 test plates read in full |
| `photo.rate` | 1 for the imported photographs, 0 for generated plates |

## How it works

- `task.json` declares 33,280 pixel values and seven categorical decisions. Only the environment holds
  the answer before the policy acts.
- `network.json` sends pixels to the convolutions. The viewer has a separate connection to the world
  after the decision. Three pixel bytes fit exactly in one float for the viewer's UDP packet.
- `environment.cpp` ends the episode after scoring it. `synthetic.hpp` draws practice plates.
  `visualiser.cpp` displays the same input pixels in dark ink on a light background.
- Each data file starts with the eight bytes `PLATES1\n`. A record holds 33,280 unsigned bytes in row order
  followed by three indices from 0 to 25 and four from 0 to 9. The actor receives the pixels divided by 255.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
