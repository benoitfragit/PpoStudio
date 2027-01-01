# Plates · Read seven characters on the CPU

Give the agent one **320 × 104** greyscale image. In one decision it predicts three letters and
four digits. Each character in the right position earns **1/7** of the reward. A single wrong
letter still earns 6/7, but only a perfect reading counts as an exact plate.

![Generated plate QOH8298. Imitation reads QDH8298 for 6/7. After PPO the second letter is correct for 7/7.](reading.svg)

*Generated example 247 from the evaluation below. The reference is shown for the reader.
The network sees only the pixels.*

[Run offline](#run-offline) · [Compare the policies](#compare-the-policies) · [Try real plates](#try-real-plates-optional) · [Train with PPO alone](#train-with-ppo-alone)

## Run offline

Copy the installed `share/PPOStudio/examples/plates` folder somewhere writable. Start in that
copy without a `data/` folder. You need CMake 3.21 or later, a C++17 compiler and a few GB of
free space. The generated exercise needs no GPU, Python or downloads.

In a shell or Developer PowerShell, put the SDK's `bin` on your path. Adjust the install path
in the first command if your SDK is elsewhere.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
cmake --build build --config Release --target plates_train
```

The second command builds the example. Only the third starts the two training stages.
It saves both policies and their reports in `build/learning/`. It leaves the project's regular
settings and checkpoints alone. To repeat the run, use a new build folder. The target refuses
to overwrite an existing `build/learning/`, even after an interruption.

**Watch in Studio.** Open `project.json`. In advanced launch settings, set **Play with** to
**Custom file**, enter `build/learning/imitation-ppo.ppokit` and start playback. Red cells mark
the positions the agent missed. Switch to `build/learning/imitation.ppokit` to see the first stage.

<details>
<summary>Watch from two terminals</summary>

Start the viewer in the first terminal.

```sh
ppokit-viewer --view ./plates_visualiser
```

From the same project folder in the second terminal, run the policy.

```sh
ppokit-run play --project . --policy build/learning/imitation-ppo.ppokit --episodes 12 --realtime --step-seconds 1.5
```

</details>

## How the agent learns

Three Conv2D layers read the whole image. The actor receives 33,280 pixel values divided by 255.
There is no character segmentation, rotation correction or alignment.

1. **Imitation** gives the agent a starting point. The generator draws 8,192 plates and supplies
   seven target actions for each. The labels serve as teaching targets and never enter the
   observation. The [imitation preset](learning/imitation.json) trains for 44 updates on 7,373
   examples and holds back 819.
2. **PPO** starts from the actor saved at update 44. It samples its own answers on 128 new plates
   per update and receives the fraction of correct positions as its reward. During the first
   three of the [20 PPO updates](learning/ppo.json) only the critic learns. The actor then
   fine-tunes its predictions using that reward.

## Compare the policies

Both policies read the same 4,096 new generated images. The [evaluation](learning/plates_generated.json)
uses deterministic actions and 128 episodes for each seed from 96001 through 96032. The table shows
**one CPU run** with training seed 7 on Linux x64 in Release mode.

| Policy in `build/learning/` | Correct characters | Exact plates |
|---|---:|---:|
| `imitation.ppokit` | 28,579 / 28,672 (99.68%) | 4,003 / 4,096 (97.73%) |
| `imitation-ppo.ppokit` | 28,591 / 28,672 (99.72%) | **4,015 / 4,096 (98.02%)** |

In this run PPO corrected 15 plates and missed 3 that imitation had read correctly. The example
above is one of those 15 corrections. Both stages already exceed the 95% target on generated images.

Open `imitation.json` and `imitation-ppo.json` beside the policies. Under `aggregates`,
`characters.mean` measures correct positions and `exact.rate` measures whole plates.
The generated suite checks both against 95% and writes reports even when a score falls short.

## Try real plates (optional)

**Neither training stage used any photographs.** You can test the frozen policy on the
[OpenALPR BR benchmark](https://github.com/openalpr/benchmarks/tree/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/endtoend/br)
to see how well it transfers to a camera image. The repository and SDK include the importer
only. They ship no photographs, prepared dataset or trained weights. Nothing downloads
automatically. Review the [dataset licence](https://github.com/openalpr/benchmarks/blob/9790ed20d475be1e940a7e2a3f492a97c2ebed9b/LICENSE)
before importing.

> **From generated plates to photographs, with no further training**
>
> The same `imitation-ppo.ppokit` read **116 of 196 characters (59.18%)** and **2 of 28 whole
> plates (7.14%)** correctly. It never saw the 74 training photos. This small test measures
> transfer to real images. It tells us little about the accuracy a model trained on photos could reach.

### 1. Import the photos after training

Keep the policies from the offline run. From the project folder, use Git and Python 3 for this
one-time import. On Windows, use `python` in place of `python3`.

```sh
python3 -m pip install "numpy>=2,<3" "opencv-python-headless>=4.10,<5"
python3 prepare.py --download
```

With a local checkout of the linked revision, replace the download command with
`python3 prepare.py --source /path/to/benchmarks/endtoend/br`. The script verifies the source
files and refuses to overwrite an existing `data/` folder.

The annotation supplies the plate rectangle. The importer clips it to the photo, converts it to
greyscale, resizes it to 320 × 104 and inverts the contrast using percentiles 4 and 85. It keeps
the original tilt. The test measures reading a supplied crop. Locating the plate in a scene
is a separate task.

### 2. Evaluate the same weights

The presence of `data/` switches the project to photos. No training command is needed. Use
validation while tuning, then run confirmation with a frozen policy.

```sh
ppokit-run eval --project . --suite plates_validation --policy build/learning/imitation-ppo.ppokit
ppokit-run eval --project . --suite plates_confirmation --policy build/learning/imitation-ppo.ppokit --replay
ppokit-viewer --view ./plates_visualiser --replay checkpoints/evaluation_plates_confirmation.ppkr --replay-rate 1
```

Read `checkpoints/evaluation_plates_confirmation.json`. Confirmation requires
`photo.rate` of 1 and at least 95% correct **characters**. It reports exact plates separately.
A missed target returns exit code 3 and still writes the report and any requested replay.

| Split | Photos | Used by |
|---|---:|---|
| `data/train.bin` | 74 | Ordinary PPO training only, if you start it |
| `data/validation.bin` | 12 | Play and `plates_validation` (seed 2001) |
| `data/test.bin` | 28 | `plates_confirmation` (seed 7001), once each |

The importer sorts the annotations and shuffles them with NumPy seed 2027. Running `eval`
without a suite also runs confirmation. The same 28 photos have been used to check V3, so use fresh
photos for an independent estimate. Move the entire `data/` folder out to return to generated images.

<details>
<summary>Evaluate a compatible V3 policy</summary>

Copy its `plaque/policy.ppokit` to `v3.ppokit` beside `project.json`. Use the prepared photos and
replace the policy path in the commands above with `v3.ppokit`. In Studio, select **Custom file**
under **Play with** or **Evaluate with**, or choose V3 if listed in your local `models.json`.
The original task identifier `placa` and the actor and critic shapes are unchanged.

</details>

## Train with PPO alone

**Train** in Studio still starts or resumes ordinary PPO using [training.json](training.json).
Choosing a policy for playback has no effect on training. Use a separate project copy to keep
photo and generated training checkpoints apart. For a short run, try the commands below.
Learning all seven positions from scratch can take much longer than 100 updates.

```sh
ppokit-run train --project . --updates 100 --history-every 20
ppokit-run eval --project . --suite plates_validation
```

## Explore the code

| File | What to look for |
|---|---|
| [synthetic.hpp](synthetic.hpp) | Drawing a plate and keeping the answer separate from the pixels |
| [task.json](task.json) and [network.json](network.json) | Pixel inputs, convolution layers and seven categorical decisions |
| [environment.cpp](environment.cpp) | Teaching actions, scoring the prediction and ending each episode |
| [train.cmake](train.cmake) | Passing the actor from imitation to PPO and evaluating both policies |
| [visualiser.cpp](visualiser.cpp) | Displaying the input and revealing the reference after the decision |

Each imported file begins with the eight bytes `PLATES1\n`. Each record holds 33,280 unsigned
bytes in row order followed by three indices from 0 to 25 and four from 0 to 9.
For the viewer's UDP packet, three pixel bytes fit exactly in one float.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
