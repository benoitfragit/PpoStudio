# @NAME@

A PPOStudio project created by `ppokit-new @NAME@ --template memory` (or the "Memory" card of
"From a template" in the studio). It teaches **PPO with memory**: a lamp lit at the first step
only tells which door to take at the end of a corridor. It already trains, and you can
watch the runner stop guessing.

## The task

| | |
|---|---|
| Observation | `lamp_left`, `lamp_right` (one of them is 1 at the first step, both are 0 afterwards); `progress` along the corridor; `at_doors` |
| Action | `door`, one choice among two (a `categorical` head): left, right. It counts only at the doors |
| Rewards | `Right` +1 for the door the lamp showed, `Wrong` -1 for the other one |
| Success | the right door (metric `success`) |
| Scenario | `corridor_length`: 8 cells by default |
| World | the runner, the lamp's side and the door taken, for the viewer only: the policy never sees it |

At the doors the observation is the same whichever side the lamp showed. A policy without
memory can only guess: it is right half of the time, however long it trains. The `gru`
block named `memory` in `network.json` carries what the lamp showed from the first step to
the last; the critic has its own.

`lstm` is a drop-in: replace `"type": "gru"` by `"type": "lstm"` in `network.json` (both
networks) and train again. Prefer it when something must be kept for much longer.
To see that memory is what solves the task, replace the two `gru` blocks by
`{ "type": "dense", "width": 16, "activation": "tanh" }`: the success rate stays near 0.5.

## Build it once

The task is C++ (`task.hpp`), so its libraries are built once. With an installed PPOStudio,
in this folder:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="@PREFIX@"
cmake --build build --config Release
```

The path at the end of the first line is the folder PPOStudio is installed in. The build
copies `@NAME@_environment`, `@NAME@_visualiser` and `ppokit_graph_network` beside
`project.json`: the folder is then ready for `ppokit-run` and `ppokit-studio`. Run the
second command again after each change of the C++ or of `task.json`.

## Train it and watch it learn

```
@TRAIN@
ppokit-run eval --project . --suite @NAME@_confirmation
ppokit-run eval --replay --xray --project . --suite @NAME@_validation
ppokit-viewer --view @NAME@_visualiser --replay checkpoints/evaluation_@NAME@_validation.ppkr
```

Training stops as soon as `@NAME@_validation` passes (every 10 updates: 8 seeds, 8
episodes each, success rate at least 0.95): on three seeds it took 70 to 90 updates, about
a second. With the curriculum switched on, train with `--until-curriculum`: training stops
when the last stage is passed. `@NAME@_confirmation` then checks the policy on 32 seeds it
never met.

What to look at while it learns:

- **Success rate** of the validation suite stays near 0.5 (a coin toss), then jumps to 1:
  the moment the memory starts carrying the lamp to the doors.
- **Mean return** starts near 0 (as many +1 as -1) and climbs towards +1.
- In the viewer, the status line keeps saying which side the lamp showed. An early
  snapshot takes the same door whatever the lamp showed, and the door turns red half of
  the time; a late one always turns the door green. `--history-every 10` keeps a snapshot
  every 10 updates; the studio's Time machine plays them side by side (PageDown, PageUp).
- Press X in the viewer for the Decision X-ray: after the first step the observation no
  longer says anything about the lamp, yet the probabilities of the two doors stay
  decided. That difference is the memory.

In `ppokit-studio`: open this folder, press Train, then Evaluate; the viewer opens from the
Time machine ("Play").

## The project folder

| File | What it is |
|------|------------|
| `project.json` | name, the program that trains, evaluates and plays it, its libraries |
| `task.json` | observation, actions, reward channels, metric, scenario, world |
| `network.json` | actor and critic, each with a `gru` block, and the observer that feeds the viewer (`network.layout.json`: where the blocks are drawn) |
| `training.json` | PPO parameters; `sequence_length` is how many consecutive steps the memory is trained through, and must cover the corridor |
| `curriculum.json` | two stages (short corridors, then long ones), used when `"curriculumEnabled"` of `project.json` is switched on; train it with `--until-curriculum` |
| `eval/validation.json`, `eval/confirmation.json` | evaluation seeds and pass gates; the validation suite runs during training and keeps the best agent (`"best"`) |
| `task.hpp`, `environment.cpp` | the task in C++; the thin adapter for `ppokit-run` |
| `world.hpp`, `visualiser.cpp` | what the viewer receives, and how it is drawn |
| `components/` | component DLLs the network uses |
| `checkpoints/` | training output: `latest.ppokit`, `policy.ppokit`, `metrics.jsonl`, and `best/`, the BEST agent that `ppokit-run play` and `export` use |

## Make it yours

1. Change the game in `task.hpp` (`Reset`, `Step`, `Observe`) and keep `task.json` in step:
   the layout header `@NAME@_layout.hpp` is generated from it at build time. The agent sees a
   new observation only once it has an input in `network.json` too, in the actor and in the
   critic.
2. A memory is useful when one observation does not say everything (something seen
   earlier, a speed to work out from two positions). With complete observations a `dense`
   block costs less and learns faster.
3. If what must be remembered is older than `sequence_length` steps, raise
   `sequence_length` in `training.json` (and `minibatch` with it).
4. If you add something to see, add it to `world.hpp`, `task.json` "world" and
   `visualiser.cpp`. The world never changes what the policy observes.

A passing unit test does not mean the policy learned: only an evaluation, on seeds
training never sees, says that.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
