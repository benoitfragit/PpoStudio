# Dynamic range: a value between two limits that move

[Documentation](../README.md) › Reference

The speed limits of an aircraft change with its altitude, its load and its type. A network that reads `250 m/s` alone cannot tell
whether that is slow or fast. The `dynamic_range` block reads the value with its two limits **of the same row**, and gives where
the value stands between them. It has no weight, no memory and no state: two agents of a batch never share their limits.

## The calculation

With the value `x`, the minimum `a` and the maximum `b`:

| `mode` | In the Studio | Output | Width |
|---|---|---|---|
| `relative` (default) | Relative [0, 1] | `(x - a) / (b - a)` | 1 |
| `centered` | Centered [−1, 1] | `2 (x - a) / (b - a) - 1` | 1 |
| `margins` | Margins | `(x - a) / scale`, `(b - x) / scale` | 2 |

250 between 200 and 300 gives `0.5`, `0`, and with a scale of 100 `0.5, 0.5`.

- **Nothing is clipped.** 320 between 200 and 300 gives `1.2` in `relative`: the network sees by how much the limit is passed.
- `scale` belongs to `margins` alone, where it is required. It is positive, in the unit of the input, and does not move:
  margins keep the real distance to each limit, which the two other modes lose.
- The block gives its result only. To also give the network the three raw values, wire them into a `concat` yourself.

## In `network.json`

```json
"nodes": {
  "flight":  { "type": "input", "from": "observation.flight" },
  "speed":   { "type": "select", "indices": [0] },
  "minimum": { "type": "select", "indices": [1] },
  "maximum": { "type": "select", "indices": [2] },
  "range":   { "type": "dynamic_range", "mode": "margins", "scale": 100 },
  "trunk":   { "type": "dense", "width": 16, "activation": "tanh" },
  "policy":  { "type": "gaussian_head" }
},
"edges": [ ["flight", "speed"], ["flight", "minimum"], ["flight", "maximum"],
           ["speed", "range.value"], ["minimum", "range.minimum"], ["maximum", "range.maximum"],
           ["range", "trunk"], ["trunk", "policy"] ]
```

The fields come from `task.json`, and the environment writes them at every step:

```json
"observation": { "flight": { "fields": ["tas_mps", "tas_min_mps", "tas_max_mps"], "convention": "m/s" } }
```

If a limit is not among the observations, the environment must write it first. PPOStudio cannot guess it.

## What is refused before anything starts

Each port reads one raw value of the observation, through `input`, `select` and `concat` only. These are refused, with the name of
the block and what to do:

- a port that is not wired, or that reads more than one value;
- the same field on two ports;
- a field that another block already transformed, or an action;
- a field of a group with `"normalize"` in `task.json`: its statistics would put the value and its limits in three different units. Leave
  the three fields out: `"normalize": { "mode": "running", "exclude": ["tas_mps", "tas_min_mps", "tas_max_mps"] }`;
- a block in a `critic.*` group of a team: that group reads what the learner gathers from the agents. Put the block in the actor.

## What is refused while it runs

A limit that is not finite, a minimum that is not below the maximum, or a result too large for a `float` stops the run with the block,
whose row it is and the three values:

```text
PPOKit dynamic range 'range': agent 2 of environment 1 reads value 250, minimum 260, maximum 240: the minimum must be below the maximum.
Check what writes these fields: the environment, or the demonstrations of an imitation
```

In an update, "row 7 of a batch of 64" is a place in a shuffled batch: look for the three values. An update that meets such a row is undone: LATEST keeps the last good update. Two things to know when you write the environment:

- **Write valid limits in the last observation of an episode too when the time limit cuts it** (`Truncated`): what would have
  followed is estimated from it. After a real end (`Terminated`) it is not read.
- **The row of an agent that is absent or destroyed is not read**, so that it may hold zeros. This holds for the actors with this
  block; the other networks run as they always did.

## Trained weights

The mode, the scale and the wiring of the three ports belong to the identity of the network. After one of them changes, the former weights are
refused by `train --resume`, `eval` and `play`, and their files stay as they were. Put the former setting back to use them, or train again with `--fresh`.
The identity of a network without this block is what it was: nothing has to be trained again.

## Exports

The [C99](export-c99.md) and [ONNX](onnx.md) exports contain the block. A row that the engine refuses gives `BAD_INPUT`, with a neutral
action and the memory unchanged. The C code makes this calculation in `double`, as the engine does.

## Try it

`tests/fixtures/dynamic_range` is a complete small task: an aircraft whose limits move at each step and differ in each episode. In a
build folder with the tests on:

```sh
cmake --build build --target PPOKitDynamicRangeTests PPOKitRunTests
ctest --test-dir build -R "PPOKitDynamicRangeTests|PPOKitRunTests" --output-on-failure
```

The first test checks the numbers above, the refusals, and the learning of one agent and of a team. The second one trains, resumes, evaluates and exports the
task with `ppokit-run`: after 30 updates the aircraft is between its limits at every step of the 12 evaluation episodes, and 82 % of the steps
after one update.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
