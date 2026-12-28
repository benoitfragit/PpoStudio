# The signals of a game

[Documentation](../README.md) › Reference

A game may describe the values it knows, by name and in their own units. It does not scale them, and it does not say what reads them.
A file of the project, `compute.json`, makes the observation from them, without building the game again.

## In C++

Two members beside those of [the SDK](../../PPOKit/include/ppokit/environment/sdk.hpp). `PPOKIT_ENVIRONMENT` finds them by itself.

```cpp
static void Describe(ppokit::signals::Catalog& signals)
{
    signals.Number("speed", "m/s").Help("Air speed");
    signals.Vector("velocity", 3, "m/s").Names({"north", "east", "up"});
    signals.Flag("gear_down");
    signals.Category("phase", {"taxi", "climb", "cruise"});
}
void Write(ppokit::signals::Writer& out) const
{
    out.Number("speed", speed_);
    out.Vector("velocity", velocity_, 3);
    out.Flag("gear_down", gear_);
    out.Category("phase", phase_);
}
```

| What Write does | What happens |
|---|---|
| writes a name that Describe does not hold, another kind, another size, a category out of its values | the step stops and names the signal, even when nobody reads it |
| leaves out a signal that is read | the step stops and names the signal: its old value is never read |
| leaves out a signal that nobody reads | nothing. `out.Wants("name")` says so before a value that costs much |

For one agent. A team that has `Describe` does not compile yet.

## In C

Three functions of [environment_abi.h](../../PPOKit/include/ppokit/environment/environment_abi.h), all of them or none: `describe_signals_v1`,
`select_signals_v1`, `write_signals_v1`. The version of the interface stays 8. A library without them loads and plays as before.

## The description

`ppokit-run signals --project DIR` prints what a game describes, on one line.

`describe_signals_v1` gives this text:

```json
{ "schema": "ppokit.signals/1",
  "signals": [
    { "name": "speed", "kind": "number", "unit": "m/s", "help": "Air speed" },
    { "name": "velocity", "kind": "vector", "size": 3, "names": ["north", "east", "up"], "unit": "m/s" },
    { "name": "gear_down", "kind": "flag" },
    { "name": "phase", "kind": "category", "names": ["taxi", "climb", "cruise"] } ] }
```

| Key | For | Meaning |
|---|---|---|
| `name` | all | identifiers, separated by dots: `flight.speed` |
| `kind` | all | `number`, `vector`, `flag` or `category` |
| `size` | vector | its number of values |
| `names` | vector, category | the names of the values. A category must have them |
| `unit` | number, vector | free text |
| `help` | all | free text |
| `begin_step` | the whole text | `true` when `begin_step` changes the signals; they are read after it in any case |

The kinds `set`, `image`, `series` and `text` are reserved. They are refused by name until a version reads them.

## An observation computed from them

`"compute": "compute.json"` in `project.json` turns it on. The format and the blocks are described at the top of
[compute_schema.hpp](../../PPOKit/engine/ppokit/schema/compute_schema.hpp). Without this key nothing changes, even if the file is there.

- In Studio, Network then Observation draws this file: "Computed here" takes a group over, the signals are in the Blocks panel, Save writes
  `compute.json` and names it in `project.json`.
- `groups` is the whole observation, in order. A group of the game stays with `"native"`; a computed one takes its place with `"replaces": true`.
- A game may write no observation at all: `"observation": {}` in `task.json`, `0` as the observation size of `PPOKIT_ENVIRONMENT`, and
  `Reset` and `Step` leave `observation` alone. Every group is then computed. The project needs its `compute.json` to train.
  An action `mask`, or an action that is active under a condition, reads what the game writes: such a group stays in `task.json`, `"native"`.
- A field reads a block of one value, or one value of a vector: `"velocity.2"` is its third value.
- `train`, `eval` and `play` give the computed values to the networks. `task.json` still says what the game writes.
- A model belongs to its computation: another one, even of the same sizes, is refused. PPOStudio before this version refuses the project.
- A computed observation that is not finite stops the step and names the block and the signal. A calculation may read such a signal without
  giving one: `greater` answers 0 for a NaN.

### Use a trained model as an observation

In **Network → Observation**, drag **Frozen policy** from **Models** onto the drawing. Choose the actor file
(`policy.ppokit`), check the proposed folder containing its task and network, and give the copy a name.
**Copy and add** imports the model. Cancel leaves the drawing alone. Undo removes the block in one step.
The files stay available for Redo and other blocks.

- Wire one vector to each input group. The inspector shows the fields in the order the model learned them.
  Use **Concat** to assemble a group. If the model has its own `compute.json`, supply its *computed observation*
  at these ports. Its file defines the layout and identity, and the block does not run that computation again.
- The output vector follows the action names of the model, in order. Connect it to a group's **+**,
  take one component with **Select**, or use it in another calculation. A field can read `helper.0` directly.
  These are the bits of `Policy::Act(observation, action, true)`, before command mapping by the game.
  The actor reads its saved normalization, masks and activity rules. Training the project never updates it.
- **Every** defaults to 1. With 3 the model decides at steps 0, 3, 6 and so on. In between, its last outputs
  and memory stay fixed. Each environment and block has its own memory and counter. Reset clears both.
  Reading the transition and then the next decision advances the model just once per game step.

Studio writes a `policy` node with `model` (a folder identifier), `inputs` (ordered group names, each with its list
of fields or its width), `outputs` (the ordered action names), optional `every` (a positive integer) and `sha256`.
The last object holds the lowercase SHA-256 of each file by name. Studio takes the computation named in the
source project's manifest, or `compute.json` in a standalone model folder. The copy in `policies/<model>/` contains
`policy.ppokit`, `network.json`, `task.json` and, when present, `compute.json`. A missing, changed or unpinned
model file stops loading. Restore the exact file or import under a new name. The digests, wiring and cadence
are part of the computation's identity. No reference follows the latest training.

Single agent only. A model cannot contain or take input from another policy. Models requiring entity sets
or external component libraries, training checkpoints and C export of this block are refused.
Existing computations need no edits. To return to an earlier model, restore the computation it learned on.

### Keep a model when changing how the observation is made

To go on from a model that learned on the observation of the game:

```
ppokit-run transfer --project DIR --from OLD/latest.ppokit --same-inputs
```

The agent plays each stage of the curriculum, as it learned, then with its actions disturbed; in the games of an evaluation, then in those of a
training. The copy is kept only if every value has the same
bits as the one the game writes. The sides of the calculation that these games never played are listed, and refused unless
`--accept-unseen` is given: nothing was compared there.

When the game no longer writes its observation, name the project the model comes from, built as it was: `--former OLD`. Both games then play
side by side with the same decisions, and must show the same bits and end together.

`ppokit-run export` writes the calculation too: `<prefix>_observe(signals, observation)`, before `<prefix>_act`. The top of the header lists the
signals to give, in `double`, and the groups the program still writes itself. The test beside it checks both functions.

Not yet: teams, sets of entities, images, rewards, actions, Python games and `ppokit::host::Agent`. Each is refused with its reason.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
