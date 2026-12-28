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

A team (`Agents`) writes the same signals agent by agent, and once those the whole team shares:

```cpp
static void Describe(ppokit::signals::Catalog& signals)
{
    signals.Number("clock", "s").Team();
    signals.Number("fuel", "kg");
}
void WriteTeam(ppokit::signals::Writer& out) const { out.Number("clock", clock_); }
void Write(std::size_t agent, ppokit::signals::Writer& out) const { out.Number("fuel", planes_[agent].fuel); }
```

`Write` is called for the agents present. After a step it is also called for an agent this step has lost, when the project computes a
reward: write the state in which it left. A signal of the team is not asked for there, and the reverse: the step stops and names it.

Things whose number changes are a set: the most there can be, then the names of the values each one has.

```cpp
signals.Set("rocks", 12, {"x", "y"}).Team();
signals.Set("mates", 3, {"x", "y"});
```
```cpp
auto rocks = out.Set("rocks");                                 // empty from here
for (Rock const& rock : rocks_) rocks.Add({rock.x, rock.y});   // the next place

auto mates = out.Set("mates");
for (std::size_t mate = 0; mate < 3; ++mate)
    if (IsHere(agent, mate)) mates.At(mate, {X(agent, mate), Y(agent, mate)});   // its own place; the others stay empty
```

One entity too many, another number of values, or a place written twice or out of order stops the step, and is named. All the values
are `double`.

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
| `kind` | all | `number`, `vector`, `flag`, `category` or `set` |
| `size` | vector | its number of values |
| `max` | set | the most entities it holds |
| `names` | vector, category, set | the names of the values; those of one entity for a set. A category and a set must have them |
| `unit` | number, vector | free text |
| `help` | all | free text |
| `team` | all | `true`: one value for the whole team, not one for each agent |
| `begin_step` | the whole text | `true` when `begin_step` changes the signals; they are read after it in any case |

The kinds `image`, `series` and `text` are reserved. They are refused by name until a version reads them.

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
- In a team the same calculation runs for each agent present, on its own signals and on those of the team. The computed values of an absent
  agent are 0. A reward reads, for each agent that acted, its state before and after the step; an agent lost in the step reads the state
  in which it left. An agent that did not act gets 0. A message names the agent, numbered from 0.
- A computed observation that is not finite stops the step and names the block, the signal and, in a set, the entity. A calculation may read such a signal without
  giving one: `greater` answers 0 for a NaN.

### Sets

A block that reads a set works on each entity, and gives a set. What the agent has once goes with every entity. A block reads one set only.
`"names": ["x", "y"]` keeps columns in a `select`. These blocks gather the entities present into values of the agent:

| Block | Gives, for each column | Of an empty set |
|---|---|---|
| `set_count` | how many entities are present | 0 |
| `set_sum` | their sum, in the order of the places | 0 |
| `set_mean` | the sum / the count | `"otherwise"`, 0 when it is not written |
| `set_min`, `set_max` | the smallest, the largest | `"otherwise"` |
| `set_nearest` | the `value` of the entity whose `distance` is the smallest, the first of two equal ones | `"otherwise"` |

A group whose fields read a set is a set for the networks, as in `task.json`. A field reads one column, and `"NODE.present"` says who is there:

```json
"rocks": { "fields": { "seen": "rocks.present", "dx": "aside.x", "dy": "aside.y" } }
```

An empty place gives 0: what the game left there is never read. A group of the game is replaced by a set of the same `max`, with its
presence at the same place. A reward reads a gathered value.

### Blocks that remember

| Block | Gives |
|---|---|
| `delay` | the value `"steps"` steps before: 1 when it is not written, 256 at most |
| `change` | the value less the one of the step before |
| `smooth` | `"keep"` x what it gave the step before + (1 - `keep`) x the value |
| `total` | the sum of the value since the start of the episode |

- One step of the game is one step of theirs. Each agent has its own memory; an agent that comes back starts again.
- They start from the first value they read: a `delay` gives it until it has seen enough steps, a `change` gives 0.
- They work in the observation and in the actions. A reward has `before` and `after` instead. A set is gathered first: an entity may change place.
- The export computes them too: `<prefix>_observe(&state, signals, observation)` is then called once per step, before `<prefix>_act`.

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
bits as the one the game writes. The sides of the calculation that these games never played (of an `if`, a comparison, a bound, a `min` or a `max`) are listed, and refused unless
`--accept-unseen` is given: nothing was compared there. For a set, a side that one entity went through is played; an empty place, an empty set and
a choice between two entities must have been met too.

When the game no longer writes its observation, name the project the model comes from, built as it was: `--former OLD`. Both games then play
side by side with the same decisions, and must show the same bits and end together.

`ppokit-run export` writes the calculation too: `<prefix>_observe(signals, observation)`, before `<prefix>_act`. The top of the header lists the
signals to give, in `double`, and the groups the program still writes itself. For a set, it lists the values of each place, then who is there; an
empty place is not read. The test beside it checks both functions.

## Rewards computed from them

The `rewards` of `compute.json` add to those of `task.json`, or make one of them again:

```json
"rewards": {
  "nodes": { "now": { "type": "input", "from": "after.speed" }, "then": { "type": "input", "from": "before.speed" }, "gained": { "type": "subtract" } },
  "edges": [ ["now", "gained.a"], ["then", "gained.b"] ],
  "channels": { "Gained": { "from": "gained", "label": "Speed gained", "weight": 2 }, "Near": { "from": "now", "replaces": true } }
}
```

An input reads `before.<signal>`, `after.<signal>`, `action.<name>`, `command.<name>`, `previous.<name>`, `end.terminated` or `end.truncated`.

- In Studio, Network then Rewards draws them: a signal before or after the step, the action, the end of the episode, blocks, then a reward.
- Its label and its weight are in `compute.json`. A reward of the game made again ("Computed here") keeps those of `task.json`.
- Its weight is changed where those of the game are: in Task, and in Progress during a training.

## Commands computed from the actions

The `actions` of `compute.json` change what the game receives: a filter, a limit, a mix of several actions.

```json
"actions": {
  "nodes": {
    "wanted": { "type": "input", "from": "action.throttle" }, "last": { "type": "input", "from": "previous.throttle" },
    "kept": { "type": "multiply", "b": 0.75 }, "new": { "type": "multiply", "b": 0.25 }, "mixed": { "type": "add" }
  },
  "edges": [ ["last", "kept.a"], ["wanted", "new.a"], ["kept", "mixed.a"], ["new", "mixed.b"] ],
  "commands": { "throttle": "mixed" }
}
```

An input reads `action.<name>`, `previous.<name>`, `signal.<name>` or `episode.start`.

- In Studio, Network then Actions draws them: "Computed here" in the settings of an action, then a wire to it.
- `action` is what the policy decides, within its bounds. `command` is what the game receives, `previous` what it received the step before.
- The learner keeps the action it drew. The command is brought within the bounds of `task.json`. A component without a command goes to the
  game as it is; a choice (a category, a decision) cannot be changed.
- For the first action of an agent, `previous` is 0, or the nearest bound, and `episode.start` is 1. An agent that comes back starts again.
- The observation can show `previous.<name>`: without it, the policy does not see what a filter remembers.
- A model belongs to its commands, as to its observation. With `"actions"`, a teacher of the game is refused.
- `ppokit-run export` writes `<prefix>_command(&state, signals, action, command)`, after `<prefix>_act`: send the command, not the action. The state
  keeps the last command until `<prefix>_reset`.

A frozen policy is read by the observation alone, and by one agent.

Not yet: images, Python games and `ppokit::host::Agent`. Each is refused with its reason.

## The values of an episode

`ppokit-run timeline --xray`, `eval --replay --xray` and "Build timeline" also record, beside the X-ray, the signals the calculation reads and
the value of each block: a `.values` file. A run that records nothing does no extra work. In PPOStudio, Training, Time machine, "See the values..." lists them
at each step, with what the network reads, its action and the points, and draws the curve of the one selected. "Show on the drawing" writes them
on the blocks: a block changed since the recording shows what it would have given. A signal that no block reads is not recorded.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
