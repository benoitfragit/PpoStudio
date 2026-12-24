# Network blocks

[Documentation](../README.md) › Reference

`network.json` (schema `ppokit.graph/2`) describes the actor and the critic as **blocks**
(nodes) joined by **wires** (edges). The graph is built when the file is loaded: no
recompilation. Sizes are inferred and checked once, every buffer is allocated then, and a
forward or backward pass allocates nothing.

You can edit the file by hand or in the Studio's Network page; both use the same
validation code as training.

- [A minimal network](#a-minimal-network)
- [Values on a wire](#values-on-a-wire)
- [Block reference](#block-reference)
- [Activations](#activations)
- [Sets: `entity_encoder`, `masked_attention`, `masked_pool`, `set_attention`](#sets-entity_encoder-masked_attention-masked_pool-set_attention)
- [Convolution and pooling](#convolution-and-pooling)
- [`layer_norm` and `add`](#layer_norm-and-add)
- [`embedding`](#embedding)
- [Memory: `gru`, `lstm`](#memory-gru-lstm)
- [A critic that shares actor layers](#a-critic-that-shares-actor-layers)
- [The team critic (MAPPO)](#the-team-critic-mappo)
- [Component DLLs](#component-dlls)
- [What is checked when the file is loaded](#what-is-checked-when-the-file-is-loaded)

## A minimal network

This is the network of the `pong` template: two observation groups, joined, two hidden
layers of 32, a categorical head for the actor and a value output for the critic.

```json
{
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "ball":     { "type": "input", "from": "observation.ball" },
      "paddle":   { "type": "input", "from": "observation.paddle" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
      "move":     { "type": "categorical_head" }
    },
    "edges": [ ["ball", "features.in1"], ["paddle", "features.in2"], ["features", "trunk"], ["trunk", "move"] ]
  },
  "critic": {
    "nodes": {
      "ball":     { "type": "input", "from": "observation.ball" },
      "paddle":   { "type": "input", "from": "observation.paddle" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
      "value":    { "type": "value" }
    },
    "edges": [ ["ball", "features.in1"], ["paddle", "features.in2"], ["features", "trunk"], ["trunk", "value"] ]
  }
}
```

An edge joins `node` (its output) to `node.port`. A node name alone targets the node's
single input. Input sizes come from `task.json`, so the two files cannot disagree.

Root keys besides `actor` and `critic`:

| Key | Meaning |
|---|---|
| `initialization` | `"uniform"` (default) or `"orthogonal"`; see [Training stability](../guides/training-stability.md) |
| `team_critic` | how the centralized critic's input is built for a team; see [below](#the-team-critic-mappo) |
| `components` | component libraries the graphs use |
| `observers` | a third graph that feeds the viewer from the `world` groups; it never trains |

## Values on a wire

| Kind | Shape | Example |
|---|---|---|
| `vector` | `[n]` | own features, the output of a dense layer |
| `set` | `[capacity, n]` plus a mask `[capacity]` | teammates, targets, tracks |

A set always travels with its mask. Blocks that read a set ignore absent entities.

**Batch rule.** A pass handles several rows at once. A batch computes exactly what its rows
compute one by one, in the same order, bit for bit: outputs, input gradients and
accumulated parameter gradients. Batch size therefore changes speed and nothing else: same
weights, same Adam state, same checkpoints.

## Block reference

| Block | Inputs | Output | Settings | When to use it |
|---|---|---|---|---|
| `input` | a group of `task.json` (`from`) | `vector`, or `set` for a masked-set group | `from` | One per observation group the network reads. |
| `dense` | `vector[n]` | `vector[width]` | `width`, `activation` | One learned layer; a projection to a given width. |
| `mlp` | `vector[n]` | `vector[width]` | `layers`, `width`, `activation` | The usual trunk: 2 layers of 32 to 128 units. |
| `concat` | `in1 … inK: vector` | `vector[sum]` | none | Join several groups or branches before a trunk. |
| `select` | `vector[n]` | `vector[k]` | `indices` | Pick some features of a group, in the order given. |
| `add` | `in1 … inK: vector[n]`, K ≥ 2 | `vector[n]` | none | A residual connection around a few layers. |
| `layer_norm` | `vector[n]`, n ≥ 2 | `vector[n]` | `epsilon` (default 1e-5) | Deep networks (3+ layers) or after an `add`, when training is unstable. |
| `embedding` | `vector[k]` of category numbers | `vector[k × width]` | `categories`, `width` | A feature is a category number (a type, a mode), not a quantity. |
| `entity_encoder` | `set[c, n]` | `set[c, width]` | `width`, `activation`, `encode_absent` | First block after a set input: the same layer for each entity. |
| `masked_pool` | `set[c, n]` | `vector[n]` | `mode`: `mean` or `max`; `mask_fill` (`max` only) | Summarize a set into a vector, whatever the number of entities. |
| `masked_attention` | `query: vector[d]`, `set: set[c, d]` (+ `keys: set[c, d]`) | `vector[d]` | `keys` (bool), `mask_fill` | Let the agent pick which entities matter given its own state. |
| `set_attention` | `set[c, d]` | `set[c, d]` | `residual` (bool) | Entities must be judged relative to each other (nearest threat, who covers what). |
| `concat_sets` | `in1 … inK: set[c_i, n]` | `set[sum of c, n]` | none | Treat two sets of the same feature width as one. |
| `conv1d` | `vector[channels × length]` | `vector[filters × out length]` | `filters`, `kernel`; `channels`, `stride`, `padding`, `activation` | The same local pattern anywhere along a line: lidar ranges, a profile. |
| `conv2d` | `vector[channels × height × width]` | `vector[filters × out height × out width]` | `height`, `width`, `filters`, `kernel`; `channels`, `stride`, `padding`, `activation` | A grid: lidar by elevation and azimuth, a local map. |
| `pool2d` | `vector[channels × height × width]` | `vector[channels × out height × out width]` | `mode` (`max`, `mean`), `height`, `width`, `kernel`; `channels`, `stride` | Shrink the grids of a `conv2d`: keep *whether* a pattern is there, forget *where*. |
| `gru` | `vector[n]` | `vector[width]` | `width` | The observation does not tell everything (something seen earlier must be remembered). |
| `lstm` | `vector[n]` | `vector[width]` | `width` | Same as `gru` when something must be kept much longer, or a `gru` does not learn it. |
| `gaussian_head` | `vector[n]` | means `[n]` | `log_std`: `parameter` (default) or `state` with `log_std_min`, `log_std_max` | Continuous actions (`"head": "gaussian"` in `task.json`). |
| `bernoulli_head` | `vector[n]` | logits `[n]` | none | On/off actions (`"head": "bernoulli"`). |
| `categorical_head` | `vector[n]` | logits `[sum of K]` | none | One choice among K (`"head": "categorical"`, `"categories": K`). |
| `value` | `vector[n]` | one value | none | The critic's output: a linear layer to a single number. |
| `component:<name>@<version>` | ports of its manifest | ports of its manifest | its manifest | Your own computation in a DLL; see [below](#component-dlls). |

Details:

- `masked_attention`: score `q·k/√d` (`k` is `keys` when wired, else the entity), softmax
  over present entities, output = weighted mean of `set`, zero for an empty set.
- `masked_pool`: zero for an empty set. On ties at the max the gradient is shared.
- `encode_absent` (default false) also encodes absent entities instead of writing zero
  rows. `mask_fill` (a finite number) adds that value to the score of an absent entity
  (`masked_attention`) or counts an absent entity as that value (`masked_pool` max). Both
  reproduce networks that masked by a fill value (such as −1e9); they are part of the
  network's identity.
- `gaussian_head` with `"log_std": "parameter"`: one learned log standard deviation per
  action, independent of the state, starting at `ppo.initial_log_std`. With `"state"`: a
  dense layer from the same input, bounded by `log_std_min` and `log_std_max` (both
  required); no gradient outside the bounds.
- `categorical_head`: one logit per category of each categorical action of `task.json`,
  one action after the other.
- `keys`, `log_std: state` and `share` enter the network's identity only when used:
  networks that do not use them keep their identity and their checkpoints.

## Activations

Blocks with an `activation` setting (`dense`, `mlp`, `entity_encoder`, `conv1d`, `conv2d`)
accept seven values. `tanh` is the default.

| `activation` | Formula | When to use it |
|---|---|---|
| `tanh` | `tanh(x)` | Bounded and smooth: the usual choice for control. |
| `relu` | `max(0, x)` | Cheap. A unit that is always negative stops learning. |
| `identity` | `x` | A linear layer. |
| `elu` | `x` if `x > 0`, else `exp(x) − 1` | A smooth relu that tends to −1 (alpha = 1). |
| `leaky_relu` | `x` if `x > 0`, else `0.01 x` | A relu whose units never die (PyTorch's slope). |
| `gelu` | `x Φ(x)` | The smooth relu of attention networks. |
| `sigmoid` | `1 / (1 + exp(−x))` | Between 0 and 1: a gate, a share. It saturates: do not stack it. |

- `gelu` is the **exact** form `0.5 x (1 + erf(x / √2))`, as `torch.nn.GELU()` by default,
  not the `tanh` approximation.
- Only single-precision `<cmath>` functions are used (`expm1`, `erf`, `exp`, `tanh`). The
  result is deterministic on one machine; between two math libraries the last bit may
  differ.
- With `"initialization": "orthogonal"` the gains are: `tanh` 5/3, `relu` √2, `identity`
  and `sigmoid` 1, `leaky_relu` `√(2 / (1 + 0.01²))`, `elu` and `gelu` √2.
- The activation is part of the network's identity. The four newer ones were added after
  the first three, whose numbers did not change: older networks keep their identity.

## Sets: `entity_encoder`, `masked_attention`, `masked_pool`, `set_attention`

A set group of `task.json` (`"set": { "capacity": 3, "fields": [...], "mask": "present" }`)
holds up to `capacity` entities. The usual chain, taken from the `team` template:

```json
"targets":        { "type": "input", "from": "observation.targets" },
"targets_embed":  { "type": "entity_encoder", "width": 16, "activation": "tanh" },
"targets_query":  { "type": "dense", "width": 16, "activation": "tanh" },
"targets_attend": { "type": "masked_attention" },
"targets_max":    { "type": "masked_pool", "mode": "max" }
```

```json
["targets", "targets_embed"], ["own", "targets_query"],
["targets_query", "targets_attend.query"], ["targets_embed", "targets_attend.set"],
["targets_embed", "targets_max"]
```

The same weights serve one, two or three present entities, in any order.

`set_attention` goes one step further. An `entity_encoder` judges each entity alone; a
`set_attention` lets every present entity **look at all present entities** (itself
included). Its output is a set of the same shape with the same mask; summarize it with a
`masked_attention` or a `masked_pool`.

```json
"embed":  { "type": "entity_encoder", "width": 8 },
"among":  { "type": "set_attention", "residual": true },
"pooled": { "type": "masked_pool", "mode": "max" }
```

One head, three learned `[d × d]` matrices without bias (query, key, value):

```
q_i = Wq x_i        k_j = Wk x_j        v_j = Wv x_j
p_ij = softmax_j(q_i · k_j / √d)        over present entities j
y_i = Σ_j p_ij v_j                      (+ x_i with "residual": true)
```

- **Mask.** An absent entity takes no part: nobody reads it, its output is zero, it
  receives no gradient. An empty set gives zeros.
- **`residual`** is false when the key is absent from the file; the Studio's palette writes
  it as true, which is the recommended setting (the block then learns a correction).
- **Equivariance.** Entities in another order give the same outputs in that order.
- **Cost** grows with the square of the number of present entities. If each entity can be
  judged alone, an `entity_encoder` is enough and cheaper.
- Not available: `share`, `mask_fill`, several heads, an output projection. To change the
  width, put an `entity_encoder` before or after.

## Convolution and pooling

There is no separate signal type for lines or grids: the block reads a `vector` and its
settings say how to cut it.

### `conv1d`

- **Input**: `channels` lines of equal length, **one after the other**. The input width
  must be a multiple of `channels`.
- **Output**: the `filters` output lines, one after the other. A second `conv1d` behind it
  takes `channels` = the first one's `filters`.
- **`kernel`**: positions a filter reads at once. **`stride`**: step between two outputs
  (default 1).
- **`padding`**: `none` (default; the output loses `kernel − 1` positions), `zero`, or
  `circular` (the other end of the line, for a ring such as a 360° lidar). With `zero` and
  `circular`, a stride of 1 keeps the length.
- Output length: `(length + padding − kernel) / stride + 1` (integer division).
- `filters` and `kernel` are required. The Studio's palette proposes `zero` and writes
  every setting to the file.

```json
"lidar":  { "type": "input", "from": "observation.lidar" },
"scan":   { "type": "conv1d", "filters": 8, "kernel": 5, "padding": "circular", "activation": "tanh" },
"deeper": { "type": "conv1d", "channels": 8, "filters": 8, "kernel": 3, "stride": 2, "padding": "circular" },
"trunk":  { "type": "mlp", "layers": 2, "width": 64 }
```

With 61 ranges: `scan` gives `vector[488]` (8 filters × 61 positions), `deeper`
`vector[248]` (8 × 31). The Studio shows this under the node ("8 filters x 61 positions").

### `conv2d`

- **Input**: `channels` grids of `height` rows of `width` values, one after the other,
  each **row after row**. `channels × height × width` must equal the input width.
- **`kernel`**: side of the square kernel. **`stride`**: step on both axes.
- **`padding`**: `none`, `zero` (four sides) or `circular_width` (columns form a ring,
  zeros above and below).
- `height`, `width`, `filters` and `kernel` are required.

```json
"scan":  { "type": "conv2d", "height": 4, "width": 36, "filters": 8, "kernel": 3, "padding": "circular_width" }
```

With 4 layers of 36 rays (144 values): `scan` gives `vector[1152]`, shown as "8 filters x 4
rows x 36 columns".

### `pool2d`

Each output is the maximum (`max`) or the mean (`mean`) of a `kernel × kernel` window,
channel by channel.

```json
"scan":   { "type": "conv2d", "height": 4, "width": 36, "filters": 8, "kernel": 3, "padding": "circular_width" },
"pooled": { "type": "pool2d", "mode": "max", "channels": 8, "height": 4, "width": 36, "kernel": 2 }
```

- **Input**: the layout a `conv2d` writes. Behind a `conv2d`, `channels` is its `filters`.
- **Output**: the same channels, each of `(size − kernel) / stride + 1` rows and columns.
  Above: `vector[8 × 2 × 18]`.
- **`stride`** defaults to `kernel` (windows side by side). There is no padding: what
  remains after the last whole window is not read.
- **Gradient.** `max`: to the first maximum met row after row (as `torch.nn.MaxPool2d`).
  `mean`: shared between the `kernel²` values.
- `mode`, `height`, `width` and `kernel` are required. No learned parameter.

## `layer_norm` and `add`

```
y = gain * (x - mean(x)) / sqrt(variance(x) + epsilon) + bias
```

- Mean and variance are those of the `n` values **of the row** (variance divided by `n`,
  as `torch.nn.LayerNorm`). A row depends on no other row, so the block computes the same
  thing during collection, update and play. The engine has no batch normalization.
- Gain 1 and bias 0 at the start. The block draws nothing from the random generator: the
  blocks after it receive the same initial weights with or without it.
- `epsilon` must be strictly positive. The input needs at least 2 values.

`add` sums vectors of the same width, value by value. Use it for a **residual
connection**: the signal on `in1`, and on `in2` the output of a few layers that read the
same signal.

```json
"lifted":     { "type": "dense", "width": 64 },
"branch":     { "type": "mlp", "layers": 2, "width": 64 },
"joined":     { "type": "add" },
"normalized": { "type": "layer_norm" }
```

```json
["lifted", "branch"], ["lifted", "joined.in1"], ["branch", "joined.in2"], ["joined", "normalized"]
```

To join different widths, use `concat`. There is no `scale` block: the gain of a
`layer_norm` or a `dense` layer does that.

## `embedding`

A dense layer would read category 2 as twice category 1. An `embedding` learns one vector
per category.

```json
"role": { "type": "input", "from": "observation.role" },
"kind": { "type": "embedding", "categories": 3, "width": 4 }
```

- **Input**: `vector[k]`, each value a whole number from `0` to `categories − 1`.
  **Output**: `vector[k × width]`.
- One table of `categories` vectors **per feature**; two features share nothing. Initial
  values uniform in [−1, 1).
- `categories` and `width` are required. At most 2²⁴ categories.
- Only the vectors that were read receive a gradient; the input receives none.
- The input must come from a group of `task.json`, directly or through `select` and
  `concat`, and that group must not be normalized (`"normalize"`).

**An out-of-range value is an error, not a clamp.** The pass stops with a message that
names the node, the feature and the value:

```
PPOKit embedding 'kind': feature 1 of its input holds 3.000000, expected the number of a category:
a whole number from 0 to 2 (categories: 3). Check what the environment writes there, and that the
group is not normalized
```

This is deliberate: such a value means the environment and the network disagree, and a
silent clamp would train the policy on the wrong category.

## Memory: `gru`, `lstm`

A `gru` remembers earlier steps of the episode: its output depends on its input and its
state, and that output is the state of the next step. With complete observations a `dense`
is cheaper and learns faster. The `memory` template is a task that cannot be solved
without it.

```json
"seen":   { "type": "dense", "width": 16, "activation": "tanh" },
"memory": { "type": "gru", "width": 16 },
"door":   { "type": "categorical_head" }
```

GRU, PyTorch convention:

```
r  = sigmoid(Wxr x + bxr + Whr h + bhr)        reset gate
z  = sigmoid(Wxz x + bxz + Whz h + bhz)        update gate
n  = tanh(Wxn x + bxn + r * (Whn h + bhn))     candidate
h' = (1 - z) * n + z * h                       next state = output
```

LSTM, PyTorch convention, gates in the order `i`, `f`, `g`, `o`:

```
i  = sigmoid(Wxi x + bxi + Whi h + bhi)        input gate
f  = sigmoid(Wxf x + bxf + Whf h + bhf)        forget gate
g  = tanh(Wxg x + bxg + Whg h + bhg)           candidate
o  = sigmoid(Wxo x + bxo + Who h + bho)        output gate
c' = f * c + i * g                             next cell
h' = o * tanh(c')                              output
```

Weights and biases are drawn uniformly in ±1/√width. No activation to choose, no `share`.
A `gru` has a quarter fewer weights than an `lstm` of the same width: try it first.

**The state is not a parameter.** It belongs to whoever runs the network, one per stream
(one per environment; in a team, one per agent):

- it restarts from zero at the beginning of each episode, in training and in play;
- it is not saved: a checkpoint keeps the block's weights, and a resumed training opens
  new episodes;
- the state of a `gru` is its output (`width` values); the state of an `lstm` is the
  output then the cell (`2 × width` values). The Studio shows "memory of 64 values (output
  and cell of 32), cleared at each episode".

**Training by sequences** (`ppo.sequence_length`, default 16). The learner records the
state each collected step started from. At update time it cuts the steps of each
environment into sequences of `sequence_length` consecutive steps, shuffles the sequences
and builds each minibatch from whole sequences. A sequence starts from its recorded state,
taken as a constant; the gradient flows back in time inside the sequence (truncated
backpropagation through time).

**Exception to the batch rule.** Rows of one sequence depend on each other: "a batch = its
rows one by one" holds between sequences, not between steps of a sequence. A network
without memory takes none of these paths.

**In a team (MAPPO).** Memory lives in the shared actor: one state per agent of each
environment, cleared when the team's episode starts. The centralized critic has no memory
of its own: a `gru` or `lstm` there is refused when `network.json` is read. It can read
the actor's memory block through `team_critic.features`. For a team, `sequence_length`
ranges from 1 to `minibatch`.

Limit: a memory block reads a `vector`.

## A critic that shares actor layers

A `dense`, `mlp` or `entity_encoder` node of the critic may carry
`"share": "<actor node>"`: it then uses that node's parameters (same type, sizes,
activation and input shapes, or the error says what differs). Training becomes joint:

- one Adam over the actor's parameters and the critic's unshared ones;
- loss = actor + `value_coefficient` × MSE − `entropy_coefficient` × entropy;
- `critic_learning_rate` must equal `actor_learning_rate`;
- `max_gradient_norm` bounds the global gradient norm of that single optimizer;
- the KL guard skips the whole step;
- the checkpoint writes one `adam` section instead of `actor_adam` and `critic_adam`.

In the Studio: the "Share" selector on critic layers.

## The team critic (MAPPO)

A task with `"agents": {"max": N}`, N > 1, is a team. One actor graph is applied to each
agent's observation. The `team_critic` section says how the centralized critic's input is
built from one vector block of the actor, computed for every member of the team:

```json
"team_critic": {
  "features": "summary",
  "own": "critic.own",
  "mean": "critic.team_mean",
  "max": "critic.team_max",
  "living_fraction": "critic.living_fraction",
  "team_fraction": "critic.team_fraction"
}
```

| Part | Content |
|---|---|
| `own` | the agent's own row of `features` (zero once the agent is gone) |
| `mean`, `max` | mean and maximum of `features` over living members |
| `living_fraction` | living members divided by N |
| `team_fraction` | members of the episode divided by N |

Each part fills a group of `"critic"` in `task.json`. The width of `own`, `mean` and `max`
is the width of the `features` block. The members of an episode are the agents present at
its first step; a row that was never present is ignored (no action, no update).

See [MAPPO step by step](../tutorials/mappo-step-by-step.md) for a worked example.

## Component DLLs

A component is a block computed by your own library. PPOKit only knows its ports and what
it can do. Write it in C++ with one header and no dependency:

```cpp
#include "ppokit/component/sdk.hpp"
class Scale final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("scale", 1);
        manifest.Input("x", {"N"}).Output("y", {"N"});   // "N": fixed by the wiring
        manifest.Trainable();                           // PPOKit's optimizer updates its parameters
        manifest.Number("initial", 1.0, -10.0, 10.0);   // a setting, with default and range
        return manifest;
    }
    Scale(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& shapes, std::uint64_t seed);
    void Forward(ppokit::sdk::Call const& call) override;
    void Backward(ppokit::sdk::GradientCall const& call) override;   // because Trainable()
    float* Parameters(std::size_t& count) override;
};
PPOKIT_COMPONENTS(Scale)                                // exports the C table
```

```cmake
add_library(scale MODULE scale.cpp)
target_link_libraries(scale PRIVATE PPOKit::ComponentSdk)
```

```json
"components": ["scale"],
"actor": { "nodes": { "scaled": { "type": "component:scale@1", "config": { "initial": 2 } } } }
```

Rules checked when the file is read:

- a component without gradient must come before any trainable block;
- an unknown port, setting or version lists what exists;
- an exception thrown by the DLL is reported with its text ("forward failed: sensor
  offline").

Limits today: one float output per component in a graph, and no stateful component. A
component is called once per row (`batch = 1`), with one cache per row; all `forward` calls
of a batch precede its `backward` calls, so what `backward` needs must be in the cache.

In the Studio, components are the "Custom" family of the Blocks panel; "Add a DLL..."
copies a library into the project's `components/` folder.

## What is checked when the file is loaded

Every error names the node and the port:

- unknown node type, missing or out-of-range setting;
- unknown port, input port not wired or wired twice;
- a `vector` wired to a port that expects a `set`, or the reverse;
- sizes that do not fit (attention query and entities of different width, a head of the
  wrong size for the actions of `task.json`, a `conv2d` whose input is not `channels ×
  height × width`, an `add` with different widths, ...);
- a cycle;
- a node whose output nobody uses.

The same validation runs live in the Studio after each edit: the faulty node, port or wire
turns red with the message.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
