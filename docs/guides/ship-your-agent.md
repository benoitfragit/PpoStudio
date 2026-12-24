# Ship your agent: `ppokit-run export`

Once a policy is good enough, put it in your game without PPOStudio: `export` writes the
trained actor as **one C99 header**, in the style of the stb libraries. It needs
`<math.h>` and `<string.h>` only, allocates nothing, and plays the deterministic action
(the most likely one), as `ppokit-run play` does.

```sh
ppokit-run export --project . --output pong_policy.h
```

```
Exported ./checkpoints/policy.ppokit (task 'mypong', 5 observations, 1 actions) to pong_policy.h.
Use it: #define POLICY_IMPLEMENTATION in one source file, include the header, then policy_reset(&state) and policy_act(&state, observation, action).
```

| Option | Meaning |
|---|---|
| `--output FILE.h` | the header to write (required) |
| `--model BEST\|LATEST` | which policy; default: the BEST if the project has one, else the latest |
| `--policy FILE` | another policy file, for instance a snapshot of `checkpoints/history/` |
| `--name PREFIX` | prefix of the generated names (default `policy`): `--name pong` gives `pong_act`, `PONG_IMPLEMENTATION` |

## What the header says

Its first comment lists every input and output, in order, with their names from
`task.json`:

```c
 * Observation: 5 values.
 *   [0] ball.ball_x
 *   [1] ball.ball_y
 *   [2] ball.ball_vx
 *   [3] ball.ball_vy
 *   [4] paddle.paddle_x
 *
 * Action: 1 values.
 *   [0] move.move  (a category number: 0 to 2)
```

It defines `POLICY_OBSERVATION_SIZE`, `POLICY_ACTION_SIZE`, `POLICY_MEMORY_SIZE` (the state
of `gru` and `lstm` blocks, 0 without), `POLICY_POLICY_UPDATE` and `POLICY_POLICY_SHA256`
(which policy it is), the type `policy_state` and two functions:

```c
void policy_reset(policy_state* state);                                  /* start of every episode */
void policy_act(policy_state* state, const float* observation, float* action);  /* once per step */
```

## In a game loop

Feed the observation exactly as `task.hpp` computes it during training. For the Pong
template, positions are in [-1, 1] and velocities in units of the default ball speed.

```c
#define POLICY_IMPLEMENTATION
#include "pong_policy.h"
#include <stdio.h>

int main(void)
{
    /* ball x, y in [-1, 1]; ball vx, vy in units of the default speed; paddle x in [-1, 1] */
    float observation[POLICY_OBSERVATION_SIZE] = {-0.6f, 0.5f, -0.5f, -0.9f, 0.0f};
    float action[POLICY_ACTION_SIZE];
    policy_state state;
    policy_reset(&state);                          /* at the start of every episode */
    for (int step = 0; step < 4; ++step) {
        policy_act(&state, observation, action);   /* once per step */
        int move = (int)action[0];                 /* 0 left, 1 stay, 2 right */
        printf("step %d: paddle %.2f, move %d\n", step, observation[4], move);
        observation[4] += (move == 0 ? -0.08f : move == 2 ? 0.08f : 0.0f);
    }
    return 0;
}
```

```sh
cc -std=c99 -O2 game.c -o game -lm && ./game
```

```
step 0: paddle 0.00, move 0
step 1: paddle -0.08, move 0
step 2: paddle -0.16, move 0
step 3: paddle -0.24, move 0
```

The ball is to the left and falling: the paddle goes left. With MSVC: `cl /O2 game.c`
(no `-lm`). Keep one `policy_state` per agent; a team exports the actor one agent runs.

A complete game driven by the exported agent, about 110 lines of C:
[pong_game.c](../../examples/pong/c/pong_game.c), explained in
[Your first agent, step 7](first-agent.md#7-put-the-agent-in-your-game-in-plain-c).

## Exactness

The generated code repeats the float operations of the training library
(`ppokit/graph/blocks.hpp`, `blocks_extra.hpp`) in the same order: the bias first then the
terms in input order for a dense layer; channel, kernel row, kernel column for a
convolution; for an attention, the scores, the largest subtracted before `expf`, the sum,
then the divisions, over the present entities only (or over every entity, an absent one
with its `mask_fill` added to its score); the residual added last. Observation
normalization, when the model uses it, is baked in as constants, and the presence of an
entity is read from its mask feature (`> 0.5`) as at run time.

Its actions equal those of the network library **bit for bit** when:

- it is compiled for the same processor family with the same C library (the `expf`,
  `tanhf`, `expm1f` and `erff` of libm: another implementation may change the last bits);
- without `-ffast-math` (nor `-Ofast`, `/fp:fast`);
- without fusing a multiply and an add into an FMA. The header switches the fusion off
  with pragmas for GCC, Clang and MSVC; with another compiler, or to be explicit, pass
  `-ffp-contract=off` (`/fp:precise` with MSVC):

  ```sh
  cc -std=c99 -O2 -ffp-contract=off -c game.c
  ```

`tests/policy_export_tests.cpp` proves it, compiling each header with
`cc -std=c99 -pedantic -Wall -Wextra -Werror` and comparing the actions with the library on
hundreds of seeded observations, for: a Gaussian, a categorical and a recurrent policy;
every vector block; conv1d, conv2d and pool2d with every padding; every set block; and the
actor of the BluePatrol attention network (nine agents, sets of red and blue tracks).

## Limits

- Exported blocks: `input` (a vector group or a set), `dense`, `mlp`, `concat`, `select`,
  `layer_norm`, `add`, `embedding`, `gru`, `lstm`, `conv1d`, `conv2d`, `pool2d`,
  `concat_sets`, `entity_encoder` (with `encode_absent`), `masked_attention` (with
  `keys` and `mask_fill`), `masked_pool` (with `mask_fill`), `set_attention` (with
  `residual`), and the Gaussian, Bernoulli and categorical heads (action masks and active
  rules included), with all seven activations. The buffers of every block are fixed-size
  locals of `policy_act`: nothing is allocated.
- Not exported: component libraries (`"type": "component:..."`), whose arithmetic is their
  own. Such a project is refused with the list of those blocks, for example:

  ```
  ppokit-run: export: the actor uses 1 block the C export does not support: 'probe' (component DLL). The C export writes: input (a vector group or a set), dense, mlp, concat, select, layer_norm, add, embedding, gru, lstm, conv1d, conv2d, pool2d, concat_sets, entity_encoder, masked_attention, masked_pool, set_attention, gaussian_head, bernoulli_head, categorical_head.
  ```

- The critic is never exported: the game only needs the actor.
- The header cannot report errors. Where the runtime refuses an input, the header goes on:
  a non-finite observation is computed as it is, an `embedding` category out of range is
  clamped, a categorical action whose mask allows nothing is 0.
- The action is always the deterministic one; there is no sampling.
- The header holds the weights of one update. Export again after a new training.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
