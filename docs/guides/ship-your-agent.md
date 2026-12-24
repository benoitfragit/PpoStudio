# Ship your agent: `ppokit-run export`

[Documentation](../README.md) › Guides

Once a policy is good enough, put it in your game without PPOStudio: `export` writes the
trained actor as **one C99 header**, in the style of the stb libraries. It needs only the
standard headers of C, allocates nothing, and plays the deterministic action
(the most likely one), as `ppokit-run play` does. It is written for small processors too:
see [On an embedded board](#on-an-embedded-board).

```sh
ppokit-run export --project . --output pong_policy.h
```

```
Exported ./checkpoints/policy.ppokit (task 'mypong', 5 observations, 1 actions) to pong_policy.h.
Use it: #define POLICY_IMPLEMENTATION in one source file, include the header, then policy_reset(&state) and policy_act(&state, observation, action).
Memory: 5392 bytes of constants, 4 per agent, 292 of arrays on the stack. Details: pong_policy_report.md.
Check it on the machine that will run it: pong_policy_test.c.
```

Three files are written. Your game needs the first one only:

| File | What it is |
|---|---|
| `pong_policy.h` | the agent |
| `pong_policy_test.c` | a small program that checks the agent on the machine that will run it |
| `pong_policy_report.md` | the memory and the operations of one decision, and what was checked |

| Option | Meaning |
|---|---|
| `--output FILE.h` | the header to write (required) |
| `--model BEST\|LATEST` | which policy; default: the BEST if the project has one, else the latest |
| `--policy FILE` | another policy file, for instance a snapshot of `checkpoints/history/` |
| `--name PREFIX` | prefix of the generated names (default `policy`): `--name pong` gives `pong_act`, `PONG_IMPLEMENTATION`; keep it short, some embedded compilers read 31 letters of a name |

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
(which policy it is), the type `policy_state`, the answers `POLICY_OK`, `POLICY_BAD_INPUT` and
`POLICY_BAD_OUTPUT`, and two functions:

```c
void policy_reset(policy_state* state);                                  /* start of every episode */
int policy_act(policy_state* state, const float* observation, float* action);   /* once per step */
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
[Your first agent, step 7](../tutorials/first-agent.md#7-put-the-agent-in-your-game-in-plain-c).

## When the agent refuses

`policy_act` returns `POLICY_OK` (0), or refuses the observations that the training refuses:

| Answer | Why |
|---|---|
| `POLICY_BAD_INPUT` | a value is infinite or not a number, a category does not exist, or a mask allows nothing |
| `POLICY_BAD_OUTPUT` | the values are so large that the network overflowed |

The action is then neutral (0, or the nearest bound) and the memory of the agent unchanged. Neutral is
not always safe: in Pong, 0 means "left". A game may ignore the answer; a machine should not:

```c
if (policy_act(&state, observation, action) != POLICY_OK) {
    stop_the_motors();   /* your own safe reaction */
}
```

A continuous action with `"map": "clip"` in `task.json` comes out within its `bounds`, as the environment
applies it. If your program already clips it, nothing changes.

## On an embedded board

Nothing to turn on: every export is written this way.

1. **Read the report.** It gives the bytes of constants (they can stay in flash), of state and of the arrays on
   the stack, and the operations of one decision, block by block: you see whether the agent fits, and which block
   costs the most. The compiler adds its own part to the stack: measure it before you size a task.
2. **Run the test on the board.** It replays 16 decisions of the training library and checks that wrong
   observations are refused. If the export warns that it replays none, its OK says nothing of the decisions. With a console, compile it alone:

   ```sh
   cc -std=c99 pong_policy_test.c -o pong_policy_test -lm && ./pong_policy_test
   ```

   ```
   OK: 16 decisions and 2 refusals, 0 failed, largest difference 0
   ```

   Without a console, add the test to the firmware, whose `game.c` defines `POLICY_IMPLEMENTATION`:

   ```sh
   cc -std=c99 -O2 -c game.c
   cc -std=c99 -O2 -DPOLICY_TEST_NO_MAIN -c pong_policy_test.c
   ```

   then call it once at the start. 0 means that every check passed:

   ```c
   float difference;
   int failures = policy_self_test(&difference);   /* declared in pong_policy.h */
   ```
3. **Write your own safety rule** around the agent, by hand, and decide what to do when it refuses.

The code follows MISRA C:2012, the coding rules of embedded C. The tests of PPOStudio check exports that use
every block with cppcheck and its MISRA addon, and accept only these deviations:

| Rule | Why |
|---|---|
| 2.5 | the header offers constants that your program may not use |
| 8.9 | the weights are declared together at the top of the file |
| 21.6 | the console part of the test prints; `POLICY_TEST_NO_MAIN` leaves it out |

cppcheck does not cover every rule: a project that needs compliance runs its own tool on the file.

**The code is not certified.** A certification (DO-178C, ISO 26262...) covers a whole product, and no tool
can prove that a network decides well on every observation.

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
- without `-ffast-math` (nor `-Ofast`, `/fp:fast`), which can also remove the checks of the inputs;
- without fusing a multiply and an add into an FMA. The header switches the fusion off
  with pragmas for GCC, Clang and MSVC; with another compiler, or if your build asks for
  `-ffp-contract=fast`, which Clang prefers to the pragma, pass
  `-ffp-contract=off` (`/fp:precise` with MSVC):

  ```sh
  cc -std=c99 -O2 -ffp-contract=off -c game.c
  ```
- with `-fno-builtin` for GCC. Without it, GCC computes a function of a value it knows in advance, `tanhf(0.3f)` for
  instance, and rounds it better than the C library: the last bit of a very small network may change.

`Tools/tests/export/policy_export_tests.cpp` proves it, compiling each header with
`cc -std=c99 -pedantic -Wall -Wextra -Werror` and comparing the actions, clipped as above, with the library on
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
- The action is always the deterministic one; there is no sampling.
- The header holds the weights of one update. Export again after a new training.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
