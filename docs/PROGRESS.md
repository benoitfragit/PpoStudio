# PPOStudio: current state

Version 2.11.1. This file says, in a few lines, what works today and what is known not to.
The user documentation is on [the website](https://benoitfragit.github.io/ppostudio-production/manual.html).

## What is in place

- **One trainer for every project.** `ppokit-run` trains, evaluates, plays and inspects any
  project from the command line; the Studio (`ppokit-studio`) drives the same program.
  A project is a folder of JSON files (`project.json`, `task.json`, `network.json`,
  `training.json`, evaluation suites) and an environment: a library built from C++, or a Python file.
- **Python games.** A Gymnasium environment, or a PettingZoo parallel one for a team, trains and plays without
  C++ and without a build; see [Flappy Bird, in Python](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/python-games)
  and [a racing car](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/car-racing). Their games come from `pip`,
  in the folder of the project: PPOStudio does not need them.
- **Programs with their own loop.** `ppokit::host::Agent` learns inside a C++ program, for one agent and one world,
  without curriculum nor evaluation; see [Bring your own loop](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/your-own-loop).
- **Algorithms.** PPO for a single agent (Gaussian, Bernoulli and categorical heads, GAE,
  clipped surrogate, KL guard, value normalization) and MAPPO for teams (shared actor,
  centralized critic built from the `team_critic` section, masked sets of agents). DQN for a single agent with one
  list of choices and SAC for a single agent with continuous actions: both replay their past steps. Imitation copies a teacher from recorded episodes, without a reward: a
  controller of the environment, a trained agent or CSV files; SAC or PPO can then go on from the copy to do better. Each algorithm is a brick with a common interface; see
  [Algorithms](reference/algorithms.md).
- **Images.** Convolutions use CPU vector instructions. PPO, MAPPO, DQN and imitation split large
  image minibatches into smaller passes, keeping the optimizer step unchanged. A recurrent pass
  still holds at least one sequence. Rollouts and replay buffers store the observations separately.
  `examples/conveyor` sorts parts from a video. [Plates](../examples/plates/README.md) reads seven characters
  from a 320 × 104 image with PPO. The optional `plates_train` target compares imitation and the same
  actor after PPO on 4,096 generated plates. After a local OpenALPR BR import, `plates_train_photos`
  can train a new reader by imitation on the 74 training photos. Ordinary PPO remains available.
- **Process control.** `examples/tanks` holds the levels of four tanks with two pumps, beside a tuned PID controller.
- **Networks as graphs.** Dense, entity encoder, masked attention, set attention, pooling,
  conv1d, conv2d, pool2d, embedding, [dynamic range](reference/dynamic-range.md), GRU, LSTM and native components, described in
  `network.json` and edited in the Studio. See [Network blocks](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/blocks).
- **Templates.** `ppokit-new --template reach|pong|team|memory` writes a project that
  already trains; see [Templates](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/templates).
- **A project of your own.** "New project" in the Studio asks for the observations, the rewards and the actions, then writes a
  C++ project with an empty game around them; `ppokit-new NAME --task FILE` does it from your own `task.json`.
- **Two models per project.** LATEST is what training resumes and overwrites; BEST is
  replaced only by a policy that passes the evaluation gates and ranks higher.
- **Evaluation with gates.** Suites of seeds and gates; exit code 3 when a gate fails.
  Curricula promote by episodes, by evaluation or by update budget, and rehearse earlier
  stages by blocks counted per stage or over the whole run (`rehearsal_clock`).
- **Inspection.** Replays and X-ray files for the viewer, `timeline`, `rewards` (reward
  channel diagnosis), `report` (one HTML page), `bench`. Single-agent graph PPO can
  record block measurements with `--probe-every`. Use [xray-shift](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cli#xray-shift)
  to compare categorical decisions before and after a bounded input change.
- **Diagnosis.** The [learning assistant](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cli#learning-assistant) lists supported
  hypotheses with a follow-up test, in the report and in Studio, or says that it found no known problem pattern.
  [`compare`](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cli#compare) overlays two runs and checks paired evaluations.
- **Tuning.** [`sweep`](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cli#sweep) compares training settings and reward
  weights across seeds, can rank runs by a task metric and says whether a difference with a
  `reference` is more than luck. `tune` performs a short
  search around the current settings.
- **Tools in the Studio.** Watch an AI learn Pong in one click, change the weight of a reward for the
  next training, see what each reward is worth over an episode, try one change on several seeds and confirm it on new ones, open the report, try another
  input in a replay. See [Studio](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/studio) and [My agent does not learn](https://benoitfragit.github.io/ppostudio-production/manual.html?page=guides/why-not-learning).
- **ONNX.** [Export a trained actor or import a compatible model](reference/onnx.md) in Evaluation or with `ppokit-run export-onnx` and `import-onnx`.
- **Shipping.** `export` writes the trained actor as one self-contained C99 header, written to follow MISRA C, with
  a test for the target board and a report of its memory and operations; see
  [Ship your agent](https://benoitfragit.github.io/ppostudio-production/manual.html?page=guides/ship-your-agent).
- **Formats.** Checkpoints `ppokit.artifact/1`, BEST manifests `ppokit.best/2`, generations
  `ppokit.generation/2`. Older formats are not read.

- **Several computers.** Another computer that runs `ppokit-worker` can play a part of a training, of an evaluation, of a sweep or of a
  search; `ppokit-run computers check` tries two together. See [Several computers](reference/computers.md).

- **A public SDK.** Only the [public headers](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cpp-api#public-headers) are installed; the engine is compiled in the programs and `ppokit_graph_network`.

- **Measured in public.** The website plays seven public games with each version, beside the scores published by CleanRL, SB3 Zoo and
  EPyMARL; the CI plays two of them. See [Benchmarks and standards](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/benchmarks).

## Known limits

- [Troubleshooting](https://benoitfragit.github.io/ppostudio-production/manual.html?page=guides/troubleshooting) covers missing libraries, command
  errors and mismatches between an X-ray and the selected policy.
- `export` supports set inputs and convolutions. It refuses actor blocks that require
  a component library. See the [supported blocks](https://benoitfragit.github.io/ppostudio-production/manual.html?page=guides/ship-your-agent#limits).
- Reward weights are compiled into the environment library (not those of a Python game, read in `task.json`). A run started in the Studio takes those of
  `task.json`; on the command line, rebuild after a change or use `--reward-weights`. `sweep` and `tune`
  keep the compiled ones.
- The work on several computers is tested on one machine, with simulated networks on Linux. A first try on two real computers worked;
  the time gained there was not measured.
- A Python game has no replay, no Decision X-ray and no Time machine: it draws itself, in its own window, with `play`.
- Time budgets (`--max-seconds`, `max_seconds`) limit one invocation; they take no part in
  a curriculum's promotion decision and do not measure convergence. A model is qualified
  by an independent multi-seed evaluation.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
