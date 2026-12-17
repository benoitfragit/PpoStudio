# PPOStudio: current state

Version 0.4.0. This file says, in a few lines, what works today and what is known not to.
The user documentation starts at [docs/mainpage.md](docs/mainpage.md).

## What is in place

- **One trainer for every project.** `ppokit-run` trains, evaluates, plays and inspects any
  project from the command line; the Studio (`ppokit-studio`) drives the same program.
  A project is a folder of JSON files (`project.json`, `task.json`, `network.json`,
  `training.json`, evaluation suites) and an environment library built from C++.
- **Algorithms.** PPO for a single agent (Gaussian, Bernoulli and categorical heads, GAE,
  clipped surrogate, KL guard, value normalization) and MAPPO for teams (shared actor,
  centralized critic built from the `team_critic` section, masked sets of agents).
- **Networks as graphs.** Dense, entity encoder, masked attention, set attention, pooling,
  conv1d, conv2d, pool2d, embedding, GRU, LSTM and native components, described in
  `network.json` and edited in the Studio. See [docs/guides/blocks.md](docs/guides/blocks.md).
- **Templates.** `ppokit-new --template reach|pong|team|memory` writes a project that
  already trains; see [docs/guides/templates.md](docs/guides/templates.md).
- **Two models per project.** LATEST is what training resumes and overwrites; BEST is
  replaced only by a policy that passes the evaluation gates and ranks higher.
- **Evaluation with gates.** Suites of seeds and gates; exit code 3 when a gate fails.
  Curricula promote by episodes, by evaluation or by update budget, and rehearse earlier
  stages by blocks counted per stage or over the whole run (`rehearsal_clock`).
- **Inspection.** Replays and X-ray files for the viewer, `timeline`, `rewards` (reward
  channel diagnosis), `report` (one HTML page), `bench`.
- **Tuning.** `sweep` (variants of `training.json`) and `tune` (a short search around it).
- **Shipping.** `export` writes the trained actor as one self-contained C99 header; see
  [docs/guides/ship-your-agent.md](docs/guides/ship-your-agent.md).
- **Formats.** Checkpoints `ppokit.artifact/1`, BEST manifests `ppokit.best/2`, generations
  `ppokit.generation/2`. Older formats are not read.

## Known limits

- Behaviour that does not work yet is marked "a known bug" in
  [docs/guides/troubleshooting.md](docs/guides/troubleshooting.md) and the guides, with a
  workaround where there is one. Among them: `--xray` must come before
  `--project`; `sweep` cannot rank by a task metric and its `weights` variants have no
  effect; the `reach` template needs its environment library copied next to the project
  when it is built against an installed package.
- `export` refuses actors with set inputs, convolutions or component libraries (so the
  `team` template); see the limits in the shipping guide.
- Reward weights are compiled into the environment library: editing them in `task.json`
  without a rebuild changes nothing.
- Time budgets (`--max-seconds`, `max_seconds`) limit one invocation; they take no part in
  a curriculum's promotion decision and do not measure convergence. A model is qualified
  by an independent multi-seed evaluation.
