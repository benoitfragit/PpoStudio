# PPOStudio documentation

PPOStudio is a C++17 toolkit to learn and use PPO and MAPPO reinforcement learning:
the PPOKit libraries, the command line `ppokit-run`, the project generator `ppokit-new`,
the desktop application `ppokit-studio` and the replay viewer `ppokit-viewer`.
Start with the [README](../README.md): build, install, and see an agent learn in 10
minutes.

## Tutorials

- [Your first agent, in pictures](guides/first-agent.md): the editor from an empty folder to an
  agent playing in a plain C program. Start here.
- [From scratch](guides/from-scratch.md): an empty folder, then every file typed and explained: the game, the actor and
  the critic, the training settings, the evaluation, the picture and the curriculum.
- [From scratch, part 2: a team](guides/from-scratch-team.md): the same game with two robots that must help each other,
  written from an empty folder: one actor for both, a critic that sees the team, a shared reward (MAPPO).
- [Teach an AI to play Flappy Bird, in Python](guides/python-games.md): a game from the internet, plugged in with one
  function, no C++ and no build; then two birds that learn to fly together (MAPPO).
- [Write your own game](guides/write-your-own-game.md): each file of a small complete game, from its C++ rules
  to its evaluation.
- [Bring your own loop](guides/your-own-loop.md): an agent inside a C++ program that keeps its own `main` and its own
  loop, followed and steered from the Studio.
- [Teach a robot to walk, then to run](guides/walking-robot.md): a MuJoCo robot that limps, why it does, and how to correct
  what it is asked.
- [PPO step by step on Pong](tutorial-ppo.md): observation, actions, reward channels,
  collect, GAE, clipped update, critic; reading the health verdicts; what to change when
  it does not learn.
- [MAPPO step by step on the team template](tutorial-mappo.md): shared actor, centralized
  critic, sets and attention, the Time machine.

## Guides

| Guide | For |
|---|---|
| [Command line](guides/cli.md) | every `ppokit-run` command and flag, with real outputs |
| [Studio](guides/studio.md) | each page of `ppokit-studio` and the question it answers |
| [My agent does not learn](guides/why-not-learning.md) | what to check, in order: report, rewards, probes, compare, sweep |
| [Templates](guides/templates.md) | `ppokit-new --template reach\|pong\|team\|memory`, measured training times |
| [Project files](guides/project-files.md) | `project.json`, `task.json`, `training.json`, curricula, evaluation suites, checkpoints |
| [Network blocks](guides/blocks.md) | every block of `network.json`, when to use it |
| [Training stability](guides/training-stability.md) | normalization, schedules, clipping, reward analysis, sweeps |
| [Ship your agent](guides/ship-your-agent.md) | `ppokit-run export`: the policy as one C99 header |
| [Performance](guides/performance.md) | `ppokit-run bench`, `--threads`, measured gains |
| [Troubleshooting](guides/troubleshooting.md) | error messages, their cause and the fix |

## API reference

The **Files**, **Namespaces** and **Classes** tabs list the installed headers under
`include/ppokit/`.

| Folder | Content |
|---|---|
| `abi/`, `environment/`, `network/`, `view/`, `component/` | the C ABIs of the libraries `ppokit-run` loads, their loaders, and the header-only C++ SDKs (`sdk.hpp`, `team_sdk.hpp`) |
| `core/` | PPO arithmetic: GAE, the clipped surrogate, KL, schedules, normalizers, the PPO settings |
| `heads/` | action distributions: Gaussian, Bernoulli, categorical |
| `runtime/` | rollouts, advantages, the update engine, curriculum, run journal, learning history |
| `graph/` | the block-graph engine, its learners (PPO and MAPPO) and Adam |
| `schema/` | readers of `project.json`, `task.json`, `network.json`, `training.json` |
| `eval/` | evaluation suites, the evaluator, the BEST store |
| `artifacts/` | checkpoint files, atomic writes, SHA-256, random state |
| `view/`, `live/`, `ipc/` | replays, Decision X-ray files, frames sent to the viewer, the control session of the Studio |
| `host/` | an agent that learns inside a program that keeps its own loop |
| `backend/rltools/` | the rl_tools Gaussian MLP learner |

The CMake package (`find_package(PPOStudio CONFIG REQUIRED)`) provides `PPOKit::Core`
(header-only), `PPOKit::ComponentSdk`, `PPOKit::Component`, `PPOKit::Artifacts`,
`PPOKit::Schema` (alias `PPOKit::Evaluation`), `PPOKit::Training`, `PPOKit::Network`,
`PPOKit::Live`, `PPOKit::Host`, `PPOKit::View` and `PPOKit::BackendRltools`.

The editor and command-line headers are private to Studio and Tools.
The SDK provides the same task binding through `find_package` and `FetchContent`.

## Licences

Noncommercial use is free, under the PolyForm Noncommercial License 1.0.0 (`LICENSE`), SDK included. Any
commercial use needs the agreement of the author first:
[open an issue on GitHub](https://github.com/benoitfragit/PpoStudio/issues/new). Dependencies: their own
licences (`THIRD_PARTY_NOTICES.md`).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
