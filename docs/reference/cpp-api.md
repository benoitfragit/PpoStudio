# The C++ interface

[Documentation](../README.md) › Reference

The comments of the headers are the reference: they are under [PPOKit/include/ppokit](../../PPOKit/include/ppokit), and in `include/ppokit/` of
an installation. Build them as HTML with the option [`PPOSTUDIO_BUILD_DOCS`](../install.md#build-options).

In the HTML pages, the tabs **Files**, **Namespaces** and **Classes** list them.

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

The [CMake package](cmake-package.md) (`find_package(PPOStudio CONFIG REQUIRED)`) provides `PPOKit::Core`
(header-only), `PPOKit::ComponentSdk`, `PPOKit::Component`, `PPOKit::Artifacts`,
`PPOKit::Schema` (alias `PPOKit::Evaluation`), `PPOKit::Training`, `PPOKit::Network`,
`PPOKit::Live`, `PPOKit::Host`, `PPOKit::View` and `PPOKit::BackendRltools`.

The editor and command-line headers are private to Studio and Tools.
The SDK provides the same task binding through `find_package` and `FetchContent`.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
