# The C++ interface

[Documentation](../README.md) › Reference

The comments of the headers are the reference: they are under [PPOKit/include/ppokit](../../PPOKit/include/ppokit), and in `include/ppokit/` of
an installation. Build them as HTML with the option [`PPOSTUDIO_BUILD_DOCS`](../install.md#build-options).

In the HTML pages, the tabs **Files**, **Namespaces** and **Classes** list them.

## Public headers

Include these in your own code. The list is [`cmake/PublicHeaders.cmake`](../../cmake/PublicHeaders.cmake), and a test
checks that the examples, the templates of `ppokit-new` and these pages use no other.

| To | Include |
|---|---|
| write a game that `ppokit-run` trains | `environment/sdk.hpp`, `environment/run_profile.h`, `runtime/step_end.hpp`, `runtime/step_outcome.hpp` |
| train from your own loop | `host/agent.hpp` |
| show the game in the viewer | `view/sdk.hpp`, `view/frames.hpp`, `view/replay.hpp`, `view/view_library.hpp`, `live/datagram.hpp` |
| add a block or a network library | `component/sdk.hpp`, `component/library.hpp`, `component/native_module.hpp`, `network/team_sdk.hpp` |
| play or train a model through the compiled engine, one agent or a team | `network/network_library.hpp` |
| run a game library from your own program | `environment/environment_library.hpp`, `environment/python_game.hpp` |
| read a project, its curriculum and its evaluations | `schema/project.hpp`, `schema/task_schema.hpp`, `schema/policy_reference.hpp`, `core/observation_normalization_spec.hpp`, `runtime/curriculum.hpp`, `runtime/promotion_window.hpp`, `eval/evaluation.hpp`, `eval/best_store.hpp` |
| read and write models and other files safely | `artifacts/artifact.hpp`, `artifacts/atomic_file.hpp`, `artifacts/random_state.hpp`, `artifacts/sha256.hpp` |
| call the C interfaces | `abi/step_end.h`, `abi/task_contract.h`, `component/abi.h`, `environment/environment_abi.h`, `network/network_abi.h`, `view/view_abi.h` |

The other headers are the learning engine. The 1.x versions still install them, so that no project
breaks, but do not start new code on them. For the same reason, five public headers (`environment/sdk.hpp`,
`environment/environment_library.hpp`, `host/agent.hpp`, `network/team_sdk.hpp`, `schema/task_schema.hpp`) still bring in
the engine names they always brought.

Define `PPOKIT_PUBLIC_ONLY` in your project to receive the public names only, and to see whether your code depends on
the engine. If a name is then missing, include the header that declares it, or a standard header such as
`<cmath>`.

```cmake
target_compile_definitions(my_game PRIVATE PPOKIT_PUBLIC_ONLY)
```

## Everything that is installed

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
