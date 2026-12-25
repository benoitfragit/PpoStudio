# Compatibility promise

[Documentation](../README.md) › Reference

What a new version of PPOStudio may change in your projects, and what it never changes.

## Bit-identical defaults

Every option added since the first release is off unless you
write its key. A project that sets none of them trains to the same checkpoint bytes, the
same journal and the same replays as before. The number of threads (`--threads`) and the
batch size of the engine change the speed and nothing else. A test compares the identity
and the numbers of the fixture networks with their recorded values.

## File formats are versioned

Every file starts with its schema (`ppokit.project/1`,
`ppokit.task/1`, `ppokit.graph/2`, `ppokit.train/1`, `ppokit.eval/1`, `ppokit.artifact/1`
for checkpoints, ...; the full list is in [Project files](project-files.md)).
A file of another version is refused with a message, never misread.

A checkpoint records the task and the network it was trained for. Loading it with another
task or network is refused, and the message says what changed.

## Binary interfaces are numbered

Environment ABI 8, network ABI 6, view ABI 2,
component ABI 1. A library built for another number is refused with "rebuild it"; nothing
is loaded on a guess. Rebuilding your library against the new headers is enough.

## C++ headers

The [public headers](cpp-api.md#public-headers) are the only ones installed. A program written for 2.x compiles with every later
2.x. A public header, or a name it declares, leaves in a major version, not before.

## From 1.x to 2.0

Version 2.0 stopped installing the headers of the learning engine. Models, project files, journals and built game libraries are
read as before: only C++ sources and `CMakeLists.txt` may need a change. Install 2.0 in a new folder, or delete the old one first:
otherwise the files that 2.0 no longer has stay there, rl_tools among them.

| Your 1.x project has | With 2.0 |
|---|---|
| `ppokit/runtime/collector.hpp` or `rollout.hpp` in a game | `ppokit/runtime/step_outcome.hpp` (`StepOutcome`) or `ppokit/runtime/step_end.hpp` (`StepEnd`) |
| `ppokit/core/observation_normalizer.hpp` | `ppokit/core/observation_normalization_spec.hpp`, for the `"normalize"` key of `task.json` |
| `GraphLearner` to play a trained model | `network::Policy`, or `network::TeamPolicy` for a team, in `ppokit/network/network_library.hpp` |
| `GraphLearner` or `HostedTrainer` to train inside a program | `host::Agent` in `ppokit/host/agent.hpp`, or `network::Learner` and `network::TeamLearner` |
| a network library built with `ppokit_add_network_library` | `ppokit_graph_network`, the same for every project |
| `core/gae.hpp`, `graph/`, `heads/` or another header of the engine | no replacement: `ppokit_graph_network` does this work |
| `PPOKit::BackendRltools`, `RLtools::Core` | bring rl_tools yourself; `ppokit_generate_networks` still writes its types |
| `find_package(PPOStudio 1.0)` | `find_package(PPOStudio 2.0)`, or no number |
| a missing name such as `std::sqrt` | include its own header, here `<cmath>`: the engine brought it before |

## Not promised

Results are deterministic on one machine and one build. Another compiler
or math library may change the last bit of `tanh` or `exp`, and so the trained weights.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
