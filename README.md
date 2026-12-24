# PPOStudio

PPOStudio is a C++17 toolkit to learn and use PPO and MAPPO reinforcement learning.
You describe a task in JSON, bring a game in C++ or in Python, then train, evaluate and watch an agent.
It ships a command line (`ppokit-run`), a project generator (`ppokit-new`), a desktop
application (`ppokit-studio`), a replay viewer (`ppokit-viewer`) and the PPOKit libraries.
Training runs on the CPU, with no GPU, and is deterministic for a seed. Python is needed only for a game written in Python.

![Two birds of Flappy Bird. Before the training they crash at once; after it, they pass pipe after pipe side by side](docs/images/python-games/flappy-two-birds.gif)

**[Teach an AI to play Flappy Bird](docs/guides/python-games.md)**: take a game from the internet, in Python, plug it in with one
function, and train it in about a minute. Then teach two birds to fly together (MAPPO). No C++, nothing to build.

![A robot with two legs, three times: it limps, it walks on both legs, it runs](docs/images/walking-robot/robot-three-gaits.gif)

**[Teach a robot to walk, then to run](docs/guides/walking-robot.md)**: a MuJoCo program that keeps its own loop, six motors, and
about 4 minutes of training for each try, on a PC without a graphics card. It limps at first. You find out why, and it runs.

![The same Pong game played by an untrained agent, which misses, and by the trained one, which returns every ball](docs/images/first-agent/before-after.gif)

**New here? [Your first agent, in pictures](docs/guides/first-agent.md)**: create a game, train, watch it learn,
then run the agent in a plain C program.

**Want to understand every line? [From scratch](docs/guides/from-scratch.md)**: start from an empty folder, write the game,
draw its actor and its critic, set the training, and build a curriculum. Then [part 2](docs/guides/from-scratch-team.md) makes a
team of two robots that learn to help each other (MAPPO).

**Your program already has its own loop? [Bring your own loop](docs/guides/your-own-loop.md)**: put an agent inside a C++ game, a
simulator or a robot with two calls, and follow it live in the Studio. Stopping the training does not stop your program.

[What’s new in 1.3.0](docs/releases/1.3.0.md) · [Pong example](examples/pong) · [Project tutorial](#see-an-agent-learn-in-10-minutes) · [Guides](#what-is-in-the-box) · [Build](#build-options) ·
[CMake package](#use-ppostudio-from-your-cmake-project) · [Compatibility](#compatibility-promise) · [Licences](#licences)

## Run the included Pong example

Open [examples/pong](examples/pong) for the complete project.
Start with [the simulation](examples/pong/src/task.hpp), [the environment adapter](examples/pong/src/environment.cpp)
and [the viewer](examples/pong/src/visualiser.cpp). The [network](examples/pong/project/network.json)
learns to move the paddle left, stay still or move right.

From the repository root, with CMake 3.21+ and a C++17 compiler, run the following
commands for a single-configuration build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPPOSTUDIO_BUILD_DESKTOP=OFF
cmake --build build --target ppokit-run pong_environment pong_visualiser
./build/ppokit-run train --project examples/pong/project --updates 1000 --until-passed pong_validation
./build/ppokit-run eval --project examples/pong/project --suite pong_confirmation --replay --xray
```

With Visual Studio, add `--config Release` to the build command and use
`build/Release/ppokit-run.exe`. To use the desktop application, build with
`PPOSTUDIO_BUILD_DESKTOP=ON` and build all targets. Open [examples/pong/project](examples/pong/project) in
`ppokit-studio`. Its checkpoints and replays stay in `examples/pong/project/checkpoints/`.

## Repository layout

| Directory | Contents |
|---|---|
| [PPOKit](PPOKit) | [Public C++ headers](PPOKit/include/ppokit), [implementations](PPOKit/src), [CMake API](PPOKit/cmake) and [unit tests](PPOKit/tests) |
| [Studio](Studio) | Desktop application, views, training controls, [headless editor](Studio/editor) and [tests](Studio/tests) |
| [Viewer](Viewer) | Replay playback, rendering, Decision X-ray and [tests](Viewer/tests) |
| [Tools](Tools) | Command line, code generation, artifact inspection, [project generator](Tools/new) and [tests](Tools/tests) |
| [examples/pong](examples/pong) | [C++ sources](examples/pong/src) and [the project to open in Studio](examples/pong/project) |
| [examples/lander](examples/lander), [examples/cart](examples/cart) | Two small complete games to copy, explained in [Write your own game](docs/guides/write-your-own-game.md) |
| [examples/starbot](examples/starbot) | The game written from an empty folder in [From scratch](docs/guides/from-scratch.md) |
| [examples/starteam](examples/starteam) | Two robots who learn to help each other, written in [From scratch, part 2](docs/guides/from-scratch-team.md) |
| [examples/catch](examples/catch) | A C++ game that keeps its own loop, explained in [Bring your own loop](docs/guides/your-own-loop.md) |
| [examples/walker](examples/walker) | A MuJoCo robot that learns to walk and to run, explained in [Teach a robot to walk](docs/guides/walking-robot.md). It downloads MuJoCo for itself and is never built with PPOStudio |
| [examples/flappy](examples/flappy), [examples/flappyteam](examples/flappyteam) | Flappy Bird, a game in Python, for one bird then for two, explained in [Teach an AI to play Flappy Bird](docs/guides/python-games.md) |
| [tests](tests) | [Integration tests](tests/integration), [shared data](tests/fixtures), [helpers](tests/support) and [CTest setup](tests/cmake) |
| [cmake](cmake) | Dependencies and installation |
| [docs](docs) | Guides, tutorials and [project status](docs/PROGRESS.md) |

The [project templates](Tools/new/templates) belong to `ppokit-new`. Each separates
`src/` from `project/`. Reach is embedded in [scaffold.cpp](Tools/new/scaffold.cpp).

The directories above describe the source repository. The installed SDK and the
projects written by `ppokit-new` retain their existing layouts.

## See an agent learn in 10 minutes

You need CMake 3.21 or newer and a C++17 compiler (GCC on Linux, MSVC on Windows). On
Linux the desktop programs also need the X11 and OpenGL headers:

```sh
sudo apt-get install -y libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1-mesa-dev
```

### 1. Build and install PPOStudio

```sh
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release
cmake --install build/release --prefix "$HOME/ppostudio"
export PATH="$HOME/ppostudio/bin:$PATH"
```

The build takes most of the 10 minutes. On Windows, add `--config Release` to the
`--build` and `--install` commands, and add `<prefix>\bin` to `PATH`.

### 2. Create your own Pong project and build its task

A project is a folder. Its task is a small C++ library, built once, in that folder:

```sh
mkdir "$HOME/agents"
cd "$HOME/agents"
ppokit-new mypong --template pong
cd "mypong"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
```

`ppokit-new` prints the last three lines with your own folders, then the line of step 3: copy
them. The build copies `mypong_environment`, `mypong_visualiser` and `ppokit_graph_network`
beside `project.json`. The commands are the same in PowerShell.

### 3. Train

```sh
ppokit-run train --project . --updates 800 --until-passed mypong_validation --history-every 10
```

```
Training environment seed 2, checkpoint every 10.
Training 'mypong' up to update 800.
update 1/800  episodes 8  mean return -0.75  explained variance 0.0416107
...
evaluation 'mypong_validation' at update 140: 32 episodes, not passed  [success.rate 0.3125 not met]
...
evaluation 'mypong_validation' at update 150: 32 episodes, passed, new BEST  [success.rate 1 ok]
Suite 'mypong_validation' passed at update 150, checkpoint saved.
Next:
  evaluate it:  ppokit-run eval --project . --suite mypong_confirmation
  watch it:     ppokit-run eval --replay --xray --project . --suite mypong_validation
                ppokit-viewer --view mypong_visualiser --replay checkpoints/evaluation_mypong_validation.ppkr
```

That took 2 seconds on the machine that wrote this page. `--until-passed` stops as soon
as the validation suite passes. `new BEST`: the project keeps its best agent in
`checkpoints/best/`. `--history-every 10` keeps a snapshot of the policy every
10 updates, for step 5. The lines after `Next:` are ready to copy: the first one is step 4.

### 4. Check it on seeds it never met

```sh
ppokit-run eval --project . --suite mypong_confirmation
```

```
evaluation 'mypong_confirmation' at update 150: 64 episodes, passed  [success.rate 1 ok]
```

### 5. Watch how it learned

```sh
ppokit-run timeline --xray --project . --suite mypong_validation
```

```
Timeline of 'mypong_validation': 16 snapshots, 32 episodes each.
...
update 0: mean return -0.625, not passed
...
update 100: mean return 3.09375, not passed
...
update 150: mean return 5, passed
Timeline: ./checkpoints/timeline/mypong_validation/timeline.json
```

`timeline` replays the same seeded episodes with every snapshot and records a replay
(`.ppkr`) per snapshot. `--xray` also records the Decision X-ray (`.xray`) beside each
replay; for the older snapshots it has no critic value (the history keeps their actor
only), and says so once.
Open two snapshots in the viewer:

```sh
T=checkpoints/timeline/mypong_validation
ppokit-viewer --view mypong_visualiser \
  --replay $T/00000000.ppkr --replay-label "update 0" \
  --replay $T/00000150.ppkr --replay-label "update 150"
```

| Key | Effect |
|---|---|
| PageDown, PageUp | next and previous replay, at the same step |
| X | show or hide the Decision X-ray: probability of left, stay, right; what the agent observed; rewards |
| Space | pause and resume |
| Left, Right | one frame back or forward |
| Up, Down | double or halve the speed |
| Home | start again |

At update 0 the paddle drifts while the ball falls beside it. At update 150 it waits under
the ball. In `ppokit-studio`, **Training → Time machine** does the same with a slider.

### 6. Read the report

```sh
ppokit-run report --project .
```

It prints `./checkpoints/report.html`: one self-contained page with the verdict, the
health checks, every curve and what each one means. Open it in a browser.

No compiler at hand? Start `ppokit-studio` and click **Watch an AI learn Pong**: it learns in a few
seconds. In a terminal, the installed example needs no build either: copy
`$HOME/ppostudio/share/PPOStudio/examples/pong` somewhere and run
`ppokit-run train --project <copy> --updates 1000 --until-passed pong_validation`.
Next: [PPO step by step on Pong](docs/tutorial-ppo.md) explains what you just ran.

## What is in the box

| You want to | Use | Guide |
|---|---|---|
| Start from zero, in the editor, with pictures | `ppokit-studio` | [Your first agent, in pictures](docs/guides/first-agent.md) |
| Write everything from an empty folder: game, network, training, curriculum | [examples/starbot](examples/starbot) | [From scratch](docs/guides/from-scratch.md) |
| The same for a team of two robots (MAPPO) | [examples/starteam](examples/starteam) | [From scratch, part 2](docs/guides/from-scratch-team.md) |
| Train on a game written in Python (Gymnasium, PettingZoo) | [examples/flappy](examples/flappy), [examples/flappyteam](examples/flappyteam) | [Teach an AI to play Flappy Bird](docs/guides/python-games.md) |
| Write your own game: its library, its evaluation | [examples/lander](examples/lander), [examples/cart](examples/cart) | [Write your own game](docs/guides/write-your-own-game.md) |
| Put an agent inside a C++ program that keeps its own loop | [examples/catch](examples/catch), `PPOKit::Host` | [Bring your own loop](docs/guides/your-own-loop.md) |
| Train a robot in a simulator (MuJoCo) | [examples/walker](examples/walker) | [Teach a robot to walk, then to run](docs/guides/walking-robot.md) |
| Understand PPO on a real example | the `pong` template | [PPO step by step](docs/tutorial-ppo.md) |
| Train a team of agents | the `team` template | [MAPPO step by step](docs/tutorial-mappo.md) |
| Start a project | `ppokit-new --template reach\|pong\|team\|memory` | [Templates](docs/guides/templates.md) |
| Train, evaluate, play from a terminal | `ppokit-run train`, `eval`, `play` | [Command line](docs/guides/cli.md) |
| Do the same with buttons and live curves | `ppokit-studio` | [Studio](docs/guides/studio.md) |
| Know what each file of a project does | `project.json`, `task.json`, ... | [Project files](docs/guides/project-files.md) |
| Design the network | blocks in `network.json` | [Network blocks](docs/guides/blocks.md) |
| See how and why the agent learned | `--history-every`, `timeline`, `eval --replay --xray` | [Command line](docs/guides/cli.md), [Studio](docs/guides/studio.md) |
| Explain a run to someone | `ppokit-run report` | [Command line](docs/guides/cli.md) |
| Find out why it does not learn | the learning assistant of `ppokit-run report`, `rewards`, Probes | [My agent does not learn](docs/guides/why-not-learning.md) |
| Know whether a change really helped | `ppokit-run compare`, `sweep` with a `reference` | [My agent does not learn, steps 4 and 5](docs/guides/why-not-learning.md#4-change-one-thing-and-compare) |
| Check a recorded evaluation, test one decision | `ppokit-run xray-audit`, `xray-shift` | [Command line](docs/guides/cli.md#xray-audit) |
| Find better settings | `ppokit-run tune`, `ppokit-run sweep` | [Command line](docs/guides/cli.md), [Training stability](docs/guides/training-stability.md) |
| Put the trained agent in your game | `ppokit-run export`: one C99 header, ready for an embedded board | [Ship your agent](docs/guides/ship-your-agent.md) |
| Make it faster | `ppokit-run bench`, `--threads` | [Performance](docs/guides/performance.md) |
| Fix an error message | | [Troubleshooting](docs/guides/troubleshooting.md) |
| Call the C++ API | `PPOKit::*` libraries | HTML reference, see [Build options](#build-options) |

## Build options

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DPPOSTUDIO_BUILD_TESTS=ON
cmake --build build/release
ctest --test-dir build/release --output-on-failure
```

| Option | Default | Builds |
|---|---|---|
| `PPOSTUDIO_BUILD_DESKTOP` | ON | `ppokit-studio` and `ppokit-viewer` (ImGui, raylib) |
| `PPOSTUDIO_BUILD_GAMES` | ON | the included [Pong example](examples/pong) |
| `PPOSTUDIO_BUILD_TESTS` | OFF | unit and integration tests (CTest) |
| `PPOSTUDIO_BUILD_DOCS` | OFF | these pages and the API reference as HTML (needs Doxygen), target `docs`, installed in `share/doc/PPOStudio/html` |

The install prefix holds `bin/` (programs and `ppokit_graph_network`), `include/`
(PPOKit, rl_tools and nlohmann/json headers), `lib/` (static libraries and
`cmake/PPOStudio/`), `share/PPOStudio/examples/pong/` (ready to train) and
`share/doc/PPOStudio/` (licences, third-party notices, `html/`).

Checked by CI: Windows x64 with MSVC and Linux x64 with GCC.
## Use PPOStudio from your CMake project

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyGame LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

add_library(my_game_environment SHARED environment.cpp)
target_link_libraries(my_game_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(my_game_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET my_game_environment TASK task.json HEADER my_game_layout.hpp)

# ppokit-run and ppokit-studio look for the libraries beside project.json: every build copies them there.
add_custom_target(my_game_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:my_game_environment>" "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS my_game_environment
    VERBATIM)
```

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="<where PPOStudio is installed>"
cmake --build build --config Release
```

`ppokit-new` writes this file, and prints the two commands with the path of your installation.

With CMake 3.24 or newer, replace the `find_package` line above with the
following block to build PPOStudio from source.
The Git reference selects the version, so pin a validated tag for repeatable builds.

```cmake
include(FetchContent)
set(PPOSTUDIO_BUILD_DESKTOP OFF CACHE BOOL "")
set(PPOSTUDIO_BUILD_GAMES OFF CACHE BOOL "")
FetchContent_Declare(PPOStudio
    GIT_REPOSITORY https://github.com/benoitfragit/PpoStudio.git
    GIT_TAG main
    GIT_SHALLOW TRUE
    OVERRIDE_FIND_PACKAGE)
find_package(PPOStudio CONFIG REQUIRED)
```

Both modes use the same targets and functions. Your project supplies its own
environment and `task.json`. The SDK generates the layout and the implementation
of `ppokit_task_semantic_hash()` in your build directory through
`ppokit_bind_task_contract`. All paths to SDK internals stay inside PPOStudio.

`ppokit-new <name>` writes a complete project of this kind. The package provides:

- libraries: `PPOKit::Core`, `PPOKit::ComponentSdk`, `PPOKit::Component`,
  `PPOKit::Artifacts`, `PPOKit::Schema` (alias `PPOKit::Evaluation`), `PPOKit::Training`,
  `PPOKit::Network`, `PPOKit::Live`, `PPOKit::Host`, `PPOKit::View`, `PPOKit::BackendRltools`;
- imported programs: `ppokit-run`, `ppokit-new`, `ppokit-codegen`, `ppokit-artifact`,
  `ppokit_graph_network`, `ppokit-studio`, `ppokit-viewer`;
- functions of `PPOKitTask.cmake`: `ppokit_bind_task_contract`,
  `ppokit_generate_task_layout`, `ppokit_generate_networks`, `ppokit_embed_files`,
  `ppokit_register_program`, `ppokit_write_program_registry`.

The package accepts a request for the same major version: `find_package(PPOStudio 1.0)`
finds every 1.x and refuses 0.9 or 2.0. Without a number, it accepts any version.

## Compatibility promise

**Bit-identical defaults.** Every option added since the first release is off unless you
write its key. A project that sets none of them trains to the same checkpoint bytes, the
same journal and the same replays as before. The number of threads (`--threads`) and the
batch size of the engine change the speed and nothing else. A test compares the identity
and the numbers of the fixture networks with their recorded values.

**File formats are versioned.** Every file starts with its schema (`ppokit.project/1`,
`ppokit.task/1`, `ppokit.graph/2`, `ppokit.train/1`, `ppokit.eval/1`, `ppokit.artifact/1`
for checkpoints, ...; the full list is in [Project files](docs/guides/project-files.md)).
A file of another version is refused with a message, never misread.

A checkpoint records the task and the network it was trained for. Loading it with another
task or network is refused, and the message says what changed.

**Binary interfaces are numbered.** Environment ABI 8, network ABI 6, view ABI 2,
component ABI 1. A library built for another number is refused with "rebuild it"; nothing
is loaded on a guess. Rebuilding your library against the new headers is enough.

**Not promised.** Results are deterministic on one machine and one build. Another compiler
or math library may change the last bit of `tanh` or `exp`, and so the trained weights.

## Licences

- **Noncommercial use is free**: personal projects, study, research, teaching. The whole repository, SDK
  included, is under the [PolyForm Noncommercial License 1.0.0](LICENSE).
- **Any commercial use needs my agreement first**, for example a game you sell that is built with PPOStudio or
  that contains an agent trained with it. [Open an issue on GitHub](https://github.com/benoitfragit/PpoStudio/issues/new) to ask.
- Dependencies keep their own licences: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

These lines are a summary: the licence file is the reference.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
