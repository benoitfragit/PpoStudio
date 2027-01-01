# Repository layout

[Documentation](../README.md) › Reference

Where things are in the sources of PPOStudio, for a reader who wants to look inside. How they work
together is in [Architecture](../architecture.md). Before you change
something, read [AGENTS.md](../../AGENTS.md), the rules of the contributors.

| Directory | Contents |
|---|---|
| [PPOKit](../../PPOKit) | [public C++ headers](../../PPOKit/include/ppokit) ([what each is for](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cpp-api#public-headers)), [headers of the engine](../../PPOKit/engine/ppokit), never installed, [implementations](../../PPOKit/src), [CMake API](../../PPOKit/cmake) and [unit tests](../../PPOKit/tests) |
| [Studio](../../Studio) | Desktop application, views, training controls, [headless editor](../../Studio/editor) and [tests](../../Studio/tests) |
| [Viewer](../../Viewer) | Replay playback, rendering, Decision X-ray and [tests](../../Viewer/tests) |
| [Tools](../../Tools) | Command line, code generation, artifact inspection, [project generator](../../Tools/new) and [tests](../../Tools/tests) |
| [Distributed](../../Distributed) | [Several computers](computers.md): `ppokit-worker`, what `ppokit-run` uses of it, and [tests](../../Distributed/tests). One folder per module, whose includes `tests/distributed_includes.py` checks |
| [examples/pong](../../examples/pong) | [C++ sources](../../examples/pong/src) and [the project to open in Studio](../../examples/pong/project) |
| [examples/lander](../../examples/lander), [examples/cart](../../examples/cart) | Two small complete games to copy, explained in [Write your own game](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/write-your-own-game) |
| [examples/starbot](../../examples/starbot) | The game written from an empty folder in [From scratch](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/from-scratch) |
| [examples/starteam](../../examples/starteam) | Two robots who learn to help each other, written in [From scratch, part 2](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/from-scratch-team) |
| [examples/storm](../../examples/storm) | A ship that flies through the dark from memory: the game with an LSTM, written in [Give an AI a memory](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/storm-lstm). After a change, run `tests/storm_guide.py` |
| [examples/conveyor](../../examples/conveyor) | A camera that sorts parts on a conveyor: the example of images (convolutions) and of the DQN algorithm. Never built with PPOStudio |
| [examples/plates](../../examples/plates/README.md) | A PPO plate reader with a live view, generated images and optional local photographs. Built separately with the SDK |
| [examples/tanks](../../examples/tanks) | Two pumps that hold the levels of four tanks: the example of process control, of the SAC algorithm and of imitation, beside a tuned PID controller. Never built with PPOStudio |
| [examples/booster](../../examples/booster) | A booster that falls flat, turns upright and is caught by the arms of a tower: a whole flight with one network and a curriculum of four stages, written in [Catch a booster](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/catch-a-booster). Never built with PPOStudio |
| [examples/catch](../../examples/catch) | A C++ game that keeps its own loop, explained in [Bring your own loop](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/your-own-loop) |
| [examples/walker](../../examples/walker) | A MuJoCo robot that learns to walk and to run, explained in [Teach a robot to walk](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/walking-robot). It downloads MuJoCo for itself and is never built with PPOStudio |
| [examples/flappy](../../examples/flappy), [examples/flappyteam](../../examples/flappyteam) | Flappy Bird, a game in Python, for one bird then for two, explained in [Teach an AI to play Flappy Bird](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/python-games) |
| [examples/apex](../../examples/apex) | A racing car, a game in Python, explained in [Teach an AI to drive a racing car](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/car-racing). The CI does not install its game: after a change, run `tests/car_racing_guide.py` |
| [tests](../../tests) | [Integration tests](../../tests/integration), [the audit](audit.md) of a package, [the damaged files](fuzzing.md), [shared data](../../tests/fixtures), [helpers](../../tests/support) and [CTest setup](../../tests/cmake) |
| [cmake](../../cmake) | Dependencies and installation |
| [packaging](../../packaging/README.md) | The packages people download, and how a version is published |
| [docs](../README.md) | Technical documentation and [project status](../PROGRESS.md) |

The [project templates](../../Tools/new/templates) belong to `ppokit-new`. Each separates
`src/` from `project/`. Reach is embedded in [scaffold.cpp](../../Tools/new/scaffold.cpp).
A project written around your own `task.json` (`ppokit-new --task`, "New project" in Studio) comes from
[task_project.cpp](../../Tools/new/task_project.cpp).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
