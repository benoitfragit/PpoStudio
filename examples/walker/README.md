# walker

A robot with two legs, in the [MuJoCo](https://mujoco.org) physics engine, learns to walk, then to run, in a program that keeps its own loop.
[Teach a robot to walk, then to run](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/walking-robot) explains it.

This example is never built with PPOStudio: it downloads MuJoCo and GLFW for itself. In this folder, with PPOStudio installed
in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
./walker . --gait run
./walker . --gait run --watch
```

`walker.xml` and `common/` come from [dm_control](https://github.com/google-deepmind/dm_control), Apache License 2.0
(`LICENSE-dm_control`). The left leg was painted blue.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
