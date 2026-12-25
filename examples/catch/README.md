# catch

A game that keeps its own `main` and its own loop: a ball falls, a paddle must be under it. The agent takes the place of
the keyboard, and learns while the game runs.
[Bring your own loop](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/your-own-loop) explains it line by line.

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
./catch .
./catch . --play
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
