# cart

A small complete game to copy: a cart rolls on a line, it must stop on the mark. The agent gives one fine value, how
hard to push. There is no picture.
[Write your own game](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/write-your-own-game) explains
each file and how to make it yours.

`environment.cpp` describes what the game knows. `compute.json` makes what the agent sees from it: Studio draws it, in Network then
Observation, without building the game again.

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 100
ppokit-run eval --project .
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
