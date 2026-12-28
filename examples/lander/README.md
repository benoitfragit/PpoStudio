# lander

A small complete game to copy: a ship falls, its motor slows it down, it must land softly. The agent makes one
choice, and a picture shows it play.
[Write your own game](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/write-your-own-game) explains
each file and how to make it yours.

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 100
ppokit-run eval --project .
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
