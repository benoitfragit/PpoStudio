# starteam

The finished files of [From scratch, part 2](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/from-scratch-team),
the guide that writes this game from an empty folder: two robots, a star, and a door that stays open only while one of
them stands on a button. One actor plays both robots, a critic sees the team (MAPPO), and a curriculum of five stages
teaches them to share the work.

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 1500
ppokit-run eval --project .
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
