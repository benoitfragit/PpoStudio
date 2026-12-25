# starbot

The finished files of [From scratch](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/from-scratch),
the guide that writes this game from an empty folder: a robot goes through a door to reach a star. It has a picture, a
network with an actor and a critic, and a curriculum of four stages. `training.json` holds the settings of step 12.

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 1500
ppokit-run eval --project .
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
