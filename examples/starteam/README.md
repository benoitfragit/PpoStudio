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

## Compare the two robots

For a short run with team diagnostics, use this training command in a copy of the project after the build.

```sh
ppokit-run train --project . --updates 8 --team-diagnostics-every 2 --team-identities A,B --team-roles first,second
```

In Studio open **Probes** and compare the latest sample with the preceding one. The two comparison groups
follow the robot slots. Their labels impose no job on either robot. Compare the number of active steps before
interpreting the rewards or the cosine. A negative cosine marks opposite directions on one sampled minibatch.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
