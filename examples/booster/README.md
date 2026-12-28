<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# booster

A booster falls flat from about 900 m, turns upright, brakes, and must stop between the two arms of a tower. One network flies it all.

Two commands, five times a second: how hard the motor pushes (off, half or full), and which way the body turns. A wind that the AI does
not see pushes it aside. Above 550 m the motor is locked and the flaps hold the body flat: the fall is the same for everyone, and what
to do with it is up to the AI.

This is a game. Its physics fits in one function, and its numbers were chosen for fun: it is not a model of a real vehicle.

[Catch a booster](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/catch-a-booster) explains it step by
step, and draws its network with the mouse. [Its page](https://benoitfragit.github.io/ppostudio-production/booster.html) lets you fly it in
your browser.

## Try it

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 300 --history-every 10
ppokit-run eval --project . --suite booster_confirmation --best --replay
ppokit-viewer --view booster_visualiser --replay checkpoints/evaluation_booster_confirmation.ppkr
```

The training takes less than a minute on four cores. `eval` then prints the share of flights that the tower catches, over 256 starts
that the training never used: between 98 and 100% for the eight seeds we tried.

| File | Contents |
|---|---|
| `environment.cpp` | the physics, the values it describes, the rewards and the four stages of the curriculum |
| `compute.json` | what the AI sees, made from these values: Studio draws it, in Network then Observation |
| `curriculum.json` | from the last metres to the whole flight, with rehearsals so that nothing is forgotten |
| `visualiser.cpp` | the 3D picture, drawn with triangles |
| `network.json` | the actor and the critic: two layers of 64 |
| `training.json` | the settings of PPO |

Then the trained pilot as one C file, checked against the network:

```sh
ppokit-run export --project . --output booster.h
cc -std=c99 -O2 booster_test.c -o booster_test -lm
./booster_test
```
