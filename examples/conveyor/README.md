# conveyor

An AI that sorts parts from a video, as at the end of a production line. A camera films a conveyor. The network receives
its last three pictures, 40 x 24 grey pixels with noise and uneven light, and turns the gate towards one of five bins before each part drops:
screws, nuts, washers, gears, and every part with a defect. Nobody tells it what a part is: it is rewarded for a part in the
right bin and pays for a part in a wrong one.

It is the example of two features: convolutions (`conv2d` in `network.json`) and the DQN algorithm (`"algorithm": "dqn"` in
`training.json`).

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 60 --history-every 5
ppokit-run eval --project . --suite conveyor_confirmation --best
```

Then the trained camera as C code for a small computer, checked against the network:

```sh
ppokit-run export --project . --output conveyor.h
cc -std=c99 -O2 conveyor_test.c -o conveyor_test -lm
./conveyor_test
```

| File | Contents |
|---|---|
| `parts.hpp` | the shapes of the parts and the sizes of the line, shared by the game and its picture |
| `environment.cpp` | the belt, the camera, the gate and the rewards |
| `visualiser.cpp` | what you see in the viewer |
| `network.json` | the network that reads the pictures; the critic serves only a training with PPO |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
