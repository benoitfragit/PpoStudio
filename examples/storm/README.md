# storm

The finished files of [Give an AI a memory](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/storm-lstm),
the guide that writes this game from an empty folder: at night, a flash shows the next three gaps for one step, then a
ship flies through them from memory. Its network has an LSTM. `without_lstm/network.json` is the same network without it,
to compare.

`environment.cpp` describes what the game knows. `compute.json` makes what the agent sees from it: Studio draws it, in Network then
Observation, without building the game again.

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 40 --history-every 2
ppokit-run eval --project . --suite storm_confirmation --best
```

If no exam reaches 95 %, there is no BEST policy yet: run the same training command again, it goes on for 40 more
updates.

Then open the memory of the trained pilot: erase it in flight, give it to another ship, read it (Linux, gcc; on Ubuntu or
Debian, `sudo apt-get install -y python3-venv` first):

```sh
ppokit-run export --project . --output agent.h
gcc -std=c99 -O2 -shared -fPIC pilot.c -o pilot.so -lm
python3 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python read_memory.py
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
