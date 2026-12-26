# apex

The finished files of [Teach an AI to drive a racing car, in Python](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/car-racing).
Nothing to build. The game is CarRacing-v3 of [Gymnasium](https://gymnasium.farama.org) (MIT License), written by Oleg
Klimov; its physics are those of [Box2D](https://github.com/pybox2d/pybox2d) (zlib License). `pip` installs them: none of
their files is here, and PPOStudio itself does not need them.

You need Python 3.10 to 3.13. In this folder, with PPOStudio extracted and its `bin` folder in `PATH`:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install "gymnasium[box2d]==1.4.0"
ppokit-run train --project . --updates 60 --history-every 5
ppokit-run eval --project . --suite apex_confirmation --best
ppokit-run play --project . --best
```

On Windows, the first two lines are `python -m venv .venv` and
`.venv\Scripts\python -m pip install "gymnasium[box2d]==1.4.0"`.

The trained driver as C99, without PPOStudio (Linux, gcc):

```sh
ppokit-run export --project . --output agent.h
gcc -std=c99 -O2 -shared -fPIC pilot.c -o pilot.so -lm
.venv/bin/python drive_with_c.py 4
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
