# flappy

The finished files of [Teach an AI to play Flappy Bird, in Python](https://benoitfragit.github.io/ppostudio-production/manual.html?page=tutorials/python-games):
a game from the internet, plugged into PPOStudio with one function. No C++, and nothing to build.

The game itself is [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium) (MIT License), which `pip`
installs. In this folder, with PPOStudio installed and its `bin` folder in `PATH`:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install flappy-bird-gymnasium==0.4.0
ppokit-run train --project . --updates 300 --until-passed flappy_validation
ppokit-run play --project .
```

On Windows, the first two lines are `python -m venv .venv` and
`.venv\Scripts\python -m pip install flappy-bird-gymnasium==0.4.0`.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
