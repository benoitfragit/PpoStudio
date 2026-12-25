# PPOStudio

**Teach an AI to play your game, and understand how it learned.**

Bring a game in C++ or in Python. Say in a small file what the agent sees, does and wins. PPOStudio trains it by trial and
error, shows you how it learns, and gives you the result as one C file. It learns with a common method called
PPO, or MAPPO for a team. It runs on a plain CPU, on Linux and Windows.

| | | |
|:---:|:---:|:---:|
| [![Pong before and after the training](docs/images/gallery/pong.gif)](docs/tutorials/first-agent.md) | [![A robot goes through a door to a star](docs/images/gallery/starbot.gif)](docs/tutorials/from-scratch.md) | [![Two robots share the work](docs/images/gallery/starteam.gif)](docs/tutorials/from-scratch-team.md) |
| **[Your first agent](docs/tutorials/first-agent.md)**<br>Pong, almost no code | **[From scratch](docs/tutorials/from-scratch.md)**<br>an empty folder, every line explained | **[Your first team](docs/tutorials/from-scratch-team.md)**<br>two robots, MAPPO |
| [![Two birds of Flappy Bird fly together](docs/images/gallery/flappy.gif)](docs/tutorials/python-games.md) | [![A robot with two legs limps, walks and runs](docs/images/gallery/robot.gif)](docs/tutorials/walking-robot.md) | [![A ship lands softly](docs/images/gallery/lander.gif)](docs/tutorials/write-your-own-game.md) |
| **[Flappy Bird](docs/tutorials/python-games.md)**<br>a Python game, no C++ | **[A robot that walks](docs/tutorials/walking-robot.md)**<br>MuJoCo, in a C++ program | **[Your own game](docs/tutorials/write-your-own-game.md)**<br>copy an example, change it |

Every agent above was trained on a PC without a graphics card, in a few seconds to a few minutes. The tutorial gives every step.

## Start in three steps

**1. Install.** [Download it](https://benoitfragit.github.io/ppostudio-production/downloads.html), for Windows or Linux. Or build it from
the sources: on Ubuntu or Debian ([on Windows](docs/install.md#windows), you need Git, CMake and Visual Studio):

```sh
sudo apt-get install -y git cmake g++ libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1-mesa-dev
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
cmake --install build --prefix "$HOME/ppostudio"
export PATH="$HOME/ppostudio/bin:$PATH"
```

**2. Watch an AI learn.** Start `ppokit-studio` and click **Watch an AI learn Pong**. It takes a few seconds.

![The Studio: the curve climbs on the left, the trained agent plays on the right](docs/images/first-agent/demo.png)

**3. Make your own.** Follow [Your first agent, in pictures](docs/tutorials/first-agent.md), or the
[Quickstart](docs/tutorials/quickstart.md) if you prefer a terminal.

## How it works

![You bring a game and a task. PPOStudio trains, tests and explains. You get an agent in one C file](docs/images/overview/how-it-works.png)

- **You see what happens.** Live curves in plain words, a *time machine* that replays the games of each stage of the training, and
  an *X-ray* that shows what the agent saw and how sure it was of each action.
- **You know whether it works.** The agent takes an exam on games it never met, and the best one is kept.
- **You find out why it does not learn.** An assistant lists the likely causes, each with a test to run.
- **You can do it again.** On one machine and one build, the same seed gives exactly the same agent.

Replays, time machine and X-ray work when PPOStudio runs your C++ game. A game in Python shows itself in its own window instead. A
program that keeps [its own loop](docs/tutorials/your-own-loop.md) has no replay either, and no exam: it decides when the agent is good enough.

## Documentation

**[All the documentation, by what you want to do](docs/README.md)**. The most useful pages:

| Learn | Solve | Look up |
|---|---|---|
| [PPO step by step](docs/tutorials/ppo-step-by-step.md) | [My agent does not learn](docs/guides/why-not-learning.md) | [The Studio](docs/reference/studio.md) |
| [MAPPO step by step](docs/tutorials/mappo-step-by-step.md) | [An error message](docs/guides/troubleshooting.md) | [Command line](docs/reference/cli.md) |
| [Bring your own loop](docs/tutorials/your-own-loop.md) | [Ship your agent](docs/guides/ship-your-agent.md) | [Project files](docs/reference/project-files.md) |

[What is new in each version](docs/releases) · [Current state and known limits](docs/PROGRESS.md) · [Use it from CMake](docs/reference/cmake-package.md)

## Licence

Free for any noncommercial use: personal projects, study, research, teaching
([PolyForm Noncommercial 1.0.0](LICENSE)). **Any commercial use needs my agreement first**, for example a game you sell that is
built with PPOStudio or that contains an agent trained with it: [open an issue](https://github.com/benoitfragit/ppostudio-production/issues/new).
Dependencies keep [their own licences](THIRD_PARTY_NOTICES.md). The licence file is the reference.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
