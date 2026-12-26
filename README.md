# PPOStudio

**Teach an AI to play your game, and understand how it learned.**

These are the sources. To use PPOStudio, go to **[its website](https://benoitfragit.github.io/ppostudio-production/)**: downloads for Windows and Linux,
demonstrations, tutorials and the user documentation.

## Build it

On Ubuntu or Debian ([on Windows](docs/install.md#windows), you need Git, CMake and Visual Studio):

```sh
sudo apt-get install -y git cmake g++ libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1-mesa-dev
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPPOSTUDIO_BUILD_TESTS=ON
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$HOME/ppostudio"
```

Then start `$HOME/ppostudio/bin/ppokit-studio` and click **Watch an AI learn Pong**.

## Work on it

| You look for | Read |
|---|---|
| the rules before a change | [AGENTS.md](AGENTS.md) |
| how it works, with diagrams | [Architecture](docs/architecture.md) |
| where things are | [Repository layout](docs/reference/repository.md) |
| the build options | [Build from the sources](docs/install.md) |
| how the packages are made and published | [The download packages](packaging/README.md) |
| what works, and the known limits | [Current state](docs/PROGRESS.md) |
| what changed in each version | [Releases](docs/releases) |
| how to use PPOStudio | [The complete guides](https://benoitfragit.github.io/ppostudio-production/manual.html), on the website |

## Licence

Free for any noncommercial use: personal projects, study, research, teaching
([PolyForm Noncommercial 1.0.0](LICENSE)). **Any commercial use needs my agreement first**, for example a game you sell that is
built with PPOStudio or that contains an agent trained with it: [open an issue](https://github.com/benoitfragit/ppostudio-production/issues/new).
Dependencies keep [their own licences](THIRD_PARTY_NOTICES.md). The licence file is the reference.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
