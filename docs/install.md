# Build PPOStudio from the sources

**The short way: [download it](https://benoitfragit.github.io/ppostudio-production/downloads.html)**, for Windows or Linux, and extract the archive.
Its `README.txt` gives the next steps.

This page builds PPOStudio from this repository instead: a few minutes, once. You end with the programs in one folder of your home, `ppostudio`.

You need Git, CMake 3.21 or newer and a C++17 compiler: the sections below install them. You will use four programs:

| Program | What it is for |
|---|---|
| `ppokit-studio` | the desktop application: draw the network, train, watch, evaluate |
| `ppokit-run` | the same work from a terminal |
| `ppokit-new` | writes a new project, from a template or from your own `task.json` |
| `ppokit-viewer` | plays the recorded games |

The first `cmake` line downloads the libraries PPOStudio needs from GitHub: stay connected.
To replace an older version, delete its folder (`ppostudio`) before the line that installs.

## Linux

Ubuntu or Debian, in a terminal:

```sh
sudo apt-get install -y git cmake g++ libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1-mesa-dev
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
cmake --install build --prefix "$HOME/ppostudio"
export PATH="$HOME/ppostudio/bin:$PATH"
```

## Windows

Install [Git](https://git-scm.com), [CMake](https://cmake.org/download/) and [Visual
Studio](https://visualstudio.microsoft.com) with *Desktop development with C++*. In the
installer of CMake, keep the choice that adds it to `PATH`. Then open a new PowerShell, so that
it knows the programs you just installed:

```powershell
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build
cmake --build build --config Release --parallel 4
cmake --install build --config Release --prefix "$HOME/ppostudio"
$env:Path = "$HOME\ppostudio\bin;$env:Path"
```

## Check that it works

This must print the list of its commands:

```sh
ppokit-run --help
```

The last line of the installation lets this terminal find the programs. **It is forgotten when you close the terminal**: type it again
in each new one, or keep it for good, once:

- on Linux: `echo 'export PATH="$HOME/ppostudio/bin:$PATH"' >> ~/.bashrc`
- on Windows, in PowerShell, then open a new terminal:

  ```powershell
  [Environment]::SetEnvironmentVariable("Path", "$HOME\ppostudio\bin;" + [Environment]::GetEnvironmentVariable("Path", "User"), "User")
  ```

## Watch an AI learn, at once

```sh
ppokit-studio
```

Click **Watch an AI learn**. It learns Pong in a few seconds, and then it plays. Nothing else to build.

## Something goes wrong

| You see | Do this |
|---|---|
| `CMake 3.21 or higher is required` | your system has an older CMake: take the one of [cmake.org](https://cmake.org/download/) |
| the build stops on a missing `X11` or `GL` header | run the `apt-get` line above again. Without a screen, add `-DPPOSTUDIO_BUILD_DESKTOP=OFF` to the first `cmake` line |
| `ppokit-run: command not found`, or *not recognized* | type the `PATH` line again in this terminal |
| another message | [Troubleshooting](https://benoitfragit.github.io/ppostudio-production/manual.html?page=guides/troubleshooting) |

## Build options

Add an option to the first `cmake` line, for example `-DPPOSTUDIO_BUILD_TESTS=ON`.

| Option | Default | Builds |
|---|---|---|
| `PPOSTUDIO_BUILD_DESKTOP` | ON | `ppokit-studio` and `ppokit-viewer` (ImGui, raylib) |
| `PPOSTUDIO_BUILD_DISTRIBUTED` | ON | `ppokit-worker` and `ppokit-run computers`: [several computers](reference/computers.md) (libsodium) |
| `PPOSTUDIO_BUILD_GAMES` | ON | the included [Pong example](../examples/pong), and installs the other examples |
| `PPOSTUDIO_BUILD_TESTS` | OFF | unit and integration tests; run them with `ctest --test-dir build --output-on-failure` |
| `PPOSTUDIO_BUILD_FUZZERS` | OFF | with the tests and Clang, `ppokit-fuzz`: [look for files that break a reader](reference/fuzzing.md) |
| `PPOSTUDIO_WARNINGS_AS_ERRORS` | OFF | nothing more, but stops at the first warning of the compiler |
| `PPOSTUDIO_COVERAGE` | OFF | with the tests and GCC or Clang, [count the lines that they run](reference/code-checks.md#coverage) |
| `PPOSTUDIO_BUILD_DOCS` | OFF | these pages and the C++ reference as HTML (needs Doxygen), in `share/doc/PPOStudio/html` |

The usual choices have a name, in [CMakePresets.json](../CMakePresets.json): `release`, `tests`, `debug`, `headless` (no window)
and `coverage`.
Visual Studio and Visual Studio Code list them. In a terminal, for example:

```sh
cmake --preset tests
cmake --build --preset tests --parallel 4
ctest --preset tests --parallel 4
```

Each one builds in its own folder, such as `build-tests`. `ctest --preset tests -L Studio` runs the tests of one product: `PPOKit`,
`Studio`, `Tools`, `Viewer`, `Distributed`, or `tests` for those that cross them.

The CI checks Windows x64 with MSVC, and Linux with Clang, and with GCC in 64 bits and in 32 bits (without the desktop programs).
The packages to download are also built and tried in 32 bits on Windows, and with the desktop programs in 32 bits on Linux.

What the installation folder holds:

| Folder | Content |
|---|---|
| `bin/` | the programs and `ppokit_graph_network` |
| `include/`, `lib/` | the public C++ headers, the static libraries and the [CMake package](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/cmake-package) |
| `share/PPOStudio/examples/` | the examples of the tutorials; `pong` is ready to train |
| `share/doc/PPOStudio/` | licences, third-party notices, and `html/` when it was built |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
