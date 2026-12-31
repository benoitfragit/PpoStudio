# Project generator tests

The build runs `ppokit-new` once per project under `<build>/tests/scaffold/`: one for each
template, and `ship`, written around its own `task.json` (`--task`), whose game is empty.
The environment and viewer tests compile those generated sources directly.
The generated `CMakeLists.txt` is run by the `PPOKitScaffoldBuildsAlone` tests: their
setup, `PPOKitInstalled`, builds what an incremental build left out and installs the build
under `<build>/tests/installed/`; they then build a new project of each template from its
own folder with the lines `ppokit-new` prints (not on Windows).
The separate [Pong example](../../../examples/pong) has its own task contract and
is built from its source directory.

Each reference directory contains two files.

- `task.json` supplies the task namespace and layout at CMake configuration time,
  before the generator is available.
- `files.sha256` records the reviewed output, including hidden files and relative
  paths. The comparison normalizes CRLF to LF and checks the task contract too.

Run `ctest --test-dir build -R 'Scaffold|Watchable|NextSteps' --output-on-failure`
after building. For an intentional template change, review the generated files
first. Update the corresponding task contract if it changed. To refresh a manifest
from a clean LF build on Linux, run the following from the repository root,
substituting `reach`, `pong_template`, `team`, `memory` or `ship` for the project name.

```sh
name=pong_template
(cd "build/tests/scaffold/$name" && find . -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum) \
  > "tests/fixtures/scaffold/$name/files.sha256"
```

Rebuild and run the checks again. Commit only the reference data.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
