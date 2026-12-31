# The download packages

People download PPOStudio from [its website](https://benoitfragit.github.io/ppostudio-production/), without the sources.
[packages.yml](../.github/workflows/packages.yml) makes sixteen archives: the **runtime** (the programs and three ready examples) and
the **SDK** (the runtime, plus what a game in C++ needs), for Windows and Linux, in 64 and 32 bits, Release and Debug.

The runtime also serves the second computer ([several computers](../docs/reference/computers.md)): `ppokit-worker` needs `ppokit-run` and the network
library beside it, already a large part of the archive. One package for both computers, rather than another one to choose.

## Publish a version

1. Put the version in `CMakeLists.txt` and its notes in `docs/releases/<version>.md`, and merge.
2. Push the tag `v<version>` on `main`.

The workflow builds the archives, uses each one on a machine without the sources, [audits](../docs/reference/audit.md) the SDK, puts
them in a release of `ppostudio-production`, then replaces the results of the audit and the catalog on the website. When a check
fails, nothing is published. It needs the secret `PPOSTUDIO_PRODUCTION_TOKEN`: a fine-grained
token with *Contents: read and write* on `ppostudio-production` alone. When it expires, the first job says so.

Before that, a pull request that changes the packaging tries the eight Release archives, and *Run workflow* tries the sixteen. Neither
publishes.

*Settings > Releases > Enable release immutability* of `ppostudio-production`, turned on before the tag, locks the files of each new
release: nobody can replace them, and `gh release verify-asset v<version> <file> --repo benoitfragit/ppostudio-production` proves that
a file is the published one. The publication checks the SHA-256 of what GitHub holds first, since nothing can be corrected afterwards.

If the last job fails, choose *Re-run failed jobs* within 14 days: it publishes the same archives. *Re-run all jobs* would build others,
which a version already published refuses.

## Files

| File | Role |
|---|---|
| [Package.cmake](../cmake/Package.cmake) | `PPOSTUDIO_PACKAGE=ON`: no debug information, no symbol table, no path of the machine, optimised code in Debug too |
| [package.py](package.py) | makes the archives of one build, and refuses one that shows more than it should |
| [sbom.py](sbom.py) | writes `share/doc/PPOStudio/sbom.spdx.json` in each archive: the components, their versions and licences, in SPDX 2.3. A dependency it does not know stops the packaging |
| [try_package.py](try_package.py) | uses an archive as a newcomer does |
| [test-two-computers.cmd](test-two-computers.cmd) | in the Windows runtime: a double click starts [`computers check`](../docs/reference/computers.md#try-two-computers) |
| [pong.md](pong.md) | the `README.md` of the Pong example in the archives |
| [audit.py](../tests/audit/audit.py) | audits the SDK, and writes the `quality.json` that the website shows |
| [publish.py](publish.py) | gives them to `ppostudio-production` |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
