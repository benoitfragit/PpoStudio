# PPOStudio, technical documentation

These pages are for those who change PPOStudio. The user documentation is on [the website](https://benoitfragit.github.io/ppostudio-production/manual.html), and only there.

| You look for | Read |
|---|---|
| how it works: programs, engine, entry points | [Architecture](architecture.md) |
| how the work is shared between several computers | [Several computers: architecture](distributed-architecture.md) |
| how to build it, and the options | [Build from the sources](install.md) |
| where things are in the sources | [Repository layout](reference/repository.md) |
| how to add a learning algorithm, and how the processor is used | [Algorithms and computation](reference/algorithms.md) |
| a value read with limits that move, as the speed of an aircraft | [Dynamic range](reference/dynamic-range.md) |
| stage rules, rehearsals and saving a plan | [Curriculum editor](reference/curriculum-editor.md) |
| opponent contracts and a first match with Duel | [Self-play](reference/self-play.md) |
| team activity and shared gradients in Starteam | [MAPPO diagnostics](reference/mappo-diagnostics.md) |
| checking and saving a trained actor | [C99 export](reference/export-c99.md) |
| exchanging an actor with another runtime | [ONNX import and export](reference/onnx.md) |
| training on two computers in two minutes, `ppokit-worker`, `ppokit-run computers` and its JSON lines | [Several computers](reference/computers.md) |
| what is checked before a version is published | [The audit](reference/audit.md) |
| how damaged files are tried, and the sanitizers | [Damaged files and sanitizers](reference/fuzzing.md) |
| the format, clang-tidy, and which lines the tests run | [Style, static analysis and coverage](reference/code-checks.md) |
| what works today, and the known limits | [Current state](PROGRESS.md) |
| what changed in each version | [Releases](releases) |
| how the packages are made and published | [The download packages](../packaging/README.md) |
| the rules before a change | [Contributor contract](../AGENTS.md) |

## Change a user guide

The guides are the files of `site/manual/` in
[ppostudio-production](https://github.com/benoitfragit/ppostudio-production). When a change of PPOStudio alters what a guide says, open
a second pull request there.

The CI types the code of three guides as a reader does, from the text of the website: when both must change, merge the guide first.
Try its new text here before, from a clone of the website:

```sh
PPOSTUDIO_GUIDES=../ppostudio-production/site/manual python3 tests/from_scratch_guide.py --prefix "$HOME/ppostudio"
```

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
