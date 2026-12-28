# The audit

[Documentation](../README.md) › Reference

What is checked on the package that people download, just before it is published. When a check fails, nothing is published.
It adds to the tests, which look at the parts of PPOStudio from the inside.

## The checks

| Name in `quality.json` | What must be true |
|---|---|
| `reference:Stable-Baselines3` | from the same weights and the same steps, PPO, DQN and SAC move the weights as the unmodified code of [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) does, and the copy of a teacher as the behavioural cloning of its companion [imitation](https://github.com/HumanCompatibleAI/imitation) |
| `reference:PyTorch` | the same for what it does not offer: each network block, the memories, double targets, the squared loss, the options of SAC, both losses of the copy of a teacher and MAPPO, against formulas written apart with the layers, derivatives and Adam of PyTorch |
| `mistakes` | twelve known mistakes, four of them in SAC and four in the copy of a teacher, put on purpose in the reference, are seen: a comparison that cannot fail proves nothing |
| `export` | the exported C file compiles without a warning and takes the same decisions as the network |
| `reproducibility` | the same seed gives the same model to the last bit, with any number of threads, with or without AVX |
| `altered_model` | `train`, `eval`, `play` and `export` refuse a model changed after its save |
| `kills` | a training killed at random moments while it saves goes on from its last save |
| `damaged_files` | a damaged file is refused, without a crash or an endless run: those of a project, of its training, and the demonstrations |
| `memory` | a long training does not take more and more memory |

The distance to a reference is the gap between the two sets of weights after an update, divided by the length of that update. Rounding
leaves about 2e-6, and up to 1e-5 for the targets of SAC, which move little; the limit is 1e-4, and the smallest of the mistakes gives
1e-2.

SAC draws the steps it learns from and the noise of its actions while it learns. The generator saved in the training file gives the
same draws to both references. In Stable-Baselines3, only its two sources of random numbers are replaced: none of its formulas is.
Its two networks of values, their two targets and the temperature are compared as well as the policy.

For the copy of a teacher, both read the same file of demonstrations: a comparison also covers its reading, the bounds of the commands and the
episodes kept aside. The lines of each minibatch come from the saved generator.

## What it does not say

- It audits the 64-bit Release package for Linux. The others are used by [try_package.py](../../packaging/try_package.py), not audited.
- It opens neither the Studio nor the viewer.
- A right update is not a good agent: the public games of
  [the benchmark](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/benchmarks) answer that.
- It is our own audit, with known references. It is not a certification.

## Run it

```sh
python3 -m venv audit && audit/bin/pip install -r tests/audit/requirements.txt
audit/bin/pip install --no-deps imitation==1.0.1
audit/bin/python tests/audit/audit.py "$HOME/ppostudio"
```

The folder is an unpacked SDK package for Linux, or the prefix of `cmake --install`. It takes about a minute and a half, and needs a C
compiler. The CI runs `--short` on each pull request ([ci.yml](../../.github/workflows/ci.yml)), and all of it before a publication
([packages.yml](../../.github/workflows/packages.yml)).

`audit/bin/python tests/audit/reference.py` needs no package. It compares the two references of SAC with each other: they must agree,
and differ once one of them holds a mistake.

| File | Role |
|---|---|
| [audit.py](../../tests/audit/audit.py) | runs the checks and writes `quality.json` |
| [reference.py](../../tests/audit/reference.py) | the comparisons with Stable-Baselines3 and PyTorch, and the C export |
| [program.py](../../tests/audit/program.py) | the programs killed, given damaged files, or run for long |
| [engine.py](../../tests/audit/engine.py) | calls the network library through its public C functions |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
