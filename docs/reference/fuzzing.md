# Damaged files and sanitizers

[Documentation](../README.md) › Reference

A file may be cut by a full disk, edited by hand, or come from someone else. PPOStudio must read it or refuse it with a sentence, and never
crash, wait for ever or fill the memory. Here is how this is checked, and what to do when a check fails.

## What is checked, and when

| Check | What it does | When |
|---|---|---|
| `PPOKitFuzzTests` | gives each reader sound files, then tens of thousands of damaged ones, the same at each run | each pull request, on Linux, in 32 bits and on Windows |
| `PPOKitPythonGames` | games in Python that give anything: text, nothing, infinities, rows of the wrong size | each pull request |
| `damaged_files` of [the audit](audit.md) | the installed programs, given damaged projects | each pull request, and more before a publication |
| [robustness.yml](../../.github/workflows/robustness.yml), fuzzing | libFuzzer looks for the contents that reach new code, with AddressSanitizer and UndefinedBehaviorSanitizer | each new version, each change of the libraries, and on demand |
| [robustness.yml](../../.github/workflows/robustness.yml), sanitizers | all the tests with AddressSanitizer, then with ThreadSanitizer | each new version, each change of the libraries, and on demand |

To start the last two by hand: **Actions**, **Robustness**, **Run workflow**.

## The targets

A target is one reader, and what it promises. The files are in [tests/fuzz](../../tests/fuzz).

| File | Targets | Promises, besides a clean refusal |
|---|---|---|
| [project_targets.cpp](../../tests/fuzz/project_targets.cpp) | the files of a project, curricula, demonstrations | a refused state leaves the curriculum as it was; accepted demonstrations are finite and complete |
| [record_targets.cpp](../../tests/fuzz/record_targets.cpp) | journals, history, live frames, replays, X-rays | a frame holds the values it announces |
| [studio_targets.cpp](../../tests/fuzz/studio_targets.cpp) | what Studio opens, edits and reads from the programs | saved twice, a network is the same file; undo undoes; the training reads what Studio writes |
| [learner_targets.cpp](../../tests/fuzz/learner_targets.cpp) | `resume_*`: a damaged training file; `learn_*`: a network nobody drew. PPO, LSTM, DQN, SAC, MAPPO, and the copy of a teacher for `resume_` | a refused file leaves the learner as it was; actions are finite; saved and read again, a learner plays the same |
| [distributed_targets.cpp](../../tests/fuzz/distributed_targets.cpp) | what [another computer](computers.md) sends: messages, lists of files, greetings, shared rollouts, episodes played, trials and their folders; the files that keep the others | an accepted path stays in its folder; nobody comes in without the code; a message is written as it was read |
| [learner_targets.cpp](../../tests/fuzz/learner_targets.cpp) | `segment_*`, `snapshot_*`: the damaged messages of a learner and its collectors, sealed again so that their digest does not refuse them first. PPO, LSTM, MAPPO | a refused message changes nothing; an update that fails after an accepted one saves the last completed one; a collector plays the same after any other snapshot |

A target whose sound files are refused fails: its damaged ones would all be refused for the same reason, and prove nothing.

## A failure of PPOKitFuzzTests

It names the target and the number of the content. This runs it again, alone:

```sh
build/tests/fuzz/PPOKitFuzzTests --target suite --from 2042 --tries 1
```

`--tries 100000` goes further than the test does.

## Look for new contents

It needs Clang and its libFuzzer (`sudo apt-get install clang libclang-rt-18-dev` on Ubuntu 24.04).

```sh
flags="-g1 -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined"
cmake -S . -B build-fuzz -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  "-DCMAKE_C_FLAGS=$flags" "-DCMAKE_CXX_FLAGS=$flags" -DPPOSTUDIO_BUILD_TESTS=ON -DPPOSTUDIO_BUILD_FUZZERS=ON -DPPOSTUDIO_BUILD_DESKTOP=OFF
cmake --build build-fuzz --target ppokit-fuzz
tests/fuzz/campaign.sh build-fuzz/tests/fuzz/ppokit-fuzz 60 campaign
```

This gives 60 seconds to each target. Add names at the end to choose them. What breaks a target is kept in `campaign/broken`; to run one again:

```sh
PPOKIT_FUZZ_TARGET=suite build-fuzz/tests/fuzz/ppokit-fuzz campaign/broken/suite/crash-...
```

Correct the reader, and add the content to its unit test: the campaign may not find it again.

## Add a reader

Add a function and a line to the table at the end of one of the five files: its name, the function, sound contents and the number of tries.
Sound contents come from the examples when they hold such files, else from the program that writes them, else from
[tests/fuzz/seeds](../../tests/fuzz/seeds).

## What it does not say

A campaign that finds nothing does not prove that there is nothing to find. Three targets accept every content (`history`,
`journal_followed`, `studio_console`): only a crash, an endless read or too much memory can break them. The windows of Studio and of the
viewer are not given damaged input here: only what they read is.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
