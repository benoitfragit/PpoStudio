# Style, static analysis and coverage

[Documentation](../README.md) › Reference

Three tools that inform and refuse nothing. On Ubuntu 24.04:

```sh
sudo apt-get install clang clang-format clang-tidy lcov
```

What does refuse a change is the warnings of GCC and of Clang, and the tests: see `PPOSTUDIO_WARNINGS_AS_ERRORS` in
[the build options](../install.md#build-options).

## Format

[.clang-format](../../.clang-format) and [.editorconfig](../../.editorconfig) describe the style that the files already have. This shows
the lines of your branch that differ from it, and only these:

```sh
python3 tests/format_diff.py
```

The CI writes the same text in the summary of its Clang job. Keep a line as you wrote it when it reads better so, and do not format whole
files: nobody could see any more what the change does.

## clang-tidy

[.clang-tidy](../../.clang-tidy) keeps the checks that find real defects here, and says why the others are left out. On the files that you
change:

```sh
cmake --preset tests -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -B build-tidy
clang-tidy -p build-tidy PPOKit/src/eval/best_store.cpp
```

A finding is a question, not a defect: [the contributor contract](../../AGENTS.md#evidence-before-conclusions) says what proves one.

## Coverage

It shows which lines of [PPOKit](../../PPOKit) and [Distributed](../../Distributed) no test runs. The preset `coverage` builds without the
desktop programs, and counts our code only, not our dependencies:

```sh
cmake --preset coverage
cmake --build --preset coverage --parallel 4
ctest --preset coverage --parallel 4
lcov --capture --directory build-coverage --output-file build-coverage/coverage.info --parallel 4 \
  --rc branch_coverage=1 --filter branch --ignore-errors unused,mismatch \
  --include "$PWD/PPOKit/*" --include "$PWD/Distributed/*" --exclude '*/tests/*'
sed -i '/^BRDA:[0-9]*,e/d' build-coverage/coverage.info
genhtml build-coverage/coverage.info --branch-coverage --output-directory build-coverage/html
```

`sed` takes away the branches that an exception would take out of each call, which no test can all run. The tests take about fifteen
minutes on four cores. To count again after a change, first delete the counters: `lcov --zerocounters --directory build-coverage`.

A line that runs is not a line that is checked: coverage only shows where a test is missing.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
