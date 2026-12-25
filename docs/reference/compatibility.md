# Compatibility promise

[Documentation](../README.md) › Reference

What a new version of PPOStudio may change in your projects, and what it never changes.

## Bit-identical defaults

Every option added since the first release is off unless you
write its key. A project that sets none of them trains to the same checkpoint bytes, the
same journal and the same replays as before. The number of threads (`--threads`) and the
batch size of the engine change the speed and nothing else. A test compares the identity
and the numbers of the fixture networks with their recorded values.

## File formats are versioned

Every file starts with its schema (`ppokit.project/1`,
`ppokit.task/1`, `ppokit.graph/2`, `ppokit.train/1`, `ppokit.eval/1`, `ppokit.artifact/1`
for checkpoints, ...; the full list is in [Project files](project-files.md)).
A file of another version is refused with a message, never misread.

A checkpoint records the task and the network it was trained for. Loading it with another
task or network is refused, and the message says what changed.

## Binary interfaces are numbered

Environment ABI 8, network ABI 6, view ABI 2,
component ABI 1. A library built for another number is refused with "rebuild it"; nothing
is loaded on a guess. Rebuilding your library against the new headers is enough.

## C++ headers

A program written for 1.x compiles with every later 1.x, whichever installed header it includes. A header that stops being
[public](cpp-api.md#public-headers), or a name it only passed on, leaves in a major version, not before.

## Not promised

Results are deterministic on one machine and one build. Another compiler
or math library may change the last bit of `tanh` or `exp`, and so the trained weights.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
