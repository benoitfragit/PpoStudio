# Export a trained actor from Studio

[Documentation](../README.md) › Reference

Open the trained project and go to **Evaluation**. The button names the agent it exports: **Export BEST**, or
**Export LATEST** while there is no BEST. Its small arrow chooses the other one. Press the button, then **C99**.
No training or evaluation starts.
Studio uses the project files saved on disk. Save your changes first if they should be included.
A policy is read once: a training that saves another one meanwhile does not change the export.

1. The agent is the one of the button. Change it here if needed: **BEST** is the one of the first suite with a best
   agent in file name order, then the HISTORICAL_BEST of `models.json`, **LATEST** the last save, and **Policy file** a
   snapshot. A relative path starts in the project folder.
2. Choose a destination. For a Pong demo, enter `paddle` as the file name and `pong` as the C prefix.
   The prefix uses lowercase letters, digits and underscores. Start with a letter.
3. Optionally select **Compile and run it here**. Its tooltip names the compiler.
   Studio looks for cc, GCC or Clang on PATH and also supports cl in a Visual Studio developer shell.
4. Click **Check compatibility**. The same `ppokit-run export` as in a terminal checks the selected
   policy and writes into a temporary directory. If anything fails, read the message, open **Details** for the rest, and retry.
   **Cancel** stops the subprocess and discards the temporary output.
5. Click **Save files** and then **Open folder**. Studio checks the three temporary files against
   their original SHA-256 digests before saving. If one changed, repeat **Check compatibility**.
   If a name is taken, choose **Edit** to change the name or folder. A newer training save leaves
   the checked copy alone. Use **Edit** and repeat the check to switch snapshots.

The equivalent terminal commands for LATEST, run from the project folder, are

```sh
ppokit-run export --project . --model LATEST --output export/paddle.h --name pong
cd export
cc -std=c99 -ffp-contract=off -fno-builtin paddle_test.c -o check -lm
./check
```

The report `paddle_report.md` lists memory, operations and the tested decisions. Check the decision
count. A test with zero replayed decisions checks refusals only. Test again with the target compiler.
The header is self-contained. In a single C translation unit for the Pong demo use

```c
#define PONG_IMPLEMENTATION
#include "paddle.h"

int main(void)
{
    pong_state state;
    float observation[PONG_OBSERVATION_SIZE] = {-0.6f, 0.5f, -0.5f, -0.9f, 0.0f};
    float action[PONG_ACTION_SIZE];
    pong_reset(&state);
    return pong_act(&state, observation, action) == PONG_OK ? 0 : 1;
}
```

Keep a separate state per agent and reset it at each episode. Feed the original observation layout.
The deterministic actor is exported. A network using external component blocks is refused by the generator.
A `dynamic_range` block computes in `double`, as the training does. The decision returns `PREFIX_BAD_INPUT` when a
minimum is not below its maximum or when a float cannot hold the result.

Studio requires three unused names and a destination supporting hard links, such as NTFS or ext4.
Use a local folder first for removable media without hard links. Local verification also needs
permission to execute there. In a terminal, `export` replaces its own files when you export again. It
refuses to replace a file that it did not write, unless it is empty: move that file, or choose
another `--output`.
Studio adds no SDK, model, project or command-line format change.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
