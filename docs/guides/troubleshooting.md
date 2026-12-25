# Troubleshooting

[Documentation](../README.md) › Guides

Real messages, what causes them, and the fix. Messages of `ppokit-run` start with
`ppokit-run:`; the same text appears in the Studio's Console, and the Studio's status line says
the cause in plain words. Paths are shortened.

## Finding the project and its libraries

**`<dir> is not a PPOKit project: it has no project.json`**
`--project` points to the wrong folder. Give the folder that holds `project.json`.

**`the project 'mypong' is not built yet: its library mypong_environment is not beside project.json.`**
The project has C++ sources and was never built, or the library was removed. The message ends
with `Build it:` and three lines, with your own folders: copy them into a terminal
(PowerShell on Windows).

```sh
cd "/home/you/agents/mypong"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/home/you/ppostudio"
cmake --build build --config Release
```

In the Studio, the Overview says **Not built yet** and links to the `README.md` of the
project, which has the same lines; Train, Evaluate and Play stay dimmed until the build is done.

**The message says `Build it from the folder above` instead of the three lines**
The project was made by an older `ppokit-new`: its `CMakeLists.txt` has no `project(` line and
does not build alone. In the folder above, write this `CMakeLists.txt`, then run the two
`cmake` lines there:

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyProjects LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)
add_subdirectory(mypong)
```

New projects accept that way too, for several projects in one build.

**`ppokit-studio` or `ppokit-viewer` stops at once after `GLFW: Failed to initialize`**
The computer shows no screen to the program (a remote terminal, a container) or its graphics driver has no
OpenGL 3.3 (some virtual machines). Install the driver of the graphics card, or stay in the terminal:
[`ppokit-run`](../reference/cli.md) needs no window.

**`ppokit/runtime/collector.hpp: No such file or directory`** (or another `ppokit/` header)
The project was written for PPOStudio 1.x, which also installed the headers of the learning engine. A game replaces this line by
`#include "ppokit/runtime/step_outcome.hpp"`; [From 1.x to 2.0](../reference/compatibility.md#from-1x-to-20) lists the others.

**`Could not find a configuration file for package "PPOStudio" that is compatible with requested version "0.7"`**
The project names a version of PPOStudio that is not the one installed. In its `CMakeLists.txt`, remove
the number: `find_package(PPOStudio CONFIG REQUIRED)`. Then build again.

**`environment library 'mypong_environment' not found in the project folder nor among the libraries of the build`**
The same, for a project without `CMakeLists.txt`: build its task library your own way and
put it beside `project.json`.

**`network.json: components[0]: mypong_visualiser: component library not found; looked for: ...`**
The environment was built but not the visualiser of a template project (a build of one
target, or a build that stopped). Build the whole project. In the Studio, the
Network page shows `<name>_visualiser: component library not found` until then.

## Libraries that do not match

**`the environment (mypong), the networks (mypong) and task.json do not have the same sizes or agents: rebuild the libraries`**
`task.json` changed (a field added or removed) after the libraries were built. Rebuild.

**`.../mypong_environment.so: compiled task contract differs from task.json`**
Same cause, when the sizes still match but names or order changed (a field renamed).
Rebuild.

**`...: environment ABI 7, this program reads 8: rebuild it`** (network, view and
component libraries say the same)
The library was built against another PPOStudio version. Rebuild it against the installed
headers.

**You changed `task.hpp`, built again, and nothing changed.** Projects that `ppokit-new` 0.7.0
or older made from the `pong`, `team` or `memory` template copy their libraries beside
`project.json` only when the visualiser is rebuilt too: after a change of the game alone, the old
library stays. Build with `cmake --build build --clean-first`, or once and for all replace the
`add_custom_command` at the end of the project's `CMakeLists.txt` with the `add_custom_target`
that a new project has today.

## Checkpoints that do not match

**`learner load: latest.ppokit: cannot be loaded: trained for another network: the same blocks with other widths, settings or wiring. Train a new model, or go back to the files it was trained with.`**
`network.json` changed in a way that changes the weights (here an `mlp` width). Start over
with `ppokit-run train --fresh` (the former run is archived), or restore the old
`network.json`. `eval` and `play` say the same with `policy: policy.ppokit: ...`.

A checkpoint trained with another environment `"contract"` is refused for the same reason;
[`ppokit-run transfer`](../reference/cli.md#transfer) makes it the starting point on purpose.

**`PPOKit curriculum: saved state belongs to another curriculum plan`**
`curriculum.json` changed after the checkpoint was saved (a threshold, a window, a stage): the
progress of the curriculum no longer applies. The message ends with the way out: `ppokit-run
train --restart-curriculum` keeps the trained agent and starts the curriculum again at the stage
the training had reached (`--curriculum-stage NAME` starts at another one). The Studio's Train
does it after you change the curriculum, and says so.

**`The curriculum is completed: nothing is left to train`**
Every stage of `curriculum.json` is passed, so `train` has nothing to continue (exit code 0).
Change a stage (a stricter rule, a new stage at the end), or train with `--no-curriculum`. The
Studio starts nothing then and says "Curriculum completed: nothing left to train. Change a stage
or switch off "Use a curriculum" to train further."

**`cannot acquire training writer lock in .../checkpoints`**
Another training runs on this project (from a terminal or the Studio). Wait for it or stop
it. The Studio says "This project is busy in another window or a terminal: wait for it to end, or
stop it there." `timeline` says: `a training run holds this project (...): it thins the learning
history while it trains. Build the timeline once it has stopped`.

## Command line

**`no evaluation suite 'nope' in mypong/eval`**
`--suite` or `--until-passed` names a suite that does not exist. The name is the `"suite"`
key inside the file (`mypong_validation`), not the file name.

**`suite 'mypong_confirmation' does not run during training: give it "during_training": {"every_updates": N}`**
`--until-passed` needs a suite that runs during training. Use the validation suite, or add
the key.

**`.../checkpoints/history has no snapshot: train with --history-every N to keep the learning history`**
`timeline` needs a history. Train again with `--history-every N`.

**`Learning history: the snapshot of update N is kept, but the history could not be thinned and indexed: ...`**,
**`The learning history could not be tidied at the resume (snapshots beyond update N may remain): ...`**
A file of `checkpoints/history/` could not be removed or written (on Windows, another
program, such as an antivirus scanner, held it). The training goes on: the history is a
convenience. The next snapshot or resume tidies it again. Until then `history/index.json`
may be out of date: `timeline` and the Time machine both notice it (it lists other
snapshots, or a policy is newer than it) and read the snapshot folders instead, so a
timeline built from them is not reported outdated. A run stopped while it replaced a
snapshot is completed by the next snapshot or resume: the new snapshot takes its place.

**`...: cannot atomically replace '.../latest.ppokit' (...); '.../latest.ppokit' is gone, its new content is kept in '.../latest.ppokit.tmp.<process>.<n>'`**
Windows only, rare: the replacement removed the former file, then could not give the new one
its name (an antivirus scanner held it for more than two seconds). Nothing is lost: the
temporary named in the message is the complete new file. Rename it to the name the message
gives (`latest.ppokit` here) once the scanner lets go, then resume.

**`cannot rename .../timeline/<suite> to .../timeline/.replaced-<suite>`**
On Windows, a program (the viewer playing one of its replays) holds a file of the former
timeline. Close it and build the timeline again: the former one is still in place.

**`no BEST policy yet in ./checkpoints/best`** (ends with `for suite 'mypong_confirmation'` when
the BEST of one suite is asked)
`--best` (or `export --model BEST`) before any BEST exists. A BEST appears when a suite
that declares `"best"` passes. Use the latest policy (the default) instead. In the Studio,
Evaluate and Play are dimmed then and say so: choose LATEST in Launch settings.
A suite that keeps no BEST of its own is evaluated with the one BEST of the project
(`Model BEST of 'mypong_validation'  ...`): this message means the project has none at all.

**`suite 'smoke' keeps no BEST and several suites have one ('a', 'b')`**
`--best` on a suite without a `"best"` section, in a project where several suites have a BEST:
`ppokit-run` does not choose one for you. Evaluate one of them (`--suite a`), or name the file
(`--policy checkpoints/best/policy.ppokit`). The Studio says "Several tests have a BEST agent
('a', 'b'): choose LATEST in Launch settings."

**`no policy at ./checkpoints/policy.ppokit`**
`eval` or `play` before any training: there is no agent yet. Train first. In the Studio, Evaluate
and Play are dimmed until a training has saved an agent.

**`--history-keep requires at least 2: the first and the newest snapshots are always kept`**,
**`choose one of --fresh and --resume`**, **`--updates and --until-update both say when to stop: give one`**,
**`--xray goes with --replay: the X-ray is recorded beside the replay`**
The command line contradicts itself; the message says what to keep.

**`--max-seconds requires a positive 64-bit integer: '0.5'`**
`--max-seconds` takes whole seconds.

**`X-ray policy SHA-256 mismatch`**

The selected policy file differs from the one recorded. Training may have replaced
LATEST. Point [xray-shift](../reference/cli.md#xray-shift) at the original policy file or record
a new X-ray with the current policy. An equal update number alone is insufficient.

**`X-ray reference action or logits mismatch`**

The actor did not reproduce the selected decision exactly. Check that the task,
graph, training settings and inference build match the recording. The command
withholds the shifted probabilities when it cannot reproduce the baseline.

## Files

**`training.json: ppo.epocs: unknown PPO parameter (did you mean 'epochs'?)`**
A typo. Every file refuses unknown keys and names the faulty one.

**`training.json: invalid JSON: [json.exception.parse_error.101] parse error at line 3, column 12: ...`**
The file is not valid JSON (a comma too many, a missing quote); the message gives the line. In the
Studio the page of that file shows the message instead of its form: fix the file and save it, the
page reads it again by itself.

**`network.json: actor.nodes.trunk.type: unknown block type 'mlpp' (types: input, dense, mlp, ...)`**
A wrong block type; the message lists the valid ones ([Network blocks](../reference/blocks.md)).

**`PPOKit embedding 'kind': feature 1 of its input holds 3.000000, expected the number of a category: ...`**
The environment writes a value that is not a category number, or the group is normalized.
Fix what the environment writes; do not normalize a group read by an `embedding`.

## Training

**`Update 42 failed: ...` then `The learner undid it. The last good state, update 41, is saved as a save at that update would have saved it: train --resume restarts from that saved state ...`**
A loss, gradient or value became non-finite. The update was undone and the project holds
exactly what a save at update 41 holds (learner, policy, environment states, curriculum,
reward weights; no journal line for update 42). Lower the learning rate, check the scale of
the rewards (`ppokit-run rewards`), consider `max_gradient_norm`; then resume:
`train --resume` restarts from update 41's saved state, drops the failed rollout, and is not
bit-identical to a run that never failed ([cli](../reference/cli.md#train)).

**It trains but does not learn.** Follow [My agent does not learn](why-not-learning.md). In
short: Read the verdicts of the report or of **Training → Progress** in the Studio, and the
reward analysis: [PPO step by step, section 6](../tutorials/ppo-step-by-step.md#6-when-it-does-not-learn).

**I changed a reward weight in `task.json` and nothing changed.** The weights are compiled
into the environment library, and a resumed run keeps the ones it was trained with. In the Studio,
change the weight in **Environment → Task**: the next Train takes it, without a rebuild. From a
terminal, give it to the run: `train --reward-weights FILE` (`{"Channel": weight}`), which is what
the `weights` variants of `sweep` use. During a training, **Training → Progress → Rewards** changes the weights live.

**`sweep` ranks every configuration the same.** Without `rank_by`, a sweep ranks by the
suite's own goal (its first `"best"` criterion, else its first gate); `success_rate` is the
share of episodes that *terminated*, which every Pong episode does. Name the metric you care
about, built-in or of the task: `"rank_by": "success.rate"`.

**`tune` says "Your current settings stay" although a candidate ranks first.** Its lead is
not larger than the noise of the seeds (the margin in `summary.json`: the spread of the
seeds pooled over the finalists, raised for the number of candidates tried, and at least
one episode of the suite for a rate): with this budget the search cannot tell it from
noise. Raise `--budget-updates` or `--seeds`, or add episodes to the suite. With two seeds
the spread is itself uncertain, so the margin is wide (a factor of 6.6 to 11.8 standard
errors): three or four seeds narrow it a lot.

**`tune --seeds is at least 2`.** With one seed per candidate the noise cannot be measured,
so no candidate could ever replace the current settings: the search is refused before it
starts. Use `--seeds 2` or more.

**`tune` or `sweep`: "another search or sweep is running on ...".** Another process holds
that folder (a search in the Studio or another terminal). Wait for it to end or stop it; the
lock goes with the process, even a crashed one, so there is nothing to delete.

**`tune` or `sweep`: "cannot lock ... for this search or sweep (...)".** The folder's lock
file cannot be created or opened; the system's reason is given (no right to write there, a
read-only disk, a folder named `.ppokit-writer.lock`). Make the folder writable.

**`tune --apply`: "... changed since the search".** The winner was measured on another
`training.json`, `task.json`, `network.json`, `project.json`, curriculum file, environment
library (a rebuild changes it) or suite than the project has now. Run `ppokit-run tune`
again on the project as it is.

**`tune` or `sweep`: "stopped at update 40 of 90 (a time limit)".** The training ended
before its budget without an error and without completing its curriculum: a stage's
`max_seconds` ran out. Such a run is a failed seed. Raise the stage's `max_seconds` or search
with a smaller budget. A run whose curriculum *completed* is not a failure: it says
"curriculum completed at update 40 of 90, evaluated there" and is scored where it ended.

**`tune`: "the run ... could not be carried out: ... the search stops here".** Something
outside the training failed: the copy of the project, a file of the search, or a training or
an evaluation that the system ended (exit code 137 is a kill, often for lack of memory with
a large `--parallel`; a code above 128 or below 0 is a signal or a crash). That says nothing
of the candidate's settings, so the search does not rank on it. Its `run.log` says more;
remove the cause (a smaller `--parallel`) and search again.

**`sweep`, `tune`, `bench`: "Note: ... is a link to nothing; the copy leaves it out."** A
symbolic link in the project points nowhere, such as the `.#task.json` an editor makes
while `task.json` is open. No run reads it, so the copies leave it out. When `project.json`
names it (a library, `settings`, `learnerSettings`, `externalCurriculum`), the copy is
refused instead, the key named: restore what it points to.

**`sweep`, `tune`, `bench`: "project.json "..." names ..., which lies in a folder every copy
of the project leaves out".** The file is in the checkpoints folder, which no copy holds.
Move it elsewhere in the project. Build trees and hidden folders that hold a file
`project.json` names are copied.

**`export: the actor uses 1 block the C export does not support: ...`**
A component library computes outside PPOKit and cannot be written in C; every other block
is exported. See [Ship your agent](ship-your-agent.md#limits).

## Viewer

**`ppokit-viewer: --view LIBRARY is required (the example's Visualiseur DLL)`**
Give the project's visualiser: `--view mypong_visualiser` (run from the project folder) or
a path.

**The X-ray panel shows no value.** For timeline snapshots other than the latest, the
critic is not kept: the history keeps the actor of each snapshot (its policy file); the
critic lives in the training checkpoint, 6 (pong) to 15 (team) times larger, kept for the
newest update only. `timeline --xray` says it once: `X-ray: 15 of 16 snapshots have no critic
value V(s)`. Expected.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
