# Command line: `ppokit-run`

[Documentation](../README.md) › Reference

`ppokit-run` trains, evaluates, plays and inspects a project folder. The Studio runs the
same program for its buttons. Every command takes `--project DIR`, the folder that holds
`project.json`.

```
ppokit-run <command> --project DIR [options]
```

| Command | What it does |
|---|---|
| [`train`](#train) | trains the networks, saves checkpoints, runs evaluation campaigns |
| [`eval`](#eval) | evaluates a policy on the seeds of an evaluation suite |
| [`play`](#play) | plays a few episodes with the deterministic policy |
| [`timeline`](#timeline) | replays the same episodes with every snapshot of the learning history |
| [`xray-audit`](#xray-audit) | checks recorded PPO or MAPPO decisions against the policy |
| [`xray-shift`](#xray-shift) | measures the effect of changing one input on one decision |
| [`transfer`](#transfer) | makes a checkpoint of another environment this project's starting point |
| [`rewards`](#rewards) | analyzes the reward channels of the run journal |
| [`compare`](#compare) | overlays two runs by update and checks paired evaluations |
| [`report`](#report) | writes a self-contained HTML report of a run |
| [`sweep`](#sweep) | trains and evaluates several settings on several seeds |
| [`tune`](#tune) | searches for better settings around `training.json` |
| [`export`](#export) | writes the trained actor as one C99 header |
| [`bench`](#bench) | measures collection, update and inference speed |

Exit codes: 0 success; 1 error (the message starts with `ppokit-run:`); 2 wrong command
line (the usage follows); 3 an evaluation gate failed (`eval`), or `--until-passed` was not
reached (`train`, also when the run was stopped before).

Ctrl+C (or SIGTERM) during `train` prints `Stopping after this update (Ctrl+C again to
kill)...` at once; the run then stops at the end of the update in progress, or at the next
step of an evaluation campaign, with a save, and exits 0 (3 with `--until-passed`, whose
suite did not pass). A second Ctrl+C kills it without a save. On Windows, closing the
console window kills the run without a save: use Ctrl+C or Ctrl+Break. `bench` stops the same
way and removes its temporary copy of the project.

`ppokit-run --help` says what each command is for and lists every option. A wrong command
line prints what is wrong and exits 2.

Every output below comes from the `mypong` project of the [quickstart](../tutorials/quickstart.md)
(Linux), trimmed where `...` shows.

## Options shared by several commands

| Option | Commands | Meaning |
|---|---|---|
| `--project DIR` | all | the project folder (required) |
| `--suite NAME` | eval, play, timeline, tune | an evaluation suite of `eval/`, by its `"suite"` name |
| `--best` | eval, play | use the BEST policy (`checkpoints/best/`) |
| `--model ROLE` | eval, play | `BEST`, `LATEST`, or a role declared in the project's `models.json` (`ppokit.models/1`) |
| `--policy FILE` | eval, play, export | a policy file, relative to the project folder |
| `--curriculum-stage NAME` | train, eval, play | play or start at a stage of `curriculum.json` |
| `--threads auto\|N` | train, bench | threads for environments and updates; changes speed, never results |
| `--control PORT/SESSION` | train, eval, play, timeline | used by the Studio to supervise the run; not for you |

`eval` and `play` without a selection use what `project.json` declares, else: `eval` the
latest policy (`checkpoints/policy.ppokit`), `play` the BEST when there is one, else the
latest policy.

## train

```
ppokit-run train --project DIR [--updates N | --until-update N] [--save-every N] [--fresh | --resume]
                 [--until-passed SUITE] [--evaluate-every N] [--max-seconds S] [--threads auto|N] [--probe-every N]
                 [--no-curriculum | --curriculum FILE] [--history-every N [--history-keep K]]
                 [--until-curriculum | --curriculum-stage NAME --one-curriculum-stage] [--restart-curriculum]
```

| Option | Meaning |
|---|---|
| `--updates N` | train N more updates (default 100) |
| `--until-update N` | train until update N (an absolute number); not with `--updates` |
| `--fresh` | start over; the former run moves to `checkpoints/archive/run-<date>-<time>/` once the new run is accepted |
| `--resume` | resume, and fail if there is no checkpoint (without either flag, train resumes when it can) |
| `--probe-every N` | record actor and critic block measurements on multiples of N (single-agent graph PPO only, off by default) |
| `--save-every N` | updates between two checkpoints (default 10) |
| `--until-passed SUITE` | stop at the first campaign of SUITE that passes its gates (and its `"goal"`); exit code 3 if it never does. The suite must run during training (`"during_training"`) |
| `--evaluate-every N` | replace the rhythm of every suite that runs during training |
| `--max-seconds S` | stop at the first update boundary after S seconds (a whole number) |
| `--reward-weights FILE` | the run starts with these reward weights, a JSON object `{"Channel": weight}`. The channels it does not name keep their weight: the one a resumed run was trained with, or the one compiled into the environment library for a new run. The journal records a change made on resume |
| `--history-every N` | keep a snapshot of the policy every N updates in `checkpoints/history/`, for `timeline` and the Time machine |
| `--history-keep K` | keep at most K snapshots (default 32, at least 2): the first and the newest stay, the others thin out evenly in proportion |
| `--no-curriculum` | train without the curriculum this time; its progress is kept |
| `--curriculum FILE` | use another curriculum file |
| `--until-curriculum` | train until the last stage of the curriculum is passed |
| `--curriculum-stage NAME` | start at that stage when no curriculum state exists |
| `--one-curriculum-stage` | stop when the stage changes |
| `--restart-curriculum` | on resume, when the curriculum file changed since the checkpoint: keep the trained agent and start the curriculum again at the stage the training had reached (the stage of that name in the changed file; the stage after it when it was the last and passed; the first stage when the name is gone), or at `--curriculum-stage NAME`. Without it such a resume is refused (`saved state belongs to another curriculum plan. Run again with --restart-curriculum to keep the trained agent.`). The Studio adds it after you change the curriculum |

Once every stage is passed, `train` loads the agent, trains nothing and says so (exit code 0):
`The curriculum is completed: nothing is left to train. To train further, change a stage of
curriculum.json or train with --no-curriculum.`

To inspect block outputs and gradient norms in Studio under **Training → Progress → Probes**, use
`ppokit-run train --project . --updates 50 --probe-every 10`. The interval is a
positive 32-bit unsigned integer. Resuming at update 75 records the next pair at 80.
Each pair adds data to `metrics.jsonl`. Omit the option on the next launch to stop
recording and keep previous entries. No checkpoint conversion is required.

This needs a runner and shared graph module with the optional v1 probe extension.
Older ABI 6 modules continue to work with the default command. An unsupported request
fails before training or archiving a run. Graph MAPPO uses `probes.every` in
`training.json` independently. Its `probes` events in `metrics.jsonl` use the same
`network` names as single-agent runs, `actor` and `critic`.

```sh
ppokit-run train --project . --updates 800 --until-passed mypong_validation --history-every 10
```

```
Training environment seed 2, checkpoint every 10.
Training 'mypong' up to update 800.
update 1/800  episodes 8  mean return -0.75  explained variance 0.0416107
...
evaluation 'mypong_validation' at update 150: 32 episodes, passed, new BEST  [success.rate 1 ok]
Suite 'mypong_validation' passed at update 150, checkpoint saved.
Next:
  evaluate it:  ppokit-run eval --project . --suite mypong_confirmation
  watch it:     ppokit-run eval --replay --xray --project . --suite mypong_validation
                ppokit-viewer --view mypong_visualiser --replay checkpoints/evaluation_mypong_validation.ppkr
```

A training that passed its suite, or finished its updates, ends with `Next:` and the lines
to copy: `eval` on the suite kept for the final check, then a replay to watch (`play` for a
project without visualiser). A training started by the Studio prints none: it has buttons.
A curriculum that is switched off says so only when this run chose it (`--no-curriculum`)
or when it has progress to keep.

Each update line gives the episodes that ended during the update, their mean return, and
the explained variance of the critic. A score of 1 allows a constant prediction error.
A score of 0 can also mean the targets barely vary. A resumed run reports its starting point.

```
Resuming from tr/mypong/checkpoints/latest.ppokit at update 30.
```

An update the learner cannot make (a loss, gradient or value that became non-finite) ends
the run with exit code 1:

```
Update 42 failed: ...
The learner undid it. The last good state, update 41, is saved as a save at that update would have saved it: train --resume restarts from that saved state (learner, environments, curriculum, reward weights): the rollout of the failed update is dropped, and the resumed run is not bit-identical to a run that never failed.
```

What is published then is exactly the generation of update 41, as `--save-every 1` would
have saved it: the learner (weights, Adam states, value and observation statistics,
generator), the policy, `generation.json` with the environments' training states, the
curriculum and the reward weights of that update, and the curriculum status. The rollout
of update 42 moved the environments, the curriculum window and the generator: none of that
is published, and the journal (`metrics.jsonl`) and the history have no entry for update
42. `train --resume` therefore restarts from update 41's saved state; it does not continue
the interrupted rollout, so the run that follows is a valid continuation, not the one an
uninterrupted run would have made. When update 41 was already saved the message says `is
already saved`. With a network library other than the PPOKit graph networks, which does
not promise to undo a failed update, nothing is saved and the last checkpoint stays.

Also accepted, for projects that predate the current curriculum files:
`--curriculum-last-stage NAME`, `--curriculum-threshold X` (0 to 1),
`--curriculum-hostile-zones`, `--curriculum-no-hostile-zones`,
`--curriculum-objective-layout NAME`. New projects do not need them.

## eval

```
ppokit-run eval --project DIR [--suite NAME] [--best | --model ROLE | --policy FILE] [--environment-state FILE]
                [--curriculum-stage NAME] [--replay [--xray]]
```

Plays the deterministic policy on the suite's seeds (every suite of `eval/` without
`--suite`), checks the gates and writes `checkpoints/evaluation_<suite>.json`. It never
changes the BEST: only the campaigns that a suite with `"best"` runs during a training do.
`--best` evaluates the BEST on the suite that keeps it: in a project with several suites,
name that one with `--suite`, or the first other suite stops with "no BEST policy yet".

| Option | Meaning |
|---|---|
| `--replay` | (not for a [Python game](project-files.md#a-game-in-python)) also record every frame of the world in `checkpoints/evaluation_<suite>.ppkr`, for `ppokit-viewer` |
| `--xray` | with `--replay`: record the Decision X-ray beside it (`.xray`): what the policy saw, its probabilities, the critic's value, the rewards |
| `--environment-state FILE` | evaluate in an explicit environment context (a `context.json` of the history, for instance) |
| `--curriculum-stage NAME` | evaluate at that stage of the curriculum. Without it, the BEST is evaluated at the stage its campaign played (`"campaign_stage"` of its manifest), on top of its saved environment state, and any other agent without a stage, which a line says when the curriculum is on |

In the viewer, press **X** to inspect the recorded decisions. The **verified** line
means the shadow policy chose the recorded action. It does not verify that the
X-ray and world replay came from the same capture. By default the viewer finds the
sidecar by filename and displays records at the matching episode and step.
`--xray` selects a file explicitly. Keep the two files from the same capture together.

For a categorical action, **logit gap** compares the recorded category's score with
the highest other eligible score before softmax. Zero means a tie. The gap is hidden
when the recorded category is masked, fails to lead or has no eligible rival. It cannot
establish whether the task used that component or explain which input caused the choice.

```sh
ppokit-run eval --replay --xray --project . --suite mypong_validation
```

```
Model LATEST  /home/me/mypong/checkpoints/policy.ppokit
SHA-256 a696227c2279aa9935a732723318b406c5cb8af90f2ca5ae33ffa7b734b53b8e  update 150
Replay of 11476 frames: ./checkpoints/evaluation_mypong_validation.ppkr
X-ray of 11476 records (verified): ./checkpoints/evaluation_mypong_validation.xray
evaluation 'mypong_validation' at update 150: 32 episodes, passed  [success.rate 1 ok]
```

The first two lines name the model: its file, then its digest and update (and the
`"contract"` of `task.json` when it has one). The Studio reads them.

Evaluate an old snapshot: `--policy checkpoints/history/00000050/policy.ppokit` prints
`evaluation 'mypong_validation' at update 50: ... not passed` and exits with code 3.

`--best` evaluates the BEST of the suite. A suite that keeps none of its own (it has no `"best"`
section, like a quick check beside the suite that ranks) is played with the BEST of the project
when exactly one suite has one, and the first line says whose it is:
`Model BEST of 'mypong_validation'  ./checkpoints/best/policy.ppokit`. When several suites have a
BEST, none is chosen for you: `suite 'smoke' keeps no BEST and several suites have one
('mypong_validation', 'other'): evaluate one of them (--suite NAME), or name the file (--policy FILE)`.

Watch the replay:

```sh
ppokit-viewer --view mypong_visualiser --replay checkpoints/evaluation_mypong_validation.ppkr
```

`ppokit-viewer` options: `--view LIBRARY` (required: the project's visualiser), `--replay FILE`
(repeatable; PageDown and PageUp switch), `--replay-label TEXT` (names the `--replay`
before it), `--replay-start I` (first replay shown, from 0), `--replay-rate FPS`, `--xray
FILE` (by default the `.xray` beside the replay is used), `--place X,Y,WIDTH,HEIGHT` (a place
on the desktop in pixels, above the other windows and without taking the keyboard: the Studio puts the
player of a training beside its curves with it). Without `--replay` it shows a
live run. Keys: Space pause, Left/Right one frame, Up/Down speed, Home restart, X X-ray
panel, Tab next agent. Changing replay keeps the matched step, pause state and speed,
but starts a fresh visualiser: view-local trails and interactive camera return to
their defaults. Pausing, stepping within a replay and live viewing do not recreate it.

On Windows the viewer requests a 1280 × 720 window in logical units. At 150% scaling
this corresponds to a 1920 × 1080 drawing area. If the drawing area reaches the
monitor width or height, the viewer starts maximized. The replay, X-ray panel and mouse
share the same logical coordinates when you resize or move the window.

## xray-audit

Before you draw conclusions from an X-ray file, check that it really comes from this policy and
that no decision is missing. The command replays the actor on every recorded decision. In Studio: **Training → Progress →
Learning → Check evaluation X-ray**, which records the evaluation first when there is none.

Record the evaluation first, then audit it with the exact policy that produced it. Do not train
the project in between. Both file paths resolve relative to the project unless absolute.

```sh
ppokit-run eval --project . --suite mypong_validation --model LATEST --replay --xray
ppokit-run xray-audit --project . --policy checkpoints/policy.ppokit \
  --xray-file checkpoints/evaluation_mypong_validation.xray
```

```
{"policy_sha256":"634694fc...","xray_sha256":"897a2a31...","task_contract":"","update":150,"records":11476,"episodes":32,"decisions":11444,"action_counts":[3510,1881,6053]}
```

A JSON line and exit code 0 mean that every decision was reproduced. `action_counts` also tells
you what the agent does: an action near zero is one it hardly uses. On a mismatch, the command
prints the reason and no JSON: record the evaluation again with the current policy.

Add `--expected-episodes N` with the positive number of episodes you intended
to record. For example, use `--expected-episodes 64` for 32 seeds recorded twice.
Without a count, a complete prefix also passes. `eval --replay --xray` records
the full suite. `timeline --episodes E --xray` can record just its first E episodes.

The command streams one record at a time. Episode IDs and step numbers must
start at zero and advance without gaps. Each episode must end with one terminal
row whose end code matches the last decision. Use verified feed-forward traces
without embeddings or native component blocks. No observer libraries are needed.
Non-finite rows, mismatched headers, inconsistent decisions and incomplete
episodes fail before any JSON is printed.

- **Single agent** requires one always-active, unmasked categorical action.
  The audit checks the action and logits and reports `action_counts` in category order.
- **MAPPO** requires recorded centralized critic inputs. Each decision step
  replays all slots together, using the recorded observations and availability
  flags (0 or 1). The audit compares actions, distribution parameters and critic
  inputs bit for bit, including inactive slots. An agent that leaves can retain
  a critic input. Each entry in `agent_decisions` counts available decisions
  for one zero-based slot **summed across all episodes**. An available slot
  counts once per step even when an action head is inactive. Terminal rows
  never count. The entries sum to `decisions`, which must be positive.
  Slot numbers do not establish persistent identities across episodes.

  If the recording includes values, the audit looks for `training.ppokit`
  beside the policy, then for the project's latest checkpoint if that file
  is absent. The probe checks the task and network identity, update, seed and
  actor parameters. With a matching checkpoint, the audit compares every
  slot's value bit for bit in return units, including agents that have left
  and the bootstrap at truncation. Termination requires zero final values.
  A mismatch fails the audit. The MAPPO report sets `critic_values_checked`
  to `true` on success. If values were omitted or the checkpoint is missing,
  unreadable or incompatible, the other checks still run and this flag is
  `false`, with exit code 0. In a script or CI, add `--require-critic-values`: the
  command then fails unless the values were checked. It always fails for a
  single agent, whose critic is not audited.

The JSON also reports `records` including terminal rows, `episodes`, `decisions`,
`update`, `policy_sha256`, `xray_sha256` and `task_contract`. An empty contract means the project declares
no environment identity. Matching the actor confirms its decisions on these
inputs. It cannot authenticate their source, establish expertise, confirm
rewards, or match the recording to a replay. Keep the report
with the evaluation metadata. The command writes no project files.

## xray-shift

How sensitive was one decision to a single input? Use it to check that the agent reacts to
what matters: would it still move left if the paddle were a little further right? Record the
evaluation with `--replay --xray` first, as for [`xray-audit`](#xray-audit), and supply the exact
actor file used for the recording. Both file paths resolve relative to the project unless
absolute.

```sh
ppokit-run xray-shift --project . --policy checkpoints/policy.ppokit \
  --xray-file checkpoints/evaluation_mypong_validation.xray \
  --record 0 --coordinate 4 --delta 0.1 --lower -1 --upper 1
```

```
{"policy_sha256":"634694fc...","record":0,"episode":0,"step":0,"coordinate":4,"delta":0.1,"lower":-1.0,"upper":1.0,
 "original":{"input":0.0,"action":0,"probabilities":[0.936,0.036,0.029]},
 "shifted":{"input":0.1,"action":0,"probabilities":[0.951,0.030,0.019]}}
```

(Shortened.) The first action goes from 94 % to 95 %: at this instant, the paddle position
hardly matters. Try another record or a larger step to find where the choice changes.

This Pong example moves the observed paddle position by 0.1 while keeping the ball
inputs fixed. Choose a continuous input and supply its valid range in observation
units. The task schema alone cannot determine whether a number is continuous.
Both values must lie inside the inclusive bounds and differ at float precision.
Record and coordinate indices start at zero. Terminal rows count towards the record
index and cannot be selected. The coordinate indexes the flattened observation.

In the viewer, pause with **Space** and open **X**. For a verified single-agent
categorical decision with a recorded update and policy hash, look for **record**
in the title and a bracketed index beside the observation, for example
`[4] paddle_x`. Use these two indices directly. The episode number displayed in
the viewer starts at one, while the JSON carries the raw episode ID. The indices
locate data. The command separately checks the graph and task for eligibility.

Standard output is one JSON object. Compare `original` and `shifted` for the
input, deterministic action index and probabilities in category order. A movement
in the distribution can leave the chosen action unchanged. This measures a local
response of the actor. It does not simulate the next state or predict a reward.

The command checks a verified X-ray header against the task, update and policy
SHA-256, then reproduces the selected action and logits exactly. It reads the
selected record directly. It does not validate the chronology of other records
or compare the companion replay. No project file is written. Observer libraries
are unnecessary. Supported graphs are single-agent and feed-forward, with one
always-active unmasked categorical action, no native component blocks and no
embeddings. A set element cannot be the changed input.

### Try a shift in the viewer

The easy way is Studio: **Training → Time machine → Try another input...** fills in the options below for you.

Open one replay and its matching X-ray. From the installed Pong project directory,
after evaluating `pong_confirmation` with `--replay --xray`, run

```sh
ppokit-viewer --view pong_visualiser --replay checkpoints/evaluation_pong_confirmation.ppkr \
  --shift-project . --shift-policy checkpoints/policy.ppokit \
  --coordinate 4 --delta 0.1 --lower -1 --upper 1
```

The replay starts paused with the X-ray open. Press **F7** to subtract one step
or **F8** to add one. Repeated steps are relative to the original input. Use a
positive step and valid bounds in the same units as the recording. The example
changes the paddle position. Read each line from recorded to shifted. Green
marks the shifted choice in the comparison. The distribution and curves below
still describe the recording.

**R** clears the comparison. Moving to a different frame, resuming playback or
hiding the panel also clears it. One calculation runs at a time. While it runs,
further step keys are ignored. A discarded calculation can finish in the
background, and closing the viewer waits for it. If the panel reports an
unavailable shift, the console gives the reason.

Use an unchanged policy file. Relative policy paths start at the shift project.
The viewer checks frame count and episode and step numbers against the X-ray.
Matching numbers alone cannot establish that the two files came from the same
evaluation. Keep the replay and its X-ray together. The same policy, graph
and coordinate restrictions as `xray-shift` apply. Omit all six shift options
for ordinary playback.

## play

```
ppokit-run play --project DIR [--episodes N] [--best [--suite NAME] | --model ROLE | --policy FILE]
                [--realtime [--step-seconds S]] [--curriculum-stage NAME]
```

Plays N episodes (default 5) with the deterministic policy. `--realtime` waits
`--step-seconds` (default 0.02) between steps, so that a live viewer can follow.

```sh
ppokit-run play --project . --episodes 3
```

```
...
Policy a696227c2279aa9935a732723318b406c5cb8af90f2ca5ae33ffa7b734b53b8e, context checkpoint.
episode 1: return 5, 375 steps, terminated
episode 2: return 5, 338 steps, terminated
episode 3: return 5, 376 steps, terminated
mean return over 3 episodes: 5
```

`--best` without a BEST fails: `ppokit-run: no BEST policy yet in ./checkpoints/best`
(followed by `for suite 'NAME'` when it is the BEST of one suite).
A project has a BEST once a suite with a `"best"` section has passed. With `--suite NAME`, a
suite that keeps no BEST of its own plays the one BEST of the project, as [`eval`](#eval) does.

## timeline

```
ppokit-run timeline --project DIR [--suite NAME] [--episodes E] [--xray]
```

Needs a history (`train --history-every N`). For each snapshot, plays the whole suite with
that policy in the context it was saved with, records the first E episodes (default 1) in a
replay and writes `checkpoints/timeline/<suite>/timeline.json` (`ppokit.timeline/1`). It
refuses to run while a training holds the project.

`timeline.json` records what it was played from: `suite_sha256` (the suite as played),
`task_contract`, and the `policy_sha256` of each snapshot. A rebuild is published whole: the
replays, X-rays and `timeline.json` are made in `checkpoints/timeline/.stage-<suite>/`, then
take the place of the former folder at once. A build that fails or is stopped (Stop in the
Studio, Ctrl+C) leaves the former timeline as it was, its replays included; the next build
removes what it left. A build stopped between the two renames of that last step has a
complete new timeline: the next build puts it in place first. On Windows, an open file
can prevent the folder from being replaced; the former timeline is kept.

Close and reopen the Viewer after regenerating a timeline. The Viewer loads the replays
when it opens, but reads the X-ray next to a replay when you switch to it. If the timeline
was replaced in the meantime, you can see an old replay with a new X-ray. For analysis,
keep a stable copy of the complete `checkpoints/timeline/<suite>/` folder and open that copy.

```sh
ppokit-run timeline --xray --project . --suite mypong_validation
```

```
Timeline of 'mypong_validation': 16 snapshots, 32 episodes each.
X-ray of 109 records (verified): ./checkpoints/timeline/.stage-mypong_validation/00000000.xray
update 0: mean return -0.625, not passed
...
update 150: mean return 5, passed
Timeline: ./checkpoints/timeline/mypong_validation/timeline.json
```

A snapshot stores only the policy. A critic value is available when the training
artifact matches that snapshot and the probe supports its critic. The runner
summarizes missing values once per reason. Both `timeline` and `eval` accept
`--xray` before or after `--project`. Only `eval` also requires `--replay`.

## transfer

```
ppokit-run transfer --project DIR --from FILE
```

A checkpoint trained with another environment contract (`task.json` `"contract"`, for
instance another aircraft) is refused by train, eval and play. `transfer` makes it this
project's starting point on purpose: the training checkpoint (or the policy, for a policy
file) is copied under this project's contract, tensors unchanged, and loaded to check that
it fits. Nothing is overwritten.

```sh
ppokit-run transfer --project tr/mypong --from agents/mypong/checkpoints/latest.ppokit
```

```
Transferred /home/me/agents/mypong/checkpoints/latest.ppokit (training, update 150, environment '') to tr/mypong/checkpoints/latest.ppokit for the environment ''.
```

A second time: `ppokit-run: nothing is overwritten: transfer destination is already in use: tr/mypong/checkpoints/latest.ppokit`.

## rewards

```
ppokit-run rewards --project DIR | --journal FILE [--last N]
ppokit-run rewards --project DIR --probe
```

Reads the journal (`checkpoints/metrics.jsonl`) and describes each reward channel over the
last N updates (all by default): share of the signal, active steps, sum per episode,
discounted sum, correlation with the return, then verdicts.

```sh
ppokit-run rewards --project . --last 20
```

```
Updates 131-150: 10240 steps, 34 episodes
  channel                 weight   step mean      |step|   share    active     episode  discounted     corr
  Hit                          1     0.01289     0.01289     92%      1.3%       3.941       1.133    0.412
  Miss                         1   -0.001074    0.001074    7.7%      0.1%     -0.3235     -0.1017    0.235
  Hit (dominant): Dominant: 92% of the reward. The other channels hardly matter next to it; check their weights.
```

The verdicts and their thresholds: [Training stability](../guides/training-stability.md#the-reward-analyzer-ppokit-run-rewards).

### Before any training

```
ppokit-run rewards --project DIR --probe
```

Plays the environment at random, for two seconds at most, and prints one line of JSON: for each
reward, the points it gave without its weight, how many steps and episodes gave them and how many of those
steps ended the episode of the agent, then the longest episode. The Task page of the Studio makes its
[estimates](studio.md#what-each-reward-is-worth) from it. The environment is built; no network and no
checkpoint is needed, and nothing is written in the project.

## compare

```
ppokit-run compare --project A --project B [--suite NAME]
ppokit-run compare --project A --project B --suite NAME --html > comparison.html
```

Did a change help this run? Train the project and a changed copy for the same number of
updates, evaluate both on the same suite, then compare. The complete recipe:
[Change one thing and compare](../guides/why-not-learning.md#4-change-one-thing-and-compare). Open
`comparison.html` in a browser, or use **Training → Progress → Compare** in Studio. A is the first project:

```
Comparable observations. Learning advantage undetermined.
Updates 146-150, observed return per episode: A 4.5 / B 3.
Return seed by seed: B higher on 0 of 8 evaluation seeds, A higher on 8, equal on 0. Median difference B - A -3.875.
success.rate A 1.0 / B 0.25
```

"Undetermined" is on purpose: one training of each setting cannot tell the setting from luck.
Next step: a [`sweep` with a `reference`](#is-the-difference-more-than-luck).

Reads two project journals without loading plugins. Standard output is JSON
(`ppokit.compare/1`, aligned updates, null for gaps, messages and comparability)
or B's self-contained HTML report with Compare runs. Use a fresh destination.
Return, entropy, approximate KL and explained variance are per update. Common
task metrics are journal evaluations grouped by suite. Curves outside the
checked window are descriptive only. Malformed ordering suppresses overlays.

The observed return pools completed episodes over the final five updates.
Require the same task, stage, per-update steps and effective reward weights,
complete samples and consecutive journals. For comparable observations also run
`eval --model LATEST --suite NAME` in both projects. Checks include the suite
digest, ordered seeds, repeats, episode rows, context, stage and weights. Missing
evidence (including older reports or unrecorded curriculum stage) gives
**Not comparable** with a reason. Built-in summaries are recomputed. Task
aggregates are reported values.

Two runs that ended at different updates are read over the last five updates
both have, for instance 376-380 for runs that ended at 380 and 850. This
describes training only. `eval` measures the end of each run, so the verdict
stays **Not comparable**. Train both with the same `--until-update` to pair them.

With a suite, the return is also compared seed by seed: on how many evaluation
seeds B is higher, and the median difference. That measures these two policies,
not the settings that trained them.

Journals cannot authenticate checkpoint provenance. Keep each run's files
together. One pair of training seeds proves nothing about learning. Repeat on
independent paired training seeds with equal budgets and held-out evaluations.
A higher observed score can be noise.

## Learning assistant

Your agent stopped improving and you want a first lead? Read the Learning assistant in the
[report](#report) or in Studio (**Training → Progress → Learning**). It never changes a setting. On a run
stuck at 15 % of successful landings it says:

```
1. Narrow action distribution may limit exploration. Mean update return 386-390 = -4.19979, 396-400 = -4.06623.
Suite validation failed stopped.rate >= 0.92 at 6 evaluations in a row, updates 350-400, with no clear change
(mean of the first half 0.15, of the second 0.15). Entropy -2.4277 nats over updates 1-5, -4.05668 nats over
updates 396-400. A run that succeeds narrows too. Test: restart from the same checkpoint with a higher entropy
coefficient or minimum deviation, on paired seeds. No gain on held-out seeds weakens this lead.
```

Each lead gives what was seen, then the test that would confirm it. A pattern is not a proof:
run the test ([how](../guides/why-not-learning.md#4-change-one-thing-and-compare)) before you keep a
change. "Cannot judge this run yet" says what is missing, often a longer training. "No known problem pattern" means that none of the patterns below was found, not that
the run is good. The rest of this section gives the exact rules.

The last 15 updates must be consecutive, with unchanged weights and completed
episodes throughout. Compare the first and last five. A fall must clear
the noise and episode limits of the health verdicts and also lower the pooled episode mean.
The order below is a triage order by evidence type, not a probability estimate.

- A single named stage transition between windows isolates curriculum difficulty
  as a question for a paired test. Cross-stage scores may use different scales.
- Otherwise, check a fall with negative recent mean explained variance and
  a recent critic probe showing over half of measured tanh/sigmoid outputs
  near saturation. Conflicting probes invalidate the observation.
- Check a fall with all five KL values above twice the explicit target, clip
  fractions above 30% and the same positive effective actor rate throughout.
- Check entropy falling from at least 0.1 to 0–0.01 nat throughout the windows
  with falling returns or two zero pooled returns and a Learning warning.
  Skip known Gaussian action spread. Missing action-type data and action
  restrictions can confound this check. On a plateau the next list applies instead.
- Check zero returns with at least 100 steps per update and a sum of active
  channel shares of at most 1% in every update. Older journals without
  activity samples cannot support this hypothesis.

**Plateaus.** A flat training return alone may be a finished run. The assistant
speaks of a plateau only when a journaled suite supports it. Within the current
stage and weights, its last 6 or more evaluations, over at least 30 updates, must
all have failed the same gate, with no clear change between the first and second
halves (within two standard errors, or 5% of the distance to the threshold; with
an odd count the middle one is left out). A latest value far outside the first
half, better or worse, rules a plateau out.

The latest evaluation must be current. The journal does not name the stage of an
evaluation, so one played right after a promotion, at the very last update,
counts for the old stage. Without such a suite (use `--evaluate-every`), or when
rehearsals keep changing the stage, no plateau is reported. Each lead
quotes the gate. The KL, clip and rate check above then applies too, with:

- explained variance at most 0.01 at each of the 15 updates. Exactly zero is
  ignored: it means that the targets do not vary;
- a narrow action distribution against the first five updates of the journal:
  mean action deviation halved (teams), else a negative entropy at least 1 nat
  lower, or an entropy of categories fallen from 0.1 or more to 0-0.01. Entropy adds up over
  action dimensions, so 1 nat means less with many of them. Successful runs narrow too;
- KL below 5% of the explicit target and clip fraction below 1% at each of the
  15 updates, with a positive actor rate;
- rare feedback with a return other than zero. A channel that pays the same amount at every
  step, when it is a penalty, is left out of the 1% bound and named.

On the project's own journal the HTML assistant also runs the
[X-ray audit](#xray-audit) on available evaluation recordings. It shows the
first passing file by name matching LATEST, update, reported policy digest
and episode count. Comparison HTML restricts this to the selected suite.
Without a recording to audit, it gives the command that records one, with the
folder and a suite of the project.
This can take time. A journal alone has no project audit. An audit describes
recorded decisions, never the cause of a training outcome.

## report

```
ppokit-run report (--project DIR [--journal FILE] | --journal FILE) [--output FILE.html]
```

Writes one self-contained HTML page (no network access needed): totals, the verdict, the
health cards, the PPO questions, every curve with what it means, the reward channels.
An optional “Investigating a return drop” section pairs a falling return with negative
mean explained variance over the last five updates and Studio’s remarks on the latest
critic probe within those five updates. The heading shows the probe’s actual update.
For example, a run ending at update 23 can use a probe from update 20.
It needs 15 consecutive updates with completed episodes in one
stage, unchanged reward weights and all five recent fit measurements. Missing or
incomplete evidence can hide the section. A single probe cannot explain a drop or
establish that training failed. Compare reward channels and neighbouring probes.

Default output: `report.html` beside the journal. It prints the path:

```
./checkpoints/report.html
```

## sweep

```
ppokit-run sweep --project DIR --spec FILE [--parallel N] [--resume]
```

Trains a **copy** of the project for every combination of settings × weights × seeds,
evaluates each copy on one suite, and ranks the configurations. The settings of the
project are never written (see [Copies of a project](#copies-of-a-project), which `tune` shares).
To try one value of one setting without writing a file, use **Training → Settings → Try a
change...** in Studio. The spec (`ppokit.sweep/1`):

```json
{
  "schema": "ppokit.sweep/1",
  "updates": 100,
  "seeds": [1, 2],
  "suite": "mypong_validation",
  "settings": [
    { "name": "base" },
    { "name": "fast", "ppo": { "actor_learning_rate": 0.0009, "critic_learning_rate": 0.003 } }
  ]
}
```

```
Sweep: 4 runs (2 settings x 1 weight sets x 2 seeds), 4 to run, 2 at once, 100 updates each, into /home/me/lr.sweep.sweep.
  start base__base__seed1
...
Ranked by success.rate (higher is better; fewer failed seeds first; ties: higher mean return) on suite 'mypong_validation' (mean over the evaluated seeds; no configuration is promoted):
  rank settings             weights          seeds failed      mean    median       std       min       max      steps/s
...
```

Keys: `updates` (required), `seeds` (required, 0 to 4294967295), `suite` (required),
`settings` (list of `{"name", "ppo": {...}}`), `weights` (list of `{"name", "rewards":
{"Channel": weight}}`), `rank_by` (a metric the suite reports, built-in or of the task such
as `success.rate`; default: the suite's own goal, its first `"best"` criterion, else its
first gate, else `mean_return`; or `first_pass_update`, [how fast it learns](#does-it-learn-faster)), `threads` (per run, default 1),
`output` (relative to the spec; default `<spec name>.sweep`; outside
the project, or in its checkpoints folder),
`reference` (compares the other configurations with one of them, below). An
existing output that holds runs is refused unless `--resume`, which runs only the unfinished
runs (a start that was refused leaves nothing but the lock file, so the next start is not
refused for it). Results: `summary.json`, `summary.txt`, one folder per run with
`result.json` and `run.log`.

The project is copied once, before the first run, into `base/` in the output: every run
copies that snapshot, so editing or rebuilding the project while the sweep runs changes none
of its runs (`--resume` keeps the snapshot the finished runs came from). A sweep holds its
output folder while it runs: a second sweep into the same output is refused with "another
search or sweep is running on ...". The lock is the operating system's, released when the
process ends, even if it crashes or is killed, so it never needs cleaning up; its empty file
`.ppokit-writer.lock` stays in the folder. A folder that cannot be locked at all (no right to
write there, a read-only disk) is refused with "cannot lock ..." and the system's reason.

Ranking: fewer failed seeds first, then the mean over the evaluated seeds of `rank_by`, in
the direction the suite prefers for it: the `"prefer"` of its `"best"` criterion on that
metric, else the direction of its gate on that metric (`>=` higher, `<=` lower), else higher
is better. A criterion or a gate on another metric does not change it (`tune` ranks the
same way); ties go to the higher mean return, then to the order
of the spec. A seed fails when its run gives no score: the copy could not be made, the
training stopped with an error (a crash, a divergence), the training ended before `updates`
without an error and without completing its curriculum (the run's or a stage's
`max_seconds` ran out), or the evaluation reported nothing. For a training that ended
without an error, `result.json` gives the update it reached in `"updates"` (read from the
generation the training published, whatever format its network library keeps its
checkpoints in). A run that a time limit stopped early is not evaluated: `summary.json`
counts such runs in `"stopped_early"` per configuration, and `summary.txt` names them below
the table. A run whose curriculum completed before `updates` (its last stage passed its
promotion) has succeeded: it is evaluated where it ended and ranked like any run;
`result.json` gives `"curriculum_completed": true`, `summary.json` counts such runs in
`"curriculum_completed"`, and `summary.txt` names them below the table.
A failed seed counts against its configuration: a configuration whose bad seeds failed
never ranks above one that evaluated all its seeds, however good the seeds that ran.
`summary.json` gives `"evaluated"` and `"failed"` per configuration, `summary.txt` the
`seeds` (evaluated) and `failed` columns. `success_rate` is the
share of episodes that *terminated*: every Pong episode terminates, so rank Pong by
`success.rate`. A `weights` variant trains its copies with `train --reward-weights`: the
weights are compiled into the environment library, which the copies share.

### Is the difference more than luck?

The ranking alone does not say. Name a reference in the spec, and every other configuration is
compared with it on the same training seeds:

```json
{
  "schema": "ppokit.sweep/1",
  "updates": 200,
  "seeds": [1, 2, 3, 4, 5, 6, 7, 8],
  "suite": "mypong_validation",
  "rank_by": "mean_return",
  "settings": [
    { "name": "base" },
    { "name": "kl", "ppo": { "learning_rate_schedule": "kl_adaptive", "target_kl": 0.01 } }
  ],
  "reference": { "settings": "base" }
}
```

This one asks whether the adaptive learning rate is worth it on the Pong template. After the
table comes the answer:

```
Against base / base, training seed by training seed (a failed seed is worse than any score):
  kl / base: worse (better on 2, worse on 6, equal on 0; median difference -2.469; p 0.0391)
  Two-sided exact signed-rank test, risk 5 %. "no difference shown" does not mean equal.
```

So keep the default here: `kl` did worse, and the seeds agree enough to say so. `p` is the
chance of seeing seeds lean this much if the two settings were equally good: 0.0391 is about
one time in 26.

In `"reference"`, `"weights"` names the weight set in the same way. Either may be left out when
the sweep has only one of that kind.

| Verdict | Meaning |
|---|---|
| better, worse | the seeds lean one way more than chance explains (corrected p below 5 %) |
| no difference shown | these seeds do not settle it. It does not mean the settings are equal |
| not compared | a run did not end as planned (killed, stopped early, refused at its start, evaluation error). Read its `run.log`, remove the cause and its `result.json`, then use `--resume` |

The test is the exact two-sided signed-rank test of Wilcoxon (1945) on the differences of
`rank_by`, with the correction of Holm (1979) when several configurations are compared. A
training that failed by itself (a divergence) is worse than any score, and two failures are
equal. The median difference uses only the seeds that both evaluated. Seeds with the same
score count for nothing.

- **Plan at least 6 seeds**, 7 to compare two configurations with the reference: with fewer,
  even a perfect agreement can be luck. The sweep says so before it starts. Small gains need
  many more.
- Choose the seeds, the budget and `rank_by` before looking at results. Adding seeds until
  the verdict changes makes chance findings likely.
- A verdict holds for this project, this budget and this suite. Confirm a winner on new
  training seeds and on a confirmation suite before keeping it.
- The seed of a run is the `seed` of its `training.json`. An environment that draws its own
  seed adds noise to every pair.

With `--resume`, a finished run made with other `updates`, another `suite` or other values is
refused, and so is a change from a score to [`first_pass_update`](#does-it-learn-faster). Results written before this option do not record them: the sweep then says so.

`summary.json` keeps the figures in `"reference"` (optional, absent without the key).

### Does it learn faster?

Two settings may end with the same score while one gets there much sooner. To compare the speed, write
`"rank_by": "first_pass_update"`: the score of a run is the update at which the suite first
passes its gates during training, and lower is better. A run that never passes counts as one update
more than the budget in the table, and the summary says how many there were. In the comparison with a
reference it is worse than any run that passed, like a failed training. The median difference uses
only the seeds where both passed.

On the Pong template, with 200 updates, 8 seeds and a learning rate three times smaller (`slow`):

```
  base / base: 3 runs never passed within 200 updates: counted as 201
  slow / base: 8 runs never passed within 200 updates: counted as 201
...
  slow / base: no difference shown (better on 0, worse on 5, equal on 3; p 0.0625): it takes at least 6 seeds that differ
```

Here the budget is too short: when both runs of a seed never pass, that seed says nothing. Give more
updates.

The suite needs gates and `"during_training": { "every_updates": 10 }`, as the validation suite of the
templates has. That interval is also the precision: with 10, a gain of 5 updates cannot be seen. Take
a budget long enough for most runs of the reference to pass. In Studio: **Training → Settings →
Try a change...**, then **Compare: how soon it passes**.

It does not work with a curriculum yet: during training the suite is played at the current stage, and passing
an easy stage is not success. The evaluations made during training count in `steps/s`, so do not
compare that column with a sweep ranked by a score.

## tune

```
ppokit-run tune --project DIR [--budget-updates N] [--parallel P] [--seeds S] [--suite NAME] [--rank-by METRIC]
ppokit-run tune --project DIR --apply
```

Tries 15 candidates around `training.json` (the current settings, learning rates ×3 and ÷3,
entropy, clip, epochs, minibatch, gamma, lambda), each on S seeds (default 2, from the seed
of `training.json`). Successive halving: all candidates train to a third of the budget,
the best third continue (resumed) to the next rung, up to `--budget-updates` (default 90:
rungs at 10, 30 and 90). The current settings always continue, for comparison. Each run
trains on one thread on a copy; nothing is changed in the project until `--apply`.

Failed seeds count against their candidate. A seed fails when its run gives no score: its
training stopped with an error it reported itself (an exit code from 1 to 128, such as a
divergence), its evaluation reported nothing, or its training ended before the updates of its rung without an error and without
completing its curriculum (a stage's `max_seconds` ran out). A run that a time limit stopped
prints `failed (stopped at update 40 of 90 (a time limit), ...)` and its score in
`summary.json` gives `"stopped_at"`. A run whose curriculum completed before the updates of
its rung has succeeded: it is evaluated where it ended and scored like any other, prints
`(curriculum completed at update 40 of 90, evaluated there)`, and its score in
`summary.json` gives `"curriculum_completed_at"`; at the later rungs it resumes, has nothing
left to train, and is evaluated again at the same update. Candidates are ranked by fewer
failed seeds first, then by the mean over the
evaluated seeds, then by the mean return, so a candidate whose bad seeds failed cannot climb
above one that evaluated all its seeds. The leaderboard shows a score over fewer seeds as
`0.75 (1 failed)`, and `summary.json` gives `"failed"` for every candidate at every rung and
the order as `"rank_order": ["failed", "mean", "mean_return"]` (both new and optional:
older summaries still read, their failures counted from their null scores).

A run that cannot be carried out for a reason outside its training is no result of its
settings, and the search stops instead of ranking it: its copy could not be made, a file of
the search could not be read or written, or the training or the evaluation was ended by the
system (a signal, such as a kill for lack of memory under a large `--parallel`, or a crash:
an exit code above 128 or below 0). The search prints `tune: the run lr_high__seed2 could
not be carried out: its training was ended by the system (exit code 137: ...) ... the search
stops here, rung 1 unranked`, ends with exit code 1, and `summary.json` keeps the rungs
ranked before it. Remove the cause and run the search again.

A candidate replaces the current settings when, at the last rung, it failed fewer seeds than
them, or as many, has scores for the same seeds, and leads them by more than the noise of the
seeds. Equal failure counts do not make results on different seeds comparable. A candidate
that failed more seeds never replaces the current settings. Otherwise "Your current settings
stay" and there is nothing to apply. A saved winner based on incomparable means is shown
as keeping the current settings, without rewriting the saved search when it is read.

The noise of the seeds is the spread of their scores pooled over every finalist (they all
played the same seeds on the same suite), as a standard error of the difference, multiplied
by a factor for the number of candidates tried, because the best of many looks better than
it is. The factor is the Student t quantile of 5 % shared among the challengers, at the
degrees of freedom of the pooled spread (the evaluated seeds of each finalist, minus one,
summed): a spread measured on a few seeds may be much smaller than the true one. With the
defaults (14 challengers, 2 seeds, 2 or 3 finalists) the factor is 11.8 or 6.6; it falls
towards 2.69 as seeds are added. If no candidate is better than the current settings and the
scores of the seeds spread normally, at most one search in twenty names a winner by chance
(a simulation of the default search puts it between 0.5 % and 2 %, whether a seed's luck
carries over from rung to rung or not). The price is that a small lead needs more seeds to
be recognized. For a rate the margin is never less than one episode of the suite
(1/episodes: a lead of 0.05 on a suite of 20 episodes is not enough).
`summary.json` says it with `"winner_is_current"` (true: nothing to apply), `"challenger"`
(the best other candidate), `"difference"` (its lead), `"margin"` (the lead it needed; null
when the noise could not be measured) and `"resolution"` (the step of a rate, or null); the
difference and the margin are null when the failed seeds decided or when the evaluated seeds differ.

| Option | Meaning |
|---|---|
| `--suite NAME` | the suite that ranks the candidates. Default: the suite with `"best"`, else the first that runs during training (the validation suite, the one `--until-passed` names), else the first file of `eval/`. A confirmation suite stays the check you run after the search |
| `--rank-by METRIC` | a metric of the suite (built-in or of the task). Default: the first `"best"` criterion, else the first gate, else `mean_return`. Its direction: the suite's `"best"` criterion on that metric, else its gate on that metric, else higher is better |
| `--parallel P` | runs at once |
| `--seeds S` | seeds per candidate (default 2, at least 2: with one, the noise of the seeds cannot be measured and no candidate could ever win, so `--seeds 1` is refused before the search) |
| `--apply` | write the winner of the last search into `training.json`; the old file is kept as `training.json.before-tune` (later applies keep theirs as `training.json.before-tune-2`, `-3`...: the first copy is never replaced). Refused when the project changed since the search (see below) |

```sh
ppokit-run tune --project . --parallel 2
```

```
Tune: 15 candidates x 2 seeds around training.json, successive halving over 3 rungs (to updates 10, 30, 90; the best third continues, resumed), ranked by success.rate (higher is better) on suite 'mypong_validation', 2 at once, into .../checkpoints/tune.
Rung 1/3: 15 candidates, 15 runs, to update 10
  run 1/15 ... 
  continue: current, lr_high, clip_low, epochs_low, gamma_short, gamma_long
...
Winner: lr_high, success.rate 0.75 after 90 updates, against 0.375 for the current settings (a lead of 0.375, more than the noise of the seeds, ...).
  Actor learning rate: 0.0003 -> 0.0009 (3x larger). Adam step size of the policy network.
  Critic learning rate: 0.001 -> 0.003 (3x larger). Adam step size of the value network.
Nothing was changed. To write these settings into training.json: ppokit-run tune --project "..." --apply
```

```sh
ppokit-run tune --project . --apply
```

```
Applied the settings of 'lr_high' to .../training.json (the former file is kept as training.json.before-tune):
  Actor learning rate: 0.0003 -> 0.0009 (3x larger). Adam step size of the policy network.
  Critic learning rate: 0.001 -> 0.003 (3x larger). Adam step size of the value network.
```

The search lives in `checkpoints/tune/` (`summary.json`, `ppokit.tune/1`, `base/` and
`runs/`); a new search replaces it. `summary.json` is rewritten after each rung; a write
that fails then (a full disk, say) is reported and the search goes on, since the next rung
writes it whole again. Only a failure of the last write ends the search with an error. The
Studio shows it in Training → Settings, under **Find good settings**.

Before the first run, the project is copied once into `checkpoints/tune/base/`; the search
reads its settings, task and suites there, and every run copies that snapshot. Editing the
project or rebuilding its libraries while the search runs therefore changes none of its
candidates. The snapshot is made beside the former search (`base.partial`) before anything
of it is removed: a copy that is refused leaves the former search, its summary and its runs
as they were. A search holds `checkpoints/tune/` while it runs: a second search on the same
project (from another terminal, or the Studio) is refused with "another search or sweep is
running on ..." and leaves the first one alone. The lock is the operating system's,
released when the process ends, even if it crashes or is killed, so a lock is never stale;
its empty file `.ppokit-writer.lock` stays in the folder.

`summary.json` records what the candidates were measured on, in `"inputs"`: the SHA-256 of
`training.json` without the settings the candidates change, of `task.json`, of
`network.json`, of `project.json` and of the curriculum file it names (each read as JSON, so
a file only formatted again keeps its digest), of the environment library it loads (its
bytes, wherever it is found), and the identity of the ranking suite as ppokit-run plays it
(the same `suite_sha256` as in evaluation reports and timelines, so a suite whose seeds are
only written another way keeps it). `--apply` (and the Studio's Apply) refuses, naming the
file, when one of them changed since the search (a rebuilt environment library, a curriculum
switched off in `project.json`...), or when a setting another candidate tried is no longer
the value the search started from: run the search again. A summary written before
`"inputs"` existed is still applied, checking only the values the winner changes; one
written before `"project_sha256"`, `"curriculum_sha256"` and `"environment_sha256"` is
checked on the digests it has.

### Copies of a project

`sweep` and `tune` train throw-away copies of the project, one per run (in the sweep's
output, or in `checkpoints/tune/runs/<run>/project`), made from the snapshot each takes once
before its first run (`base/`); `bench` measures one in a temporary folder. The three make
them the same way. A copy is whole by itself, and everything it writes stays inside it:

- Symbolic links (and Windows junctions) are copied as what they point to: a linked
  `training.json` becomes a real file of the copy, a linked folder a real folder. Nothing
  written in the copy can reach the original through a link. Only the snapshot (`base/`)
  reads the links: the runs copy the snapshot, which holds none, so linked data is read
  once, though each run's copy holds its own copy of it.
- The checkpoints folder is left out, wherever `project.json` puts it (`"checkpoints":
  {"root": ...}`) and whatever path or link leads to it: each copy starts its own.
- The folders at the top of the project that no run reads are left out: hidden folders
  (version control such as `.git`, `.svn`, `.hg`; editor folders such as `.vs`, `.idea`) and
  build trees, named `build`, `build-*`, `build_*` or `cmake-build-*` (a folder such as
  `buildings/` is copied), which can weigh gigabytes. A folder that holds a file
  `project.json` names is kept whatever its name: the environment or network library
  (`"libraries": {"environment": "build/Release/myenv_environment"}` keeps `build/`),
  `settings`, `learnerSettings` and `externalCurriculum`. A file `project.json` names that no
  copy can hold (one in the checkpoints folder) is refused before anything is copied, the
  key named.
- A link that leads back to a folder being copied (a loop) is refused. A link to nothing
  (such as the `.#task.json` an editor makes while `task.json` is being edited) is left out,
  with a note (`Note: ... is a link to nothing; the copy leaves it out.`); one that
  `project.json` names, or that lies on the way to a file it names, is refused, the key
  named.
- The files a run writes, as `project.json` names them (`checkpoints.root`,
  `checkpoints.training`, `checkpoints.policy`, `checkpoints.training_policy`, `journal`,
  `externalCurriculumProgress`), must lie inside the copy. A path that climbs out with
  `..` is refused, the key named (for example `project.json "journal" leads outside the
  project`); an absolute path is already refused when the project is read.

## export

```
ppokit-run export --project DIR --output FILE.h [--model BEST|LATEST | --policy FILE] [--name PREFIX]
```

Writes the actor as one C99 header, and beside it `FILE_test.c`, which checks it on the machine that will
run it, and `FILE_report.md`, its memory and its operations. Default model: the BEST if there is one, else the
latest policy. `--name` changes the prefix of the generated names (default `policy`).

```
Exported ./checkpoints/policy.ppokit (task 'mypong', 5 observations, 1 actions) to pong_policy.h.
Use it: #define POLICY_IMPLEMENTATION in one source file, include the header, then policy_reset(&state) and policy_act(&state, observation, action).
Memory: 5392 bytes of constants, 4 per agent, 292 of arrays on the stack. Details: pong_policy_report.md.
Check it on the machine that will run it: pong_policy_test.c.
```

How to use it, and what it cannot export: [Ship your agent](../guides/ship-your-agent.md).

## bench

```
ppokit-run bench --project DIR [--updates N] [--threads auto|N] [--json FILE]
```

Trains N updates (default 10) on a temporary copy of the project and reports medians.
Nothing is written into the project. The copy is made as `sweep` and `tune` make theirs
([Copies of a project](#copies-of-a-project)): without the checkpoints folder, hidden
folders (`.git`...) and build trees (`build`, `build-*`, `build_*`, `cmake-build-*`) that
hold no file `project.json` names; it is removed at the end,
also after Ctrl+C. `--json` writes the figures (`ppokit.bench/1`).

```
Benchmark of 'mypong' (.): 3 updates, 1 environment, nothing is written into the project.
  collection   427031 environment steps/s  (0.0012 s for 512 steps)
    decide       0.0006 s  51.2 %
    environment  0.0000 s  2.4 %
    record       0.0005 s  44.0 %
  update       0.0068 s/update  75818 rows/s  (512 rows)
  inference    1 agent: median 0.90 us, p99 1.39 us  (20000 calls)
Medians over 3 updates; collection on 1 thread, updates on up to 4, 4 processors.
Measures written to /home/me/mypong/bench.json.
```

What the figures mean and how to act on them: [Performance](../guides/performance.md).

## Other programs

| Program | Usage |
|---|---|
| `ppokit-new` | `ppokit-new <name> [--into DIR] [--template NAME] [--curriculum]`, `ppokit-new --list-templates`; see [Templates](templates.md) |
| `ppokit-studio` | `ppokit-studio` (start screen), `ppokit-studio <project folder>`, `ppokit-studio --check <task.json> <network.json>` (validate a network, no window); see [Studio](studio.md) |
| `ppokit-viewer` | see [eval](#eval) above |

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
