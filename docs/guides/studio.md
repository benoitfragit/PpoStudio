# The Studio: `ppokit-studio`

New to PPOStudio? [Your first agent, in pictures](first-agent.md) shows these pages in use.

`ppokit-studio` is the desktop front end of a project folder. It reads and writes the same
files as the command line, and its Train, Evaluate and Play buttons run `ppokit-run` in
the background. Everything it shows can also be done from a terminal: see
[Command line](cli.md).

```sh
ppokit-studio                      # start screen
ppokit-studio path/to/mypong       # open that project
ppokit-studio --check task.json network.json   # validate a network, no window ("valid: network.json")
```

## Start screen

**Question: which project do I work on?** Open a folder that holds a `project.json`, reopen
one of the recent projects (the Studio never searches the disk), or **New project**: pick a
card (Reach, Pong, Team, Memory, the [templates](templates.md)), a name and a parent
folder, and optionally "Use a curriculum". Create writes the same files as `ppokit-new`
and opens the project. A template project has C++ sources: build it once (see the
[quickstart](../../README.md)) before Train; until then the Network page reports
`component library not found: <name>_visualiser`.

## The project window

The top bar names the project and what is running. It holds **Train**, **Evaluate** and
**Play** (Pause and Stop while a program runs; Stop asks the run to save at the next update
boundary, Kill ends it at once). Unsaved network or training changes are saved before a
launch. **Launch settings...** chooses, for this window only: start from scratch
(the former run is archived) or resume, the training budget (additional updates or an
absolute target; by default the length written in `project.json`, else 100 more updates), the policy evaluated and played (BEST, LATEST, a custom file),
collection threads, **Keep learning history** (`--history-every`, needed by the Time
machine) and the graceful stop timeout.

For a single-agent project that trains with `ppokit-run` and `ppokit_graph_network`,
check **Record PPO probes** and choose the interval in updates (initially 10).
Inspect the results in **Run → Probes**. Smaller intervals grow the journal faster.
Unchecking restores the project command, including any interval it declares.
If an older module refuses the option, uncheck it or update the runner and graph
module together. This choice stays in the current window.

The menu has four parts. A page whose files have a problem carries an amber dot; hovering
it shows the message, which is also the first line of the page.

| Page | Group | The question it answers |
|---|---|---|
| Overview | | Where does my project stand? |
| Environment | Set up | Which simulation, with which scenario settings? |
| Task | Set up | What does the agent see, control and get rewarded for? |
| Network | Set up | Which blocks turn observations into actions and values? |
| Training | Train | Which PPO settings, could better ones be found, and is a change really better? |
| Curriculum | Train | Should training start easy, and how far has it got? |
| Evaluation | Train | On which seeds, and with which pass conditions, is the policy judged? |
| Run | Follow | Is the training going well, right now? |
| Time machine | Follow | How did the agent learn, and when did it click? |
| Console | Follow | What did the program print? |

### Overview

One block, "Last training": when it ran and for how long, the curve of the mean episode
reward, three figures (BEST, LATEST, the last evaluation) and, with a curriculum, the
current stage. A project never trained shows nothing yet. The link **How it learns** draws
one PPO update as boxes (collect, advantages, policy, critic, repeat) with the project's own
numbers; for a team it adds what MAPPO changes.

### Environment and Task

Environment shows the simulation library and the scenario settings it accepts; a value is
editable only where the environment allows it. Task shows `task.json`: observation groups,
actions, reward channels, metrics. The task is set by the environment library: change it in
`task.json` and rebuild.

### Network

The actor and critic graphs of `network.json`, and the Observers canvas (what feeds the
viewer). "+ Add block" opens the palette; drag a block onto the canvas or onto a wire.
Drag from pin to pin to wire. Double-click a block for its settings. Delete removes,
Ctrl+Z / Ctrl+Y undo and redo, Ctrl+S saves. The status line runs the same validation as
training after every change, and the faulty node, port or wire turns red with the message.
Components are the "Custom" family; "Add a DLL..." copies a library into `components/`.
Block reference: [Network blocks](blocks.md).

### Training

The Training page edits the PPO settings in `training.json`. A status line says whether
the values work together. In a narrow window each control and its reset link move
below the explanation. Section subtitles wrap below their titles when space runs out.
The five settings that matter most come first (learning rate, horizon, data per update,
exploration, parallel environments), each with a sentence, a suited widget and its state
("default", or a Reset link when `training.json` sets it). Ctrl+click a slider to type an exact
number. The rest is behind **Show N advanced settings**. **Find good
settings** runs `ppokit-run tune` and shows its leaderboard (a score over fewer seeds than
the search ran says how many failed, `0.75 (1 failed)`: a failed seed counts against its
candidate); nothing changes in `training.json` until you click **Apply**. Apply refuses a
search measured on another `training.json`, `task.json`, `network.json`, `project.json`,
curriculum, environment library or suite than the project has now, and says which file
changed: search again.

In a narrow window, the leaderboard lists scores below each candidate. The label
next to each score gives the update budget for that stage of the search. Long
setting changes wrap onto the next line.

After a search with multiple training seeds, open **Compare scores by seed** below
the leaderboard. Each row pairs the current settings with the best challenger by
seed at the final budget. The heading gives the suite, metric, preferred direction
and number of seeds scored by both finalists. For example, each finalist might
score one of two seeds, yet have no scored seeds in common. The rows show which runs
failed, stopped early or completed the curriculum early.

Opening the comparison leaves the ranking and training files unchanged. Studio
keeps the comparison open when the same challenger returns after a refresh. If a
multi-seed summary names a challenger but the results cannot be paired reliably,
Studio replaces the link with a warning about the inconsistent summary.

**Try one change on several seeds** answers "is this value really better, or was it luck?".
Choose a setting, a value and the number of seeds. Studio trains the current value and the new
one on the same seeds, on copies of the project, then says *better*, *worse* or *no difference
shown*. Each trial takes seeds that no trial of the project used. After a gain, **Confirm on N new
seeds** repeats the same comparison and answers *Confirmed* or *Not confirmed*: a value picked because
it won may only have been lucky. **Use** puts the value in the page, and **Save** keeps it. Example and
advice: [My agent does not learn, step 5](why-not-learning.md#5-repeat-on-several-seeds). The seed
and the data per update are not offered: at the same number of updates, more data is more
experience, not a better setting. A verdict made before the project changed says so. Each
trial keeps its runs in `checkpoints/seed-trials/`: you can delete that folder to free space.

### Curriculum

The stages of `curriculum.json`, the switch that turns the curriculum on or off
(`"curriculumEnabled"` in `project.json`), and the progress of the current run.

### Evaluation

One tab per suite of `eval/`, and "+ Add suite". The results come first: the BEST, the
last evaluation on demand, then the campaigns of the training journal, newest first, with
"passed" or the first condition that failed. Below, the rules as sentences: the scenarios
(seeds, episodes per seed), the pass conditions, whether a campaign runs every N updates
during training, and the criteria that decide whether a passing campaign replaces the BEST.
A suite that `ppokit-run` would refuse is never saved.

In BEST results, **termination rate** is the built-in `success_rate`, the fraction of
episodes that ended by termination instead of truncation. A missed ball ends a
Pong episode too. Use the task metric `success.rate` to gate or rank Pong by
wins. Check the default `success_rate` gate when adding a suite.

### Run

The curves and the health of the last training, live while it runs, read from
`checkpoints/metrics.jsonl`. A summary line says in plain words whether it goes well, then
six tabs:

**Open report** writes the page of [`ppokit-run report`](cli.md#report) as `checkpoints/report.html` and
opens it in your browser: the verdict, the curves with what they mean, and the learning
assistant, in one file that you can send as it is.

- **Compare** overlays a reference project A with the displayed run B. Enter A's folder,
  optionally a suite, and choose **Compare runs**. Refresh the snapshot after either run
  changes. See [comparison checks and limitations](cli.md#compare).

- **Rewards**: the return per episode and what its trend means; "Where the return comes
  from", one row per reward channel with its share and its weight. While the Studio
  supervises a training, a weight can be changed live; it applies at the next update.
- **Learning** opens with the [learning assistant](cli.md#learning-assistant).
  It lists possible reasons with measurements and a test for each, or says that it found no
  known problem pattern.
  Compare a reference first to include its comparability result. Choose
  **Check evaluation X-ray** for a background audit. A new journal snapshot
  invalidates an earlier audit. No settings change.
  Below it are at most three questions (is the policy changing at a safe pace, is it still
  exploring, does the critic track changes in its targets), each with a verdict and curves.
  A suggested setting links to Training. Explained variance alone cannot tell you
  whether to raise or lower the critic learning rate.
  Studio and the HTML report need 15 updates to compare two five-update entropy
  windows ten updates apart. A gap, a change of stage or reward weights, or a
  window with missing actor samples makes the comparison inconclusive.
  Mean entropy within 0.01 nats of zero prompts a check of legal actions or
  continuous action deviation. A single legal action gives zero entropy, and
  a Gaussian can have zero differential entropy with nonzero deviation.
  Check sampled actions before concluding that exploration stopped.
- **Probes** shows the recorded output distribution and parameter gradient norms per
  block. Check the update number and how many blocks had parameters and observed
  outputs. A gap in an output curve means no usable measurement. A zero output can come
  from an active ReLU on a particular input. Large values alone do not identify
  saturation, so the warning requires an explicit tanh or sigmoid label. A small
  gradient on one update cannot establish that learning has stopped. Recording
  depends on the backend. The graph MAPPO runner exports these events at the
  configured interval. For a single-agent graph, use **Record PPO probes** or start training with
  [`--probe-every N`](cli.md) and open the project to inspect the recorded updates.
  Open **Inspect block values** for the selected network at its latest probe.
  Each row gives the output count, mean, standard deviation, range and recorded
  gradient norm. The count refers to scalar outputs across samples and units.
  A gradient can be recorded independently of the output count.
- **Speed**: where the time goes (decisions, environment, record, update) and what would
  make training faster.
- **Settings**: the run's hyper-parameters, read only.

"Open viewer" starts `ppokit-viewer` on the run's world. The verdicts are explained in
[PPO step by step](../tutorial-ppo.md#5-read-the-run-the-health-verdicts).

### Time machine

The same seeded episodes replayed by the policy of update 0, 25, 50...: how the agent
learned and where it clicked. It needs a learning history: tick **Keep learning
history** in the launch settings (or train with `--history-every N`). **Build timeline**
runs `ppokit-run timeline`. Then the page shows "where it clicked" in one sentence, the
score against the update (click a point or drag the slider), **Play** (the viewer opens on
that snapshot with all snapshots loaded: PageUp and PageDown switch at the same step), and
**Compare with** (a second snapshot) and **Flip A/B**.

**Try another input...** answers "would the agent have decided otherwise?". Choose an input (only
those that moved in the replay are listed) and a step, then **Open in the viewer**. The replay opens
paused. Go to the moment you want, press **F8** or **F7** to raise or lower the input, and read the
action and its probabilities before and after. **R** puts the input back. The picture and
the other blocks do not move: only the **input shift** block, at the top right, shows the change. The
input stays within the values seen in the replay. Actions are numbered from 0, in
the order the environment defines: in Pong, 0 is left, 1 is stay, 2 is right. With `ball_x` chosen, **F7**
moves the ball left, so `P(0)` should rise. If nothing changes, the agent does not use that input there.
It needs one agent that chooses one action from a list, without memory; otherwise the page says
which condition is missing. The same measure on the command line: [`xray-shift`](cli.md#xray-shift).

A timeline that no longer shows the project is said outdated, with the reason, and **Build
timeline** is suggested. The page reads the learning history as `ppokit-run timeline` does:
`history/index.json` while it still describes the snapshot folders, the folders themselves
when it does not (a training whose index could not be rewritten), so a stale index never
makes a rebuilt timeline look outdated. The reasons: the training kept other snapshots; a snapshot of the same update
holds another policy (a run resumed from an earlier save kept it again); the suite was
edited (seeds, episodes, gates: the scores and pass marks shown are the former suite's,
unsaved edits included, since a build saves them first); the task contract changed; or the
file does not record its suite and task and cannot be checked.

### Console

What `ppokit-run` printed for the last Train, Evaluate, Play or timeline.

## Live weights and stopping

The Studio supervises a run through a UDP session (`"controlProtocol": "udp/1"` in
`project.json`): pause, resume, stop with a save, reward weights applied at the next update
boundary. A training started from a terminal is not supervised; the Run page still follows
its journal.
