# The Studio: `ppokit-studio`

[Documentation](../README.md) › Reference

New to PPOStudio? [Your first agent, in pictures](../tutorials/first-agent.md) shows these pages in use.

`ppokit-studio` is the desktop front end of a project folder. It reads and writes the same
files as the command line, and its Train, Evaluate and Play buttons run `ppokit-run` in
the background. Everything it shows can also be done from a terminal: see
[Command line](cli.md).

```sh
ppokit-studio                      # start screen
ppokit-studio path/to/mypong       # open that project
ppokit-studio --check task.json network.json   # validate a network, no window ("valid: network.json")
```

| You look for | Go to |
|---|---|
| how to open or create a project | [Start screen](#start-screen) |
| the buttons at the top, the launch settings, the menu | [The project window](#the-project-window) |
| where the project stands | [Overview](#overview) |
| what the agent sees, does and wins, and the curriculum | [Environment](#environment) |
| the drawing of the actor and the critic | [Network](#network) |
| the PPO settings, and how to find better ones | [Training: Settings](#training-settings) |
| the curves of a training | [Training: Progress](#training-progress) |
| how the agent learned | [Training: Time machine](#training-time-machine) |
| the exam of the agent | [Evaluation](#evaluation) |
| what the program printed | [Console](#console) |
| pause, stop, change a weight while it trains | [Live weights and stopping](#live-weights-and-stopping) |

## Start screen

**Question: which project do I work on?**

![The start screen: Watch an AI learn Pong, Open project, New project](../images/studio/studio-start.png)

**Watch an AI learn Pong** opens a ready project and trains it at once, with the player beside
the curves. Training stops when the agent wins all 64 validation games, about 2 to 4 seconds on
a 4-core computer, and its BEST plays. The project is `pong_demo` in the `PPOStudio` folder of your home
folder. Each click, and Train in that project, learns from zero: the former run goes to
`checkpoints/archive`. The files you changed are kept (after an update of PPOStudio, a changed `task.json`
becomes `task.json.before-update`); delete the folder to get the original back (its `about-this-demo.txt`
says so). If the demo already trains in
another window, it is opened without starting. A folder named `pong_demo` that is not the demo (a project of
yours, for instance) is never touched: the demo goes to `pong_demo_2`. The button is absent from a PPOStudio built without its
Pong example.

Open a folder that holds a `project.json`, reopen
one of the recent projects (the Studio never searches the disk), or **New project**: pick a
card (Reach, Pong, Team, Memory, the [templates](templates.md)), a name and a folder, and
optionally "Use a curriculum". A name such as "My Game" is welcome: the form shows the name
the folder gets (`my_game`), and says so when that folder already exists. Create writes the
same files as `ppokit-new` and opens the project. A template project has C++ sources: build
it once, in a terminal, before Train. The Studio builds nothing itself: until then the
**Overview** says **Not built yet**, and **How to build it** opens the `README.md` of the
project, which has the two lines to type with your own folders.

Train, Evaluate and Play are dimmed meanwhile. The Studio sees the build by itself: nothing
to reopen.

## The project window

The top bar names the project and what is running. It holds **Train**, **Evaluate** and
**Play** (Pause and Stop while a program runs; Stop asks the run to save at the next update
boundary, Kill ends it at once). Unsaved network or training changes are saved before a
launch. A training that `project.json` stops at a goal (`--until-passed`) ends with "Goal reached at
update N. Press Play to watch it." A training whose last test did not pass says which test and how
far it is: "Goal not reached: 'pong_validation' at 40 % of 95 %. Press Train to continue, or Play to
watch BEST (update 150)."

**Evaluate** and **Play** are dimmed while the project has no trained agent ("Train first."), or when
Launch settings ask for the BEST and no test keeps one; they come back once a training has saved an
agent. A test that keeps no BEST of its own is evaluated with the BEST of the project when there is
exactly one, and the status says whose it is ("Model: BEST of 'my_pong_validation', update 150").
A program that fails says why in the same line, and what to press next: the project is busy in another
window or a terminal, a file does not read (with the line), an agent file is missing, the program was
killed. The Console keeps everything it printed. Closing the game window of Play (Esc, or its close
button) ends Play, and so does opening a replay, which takes that window; a training goes on without it.

A file changed in another editor is read again by itself, within a second or two. A page with unsaved
changes keeps them, and its Save then writes nothing: "Not saved: the file changed on disk. Press
Revert, then change it again." On the Network page, a second Ctrl+S replaces the file, and **Open the
file and lose this drawing** takes it instead. A drawing whose file was removed stays, to be saved again.

**Launch settings...** opens a small panel with the choices of this window: **Start** (as the project
says, continue, or from scratch: the former run is archived, and the next Train continues the new
one), **Length** (more updates, or up to an
update; by default the length written in `project.json`, else 100 more updates) and **History**
(**Keep learning history**, `--history-every`, needed by the Time machine; already ticked when
the project asks for it, as Pong does). Behind **Show N advanced settings**: probes, threads, the
policy evaluated and played (BEST, LATEST, a custom file) and how long Studio waits for a stopped
training.

![The panel of the launch settings: Start, Length and History](../images/studio/studio-launch-settings.png)

For a single-agent project that trains with `ppokit-run` and `ppokit_graph_network`,
check **Launch settings → Show N advanced settings → Probes** and choose the interval in updates (initially 10).
Inspect the results in **Training → Progress → Probes**. Smaller intervals grow the journal faster.
Unchecking restores the project command, including any interval it declares:
a project made by `ppokit-new` or New project may already record probes with the box unticked.
If an older module refuses the option, uncheck it or update the runner and graph
module together. This choice stays in the current window.

The menu has six entries, in the order of the work. Two of them have tabs. An amber dot marks
a page whose files have a problem: hover over it to read the message. Once the file is repaired
and saved, in any editor, the page reads it again by itself. A green dot marks a
training in progress, a grey ring unsaved changes. A **?** beside a name holds its explanation:
hover over it.

| Entry | Tab | The question it answers |
|---|---|---|
| Overview | | Where does my project stand? |
| Environment | Task | What does the agent see, control and get rewarded for? |
| | Settings | With which settings does the simulation run? |
| | Curriculum | Should training start easy, and how far has it got? |
| Network | | Which blocks turn observations into actions and values? |
| Training | Settings | Which PPO settings, could better ones be found, and is a change really better? |
| | Progress | Is the training going well, right now? |
| | Time machine | How did the agent learn, and when did it click? |
| Evaluation | | On which seeds, and with which conditions, is the agent judged? |
| Console | | What did the program print? |

### Overview

![The Overview of a trained Pong: its curve, its BEST, its last evaluation, and one line per part of the project](../images/studio/studio-overview.png)

First the agent. **Last training** says when it ran and for how long, and draws the mean episode
reward, with three figures (BEST, LATEST, the last evaluation) and, with a curriculum, the
current stage. **Open progress** shows the full curves. A project that came with its model
but not its journal says **Trained**, without a curve. A new one says **Not trained yet**. One
whose libraries are not built says **Not built yet**, with a link to the `README.md` of the
project, which says how.

Then the project, one line per part; a name opens its page. **Show how it learns** draws one PPO
update as boxes (collect, advantages, policy, critic, repeat) with the project's own numbers; for
a team it adds what MAPPO changes.

### Environment

![The Task tab: five values seen, one choice, two rewards with their weights and what they are worth](../images/studio/studio-task.png)

**Task** shows `task.json`: what the agent sees, what it controls, what it is rewarded for (a table:
**Reward**, **Name**, **Weight**, [**Seen from the start**](#what-each-reward-is-worth)) and the metrics it is judged on. Type a new weight: it is saved in
`task.json`, and the next **Train** takes it, even when it continues a training. No rebuild is needed.
The line under the table says what the next Train takes, or which other weight the training keeps (one changed
live in **Progress**, for example).
**Try a change...** and **Find good settings** train copies, with the weights of the library.
For the rest, the environment library sets the task: click **Open task.json**, change it, then rebuild. **Change a kind** changes the type of an action here;
it needs a rebuild and a new training too. **Show details** gives the files and, when the project
has a curriculum, the scenario parameters a stage can set.

#### What each reward is worth

**Seen from the start** estimates, before any training, what each reward adds up to over the longest episode, seen
from its first step: points that come k steps later count gamma^k. The bars compare the rewards with each other.
Rest the mouse on a line for the points, when they come, in how many episodes, and the sum without gamma. Amber marks
a reward given once in an episode and of which less than a tenth is left at the start: the agent hardly sees it from there. A
larger gamma, a shorter episode or smaller rewards on the way help.

The points come from the game itself, which the Studio plays at random for a moment, in the first stage of the
curriculum if there is one. So this is an estimate, not a score to expect:

- a reward given once, a win for example, is counted at the last step, the least favourable case;
- the others keep the frequency and the points of random play: a trained agent does better, and a reward for progress
  is often negative here. In one channel that mixes a cost of each step with a prize on the way, the prize is
  spread over the steps too: give it a channel of its own;
- **not seen** means that random play never got it, **not a number** that the game has a fault to fix, and
  **guides only** marks a [potential](../guides/training-stability.md).

**Longest episode** is the longest one random play met. When random play always ends early, as in Pong, type the time
limit of your game: it changes the estimates, not the game. **Reset** goes back to
the one of random play.

**Settings** exists only when the project has a settings file. A value is editable only where the
environment allows it.

**Curriculum** exists only when `project.json` declares a curriculum, as the templates do. It holds
the switch **Use a curriculum** (`"curriculumEnabled"` in `project.json`), then where the training
stands ("Stage 1 of 2: pair", with the share of its last episodes that succeed, or "Completed: all 2
stages passed") and the stages of `curriculum.json` as a row of buttons. Switching it off keeps both.

A stage shows its rule as one sentence, "Moves on when 80 % of 50 episodes succeed." (for the last
stage, "The curriculum is completed when ..."), and what it sets in the environment. The numbers of
the sentence and the values the stage sets are fields: type a new one, then **Save** (**Revert**
drops the changes). A share of episodes is between 1 and 100 %, and at least 1 episode is counted.
Two numbers of a parameter `task.json` declares with a range read "Team size from [2] to [2]":
the environment draws between them; the tooltip of the name says what the task allows. Before it
writes the file, Save reads it with the reader of `ppokit-run` and compares the values you changed
with what `task.json` lets a stage set (`"scenario"`): a file a training would refuse is not
written, and the page says why ("Not saved: Stage 'pair' sets Team size from 2 to 5: the task
allows 2 to 3."). Stage names, new stages and the metric a rule counts are changed in the file:
**Open the file**, at the bottom of the page, which reads it again once it is written. A file that
no longer reads is said at the top of the page with its line; Train then starts nothing until it
is fixed.

A training keeps its progress in the curriculum it was trained with. After a change, the next
**Train** keeps the trained agent and starts the stage it had reached again; the save says so
("Saved. Train restarts at stage 2 (trio)."), and so do the Overview and Progress until that Train. A
stage added after the last one, once all are passed, simply goes on ("Train goes on at stage 3
(quartet)."). To train a stage that is already passed again: **Launch settings > Start > From
scratch**. Switching the curriculum off and on changes none of this. Once every stage is passed, the training ends on "Curriculum completed at update 53.
Press Play to watch it.", and Train then starts nothing and says how to train further:
"Curriculum completed: nothing left to train. Change a stage or switch off "Use a curriculum" to
train further."

### Network

![The actor of Pong: two inputs, a concat, an MLP and a categorical head. The line below says Ready to train](../images/studio/studio-network.png)

The actor and critic graphs of `network.json`, and the Observers canvas (what feeds the
viewer). Without that file the page is an empty drawing, and Train waits for it. "+ Add block" opens the palette; drag a block onto the canvas or onto a wire.
Drag from pin to pin to wire. Double-click a block for its settings. Delete removes,
Ctrl+Z / Ctrl+Y undo and redo, Ctrl+S saves. The mouse wheel zooms, the middle button moves the
canvas. The status line runs the same validation as training after every change, and the faulty
node, port or wire turns red with the message. While the network has a problem, Train, Evaluate and
Play start nothing and save nothing: `network.json` keeps the last network you saved, and your changes
stay in the editor. Ctrl+S still saves the network as a draft, and says so.
Components are the "Custom" family; "Add a DLL..." copies a library into `components/`.
Block reference: [Network blocks](blocks.md).

### Training: Settings

![The five settings that matter most, then Find good settings and Try a change](../images/studio/studio-settings.png)

This tab edits the PPO settings in `training.json`. A status line says whether the values work
together. The five settings that matter most come first (learning rate, horizon, data per update,
exploration, parallel environments), each with its state ("default", or a Reset link when
`training.json` sets it). The **?** beside a name says what the setting does. Rates and
sizes have **/2** and **x2** beside the number. The rest is behind **Show N advanced settings**.
A setting the training would not use (the end of a schedule that is off) is not shown.
In a narrow window each control moves below its name.

Under the settings, two buttons help you to improve them.

**Find good settings** runs `ppokit-run tune` and shows its leaderboard (a score over fewer seeds than
the search ran says how many failed, `0.75 (1 failed)`: a failed seed counts against its
candidate). Nothing changes in `training.json` until you click **Apply these settings**. That
button refuses a search measured on another `training.json`, `task.json`, `network.json`,
`project.json`, curriculum, environment library or suite than the project has now, and says which
file changed: search again.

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

**Try a change...** answers "is this value really better, or was it luck?".
Choose a setting, a value and the number of seeds. Studio trains the current value and the new
one on the same seeds, on copies of the project, then says *better*, *worse* or *no difference
shown*. Each trial takes seeds that no trial of the project used. After a gain, **Confirm on N new
seeds** repeats the same comparison and answers *Confirmed* or *Not confirmed*: a value picked because
it won may only have been lucky. **Use** puts the value in the page, and **Save** keeps it. Example and
advice: [My agent does not learn, step 5](../guides/why-not-learning.md#5-repeat-on-several-seeds). The seed
and the data per update are not offered: at the same number of updates, more data is more
experience, not a better setting. A verdict made before the project changed says so. Each
trial keeps its runs in `checkpoints/seed-trials/`: you can delete that folder to free space.

### Training: Progress

![The Progress tab: the verdict Going well, the curve of the return, and where the return comes from](../images/studio/studio-progress.png)

The curves and the health of the last training, live while it runs, read from
`checkpoints/metrics.jsonl`. A summary line says in plain words whether it goes well and, once the
training has ended, whether its last test passed ("Goal not reached. 'pong_validation' at 40 % of
95 %. The return was still rising: train longer."). With a
curriculum, the line above it says where it stands: "Stage 1 of 2: pair · 62 % success, moves on
at 80 %" (for the last stage, "completes at 80 %"), then "Curriculum completed: all 2 stages
passed". Its figures are those of the last checkpoint; the stage is named from the first update.

**Open report** writes the page of [`ppokit-run report`](cli.md#report) as `checkpoints/report.html` and
opens it in your browser: the verdict, the curves with what they mean, and the learning
assistant, in one file that you can send as it is. The **...** menu beside it stops following the
run, or reads the journal again now.

Six tabs give the detail:

- **Rewards**: the return per episode and what its trend means; "Where the return comes
  from", one row per reward channel with its share and its weight. While the Studio
  supervises a training, a weight can be changed live; it applies at the next update.
- **Learning** opens with the [learning assistant](cli.md#learning-assistant).
  It lists possible reasons with measurements and a test for each, or says that it found no
  known problem pattern.
  Compare a reference first to include its comparability result. Choose
  **Check evaluation X-ray** for a background audit. A new journal snapshot
  invalidates an earlier audit. No settings change. When the project has no X-ray of its latest
  policy, the button records one first: it plays the validation suite, then checks it.
  Below it are at most three questions (is the policy changing at a safe pace, is it still
  exploring, does the critic track changes in its targets), each with a verdict and curves.
  A suggested setting links to **Training → Settings**. Explained variance alone cannot tell you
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
  configured interval. For a single-agent graph, use **Launch settings → Probes** or start training with
  [`--probe-every N`](cli.md) and open the project to inspect the recorded updates.
  Open **Inspect block values** for the selected network at its latest probe.
  Each row gives the output count, mean, standard deviation, range and recorded
  gradient norm. The count refers to scalar outputs across samples and units.
  A gradient can be recorded independently of the output count.
- **Speed**: where the time goes (decisions, environment, record, update) and what would
  make training faster.
- **Settings used**: the settings this run was started with, read only.
- **Compare** overlays a reference project A with the displayed run B. Enter A's folder,
  optionally a suite, and choose **Compare runs**. Refresh the snapshot after either run
  changes. See [comparison checks and limitations](cli.md#compare).

Train opens the player beside the curves; close it to give them the full width. "Open viewer" starts `ppokit-viewer` on the run's world. The verdicts are explained in
[PPO step by step](../tutorials/ppo-step-by-step.md#5-read-the-run-the-health-verdicts).

### Training: Time machine

![The Time machine: one point for each snapshot, and the sentence It clicked at update 150](../images/studio/studio-time-machine.png)

The same seeded episodes replayed by the policy of update 0, 25, 50...: how the agent
learned and where it clicked. It needs a learning history: tick **Keep learning
history** at the bottom of the page or in the launch settings (or train with `--history-every N`).
**Build timeline** runs `ppokit-run timeline`. Then the page shows "where it clicked" in one sentence, the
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

### Evaluation

![The Evaluation page: 8 seeds of 4 games, pass if success.rate is at least 0.95, and the results of the training](../images/studio/studio-evaluation.png)

One tab per suite of `eval/`, and **+ Add suite**. A suite is a test: games the agent never trained
on, and what it must reach. **Evaluate now** plays the suite shown; **Evaluate** in the top bar plays
them all and opens this page.

The rules are a table:

| Rule | What you choose |
|---|---|
| **Play** | the seeds, and the number of games for each |
| **Pass if** | the conditions. Without any, the suite always passes: it only measures. **Metrics** shows what a condition can use |
| **During training** | whether the suite also runs every N updates, and what more it must reach for the goal to be reached |
| **Keep as BEST** | the criteria that decide whether a passing agent replaces the BEST. A new project has two, on the suite that runs during training; a suite without any says **Never**, until you add one with **Change** |
| **Name** | the name of the suite and of its file, with **Duplicate** and **Remove** |

The results are below: the BEST, the last evaluation on demand (until a later campaign replaces it; it says
*Former agent, evaluate again* once the project has another agent), then the campaigns of the training, newest first,
with "passed" or the first condition that failed. A suite that `ppokit-run` would refuse is never saved.

In BEST results, **termination rate** is the built-in `success_rate`, the fraction of
episodes that ended by termination instead of truncation. A missed ball ends a
Pong episode too. Use the task metric `success.rate` to gate or rank Pong by
wins. A suite made with **+ Add suite** proposes `success.rate` when the task has a `success`
metric, else the only metric of this kind that another suite already asks to reach, else `success_rate`.

### Console

What `ppokit-run` printed for the last Train, Evaluate, Play or timeline.

## Live weights and stopping

The Studio supervises a run through a UDP session (`"controlProtocol": "udp/1"` in
`project.json`): pause, resume, stop with a save, reward weights applied at the next update
boundary. A training started from a terminal is not supervised: the top bar says "Training
elsewhere", Train is dimmed until it ends, and the Progress tab follows its journal. To pause it and
change its weights from the Studio, choose **... > Connect a terminal run** on the Progress tab (a
link on the page itself before the first curves), then start it with the argument that
**Copy --control argument** gives. A program of yours that keeps [its own loop](../tutorials/your-own-loop.md) connects the same way.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
