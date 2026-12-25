# My agent does not learn

[Documentation](../README.md) › Guides

Follow these steps in order: each costs more time than the one before, and most problems stop
at the first two. The commands use the `mypong` project of the
[quickstart](../tutorials/quickstart.md). Run them from the folder that **holds** `mypong`: if you are still
inside it, `cd ..` first.

| Step | Question | Tool | In Studio |
|---|---|---|---|
| 1 | What does the run look like? | `report` | Training → Progress → Open report |
| 2 | Does the reward say what I want? | `rewards` | Training → Progress → Rewards |
| 3 | Is a layer of the network stuck? | `train --probe-every` | Training → Progress → Probes |
| 4 | Did my change help this run? | `compare` | Training → Progress → Compare |
| 5 | Does it help on other seeds too? | `sweep` with a `reference` | Training → Settings → Try a change... |
| 6 | Can the computer look for me? | `tune` | Training → Settings → Find good settings |

## 1. Read the report

```sh
ppokit-run report --project mypong
```

**In Studio**, click **Training → Progress → Open report**. Both write one page,
`mypong/checkpoints/report.html`: a verdict, the curves with what each one means, and the **Learning assistant**. The assistant looks for known patterns in the last
updates. On a run without problems, as `mypong` should be, it finds none. Here is what it said
about a real run of another project, an aircraft that stayed at 15 % of successful landings:

```
1. Narrow action distribution may limit exploration. [...] Suite validation failed stopped.rate >= 0.92
at 6 evaluations in a row, updates 350-400, with no clear change [...] Test: restart from the same
checkpoint with a higher entropy coefficient or minimum deviation, on paired seeds.
```

It says what it saw, then which test would confirm it. Treat it as a lead, not as an answer: steps 4 and 5 run the test. To judge a plateau, the
assistant needs evaluations during training. The validation suite of the templates provides
them.

"No known problem pattern" does not prove that all is well. Trust the evaluation: if
`success.rate` is not where you want it, go on.

## 2. Check the reward

```sh
ppokit-run rewards --project mypong --last 20
```

```
  channel                 weight   step mean      |step|   share    active     episode  discounted     corr
  Hit                          1     0.01289     0.01289     92%      1.3%       3.941       1.133    0.412
  Miss                         1   -0.001074    0.001074    7.7%      0.1%     -0.3235     -0.1017    0.235
  Hit (dominant): Dominant: 92% of the reward. The other channels hardly matter next to it; check their weights.
```

Here "dominant" is expected: hitting the ball **is** the goal of Pong. It is a problem when the
dominant channel is not what you want most.

A channel that is "never active" teaches nothing. "Contradictory"
means that the channel falls when the episode goes well. Meaning of each verdict:
[the reward analyzer](training-stability.md#the-reward-analyzer-ppokit-run-rewards).

## 3. Look inside the network

```sh
ppokit-run train --project mypong --updates 50 --probe-every 10
```

Every 10 updates, the run also measures each block: how large its outputs are, how many are
saturated, how much gradient reaches it. Open the project in Studio, **Training → Progress →
Probes**. A layer that is mostly saturated or receives almost no gradient has stopped learning.

When you train from Studio, a project created with `ppokit-new` already records probes. For an older
one, tick **Launch settings → Show N advanced settings → Probes**. A team does not take `--probe-every`: tick
**Training → Settings → Show N advanced settings → Probe the network blocks** instead.

## 4. Change one thing and compare

Copy the project, change **one** setting in the copy, and give both the same number of updates:

```sh
cp -r mypong mypong-fast
# In mypong-fast/training.json: "actor_learning_rate": 0.0009 instead of 0.0003
ppokit-run train --project mypong --fresh --until-update 150
ppokit-run train --project mypong-fast --fresh --until-update 150
ppokit-run eval --project mypong --suite mypong_validation --model LATEST
ppokit-run eval --project mypong-fast --suite mypong_validation --model LATEST
ppokit-run compare --project mypong --project mypong-fast --suite mypong_validation --html > comparison.html
```

`--fresh` restarts from zero. The former run is kept in `checkpoints/archive/`.

The evaluation of `mypong-fast` ends with "not passed" and exit code 3: that is its result, not
an error.

`comparison.html` overlays the curves and says what can be compared (A is the first project).
The lines that matter most:

```
Comparable observations. Learning advantage undetermined.
Return seed by seed: B higher on 0 of 8 evaluation seeds, A higher on 8, equal on 0. Median difference B - A -3.875.
success.rate A 1.0 / B 0.25
```

`success.rate` is the success that the task defines. Do not confuse it with `success_rate`, which counts
every episode that ended before the time limit, won or lost.

Here the faster rate gave a worse agent. But each setting was trained **once**: another
training seed could say the opposite. That is why the page answers "undetermined", and why
step 5 exists.

## 5. Repeat on several seeds

**In Studio**, open **Training → Settings** and click **Try a change...** Choose the
setting and the value to try, then click **Try it on 8 seeds**. Studio trains the current value and
the new one on the same seeds. On `mypong` it takes less than a minute, then it answers:

```
Learning rate 0.0006 is worse than 0.0003.
Better on 1, worse on 6, equal on 1 of 8 seeds (success.rate on 'mypong_validation' after 150 updates, median difference -0.1094; p 0.0469). Keep 0.0003.
```

To know which one learns **faster** rather than which one ends better, set **Compare** to
"how soon it passes" (on the command line, add `"rank_by": "first_pass_update"` to the file below). Use at
least 300 updates on `mypong`: a training that never passes says nothing about speed.

When the new value is better, a **Use** button puts it in your settings. Your settings do not
change otherwise.

**Before you use it, click Confirm on 8 new seeds.** A value picked because it won may only have
been lucky. The same comparison runs again on seeds that no trial used, and the answer starts with
*Confirmed* or *Not confirmed*.

This happens for real. We tried to help an aircraft agent that often stayed stuck at the start, by
raising its minimum deviation (`minimum_log_std`) so that it keeps exploring:

| | Trainings per value | Leaves the first stage | p |
|---|---|---|---|
| First trial | 18 | 31 % sooner | 0.034 |
| New seeds | 20 | 8 % later | 0.73 |

The first trial alone would have changed the setting for nothing. More exploration can still help
your project: try it, then confirm it.

**On the command line**, you can also compare several settings or reward weights at once. Describe
the settings in a file, `rate.json`, beside the project:

```json
{
  "schema": "ppokit.sweep/1",
  "updates": 150,
  "seeds": [1, 2, 3, 4, 5, 6, 7, 8],
  "suite": "mypong_validation",
  "settings": [
    { "name": "base" },
    { "name": "fast", "ppo": { "actor_learning_rate": 0.0009 } }
  ],
  "reference": { "settings": "base" }
}
```

```sh
ppokit-run sweep --project mypong --spec rate.json --parallel 4
```

```
  rank settings             weights          seeds failed      mean    median       std       min       max      steps/s
  1    base                 base                 8      0    0.7969     0.875    0.2315    0.4062         1    3.762e+04
  2    fast                 base                 8      0    0.6172    0.6406    0.4025    0.0625         1    3.729e+04
Against base / base, training seed by training seed (a failed seed is worse than any score):
  fast / base: no difference shown (better on 3, worse on 4, equal on 1; median difference -0.1719; p 0.375)
```

Step 4 made the faster rate look clearly worse. Over 8 training seeds it wins three times and
loses four: nothing is proven, so keep the setting you have. To confirm a "better", run the same
file again with other `seeds`, under another name. How to read the other answers:
[Is the difference more than luck?](../reference/cli.md#is-the-difference-more-than-luck)

## 6. Let the computer look

```sh
ppokit-run tune --project mypong --suite mypong_validation --parallel 4
```

It tries your settings and 14 variations of them, and tells you whether one beats them by more than the
luck of the seeds ([`tune`](../reference/cli.md#tune)). Its last line is the answer:

```
Your current settings stay (success.rate 0.3906 after 90 updates): the best other candidate, lr_high (0.625), leads by 0.2344, not more than the noise of the seeds (1.504): nothing to change.
```

## Does the agent look at the right thing?

In Studio, open **Training → Time machine → Try another input...**, choose an input that should matter and
change it at any moment of a replay. If the action and its probabilities do not move, the agent
ignores that input there: check that it is in a sensible unit and range in `task.json`
([how it works](../reference/studio.md#training-time-machine)).

## Still stuck?

Make the task easier first with a [curriculum](../reference/project-files.md#curriculumjson), then check the
stability options in [Training stability](training-stability.md). An error message rather than a
bad score: [Troubleshooting](troubleshooting.md).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
