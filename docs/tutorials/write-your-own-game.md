# Write your own game

[Documentation](../README.md) › Tutorials

You have a game in mind and want an agent to learn it. This page shows what to write, on two small complete
games that you copy and change. You need to read simple C++. You do not need to know machine learning.

To write everything yourself from an empty folder, network and curriculum included, follow [From scratch](from-scratch.md).
Your game is in Python, or you prefer Python? See [Teach an AI to play Flappy Bird](python-games.md): nothing to build.
Your program must keep its own loop? See [Bring your own loop](your-own-loop.md).
If you never trained an agent, do [Your first agent, in pictures](first-agent.md) first: 15 minutes, almost no code.

**You write one library, the game** (a `.dll` on Windows, a `.so` on Linux). PPOStudio does the training. There is
no library to write for the evaluation either: it is a small text file.

| Step | You will |
|---|---|
| [1](#1-copy-an-example-and-see-it-learn) | copy an example and see it learn |
| [2](#2-the-files) | see which file does what |
| [3](#3-the-rules-environmentcpp) | read the rules of the game |
| [4](#4-the-names-taskjson) | give a name to each number |
| [5](#5-good-enough-the-evaluation) | decide when the agent is good enough |
| [6](#6-make-it-your-game) | turn the example into your game |
| [7](#7-something-goes-wrong) | fix the usual mistakes |

A few words come back everywhere:

| Word | Meaning |
|---|---|
| **step** | one instant of the game: the agent acts once |
| **episode** | one whole game |
| **update** | one learning step, after a few games |
| **seed** | the number that sets the dice: the same seed gives the same games |
| **LATEST** | the agent at the end of the training |
| **BEST** | the best agent seen during the training, kept in its own file |

## 1. Copy an example and see it learn

You need PPOStudio installed ([how](../install.md)), CMake and
a C++ compiler. `$HOME/ppostudio` below is the folder where you installed PPOStudio.

**Choose the example closest to your game:**

| | `lander` | `cart` |
|---|---|---|
| The game | a ship falls, its motor slows it down, it must land softly | a cart rolls on a line, it must stop on the mark |
| The agent decides | **one choice**: motor off or on | **one fine value**: how hard to push, from -1 to 1 |
| Has a picture | yes | no, so fewer files |

This page follows `lander`. `cart` has the same files, in the same order. Without a picture, **Play** shows nothing:
judge it with **Evaluate**. If you want to watch your game, start from `lander`.

![The lander, its motor on, above the ground](../images/your-own-game/play.png)

**Copy it and give it your name.** The word `lander` must become your name in every file.

- On Linux, in a terminal:

  ```sh
  cp -r "$HOME/ppostudio/share/PPOStudio/examples/lander" mygame
  cd mygame
  sed -i 's/lander/mygame/g' *.* eval/*.json
  ```

- On Windows: copy the folder `share\PPOStudio\examples\lander` with the Explorer and rename it `mygame`. Open it
  in your code editor and use *Replace in files*, with *Match case* on: `lander` becomes `mygame`. Then open
  PowerShell in this folder for the next commands.

A name has small letters, digits and `_`, and starts with a letter. Avoid the words of C++, such as `time` or `class`.
`Lander` with a capital letter stays in a few places: that is fine.

**Build it**, in the folder `mygame`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
```

The build puts the libraries beside `project.json`, where PPOStudio looks for them. Later, after each change, only the second line is needed.

**Train it:**

1. start `ppokit-studio` and click **Open project**; give the full path of your folder `mygame`;
2. click **Train**: after a few seconds the agent lands every time;
3. click **Play** to watch it, then **Stop**.

## 2. The files

| File | What it says | You |
|---|---|---|
| `environment.cpp` | the rules of the game | **write it** |
| `task.json` | a name for each number: what the agent sees, does and is rewarded for | **write it** |
| `eval/validation.json`, `eval/confirmation.json` | when the agent is good enough | **write it**, or use the **Evaluation** page |
| `network.json` | the brain of the agent | change a word or two, see [step 6](#6-make-it-your-game) |
| `visualiser.cpp` | the picture (`lander` only) | change it when the rest works |
| `training.json`, `project.json`, `CMakeLists.txt` | settings of the training, names of the libraries, how to build | leave them |

## 3. The rules: environment.cpp

The game is one C++ class. PPOStudio calls it; you never call PPOStudio. You write four functions.

### Reset: start a new game

```cpp
void Reset(float* observation, float* world)
{
    height_ = std::uniform_real_distribution<double>(0.6, 1.0)(random_);
    speed_ = std::uniform_real_distribution<double>(-0.015, 0.0)(random_);
    fuel_ = 1.0;
    motor_ = false;
    landed_ = false;
    steps_ = 0;
    Observe(observation, world);
}
```

Put some chance in it, as here: an agent that always starts from the same place learns only that place.

### Observe: what the agent sees

```cpp
observation[0] = static_cast<float>(height_);
observation[1] = static_cast<float>(speed_ / 0.05);
observation[2] = static_cast<float>(fuel_);
```

Bring each number near the range -1 to 1: the agent learns much better. Here the speed is divided by 0.05, about the
largest one.

### Step: play one instant

It always does the same five things. This is a summary; the file has every line:

```cpp
// 1. Read the action: 0 or 1.
motor_ = action[0] > 0.5F && fuel_ > 0.0;

// 2. Move the world.
speed_ += motor_ ? MotorPower - Gravity : -Gravity;
height_ += speed_;

// 3. Give the rewards: one value per reward of task.json, times its weight.
rewards[0] = weights_[0] * (landed_ ? 1.0 : 0.0);

// 4. Write what the agent sees now.
Observe(observation, world);

// 5. Say whether the game is over.
if (touched || lost) return StepEnd::Terminated;
return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running;
```

| Return | When |
|---|---|
| `StepEnd::Running` | the game goes on |
| `StepEnd::Terminated` | the game is over, won **or** lost |
| `StepEnd::Truncated` | time is out and nothing was decided |

### EpisodeMetrics: measure the game that just ended

```cpp
metrics[0] = landed_ ? 1.0 : 0.0;   // did it land?
metrics[1] = std::abs(speed_);      // its speed at the end
```

These are the numbers the evaluation judges. **It is the only code an evaluation needs.**

Leave the rest of the file as it is. `SetWeights` and `Weights` let Studio change the weight of a reward, and the last
line, `PPOKIT_ENVIRONMENT(...)`, makes the library.

### Good rewards

A reward must say **how well** things go, not only won or lost. The first version of this game gave -1 for any crash.
On 6 trainings, 2 never learned: they fell without using the motor, because each try cost some fuel and changed
nothing else. In the version you have, a hard crash costs more than a gentle one:

```cpp
rewards[1] = weights_[1] * (lost ? -1.0 : (touched && !landed_ ? speed_ / HardestImpact : 0.0));
```

The same 6 trainings then all learned, in 30 updates or fewer.

## 4. The names: task.json

`task.json` gives a name to each number of the C++ code. **The order must be the same in both files.**

| In `task.json` | In `environment.cpp` |
|---|---|
| `observation`: `height`, `speed`, `fuel` | `observation[0]`, `[1]`, `[2]` |
| `actions`: `motor` | `action[0]` |
| `rewards`: `Landed`, `Crashed`, `Fuel` | `rewards[0]`, `[1]`, `[2]` |
| `metrics`: `landed`, `touchdown_speed` | `metrics[0]`, `[1]` |
| `world`: `height`, `speed`, `fuel`, `motor` | `world[0]` to `[3]`: only for the picture, the agent never sees it |

Studio shows the result in **Environment → Task**:

![The Task page: what the agent sees, controls, is rewarded for and is judged on](../images/your-own-game/task.png)

A metric is a `flag` (yes or no) or a `number`. The evaluation calls them:

| In `task.json` | In the evaluation | Meaning |
|---|---|---|
| `"landed": { "kind": "flag" }` | `landed.rate` | share of the games where it was yes: 0.95 is 95 % |
| `"touchdown_speed": { "kind": "number" }` | `touchdown_speed.mean` | average over the games |

## 5. Good enough? The evaluation

An evaluation plays games the agent never trained on, reads the metrics of step 3, and compares them with your limits.
**It is a file, not a program.** This is `eval/validation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "mygame_validation",
  "seeds": { "first": 2001, "count": 8 },
  "episodes": 4,
  "policy": "deterministic",
  "during_training": { "every_updates": 10 },
  "gates": { "landed.rate": ">= 0.95" },
  "best": [
    { "metric": "landed.rate", "prefer": "higher" },
    { "metric": "touchdown_speed.mean", "prefer": "lower" }
  ]
}
```

| Line | In plain words |
|---|---|
| `seeds`, `episodes` | play 8 series of 4 games: 32 games, the same ones each time |
| `gates` | it passes when at least 95 % of the games end with a soft landing |
| `during_training` | do it every 10 updates of the training |
| `best` | among the agents that pass, keep as BEST the one that lands most often; if two are equal, the softest |

The **Evaluation** page of Studio writes the same file for you. When it saves, it names the files after the evaluations:
`eval/mygame_validation.json`.

![The Evaluation page: 8 seeds of 4 games, pass if landed.rate is at least 0.95](../images/your-own-game/evaluation.png)

There are two evaluations, on different games:

- `validation` runs during the training and chooses the BEST;
- `confirmation` does not run during the training: it is the final exam. Click **Evaluate**: Studio plays both, with
  the LATEST agent.

### Exercise: judge the fuel left

1. In `task.json`, add a third metric at the end of `metrics` (and the comma before it):
   `"fuel_left": { "kind": "number", "label": "Fuel left" }`
2. In `environment.cpp`, set `MetricCount` to 3 and add in `EpisodeMetrics`: `metrics[2] = fuel_;`
3. Build again: `cmake --build build --config Release`
4. In Studio, go back with the arrow at the top left and open the project again.
5. In **Evaluation**, click `mygame_validation`. On the line **Pass if**, click **+ condition**, choose `fuel_left.mean`,
   keep **is at least**, and replace `0.9` with `0.5`: half of the fuel must remain.
6. Click **Evaluate now**. It saves the file and says *passed* or *failed*.

## 6. Make it your game

The example works. Change one thing, build, train, then change the next one: if something breaks, you know what did it.

**First, write on paper** what the agent sees, what it decides, and what a won game is. If you could not play with what
it sees, neither can the agent.

**Then follow this table.** Each line is complete: do everything on it, then build again.

| You change | In `environment.cpp` | In `task.json` | Elsewhere |
|---|---|---|---|
| what the agent **sees** | `Observe` | `observation` → `fields`: **one name for each `observation[...]`** | |
| what it **decides** | the first lines of `Step` | `actions`, see below | `network.json`, see below |
| a **reward** | `rewards[...]` in `Step` | `rewards` | |
| a **measure** | `EpisodeMetrics`, and `MetricCount` = how many | `metrics` | `eval/*.json`: its name **and a limit that suits your game**, in both files |
| what the **picture** shows | the `world[...]` lines, and `WorldSize` = how many | `world` → `fields` | `visualiser.cpp`: `Render`, and the size `4` in `Input("ship", {4})`, `{{"ship", 4}}` and `size() < 4` |

Count twice what the agent sees: with one `observation[...]` more than names, the game builds and runs, but it writes
outside its memory and anything can happen.

**What the agent decides**, with the lines to copy:

| You want | `actions` in `task.json` | You read in `Step` | In `network.json`, block of the actor |
|---|---|---|---|
| one choice among 3 | `"move": { "head": "categorical", "names": ["move"], "categories": 3 }` | `action[0]` is 0, 1 or 2 | `"type": "categorical_head"` |
| two fine values | `"push": { "head": "gaussian", "names": ["x", "y"], "bounds": [-1, 1], "map": "clip" }` | `action[0]` and `action[1]`, that you clamp | `"type": "gaussian_head"` |

For a choice, read it as a whole number:

```cpp
int const choice = static_cast<int>(action[0]);
```

A fine value can go a little past its bounds. Always clamp it, as `cart` does:

```cpp
double const push = std::clamp(static_cast<double>(action[0]), -1.0, 1.0);
```

**After a change of what the agent sees or decides**, the former agent does not fit any more. In **Launch settings...**,
set **Start** to **From scratch**, then click **Train**.

**Each time you build:** stop the training and close the player first, then open the project again in Studio.
Only the weights of the rewards change without a build, in **Environment → Task**.

**Your game already exists in C++?** Keep it. The class then only calls it: `Reset` starts your game, `Step` gives it
the action and reads its state.

## 7. Something goes wrong

| You see | Do this |
|---|---|
| **Train** is dimmed | the game is not built: run the two `cmake` commands of step 1 in the folder of your game |
| `compiled task contract differs from task.json` | `task.json` changed: build again |
| `... rebuild the libraries` | build again. Still there? `MetricCount` or `WorldSize` is not the number of names in `task.json` |
| `the task has no categorical action`, or `no Gaussian action` | `network.json` has the wrong block for your action: see step 6 |
| `port 'ship' expects 4 ...` | the picture expects another number of values: see the last line of the table in step 6 |
| `task.json changed its shapes or names` | the former agent does not fit: **From scratch**, or `ppokit-run train --fresh --project .` |
| It trains but does not learn | check that a won game brings more reward than a lost one, that `Reset` sets every variable, and that the game can be won: write a few steps to the screen with `std::printf`. Then [My agent does not learn](../guides/why-not-learning.md) |
| **Evaluate** fails, but it said *passed* during the training | the LATEST agent is in a dip; **Play** uses the BEST. Train a little more and evaluate again |
| The curve is high but the evaluation never passes | `EpisodeMetrics` does not measure what you reward, or a limit does not suit your game |
| Another message | [Troubleshooting](../guides/troubleshooting.md) |

The same without Studio, in the folder of your game (`ppokit-run` is in the `bin` folder of PPOStudio):

```sh
ppokit-run train --project . --updates 100
ppokit-run eval --project .
```

## What next?

| You want to | Read |
|---|---|
| put the agent in your program, in plain C | [Ship your agent](../guides/ship-your-agent.md) |
| know every field of every file | [Project files](../reference/project-files.md) |
| make several agents play together | [MAPPO step by step](mappo-step-by-step.md) |

---

← [Flappy Bird, in Python](python-games.md) · [All the documentation](../README.md) · [Bring your own loop](your-own-loop.md) →

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
