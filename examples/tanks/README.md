<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
# tanks

Two pumps, four tanks, and two water levels to hold. The AI sets the power of both pumps so that the two lower tanks stay at the
levels asked for, which change during the episode.

It sounds easy. It is not: each pump sends most of its water to the *other* side, through an upper tank that drains slowly into the
lower one. So what you do shows up late, and in the wrong place first. The rest is as in a real workshop: the level sensors are noisy
and the pumps wear out.

In factories this is the job of a **PID**, a classical controller: it looks at the error, at how long it has lasted and at how fast it
moves, and corrects the pump accordingly. This example compares the AI with a PID tuned with care.

This is the example of the **SAC** algorithm (`"algorithm": "sac"` in `training.json`). SAC suits this kind of machine. The commands
are amounts (volts), not choices, and a real plant is slow: one decision every 15 seconds makes only 5,760 a day. SAC remembers them
and learns from each one many times.

This is a simplified simulation, not a digital twin of any installation.

## Try it

In this folder, with PPOStudio installed in `$HOME/ppostudio`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
ppokit-run train --project . --updates 100 --history-every 10
ppokit-run eval --project . --suite tanks_confirmation --best
./build/pi_controller .
```

The training takes about two minutes on one core. `eval` then prints the mean level error, about 0.86 cm. The last command tunes the
classical controllers and scores them on the same 200 episodes (about one minute). With a multi-configuration generator (Visual Studio) it is `build\Release\pi_controller.exe`.

| File | Contents |
|---|---|
| `plant.hpp` | the constants and the physics, shared by the game and its picture |
| `environment.cpp` | the pumps, the transmitters, the set points, the wear and the rewards |
| `visualiser.cpp` | what you see in the viewer |
| `pid.hpp` | the PID with its tuned gains: the teacher, and one of the controllers compared |
| `pi_controller.cpp` | the PI and PID controllers the AI is compared with |
| `network.json` | the actor, and the critic, which also reads the two commands |
| `training.json` | the settings of SAC |

Then the trained controller as C code for a small computer, checked against the network:

```sh
ppokit-run export --project . --output tanks.h
cc -std=c99 -O2 tanks_test.c -o tanks_test -lm
./tanks_test
```

## Copy the PID instead

Learning from scratch is one way. When a controller already does the job, the AI can also **copy** it: it watches the PID work, then does the
same. It takes seconds instead of minutes, and it needs no reward to learn. The environment holds the PID of the table below as its *teacher* (`Teacher` in `environment.cpp`).

In Studio: open this folder, go to **Training**, choose **Imitation** as the learning algorithm, press **Record the teacher**, then **Train**. The
curve shows the score of the copy, with that of the PID as a line. The settings of SAC wait in `demonstrations/former.training.json`.

From a terminal, first keep the settings of SAC, `cp training.json sac.json`. Then replace all of `training.json` with `{ "schema": "ppokit.train/1", "algorithm": "imitation" }`, and:

```sh
ppokit-run demonstrate --project . --episodes 100
ppokit-run train --project . --fresh --updates 100
ppokit-run eval --project . --suite tanks_confirmation --best
ppokit-run eval --project . --suite tanks_confirmation --teacher
```

`demonstrations/teacher.csv` holds what was recorded. You have nothing to do with it here. If one day you write such a file from your own controller, mind the scales:

| Column | Scale |
|---|---|
| `level1` to `level4`, `setpoint1`, `setpoint2` | (level in cm - 15) / 15 |
| `error1`, `error2` | (set point - level, in cm) / 5, kept between -3 and 3 |
| `integral1`, `integral2` | sum of the errors x 15 s, in m s, kept between -3 and 3 |
| `command1`, `command2`, and the actions `pump1`, `pump2` | volts / 5 - 1 |

The last two commands above give the level error of the copy, then that of the PID. Five trainings for each number of demonstrations, on the 200 confirmation episodes:

| Episodes shown | Level error of the copy (cm), PID: 0.935 | From one training to another |
|---|---|---|
| 5 | 1.081 | 1.042 to 1.116 |
| 20 | 1.020 | 1.014 to 1.027 |
| 100 | 0.969 | 0.965 to 0.973 |

The more it is shown, the closer it gets; with 100 episodes it stays about 4 % behind the PID. The copy misses the gate of
`eval/tanks_confirmation.json` (0.93 cm), and that is expected: the gate asks to beat the PID, which misses it too.

It can copy the PID because it sees nearly all that the PID uses, first of all the running integral of each error: without it, a copy could not correct
the wear of the pumps. The PID also uses how fast each level moves, which the agent does not see. That is a likely reason for the last few percent.

## Then do better than the PID

A copy does at best about as well as its teacher. But it is a good place to start from: SAC can go on from it, and learn from the recorded episodes too, as if it had
lived them.

In Studio: once the copy is trained, **Training > Improve the copy**, then **Train**. From a terminal:

```sh
ppokit-run improve --project . --settings sac.json
ppokit-run train --project . --fresh --updates 100 --history-every 10
ppokit-run eval --project . --suite tanks_confirmation --best
```

The second command takes about two minutes on one core. The last one prints the level error: near 0.85 cm, against 0.935 for the PID.

What the copy brings, over five trainings of 160,000 decisions each, tested every 16,000. The 13,200 recorded decisions of the PID are not counted:

| SAC starts from | Decisions to reach 0.88 cm on the validation suite, median | Level error on the confirmation suite (cm) | From one training to another |
|---|---|---|---|
| nothing | 80,000 | 0.861 | 0.842 to 0.894 |
| **the copy, with the demonstrations** | **32,000** | **0.846** | 0.822 to 0.862 |
| the copy alone | 48,000 | 0.876 | 0.861 to 0.888 |
| the demonstrations alone | 48,000 | 0.855 | 0.844 to 0.867 |

- **It learns faster.** Each of the five trainings reached 0.88 cm sooner than the one of the same seed that started from nothing.
- **It does not clearly end better.** 0.846 against 0.861 is less than the difference between two trainings: five are too few to tell.
- **The demonstrations matter.** `improve` uses them by itself, so keep the folder. From the copy alone, SAC forgets part of what it copied during its first updates.
- **PPO gains less.** From a copy it starts better, but after 160,000 decisions it was no better than from nothing (0.914 cm against 0.896, five trainings each).

## Results

On the confirmation suite (200 episodes, seeds 9001 to 9008), Linux, x86-64. The AIs are five trainings each, with seeds 1 to 5,
160,000 decisions a training. The model kept is the best one of the validation suite.

| Controller | Level error (cm) | From one training to another | Overflows | Pump energy (Wh) |
|---|---|---|---|---|
| **SAC** | **0.861** | 0.842 to 0.894 | 0 | 115.5 to 117.5 |
| PPO | 0.903 | 0.889 to 0.917 | 0 | 119.0 to 135.3 |
| PID with feedforward | 0.935 | | 0 | 113.5 |
| PI with feedforward | 0.990 | | 0 | 111.5 |
| PI | 0.996 | | 0 | 111.6 |

A PI is a PID that ignores how fast the error moves. "With feedforward": the controller also knows the plant's equations, and starts from
the voltages that should hold the level.

Episode by episode, each of the five SAC trainings is better than the PID on average, by 0.04 to 0.09 cm (95 % interval: about
0.012 cm), in 130 to 175 episodes of 200. The gate of `eval/tanks_confirmation.json`, 0.93 cm, asks to beat the PID.

What these figures do not show:

- The gain is real but small, and SAC spends a little more pump energy, which no reward asks it to save.
- The AIs read the four levels and the integrals; each loop of the PID reads only its own lower level. A multivariable
  controller (LQG, model predictive control) was not tried and could well do better than all of them.
- A PID can run faster than one decision every 15 s. Tuned the same way with one every 5 s, it made 0.939 cm: no better.
- **When trying costs nothing, PPO ends better.** In this simulation PPO can play twenty times more decisions: with 3.3 million, one every
  5 s, it reached 0.81 to 0.83 cm. SAC is for plants where decisions are slow or dear.
- The PPO of this table has the same actor inputs, a critic without the action, 64 units a layer, 3,200 decisions an update, 8
  epochs and minibatches of 64. The settings of both were chosen on the validation suite, with seed 1 only; seeds 2 to 5 were
  trained once, afterwards. More tries went to the settings of SAC.
- One plant, one set of disturbances. Nothing here says how the policy behaves on a plant whose constants differ from these.
- Set points are not announced in advance to any controller.

## For the curious: the process

The quadruple-tank process is a classic bench for process control. Most of a pump's water reaches the other side, and late: the
process is "non-minimum phase", a level first moves the wrong way.

With `h` the four levels in metres and `v` the two voltages (equations of the `four_tank` model of
[PC-Gym](https://arxiv.org/abs/2410.22093), MIT licence, after K. H. Johansson, *The quadruple-tank process*, 2000; no code
of PC-Gym is used):

```
A dh1/dt = -a1 sqrt(2 g h1) + a3 sqrt(2 g h3) + g1 k1 v1
A dh2/dt = -a2 sqrt(2 g h2) + a4 sqrt(2 g h4) + g2 k2 v2
A dh3/dt = -a3 sqrt(2 g h3) + (1 - g2) k2 v2
A dh4/dt = -a4 sqrt(2 g h4) + (1 - g1) k1 v1
```

`A` = 1 m², `a1..a4` = 0.0035, 0.0030, 0.0020, 0.0025 m², `k1` = 0.00085, `k2` = 0.00095 m³/s/V, `g1` = `g2` = 0.2,
`g` = 9.81 m/s². A worn pump delivers `health x k v`.

## For the curious: the choices, and why

| Choice | Value | Reason |
|---|---|---|
| Voltage | 0 to 10 V | At rest the lower levels then reach 36 cm and 43 cm. The action -1..1 maps to it, so that the first, untrained action is the middle. |
| Tank height | 60 cm | At rest at 10 V tank 3 would reach 74 cm: a pump left at full power spills. |
| Set points | levels at rest under 3 to 8 V (tank 1: 3 to 23 cm, tank 2: 4 to 27 cm) | Always reachable, even by pumps at 80 % health (8 V / 0.8 = 10 V). |
| Decision period | 15 s | The tank time constants `(A/a) sqrt(2h/g)` are 50 to 90 s at 15 cm; the inverse response (right half plane zero near 0.037 rad/s) lasts about 27 s. Every 5 s, one decision changes too little for a critic that values single actions: SAC then learned no better than PPO. |
| Integration | RK4, 1 s | Far below the fastest time constant, also for a nearly empty tank. |
| Episode | 132 decisions, 1980 s, four pairs of set points | A new pair about every 495 s (give or take 100 s): time enough to settle and hold. |
| Sensor noise | 3 mm standard deviation on the four levels | 0.5 % of the span. |
| Pump health | starts in 88 to 100 %, then only falls, by up to 6 % an episode | The controller does not see it. |
| Pump energy | 370 W at 10 V, growing as the cube of the voltage | An assumption (pump affinity law), used for the metric only. |

Everything random comes from the seed, and none of it depends on the actions. An evaluation episode depends only on the suite's
seed and its place in the suite, so the AI and the classical controllers meet exactly the same episodes.

The agent sees twelve values: the four measured levels, the two set points, the two errors, their running integrals (without
which it could not correct the wear) and the two present voltages. It is rewarded for a small mean error of the two lower
levels, and pays a little for voltages that jump and for tanks that spill.

The metrics are the mean error of the two lower levels in centimetres (true levels, over the whole episode, transients
included), the number of overflows and the pump energy.

## For the curious: the classical controllers

Two loops, one per pump. The relative gain of (pump 1, tank 1) is `1 / (1 - (1-g1)(1-g2)/(g1 g2))` = -0.067: negative, so
pump 1 holds tank 2 and pump 2 holds tank 1. Both loops have anti-windup (back-calculation), a set-point weight and a filter
on the measurement. Three variants are searched in turn (3000 random draws, then a pattern search) on 64 episodes of seeds
101 to 108, which are used neither for validation nor for confirmation: PI, PI with a share of static decoupling feedforward
(the voltages that would hold the set points at rest, from the plant's model), and PID with the same.
