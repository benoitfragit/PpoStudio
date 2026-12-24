# Teach an AI to play Flappy Bird, in Python

[Documentation](../README.md) › Tutorials

In this guide, you take a game that already exists, **Flappy Bird**, and teach an AI to play it. The game comes from the
internet, in Python. Once PPOStudio is installed, you write no C++ and build nothing. Then you teach **two birds to fly
together**, without touching each other:

![Left: before the training, the two birds crash at once. Right: after it, they pass pipe after pipe side by side and never touch](../images/python-games/flappy-two-birds.gif)

You start with an empty folder, and every line you need is on this page. Allow half an hour, once PPOStudio is
installed. You need to read simple Python. You do not need to know machine learning.

| Step | You write | You will |
|---|---|---|
| [1](#1-get-the-game) | | install the game |
| [2](#2-connect-the-game-gamepy) | `game.py` | connect the game to PPOStudio, in one function, and play it yourself |
| [3](#3-say-what-the-bird-sees-and-does-taskjson) | `task.json` | name what the bird sees, does and wins |
| [4](#4-give-it-a-brain-networkjson) | `network.json` | describe its brain |
| [5](#5-set-the-training-and-the-exam) | `project.json`, `training.json`, `eval/*.json` | say how it learns, and what "good" means |
| [6](#6-train) | | train it in about a minute |
| [7](#7-watch-it-play) | | watch it play, in the real window of the game |
| [8](#8-why-the-numbers-are-rescaled) | | remove one idea, and see what it was for |
| [9](#9-two-birds-one-brain-mappo) | the same files, for a team | teach two birds to fly together (MAPPO) |
| [10](#10-your-turn-another-game) | | connect another game |

A letter wrong somewhere? The finished files are in [examples/flappy](../../examples/flappy) and
[examples/flappyteam](../../examples/flappyteam): compare yours with them. [Something goes wrong](#something-goes-wrong)
lists the usual messages.

## 1. Get the game

You need **PPOStudio**, installed as in [Install](../install.md), and **Python 3.10
or newer**. Open a terminal. In each new one, first type the line that lets it find PPOStudio: `export
PATH="$HOME/ppostudio/bin:$PATH"` on Linux, `$env:Path = "$HOME\ppostudio\bin;$env:Path"` on Windows. Then create a
folder with its own Python:

**On Linux** (on Ubuntu or Debian, `sudo apt-get install -y python3-venv` first):

```sh
cd "$HOME"
mkdir flappy
cd flappy
mkdir eval
python3 -m venv .venv
.venv/bin/python -m pip install flappy-bird-gymnasium==0.4.0
```

**On Windows**, in PowerShell:

```powershell
cd $HOME
mkdir flappy
cd flappy
mkdir eval
python -m venv .venv
.venv\Scripts\python -m pip install flappy-bird-gymnasium==0.4.0
```

The folder `.venv` is a small Python that belongs to this project. **PPOStudio finds it by itself**: you have nothing to
activate.

[This game](https://github.com/markub3327/flappy-bird-gymnasium) was written by others, for
[Gymnasium](https://gymnasium.farama.org): the usual way to write a game for an AI in Python. Hundreds of games follow
it, and they connect like this one, as long as they show numbers.

## 2. Connect the game: game.py

**Every file of steps 2 to 5 goes in the folder `flappy`.** Create `game.py`:

```python
import flappy_bird_gymnasium
import gymnasium


def make(render_mode=None, pipe_gap=100):
    return gymnasium.make("FlappyBird-v0", render_mode=render_mode, pipe_gap=pipe_gap,
                          use_lidar=False, score_limit=20)
```

PPOStudio calls `make()` and gets the game. That is all it needs. The settings are those of this game:

| Setting | What it does |
|---|---|
| `render_mode` | PPOStudio gives it: `None` during the training, so that the game runs fast and without a window, and `"human"` when you want to watch |
| `pipe_gap=100` | the size of the hole between two pipes, in pixels |
| `use_lidar=False` | the bird sees 12 simple numbers, instead of the 180 of a laser scanner |
| `score_limit=20` | the game stops after 20 pipes: a bird that never falls would play for ever |

### Play it yourself first

Before the AI, try it. This file is only for you. Create `play_yourself.py`:

```python
import pygame

import game

bird = game.make(render_mode="human")
bird.reset()
playing = True
while playing:
    flap = 0
    for event in pygame.event.get():
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            flap = 1
        if event.type == pygame.QUIT:
            playing = False
    _, _, fell, finished, info = bird.step(flap)
    if fell or finished:
        print("Pipes passed:", info["score"])
        playing = False
bird.close()
```

Then start it, click in the window, and flap with the **space bar**:

```sh
.venv/bin/python play_yourself.py
```

On Windows, type `.venv\Scripts\python play_yourself.py`. The bird falls at once, so be ready. One crash ends the game:
type the command again for another try.
How many pipes did you pass? The AI will have to pass 18 on average.

## 3. Say what the bird sees and does: task.json

At each step, the game shows 12 numbers and waits for one choice.

![The 12 numbers on a picture of the game: the place of the next pipes, and the height, speed and angle of the bird](../images/python-games/flappy-numbers.png)

`task.json` gives them names. Create it:

```json
{
  "schema": "ppokit.task/1",
  "name": "flappy",
  "namespace": "flappy",
  "observation": {
    "pipes": {
      "fields": ["x1", "top1", "bottom1", "x2", "top2", "bottom2", "x3", "top3", "bottom3"],
      "normalize": "running"
    },
    "bird": {
      "fields": ["height", "speed", "angle"],
      "normalize": "running"
    }
  },
  "actions": {
    "wing": { "head": "categorical", "names": ["wing"], "categories": 2 }
  },
  "rewards": {
    "Flight": { "label": "Points of the game", "weight": 1.0 }
  },
  "metrics": {
    "score": { "kind": "number", "label": "Pipes passed" }
  }
}
```

| Part | What it says |
|---|---|
| `observation` | the 12 numbers, **in the order of the game**, in two groups: `pipes` (from left to right, the first one may just have been passed) and `bird` (`height` is counted from the top). `normalize` rescales them; step 8 shows why it matters |
| `actions` | one choice between 2: `0` does nothing, `1` flaps |
| `rewards` | the points. There is one reward, so it is the reward of the game: +0.1 at each step alive, +1 for a pipe, -1 for a crash, and -0.5 for touching the top of the screen |
| `metrics` | what we measure to judge the bird. `score` is a name that the game gives in its `info` |

You cannot get the sizes wrong in silence: PPOStudio compares this file with the game before it starts, and says what
differs.

## 4. Give it a brain: network.json

There are two brains. The **actor** plays: it reads the 12 numbers and chooses. The **critic** is a coach: it guesses
how many points will come, and the actor learns from the difference. It is only there during the training. Create
`network.json`:

```json
{
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "pipes":    { "type": "input", "from": "observation.pipes" },
      "bird":     { "type": "input", "from": "observation.bird" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 64, "activation": "relu" },
      "wing":     { "type": "categorical_head" }
    },
    "edges": [
      ["pipes", "features.in1"], ["bird", "features.in2"],
      ["features", "trunk"], ["trunk", "wing"]
    ]
  },
  "critic": {
    "nodes": {
      "pipes":    { "type": "input", "from": "observation.pipes" },
      "bird":     { "type": "input", "from": "observation.bird" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 64, "activation": "relu" },
      "value":    { "type": "value" }
    },
    "edges": [
      ["pipes", "features.in1"], ["bird", "features.in2"],
      ["features", "trunk"], ["trunk", "value"]
    ]
  }
}
```

You will soon see it as a drawing in Studio:

![The actor in Studio: the inputs pipes and bird go into a concat, then an MLP, then a head with two choices](../images/python-games/flappy-network.png)

Read the drawing from left to right. The two groups are put together (`concat`), go through two layers of 64 small
calculators (`mlp`), and come out as a choice (`categorical_head`). The critic is the same, but gives one number: its
guess. You can also draw all this with the mouse: [From
scratch](from-scratch.md#6-build-the-brain-the-actor-and-the-critic) shows how.

## 5. Set the training and the exam

`project.json` ties the files together. The line to look at is `libraries`: **the game is a Python file.**

```json
{
  "schema": "ppokit.project/1",
  "name": "flappy",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--updates", "300", "--history-every", "10"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": { "environment": "game.py", "network": "ppokit_graph_network" }
}
```

`training.json` says how it learns:

```json
{
  "schema": "ppokit.train/1",
  "ppo": {
    "rollout_steps": 4096,
    "environments": 4,
    "minibatch": 128,
    "epochs": 4,
    "actor_learning_rate": 0.0005,
    "critic_learning_rate": 0.0005,
    "gamma": 0.99,
    "entropy_coefficient": 0.01,
    "target_kl": 0.02,
    "value_normalization": "running",
    "seed": 1
  }
}
```

| Setting | What it does |
|---|---|
| `rollout_steps`, `environments` | before each lesson, the bird plays 4096 steps, in 4 games at the same time |
| `minibatch`, `epochs` | it studies these steps 4 times, in small packs of 128 |
| `actor_learning_rate`, `critic_learning_rate` | how much one pack changes each brain |
| `gamma` | how far ahead it looks. 0.99: about 100 steps, the time to cross almost three pipes |
| `entropy_coefficient` | a little curiosity: it keeps trying both choices |
| `target_kl` | a safety: the lesson stops early if the actor is changing too much at once |
| `value_normalization` | puts the guesses of the critic on a small, steady scale, as `normalize` does for the numbers it reads |
| `seed` | the luck of this training. The same number gives the same training again |

One lesson is called an **update**.

Two exams decide what "good" means. Create `eval/flappy_validation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "flappy_validation",
  "seeds": { "first": 2001, "count": 16 },
  "episodes": 1,
  "policy": "deterministic",
  "during_training": { "every_updates": 10 },
  "gates": { "score.mean": ">= 18" },
  "best": [ { "metric": "score.mean", "prefer": "higher" } ]
}
```

It is played every 10 updates, on 16 games that are always the same: the bird passes with **18 pipes on average, out of
20**. In this file, `seeds` chooses the games, `gates` is the pass mark, and `deterministic` means that the bird always
takes the choice it prefers. Then create `eval/flappy_confirmation.json`, with 64 other games that nothing in the
training looks at:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "flappy_confirmation",
  "seeds": { "first": 7001, "count": 64 },
  "episodes": 1,
  "policy": "deterministic",
  "gates": { "score.mean": ">= 15" }
}
```

## 6. Train

```sh
ppokit-run train --project . --updates 300 --history-every 10 --until-passed flappy_validation
```

The first exams are poor, then it goes fast:

```text
evaluation 'flappy_validation' at update 10: 16 episodes, not passed  [score.mean 0 not met]
...
evaluation 'flappy_validation' at update 40: 16 episodes, not passed  [score.mean 6.75 not met]
evaluation 'flappy_validation' at update 50: 16 episodes, not passed  [score.mean 9.8125 not met]
evaluation 'flappy_validation' at update 60: 16 episodes, passed, new BEST  [score.mean 19.375 ok]
Suite 'flappy_validation' passed at update 60, checkpoint saved.
```

This took about a minute on a computer with 4 processors. `--until-passed` stops as soon as the exam is passed, and
`--history-every` keeps a copy of the bird every 10 updates. Here are four of them:

![Four birds side by side. Before the training and after 20 updates, they crash into the first or second pipe. After 40 updates, the bird passes a few pipes. After 60, it does not stop](../images/python-games/flappy-learning.gif)

Your numbers can differ a little from these, because two computers do not calculate exactly alike. With five different
seeds, we needed 60 to 200 updates.

Now the second exam, on 64 games that it has never seen:

```sh
ppokit-run eval --project . --suite flappy_confirmation
```

```text
evaluation 'flappy_confirmation' at update 60: 64 episodes, passed  [score.mean 18.4219 ok]
```

**You prefer buttons?** Open the folder in Studio with `ppokit-studio .`, press **Train**, and watch the curve: it shows
the points of each game. Then **Stop**, and **Play**:

![In Studio, Train is pressed and the curve goes up, faster than in reality. Then Play opens the window of the game, and the bird passes the pipes](../images/python-games/flappy-studio.gif)

## 7. Watch it play

```sh
ppokit-run play --project .
```

The real window of the game opens, and nobody touches the space bar. Close the window to stop. The terminal shows the
points of each game, and why it ended: `terminated` for a crash, `truncated` when it reached the 20 pipes.

To see what it was like at the start, play one of the copies:

```sh
ppokit-run play --project . --policy checkpoints/history/00000020/policy.ppokit
```

## 8. Why the numbers are rescaled

Look again at `"normalize": "running"` in `task.json`. A brain learns badly when one number hardly moves and another one
jumps. The place of a hole moves between 0.2 and 0.6, for example, while the angle of the bird goes from -1 to 0.5.
`running` measures each number while the bird plays, and brings them all to the same scale. `value_normalization` does
it for the guesses of the critic.

Remove both and train again. In `task.json`, delete the two lines `"normalize": "running"` (and the comma at the end of
the line above each), and in `training.json`, the line `"value_normalization"`. Then:

```sh
ppokit-run train --project . --updates 200 --until-passed flappy_validation --fresh
```

`--fresh` starts again from nothing. This time the exam is never passed: after 200 updates, our bird was at
7.6 pipes, and its best exam was 9.7. With the three lines, 60 updates were enough.

**Put the three lines back**, then train again as in step 6, with `--fresh`: the bird you have now learned without them,
and PPOStudio refuses to mix the two.

```sh
ppokit-run train --project . --updates 300 --history-every 10 --until-passed flappy_validation --fresh
```

This is worth remembering for your own games. When nothing is learned, look first at what the agent sees.

## 9. Two birds, one brain: MAPPO

Now two birds, in the same sky, with the same pipes. They must pass together, **and never touch each other**. If one
falls, both have lost.

Flappy Bird has no version for two, so we make one, in a second folder. The game is installed again, because each
project has its own Python. On Linux:

```sh
cd "$HOME"
mkdir flappyteam
cd flappyteam
mkdir eval
python3 -m venv .venv
.venv/bin/python -m pip install flappy-bird-gymnasium==0.4.0
```

On Windows, use the lines of step 1, with `flappyteam` instead of `flappy`.

### The game for two: game.py

The idea is simple: **two games of Flappy Bird run side by side with the same pipes**, one bird in each. We only add
what happens between the birds. Create `game.py` in `flappyteam`:

```python
import flappy_bird_gymnasium
import gymnasium
import numpy
import pygame

BIRD_HEIGHT = 24


class TwoBirds:
    """Two games of Flappy Bird with the same pipes, played at the same time: one bird in each."""

    possible_agents = ["yellow", "blue"]

    def __init__(self, render_mode, pipe_gap):
        self.shown = render_mode is not None
        self.window = None
        self.games = {}
        for name in self.possible_agents:
            game = gymnasium.make("FlappyBird-v0", render_mode="rgb_array" if self.shown else None,
                                  pipe_gap=pipe_gap, bird_color=name, use_lidar=False, score_limit=20)
            self.games[name] = game.unwrapped

    def observation_space(self, name):
        return gymnasium.spaces.Box(-numpy.inf, numpy.inf, (14,))

    def action_space(self, name):
        return gymnasium.spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        yellow, blue = self.games["yellow"], self.games["blue"]
        if seed is None:
            seed = int(yellow.np_random.integers(1_000_000))
        yellow.reset(seed=seed)
        blue.reset(seed=seed)
        yellow._player_y -= 40
        blue._player_y += 40
        self.agents = list(self.possible_agents)
        self.draw()
        views = {name: game._get_observation()[0] for name, game in self.games.items()}
        return self.add_the_mate(views), {name: {"score": 0} for name in self.agents}

    def step(self, actions):
        views, points, fell, won, infos = {}, {}, {}, {}, {}
        for name, game in self.games.items():
            views[name], points[name], fell[name], won[name], infos[name] = game.step(actions[name])

        yellow, blue = self.games["yellow"], self.games["blue"]
        touched = abs(yellow._player_y - blue._player_y) < BIRD_HEIGHT
        team_lost = touched or fell["yellow"] or fell["blue"]
        team_won = won["yellow"] and not team_lost
        team_points = -1.0 if team_lost else min(points.values())

        if team_lost or team_won:
            self.agents = []
        self.draw()
        everyone = self.possible_agents
        return (self.add_the_mate(views), {name: team_points for name in everyone},
                {name: team_lost for name in everyone}, {name: team_won for name in everyone}, infos)

    def add_the_mate(self, views):
        yellow, blue = views["yellow"], views["blue"]
        return {
            "yellow": numpy.append(yellow, [blue[9] - yellow[9], blue[10]]),
            "blue": numpy.append(blue, [yellow[9] - blue[9], yellow[10]]),
        }

    def draw(self):
        if not self.shown:
            return
        if self.window is None:
            self.window = pygame.display.set_mode((288, 512))
            self.clock = pygame.time.Clock()
        yellow, blue = self.games["yellow"], self.games["blue"]
        yellow.render()
        self.window.blit(yellow._surface, (0, 0))
        bird = pygame.transform.rotate(blue._images["player"][blue._player_idx], min(blue._player_rot, 20))
        self.window.blit(bird, (blue._player_x, blue._player_y))
        pygame.event.get()
        pygame.display.flip()
        self.clock.tick(30)

    def close(self):
        for game in self.games.values():
            game.close()


def make(render_mode=None, pipe_gap=200):
    return TwoBirds(render_mode, pipe_gap)
```

It looks long, but only these parts matter:

| Part | What it does |
|---|---|
| `possible_agents` | the names of the players. **This is the line that says "I am a team"**: PPOStudio then gives and receives everything by name |
| `reset` | starts the two games with the same `seed`, so with the same pipes, and puts one bird higher than the other |
| `step` | plays one step in each game, then looks at both: a touch or a fall ends the game for the team |
| `team_points` | **both birds always get the same points**. Neither can win alone |
| `add_the_mate` | each bird sees its 12 numbers, and 2 more: how far its mate is, and how fast it moves |
| `draw` | shows one game, and draws the second bird in it |

This is how [PettingZoo](https://pettingzoo.farama.org/api/parallel/), the Gymnasium of teams, writes its *parallel*
games: if you find one there, it connects the same way. The hole is larger here (`pipe_gap=200`), since two birds must
fit in it.

### What changes in the other files

`task.json` says that there are two agents, and adds the group `mate`. The part `critic` is new too:

```json
{
  "schema": "ppokit.task/1",
  "name": "flappyteam",
  "namespace": "flappyteam",
  "agents": { "min": 2, "max": 2 },
  "observation": {
    "pipes": {
      "fields": ["x1", "top1", "bottom1", "x2", "top2", "bottom2", "x3", "top3", "bottom3"],
      "normalize": "running"
    },
    "bird": {
      "fields": ["height", "speed", "angle"],
      "normalize": "running"
    },
    "mate": {
      "fields": ["mate_distance", "mate_speed"],
      "normalize": "running"
    }
  },
  "actions": {
    "wing": { "head": "categorical", "names": ["wing"], "categories": 2 }
  },
  "rewards": {
    "Flight": { "label": "Points of the team", "weight": 1.0 }
  },
  "metrics": {
    "score": { "kind": "number", "label": "Pipes passed" }
  },
  "critic": {
    "own": { "size": 14 },
    "team_mean": { "size": 14 },
    "team_max": { "size": 14 },
    "living": { "size": 1 },
    "team": { "size": 1 }
  }
}
```

`network.json`: **there is still one actor**. Both birds use the same brain, each with its own 14 numbers. The critic,
the coach, looks at the two birds together:

```json
{
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "pipes":    { "type": "input", "from": "observation.pipes" },
      "bird":     { "type": "input", "from": "observation.bird" },
      "mate":     { "type": "input", "from": "observation.mate" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 64, "activation": "relu" },
      "wing":     { "type": "categorical_head" }
    },
    "edges": [
      ["pipes", "features.in1"], ["bird", "features.in2"], ["mate", "features.in3"],
      ["features", "trunk"], ["trunk", "wing"]
    ]
  },
  "critic": {
    "nodes": {
      "own":      { "type": "input", "from": "critic.own" },
      "mean":     { "type": "input", "from": "critic.team_mean" },
      "together": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 64, "activation": "relu" },
      "value":    { "type": "value" }
    },
    "edges": [
      ["own", "together.in1"], ["mean", "together.in2"],
      ["together", "trunk"], ["trunk", "value"]
    ]
  },
  "team_critic": {
    "features": "features",
    "own": "critic.own",
    "mean": "critic.team_mean",
    "max": "critic.team_max",
    "living_fraction": "critic.living",
    "team_fraction": "critic.team"
  }
}
```

This is **MAPPO**: PPO for a team, with one actor for all and a critic that sees everybody. `team_critic` says what the
critic receives of the team: the 14 numbers of the bird being judged (`own`), and the average of both birds (`mean`).
[From scratch, part 2](from-scratch-team.md#1-the-idea-ppo-for-a-team) explains each line, and why it works.

Two files change only by a name. `project.json`:

```json
{
  "schema": "ppokit.project/1",
  "name": "flappyteam",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--updates", "300", "--history-every", "10"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": { "environment": "game.py", "network": "ppokit_graph_network" }
}
```

And the two exams, `eval/flappyteam_validation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "flappyteam_validation",
  "seeds": { "first": 2001, "count": 16 },
  "episodes": 1,
  "policy": "deterministic",
  "during_training": { "every_updates": 10 },
  "gates": { "score.mean": ">= 18" },
  "best": [ { "metric": "score.mean", "prefer": "higher" } ]
}
```

then `eval/flappyteam_confirmation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "flappyteam_confirmation",
  "seeds": { "first": 7001, "count": 64 },
  "episodes": 1,
  "policy": "deterministic",
  "gates": { "score.mean": ">= 15" }
}
```

**`training.json` is the same file**: copy the one of the first bird (with `value_normalization`!).

```sh
cp ../flappy/training.json .
```

### Train the team

```sh
ppokit-run train --project . --updates 300 --history-every 10 --until-passed flappyteam_validation
ppokit-run eval --project . --suite flappyteam_confirmation
ppokit-run play --project .
```

```text
evaluation 'flappyteam_validation' at update 50: 16 episodes, not passed  [score.mean 1.5 not met]
...
evaluation 'flappyteam_validation' at update 90: 16 episodes, not passed  [score.mean 17.125 not met]
evaluation 'flappyteam_validation' at update 110: 16 episodes, not passed  [score.mean 4.625 not met]
...
evaluation 'flappyteam_validation' at update 140: 16 episodes, passed, new BEST  [score.mean 18.4375 ok]
...
evaluation 'flappyteam_confirmation' at update 140: 64 episodes, passed  [score.mean 19.5625 ok]
```

It is longer than for one bird: 80 seconds here. With five different seeds, we needed 120 to 140 updates. The exam can go
down for a while before it is passed: this is usual, keep going.

Watch them. Nobody told them how to share the hole: **they learned to keep their distance**, because the same points go
to both.

## 10. Your turn: another game

For another Gymnasium game, make a new folder with its own `.venv`, as in step 1. Copy the files of `flappy` in it,
**but not the folder `checkpoints`**, which holds the trained bird. Then change:

1. **The names**: `name` in `project.json`, `name` and `namespace` in `task.json`, the two files of `eval` and their
   `suite`.
2. **The game**: its package with `pip install`, and the call in `game.py`.
3. **`task.json`**. This prints what a game shows and waits for:

```sh
.venv/bin/python -c "import game; g = game.make(); print(g.observation_space, g.action_space, g.reset(), sep='\n')"
```

| The game says | In `task.json` |
|---|---|
| `Box(..., (12,), ...)` first: 12 numbers to see | 12 names in `observation`, in any groups you like |
| `Discrete(2)`: one choice between 2 | `"head": "categorical"`, one name, `"categories": 2` |
| `MultiDiscrete([3 2])` | two `categorical` actions, of 3 and 2 categories |
| `MultiBinary(4)` | `"head": "bernoulli"`, 4 names |
| `Box(-2.0, 2.0, (1,), ...)` for the action | `"head": "gaussian"`, 1 name, `"bounds": [-1, 1]`, `"map": "clip"`. PPOStudio brings -1 and 1 to the limits of the game |

The name of the reward is yours to choose.

4. **`network.json`**: the groups in the inputs, and the head: `categorical_head`, `bernoulli_head` or `gaussian_head`.
5. **The metrics**, in `task.json`, and the pass mark, in `eval`. A metric is a name of the last `info` of the game. One
   needs nothing from the game: `"steps": { "kind": "number" }`, the length of a game.

Then train it with the command of step 6 and the new name of the exam. CartPole, for example, where a stick must stay
up, is `gymnasium.make("CartPole-v1", render_mode=render_mode)`: 4 numbers to see, one choice between 2, and a pass mark
of `"steps.mean": ">= 475"`. Its package is `"gymnasium[classic-control]"`. It learns in a few seconds.

Good to know:

- **Several rewards.** A game that puts `info["rewards"] = {"Pipe": 1.0, "Crash": 0.0}` gives each one separately. Name
  them in `task.json`: you can then weight them there, and Studio draws one curve for each.
- **A curriculum.** A curriculum goes from easy to hard, stage by stage. The settings of a stage (`payload`) become the
  arguments of `make()`. `make(render_mode=None, pipe_gap=100)` can start with `{"pipe_gap": 160}`, and make the hole
  smaller later. [From scratch](from-scratch.md#11-make-it-hard-the-curriculum) shows how to write the stages.
- **Pictures.** A game that shows only an image is not a good choice here: PPOStudio learns from numbers.
- **Speed.** Each game runs in its own Python. As many `environments` as your computer has processors is a good start.
- **Your trained bird elsewhere.** `ppokit-run export` writes the actor in one C file: see [Ship your
  agent](../guides/ship-your-agent.md).

## Something goes wrong

| You see | Do this |
|---|---|
| `ModuleNotFoundError: No module named 'flappy_bird_gymnasium'` | the game is not in the Python that was used, which is named below the message. Copy the `pip install` line that is printed. If this Python is not the one of `.venv`, the folder `.venv` is not beside `project.json` |
| `this game is written in Python, and no Python was found` | create the `.venv` of step 1, or put the path of your Python in the variable `PPOSTUDIO_PYTHON` |
| `the game shows 180 numbers at each step, but "observation" of task.json describes 12` | `use_lidar=False` is missing in `game.py` |
| `the game waits for one choice among 2` | `actions` does not describe the choices of the game |
| `task.json has the metric "score", but the game does not give it` | the message lists the names that exist: use one of them |
| `game.py, line 12: ...` | an error of the game itself. The line is that of your file, and the details are printed above |
| `it reads raw observations, task.json now normalizes some` | you changed `normalize` after the training: train again with `--fresh` |
| `it was trained for the task` | the folder `checkpoints` comes from another project: train with `--fresh` |
| no window with `play` | give `render_mode` to the game in `make()`, and check that you are not on a computer without a screen |
| it does not learn | the three lines of step 8, then [My agent does not learn](../guides/why-not-learning.md) |

---

← [From scratch, part 2](from-scratch-team.md) · [All the documentation](../README.md) · [Write your own game](write-your-own-game.md) →

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
