# From scratch: your first AI, from an empty folder

You start with an **empty folder**. You type every file yourself, in order, and you see what each one adds. At the end
you have a small game, an agent with its own brain, a training you understand, and a robot that does this:

![Left: before the training, the robot crashes into the wall or the edge. Right: after it, the robot goes through the door and reaches the star](../images/from-scratch/starbot-before-after.gif)

No template, no example to copy, nothing hidden: every line you need is on this page, with what it is for. You need to
read simple C++. You do not need to know machine learning. Allow about one hour.

| Step | You write | You will |
|---|---|---|
| [0](#0-install-ppostudio) | | install PPOStudio |
| [1](#1-the-idea) | | understand the game and the seven words of this page |
| [2](#2-describe-the-game-taskjson) | `task.json` | say what the agent sees, does and wins |
| [3](#3-write-the-game-environmentcpp) | `environment.cpp` | write the rules, piece by piece |
| [4](#4-build-it-cmakeliststxt) | `CMakeLists.txt` | build the game |
| [5](#5-open-it-in-studio-projectjson) | `project.json` | open it in Studio |
| [6](#6-build-the-brain-the-actor-and-the-critic) | `network.json` | draw the actor and the critic |
| [7](#7-set-the-training-trainingjson) | `training.json` | choose how it learns |
| [8](#8-decide-what-good-means-eval) | `eval/*.json` | decide what "good" means |
| [9](#9-train) | | train, and read the curve |
| [10](#10-see-it-play-visualisercpp) | `visualiser.cpp` | draw the game and watch it |
| [11](#11-make-it-hard-the-curriculum) | `curriculum.json` | make the game hard, see it fail, fix it with a curriculum |
| [12](#12-learn-faster-change-the-settings) | | change the settings, and measure what it brings |
| [13](#13-you-are-done-what-you-can-do-now) | | use it, and make your own |

Stuck, or a letter wrong somewhere? The finished files are in [examples/starbot](../../examples/starbot): compare
yours with them. [Something goes wrong](#something-goes-wrong) lists the usual messages.

## 0. Install PPOStudio

You need four tools: Git, CMake 3.21 or newer, a C++17 compiler and a text editor.

**On Linux** (Ubuntu or Debian), in a terminal:

```sh
sudo apt-get install -y git cmake g++ libx11-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev libgl1-mesa-dev
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
cmake --install build --prefix "$HOME/ppostudio"
export PATH="$HOME/ppostudio/bin:$PATH"
```

**On Windows**, install [Git](https://git-scm.com), [CMake](https://cmake.org/download/) and [Visual
Studio](https://visualstudio.microsoft.com) with *Desktop development with C++*. Then open a new PowerShell, so that
it knows the programs you just installed:

```powershell
git clone https://github.com/benoitfragit/PpoStudio
cd PpoStudio
cmake -S . -B build
cmake --build build --config Release --parallel 4
cmake --install build --config Release --prefix "$HOME/ppostudio"
$env:Path = "$HOME\ppostudio\bin;$env:Path"
```

The build takes several minutes, once. PPOStudio is now in the folder `ppostudio` of your home folder. The last line
lets this terminal find its programs. **It is forgotten when you close the terminal**: type it again in each new one.

Check that it works. This must print the list of its commands:

```sh
ppokit-run --help
```

## 1. The idea

A blue robot is on the left of a room. A star is on the right. Between them there is a wall, with a door. The robot
must reach the star without touching the wall or the edges of the room.

![The room: the robot on the left, the wall and its door in the middle, the star on the right](../images/from-scratch/room.png)

You will **never** write "go to the door, then to the star". You write the rules of the game, and the agent finds how
to play by trying, thousands of times. This way of learning is called *reinforcement learning*, and PPO is the recipe
PPOStudio uses.

![The loop: the game shows what it sees to the agent, the agent answers with an action, the game answers with a reward](../images/from-scratch/loop.png)

Seven words are enough:

| Word | Here |
|---|---|
| **agent** | the one who plays: it chooses where the robot goes |
| **step** | one instant of the game: the agent acts once |
| **episode** | one whole game, from the start to the star, a crash or the end of the time |
| **observation** | the numbers the agent sees at each step |
| **action** | what it decides at each step |
| **reward** | the points it gets at each step. The agent learns to get as many as possible |
| **update** | one learning step: the agent plays a few games, then corrects itself |

You will also meet **return**, the sum of the rewards of one episode, and **policy**, the way the agent plays, which
is what a training produces.

## 2. Describe the game: task.json

Go back to your home folder and create an empty folder, with a folder `eval` inside for later. From now on, **every
file goes in `starbot`**, and every command is typed there:

```sh
cd "$HOME"
mkdir starbot
cd starbot
mkdir eval
```

PPOStudio only knows numbers. `task.json` gives a name to each of them. Create the file `task.json`:

```json
{
  "schema": "ppokit.task/1",
  "name": "starbot",
  "namespace": "starbot",
  "observation": {
    "robot": { "fields": ["robot_x", "robot_y"] },
    "star": { "fields": ["star_dx", "star_dy"] },
    "door": { "fields": ["door_dy"] }
  },
  "actions": {
    "move": { "head": "categorical", "names": ["direction"], "categories": 4 }
  },
  "rewards": {
    "Star": { "label": "Star caught", "weight": 1.0 },
    "Crash": { "label": "Wall or edge touched", "weight": 1.0 },
    "Time": { "label": "Time passing", "weight": 1.0 }
  },
  "metrics": {
    "caught": { "kind": "flag", "label": "Star caught" },
    "steps": { "kind": "number", "label": "Steps played" }
  },
  "world": {
    "scene": { "fields": ["robot_x", "robot_y", "star_x", "star_y", "door_y", "door_width"] }
  }
}
```

| Part | What it says |
|---|---|
| `schema` | which kind of file this is. Every file of PPOStudio starts with it |
| `name`, `namespace` | the name of the game, and the name its C++ code will use |
| `observation` | **what the agent sees**: 5 numbers, in 3 groups. Where the robot is; how far the star is, across (`dx`) and up (`dy`); how far up or down the middle of the door is |
| `actions` | **what it decides**: one choice among 4 (`categorical`): left, right, down or up |
| `rewards` | **what it earns**: three kinds of points. A `weight` multiplies the points of its line; 1 changes nothing |
| `metrics` | **how you will judge it**: did it catch the star (`flag`: yes or no), and in how many steps (`number`) |
| `world` | what the picture needs. The agent never sees it |

Why `star_dx` and not the place of the star? "The star is 0.4 to your right" is directly useful. With two places, the
agent would first have to learn to subtract.

## 3. Write the game: environment.cpp

The game is one C++ class. You type it in eight pieces. **Each piece goes at the end of the file**, below the
previous one.

![The file environment.cpp grows piece by piece, and the room appears beside it](../images/from-scratch/code-environment.gif)

The room is a square: `x` and `y` go from -1 to 1, and the wall is at `x = 0`.

### Piece 1: the tools

Create `environment.cpp`:

```cpp
#include "starbot_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>

using Layout = starbot::TaskLayout;
using ppokit::runtime::StepEnd;
```

`starbot_layout.hpp` is a file you never write: the build makes it from `task.json`. That is how the C++ knows how
many values you declared. Your editor may underline it in red until the first build. `sdk.hpp` comes with PPOStudio.
The other lines are standard C++.

### Piece 2: the class

```cpp

class Starbot final
{
public:
    static constexpr std::size_t MetricCount = 2;

    Starbot(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }
```

- `MetricCount` is the number of `metrics` in `task.json`: `caught` and `steps`.
- PPOStudio creates the game and gives it a **seed**, the number that sets the dice. The same seed gives the same
  games: you can repeat a training exactly.
- `random_` is the dice. `weights_` holds the weights of the rewards, and starts with those of `task.json`
  (`DefaultWeights`). You declare both in piece 7.

### Piece 3: start a game

```cpp

    void Reset(float* observation, float* world)
    {
        robotX_ = Between(-0.9, -0.3);
        robotY_ = Between(-0.9, 0.9);
        starX_ = Between(0.3, 0.9);
        starY_ = Between(-0.9, 0.9);
        doorWidth_ = Between(narrowest_, widest_);
        doorY_ = Between(-1.0 + doorWidth_ / 2.0, 1.0 - doorWidth_ / 2.0);
        steps_ = 0;
        caught_ = false;
        Show(observation, world);
    }
```

PPOStudio calls `Reset` before each game. The robot starts anywhere on the left, the star anywhere on the right, and
the door anywhere in the wall. **Always put some chance here**: an agent that always starts from the same place learns
only that place.

`Between` draws a number between two others, and `Show` gives the agent what it sees: you write both in piece 6.

### Piece 4: play one step

This is the heart of the game.

```cpp

    StepEnd Step(float const* action, float* observation, float* world, double* rewards)
    {
        double const previousX = robotX_;
        int const direction = static_cast<int>(action[0]);
        if (direction == 0) robotX_ -= Stride;
        if (direction == 1) robotX_ += Stride;
        if (direction == 2) robotY_ -= Stride;
        if (direction == 3) robotY_ += Stride;
        ++steps_;

        caught_ = std::hypot(starX_ - robotX_, starY_ - robotY_) < CatchDistance;
        bool const outside = std::abs(robotX_) > 1.0 || std::abs(robotY_) > 1.0;
        bool const crossed = (previousX < 0.0) != (robotX_ < 0.0);
        bool const hitWall = crossed && std::abs(robotY_ - doorY_) > doorWidth_ / 2.0;
        bool const crashed = outside || hitWall;

        rewards[0] = weights_[0] * (caught_ ? 1.0 : 0.0);
        rewards[1] = weights_[1] * (crashed ? -1.0 : 0.0);
        rewards[2] = weights_[2] * -0.005;

        Show(observation, world);
        if (caught_ || crashed) return StepEnd::Terminated;
        return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running;
    }
```

It has four parts, always in this order:

1. **Move.** `action[0]` is the choice of the agent: 0, 1, 2 or 3. The robot moves by one `Stride`.
2. **Look at what happened.** The star is caught when the robot is close enough. `crossed` is true when the robot
   changed side during this step; it hit the wall if it was not in front of the door at that moment.
3. **Give the rewards**, in the order of `task.json`: +1 for the star, -1 for a crash, and -0.005 at every step, so
   that dawdling costs a little.
4. **Say if the game is over.** `Terminated`: it is over, won or lost. `Truncated`: the time is out. `Running`: it
   goes on.

### Piece 5: judge the game, and the weights

```cpp

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = caught_ ? 1.0 : 0.0;
        metrics[1] = static_cast<double>(steps_);
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }
```

`EpisodeMetrics` is called when a game ends, and fills the `metrics` of `task.json`, in order. The last two lines let
Studio read and change the weights of the rewards. They are the same in every game.

### Piece 6: what the agent sees

```cpp

private:
    static constexpr double Stride = 0.05;
    static constexpr double CatchDistance = 0.1;
    static constexpr int StepLimit = 100;

    double Between(double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); }

    void Show(float* observation, float* world) const
    {
        observation[0] = static_cast<float>(robotX_);
        observation[1] = static_cast<float>(robotY_);
        observation[2] = static_cast<float>(starX_ - robotX_);
        observation[3] = static_cast<float>(starY_ - robotY_);
        observation[4] = static_cast<float>(doorY_ - robotY_);
        if (world == nullptr) return;
        world[0] = static_cast<float>(robotX_);
        world[1] = static_cast<float>(robotY_);
        world[2] = static_cast<float>(starX_);
        world[3] = static_cast<float>(starY_);
        world[4] = static_cast<float>(doorY_);
        world[5] = static_cast<float>(doorWidth_);
    }
```

The robot needs 40 steps to cross the room, and it has 100.

`observation[0]` to `[4]` are the five names of `observation` in `task.json`, **in the same order**. `world` is for the
picture: PPOStudio gives you the place to write its six numbers, even when no window is open. `nullptr` means "no place
given": a game must never write there, so the line `if (world == nullptr) return;` stays.

**Keep what the agent sees between about -2 and 2.** Large numbers make learning slow or impossible. Here the room is
already the right size.

### Piece 7: what the game remembers

```cpp

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    double narrowest_ = 2.0;
    double widest_ = 2.0;
    double robotX_ = 0.0;
    double robotY_ = 0.0;
    double starX_ = 0.0;
    double starY_ = 0.0;
    double doorY_ = 0.0;
    double doorWidth_ = 0.0;
    int steps_ = 0;
    bool caught_ = false;
};
```

Look at `narrowest_` and `widest_`: the door is between 2 and 2 wide, and the room is 2 high. So **the door is as
large as the wall: for now, there is no wall**. Start easy, always. You will close the door in step 11.

### Piece 8: make it a library

```cpp

constexpr std::size_t WorldSize = 6;

PPOKIT_ENVIRONMENT(Starbot, "starbot", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
```

`WorldSize` is the number of values of `world`. The last line turns your class into a library that PPOStudio can load.
It takes the class, the `name` of `task.json`, then how many numbers the agent sees, how many it decides, how many
kinds of reward there are, and how many numbers the picture needs. `Layout` counts the first three for you. The game
is complete.

## 4. Build it: CMakeLists.txt

A computer cannot run C++ directly: a compiler turns it into a library (`.so` on Linux, `.dll` on Windows).
`CMakeLists.txt` says how. Create it:

```cmake
cmake_minimum_required(VERSION 3.21)
project(Starbot LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The game.
add_library(starbot_environment SHARED environment.cpp)
target_link_libraries(starbot_environment PRIVATE PPOKit::Core)
set_target_properties(starbot_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET starbot_environment TASK task.json HEADER starbot_layout.hpp)

# Copy the libraries beside project.json, where PPOStudio looks for them.
add_custom_target(starbot_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:starbot_environment>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS starbot_environment
    VERBATIM)
```

| Line | What it does |
|---|---|
| the first four | the version of CMake, the name of the project, C++17, and "find PPOStudio" |
| `add_library` | make the library `starbot_environment` from `environment.cpp`. `SHARED`: a file that another program loads |
| `target_link_libraries` | it uses the core of PPOStudio |
| `set_target_properties` | give the file its exact name, and keep the inside of the library private |
| `ppokit_bind_task_contract` | read `task.json` and write `starbot_layout.hpp` from it |
| `add_custom_target` | after each build, copy two libraries into your folder: your game, and `ppokit_graph_network`, the part of PPOStudio that runs the brain |

Build. The first line prepares the folder `build`, the second one compiles:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
```

It ends with `Built target starbot_libraries` (or a line about this target on Windows), and your folder has two new
files: `starbot_environment` and `ppokit_graph_network`, with `.so` or `.dll` at the end. If the compiler complains,
look at the **first** error: it gives the number of a line. Compare that line with this page. If it is the same, a `}`
or a `;` is missing higher up.

**Remember the second line.** You type it again each time you change the C++ or `task.json`.

## 5. Open it in Studio: project.json

`project.json` ties everything together. Create it:

```json
{
  "schema": "ppokit.project/1",
  "name": "starbot",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--updates", "200", "--history-every", "10"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": { "environment": "starbot_environment", "network": "ppokit_graph_network" }
}
```

| Part | What it says |
|---|---|
| `controlProtocol` | how Studio talks to a training, to pause it or stop it. Always `udp/1` |
| `program` | what the buttons **Train**, **Evaluate** and **Play** start. `ppokit-run` is the program that does the work; `{project}` means "this folder". **Train** does 200 updates and keeps a memory of the agent every 10 |
| `libraries` | your game, and the brain. The names have no `.so` or `.dll`: PPOStudio adds it |

Start Studio on this folder:

```sh
ppokit-studio .
```

Click **Environment**. The page **Task** shows your game as the agent knows it:

![The Task page of Studio: what the agent sees, controls, and is rewarded for](../images/from-scratch/starbot-task.png)

The amber dots in the menu say what is missing: the brain, the training and the evaluation. These are the next three
steps. **Do not click Train yet**, even if **Overview** invites you to: without a brain it stops with `network.json:
cannot open the file`. Nothing is broken if you did: go on with step 6.

Studio keeps this terminal busy. For the next commands, **open a second terminal**, go to the folder again (`cd
"$HOME/starbot"`), and type the last line of step 0 again.

Studio and the trainings add a few files of their own in your folder: `checkpoints/` (the agents), `imgui.ini` and
`network.layout.json` (the look of the windows). Leave them.

## 6. Build the brain: the actor and the critic

The brain of the agent is a *neural network*: numbers go in on the left, are mixed by small calculators called
*neurons*, and come out on the right. PPO needs **two** of them.

| | The **actor** | The **critic** |
|---|---|---|
| Its question | "What do I do now?" | "How many points will I get from here?" |
| It receives | the 5 numbers of the observation | the same 5 numbers |
| It answers | a chance for each of the 4 directions | one number |
| It learns | to do more often what went better than the critic expected | to be closer to the points that really came |
| It is used | in training, and when the agent plays | **only in training** |

The actor is the player. The critic is its coach: it does not play, it says what was to be expected. When a move ends
better than the critic expected, the actor does it more often; when it ends worse, less often. PPO adds one rule:
never change the player too much at once. This limit is called `clip`, and it is already set to a good value, 0.2.

**During the training, the actor draws its move at random, following its chances.** With "right 88 %, up 2 %", it goes
up now and then. That is how it discovers better moves. When it is judged, it always takes the move with the largest
chance.

![The actor and the critic: same inputs, one gives a move, the other a score](../images/from-scratch/actor-critic.png)

You could type these networks, but it is easier to draw them. Create a `network.json` with two empty networks:

```json
{
  "schema": "ppokit.graph/2",
  "actor": { "nodes": {}, "edges": [] },
  "critic": { "nodes": {}, "edges": [] }
}
```

In Studio, click **Network**: the page is blank, and the line at the bottom says what is missing. Some messages name
the file `graph.json`: they mean your `network.json`.

### Draw the actor

![In Studio, the actor is built from an empty page: three inputs, a concat, an MLP and a categorical head, wired one by one](../images/from-scratch/network-actor.gif)

1. Click **+ Add block**: the list of blocks opens on the right. You can close it and open it again with the same
   button.
2. **What it sees.** Drag **Input** onto the page. Double-click it: its settings open on the right. In **Group**,
   choose `observation.robot`. Double-click the text in **Name** to select it, type `robot`, then press Enter. Click
   the button with an arrow, **← Blocks**, to come back to the list.
3. Do the same twice: an input `star` with the group `observation.star`, and an input `door` with `observation.door`.
4. **Put it together.** Drag **Concat** onto the page and name it `features`. Now the wires: press the mouse on the
   dot at the right of `robot`, and release it on the dot `in1` of `features`. Then `star` to `in2`, and `door` to
   `in3`. A free dot appears each time. If the block moves instead, you missed the dot: try again.
5. **Think.** Drag **MLP**, name it `trunk`, and set **Width** to 32. Press Enter after the number. Wire `features` to
   `trunk`.
6. **Decide.** Type `categ` in the search box, drag **Categorical head**, and name it `move`. Wire `trunk` to `move`.

An amber message in a block says what it still needs. It goes away when you add the next wire. The block then becomes
smaller and its dot moves a little: look where the dot is before you start the next wire.

| Block | What it does |
|---|---|
| **Input** | brings one group of `task.json` |
| **Concat** | puts several groups side by side: 2 + 2 + 1 = 5 numbers |
| **MLP** | the neurons (*multi-layer perceptron*, the simplest kind of network): here 2 layers of 32. `tanh` is what each neuron does with its result, it keeps it between -1 and 1 |
| **Categorical head** | a *head* is the end of a network. This one turns the thought into one chance for each choice. It reads in `task.json` that there are 4 |

Two layers of 32 are plenty for a small game. A larger brain is slower, and not better here.

### Draw the critic

Click **Critic**, at the top, then **+ Add block** if the list is closed. Clear the search box, then build the same
network with **one difference**: the last block is **Value** (type `value` in the search box), named `value`.

![The critic is built the same way, and ends with a Value block. The line at the bottom says Ready to train](../images/from-scratch/network-critic.gif)

Click **Save**. The line at the bottom says **Ready to train**: it speaks of the network only. The amber dots of
**Training** and **Evaluation** stay until steps 7 and 8. The numbers beside the dots are the number of values in each
wire: `vector[5]`, 5 numbers, goes into the neurons, and `vector[1]`, one number, comes out of the critic.

### What Studio wrote

Open `network.json` again: your drawing is now text. `nodes` are the blocks, `edges` are the wires. This is the same
network, with shorter lines:

```json
{
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "robot":    { "type": "input", "from": "observation.robot" },
      "star":     { "type": "input", "from": "observation.star" },
      "door":     { "type": "input", "from": "observation.door" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
      "move":     { "type": "categorical_head" }
    },
    "edges": [
      ["robot", "features.in1"], ["star", "features.in2"], ["door", "features.in3"],
      ["features", "trunk"], ["trunk", "move"]
    ]
  },
  "critic": {
    "nodes": {
      "robot":    { "type": "input", "from": "observation.robot" },
      "star":     { "type": "input", "from": "observation.star" },
      "door":     { "type": "input", "from": "observation.door" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
      "value":    { "type": "value" }
    },
    "edges": [
      ["robot", "features.in1"], ["star", "features.in2"], ["door", "features.in3"],
      ["features", "trunk"], ["trunk", "value"]
    ]
  }
}
```

**You prefer to type, or your drawing does not work?** Use this file instead of your drawing, in this order:

1. In Studio, click **Save** on the page **Network**, even if the drawing is not finished. As long as it has unsaved
   changes, Studio keeps the drawing and not your file.
2. Replace the whole content of `network.json` with the text above, and save it in your editor.
3. Wait a second: Studio shows the new network, and **Ready to train**.

Studio still shows the old drawing, or says `network.json changed on disk`? You did 2 before 1. **Do not click Save
now**: it would put your drawing in the place of the file. Click **‹** at the top left, then **Discard**, and open the
project again.

## 7. Set the training: training.json

One **update** is one turn of this loop:

![One update: play 1024 steps, compare with what the critic expected, correct the actor and the critic, start again](../images/from-scratch/update.png)

`training.json` sets this loop. Create it. (It is already there if you clicked **Train** too early: replace its whole
content.)

```json
{
  "schema": "ppokit.train/1",
  "ppo": {
    "rollout_steps": 1024,
    "minibatch": 64,
    "epochs": 4,
    "actor_learning_rate": 0.0003,
    "critic_learning_rate": 0.001,
    "gamma": 0.99,
    "entropy_coefficient": 0.01,
    "target_kl": 0.02,
    "seed": 1
  }
}
```

The first three numbers work together. The agent plays 1024 steps, cuts them into packs of 64, which makes 16 packs,
and corrects itself after each pack. Then it does it all again, 4 times: 16 × 4 = **64 small corrections per update**.

The last two columns say what usually happens. A small game like this one forgives a lot; a harder one does not.

| Setting | What it means | Too small | Too large |
|---|---|---|---|
| `rollout_steps` | steps played before the corrections | it judges its moves on a few lucky games | each update is slow |
| `minibatch` | steps in one pack | each correction is a little random | few corrections |
| `epochs` | times it studies the same steps | wastes what it played | learns these games by heart |
| `actor_learning_rate` | size of each correction of the actor | learns slowly | jumps around, and can forget everything |
| `critic_learning_rate` | the same for the critic, which can go faster | the coach is late | the coach is unstable |
| `gamma` | how much the future counts. A point that comes one step later is worth 0.99, two steps later 0.99 × 0.99... It looks about 1 / (1 - 0.99) = 100 steps ahead, the length of a game | only sees the next steps | learns slowly |
| `entropy_coefficient` | a bonus for trying different moves | stops exploring too early | keeps playing at random |
| `target_kl` | a second limit on "too much at once", beside `clip`. The KL measures how far the actor has moved since the update began. Too far, and its next corrections are skipped; the critic still learns. 0 removes this second limit | many corrections are skipped | the limit is never used |
| `seed` | sets the dice of the training | | |

These are good first values for a small game. Do not change them yet: a first training that works is the best place to
start from.

In Studio, **Training → Settings** now shows the same values. **Learning rate** is `actor_learning_rate`, **Data per
update** is `rollout_steps`, and **Exploration** is `entropy_coefficient`. Point at a **?** to read what a setting
does.

## 8. Decide what "good" means: eval/

During the training, the agent draws its moves at random. To know what it is worth, make it always play its best move,
on games it never trained on. This is an *evaluation*. Create `eval/validation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "starbot_validation",
  "seeds": { "first": 2001, "count": 8 },
  "episodes": 8,
  "policy": "deterministic",
  "during_training": { "every_updates": 10 },
  "gates": { "caught.rate": ">= 0.95" },
  "best": [
    { "metric": "caught.rate", "prefer": "higher" },
    { "metric": "steps.mean", "prefer": "lower" }
  ]
}
```

| Line | In plain words |
|---|---|
| `suite` | the name of this evaluation |
| `seeds`, `episodes` | 8 seeds of 8 games: 64 games, the same ones each time |
| `policy` | `deterministic`: always the move it believes is the best |
| `during_training` | do it every 10 updates |
| `gates` | it passes when it catches the star in at least 95 % of the games: 61 of 64. `caught` is your metric; `.rate` is the share of "yes", and `.mean`, below, is an average |
| `best` | among the agents that pass the gate, keep the best one in its own file, called **BEST**: the one that wins the most, then the fastest one |

We used these 64 games to choose the BEST. Perhaps it was only lucky on them. So the last word belongs to games that
never chose anything. Create `eval/confirmation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "starbot_confirmation",
  "seeds": { "first": 7001, "count": 32 },
  "episodes": 8,
  "policy": "deterministic",
  "gates": { "caught.rate": ">= 0.9" }
}
```

It plays 256 games, with other seeds, only when you ask. It passes from 231 stars.

**Judge with your own metric.** If you make a test in Studio with **+ Add suite**, it proposes `success_rate`. For this
game, that is not the share of stars: it counts every game that **ended** before the time limit, crashes included. An
agent that crashes nine times out of ten would pass. Choose `caught.rate` instead.

Your folder is complete:

```
starbot/
  task.json               the names
  environment.cpp         the rules
  CMakeLists.txt          how to build
  project.json            what the buttons do
  network.json            the brain: actor and critic
  training.json           how it learns
  eval/validation.json    good enough?
  eval/confirmation.json  the last word
  build/ and two libraries, made by the build
```

## 9. Train

You created files while Studio was open. It reads them by itself, about a second after you save them: the amber dots
are gone.

Click **Train**. That is all: 200 updates take a few seconds.

![In Studio, the curve of the reward climbs from below 0 to about 0.8 while it trains](../images/from-scratch/train.gif)

**Training → Progress** draws the **Return per episode**, the sum of the rewards of one game. Read it like this:

- at the start it is **negative**: the robot goes anywhere and falls off the edge, which costs 1;
- it **climbs** when the robot discovers the star, and that the star pays;
- it stays **near 0.8**: +1 for the star, minus 0.005 for each step on the way.

The number beside the title is the average of the last five updates; the table under the curve is the last update
alone. They differ a little. **Has it already caught a star?** Click **Show the reward curves per channel** (a channel
is one line of `rewards`), then **Cumulative**, and scroll down: the line **Star caught** leaves 0 at the first star.

*Going well* and *every check is green* speak of the learning itself: the numbers of PPO are healthy. They do not say
that the agent plays well. Only the evaluation says that. Here it passes long before the end, and the training still
does its 200 updates: that is what `project.json` asks.

Then click **Evaluate**, and open **Console** in the menu to read the result:

```
evaluation 'starbot_confirmation' at update 200: 256 episodes, passed  [caught.rate 0.988281 ok]
evaluation 'starbot_validation' at update 200: 64 episodes, passed  [caught.rate 1 ok]
```

`caught.rate 0.988281` means that it caught the star in 98.8 % of the 256 games of the confirmation. You wrote nothing
about how to go there. (Your numbers may differ: another computer or compiler rounds differently, and a tiny difference
grows during a training.)

**Two agents are kept.** LATEST is the one at the end of the training: **Evaluate** judges it. BEST is the best one of
the training (step 8): **Play** uses it, or LATEST when there is no BEST yet.

The same without Studio, in a terminal:

```sh
ppokit-run train --project . --updates 200 --fresh --history-every 10
ppokit-run eval --project .
```

`--fresh` starts from zero. Without it, `train` continues with the agent you have. `--history-every 10` keeps a copy of
the agent every 10 updates, as the button **Train** does: **Training → Time machine** needs them to show how it played
at each moment. In a long training only 32 copies stay, spread from the start to the end. When an evaluation does not
pass, `eval` ends with the exit code 3: it is a result, not a crash. In the terminal, `mean return` is the curve of
Studio, and `explained variance` says how well the critic guesses: 1 is perfect, 0 is no better than always answering
the average.

## 10. See it play: visualiser.cpp

Numbers are good, seeing is better. The picture is a second small library. It has two classes: one **sends** the
`world` of the game, the other **draws** it.

![The file visualiser.cpp grows, and each new line adds something to the picture](../images/from-scratch/code-visualiser.gif)

### Piece 1: send

Create `visualiser.cpp`:

```cpp
#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

class StarbotWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("starbot_watch", 1);
        manifest.Input("scene", {6});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    StarbotWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"scene", 6}})
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};
```

This class is a new block for `network.json`, like **MLP** or **Concat**.

- `Describe` presents it: its name `starbot_watch`, its version 1, and one input, `scene`, with the 6 values of
  `world`.
- `Observer` means that it only watches: it changes nothing in the training.
- It has two settings. `port` is the door it uses on your computer: 47000 unless you say otherwise, from 1024 to
  65535. `rate` is the number of pictures per second: 30, from 1 to 240.
- PPOStudio calls `Forward` at each step, and `sender_` sends the values to the *player*, a separate window.

### Piece 2: prepare the drawing

At the end of the file:

```cpp

class StarbotView final
{
public:
    static char const* Name() { return "starbot"; }

    explicit StarbotView(std::string const& /*config*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }
    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x14171CFFU);
        Frame::Port const* const scene = frame_.Find("scene");
        if (scene == nullptr || scene->values.size() < 6) return;

        float const scale = std::min(canvas.Width(), canvas.Height()) * 0.45F;
        float const middleX = canvas.Width() / 2.0F;
        float const middleY = canvas.Height() / 2.0F;
        auto const pixelX = [&](float x) { return middleX + x * scale; };
        auto const pixelY = [&](float y) { return middleY - y * scale; };
```

`Name` is the name of the picture. `Receive` keeps the last values received, and `Render` draws them. `Input` would
receive the keys and the mouse: we do not need them. `canvas.Clear` paints the background; a color is written
`0xRRGGBBFF`, the red, the green, the blue, then `FF` for "not transparent". `pixelX` and `pixelY` turn a place in the
room (-1 to 1) into a place on the screen. On a screen, `y` goes down: hence the minus sign. The `F` after a number
makes it a `float`.

### Piece 3: draw

```cpp

        float const doorTop = scene->values[4] + scene->values[5] / 2.0F;
        float const doorBottom = scene->values[4] - scene->values[5] / 2.0F;
        canvas.Rectangle(pixelX(-1.0F), pixelY(1.0F), 2.0F * scale, 2.0F * scale, false, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), pixelY(1.0F), pixelX(0.0F), pixelY(doorTop), 6.0F, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), pixelY(doorBottom), pixelX(0.0F), pixelY(-1.0F), 6.0F, 0x8A93A3FFU);
        canvas.Circle(pixelX(scene->values[2]), pixelY(scene->values[3]), 0.06F * scale, true, 0xF2C14EFFU);
        canvas.Circle(pixelX(scene->values[0]), pixelY(scene->values[1]), 0.05F * scale, true, 0x4EA1F2FFU);
    }

private:
    Frame frame_;
};

PPOKIT_COMPONENTS(StarbotWatch)
PPOKIT_VIEWS(StarbotView)
```

`values[0]` to `[5]` are the six names of `world`, in the same order. The lines draw, one after the other: the room,
the wall above the door, the wall below it, the star (yellow) and the robot (blue). The last two lines make the
library.

### Build it

In `CMakeLists.txt`, two changes. First, above the line `# Copy the libraries...`, add the new library:

```cmake
# The picture.
add_library(starbot_visualiser MODULE visualiser.cpp)
target_link_libraries(starbot_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(starbot_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

```

It is made like the first one. `MODULE` is a library that is only loaded while a program runs, and the last line keeps
the inside private.

Then copy it with the others: replace the last block, from `add_custom_target` to the end, with:

```cmake
add_custom_target(starbot_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:starbot_environment>" "$<TARGET_FILE:starbot_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS starbot_environment starbot_visualiser
    VERBATIM)
```

Build:

```sh
cmake --build build --config Release
```

### Plug it in

At the end of `network.json`, the last lines are the end of the critic and the end of the file. Add a comma after the
`}` of the critic, then these lines, before the very last `}`:

```json
  "components": ["starbot_visualiser"],
  "observers": {
    "nodes": {
      "scene": { "type": "input", "from": "world.scene" },
      "watch": { "type": "component:starbot_watch@1", "config": { "port": 47000, "rate": 30 } }
    },
    "edges": [ ["scene", "watch.scene"] ]
  }
```

`components` names the library, and `observers` is a third small network: the `world` of the game goes into your new
block. `component:starbot_watch@1` is the name and the version you wrote in `Describe`. Studio shows it in **Network →
Observers**.

In Studio, click **Play**. A window opens, and your agent plays, game after game:

![The player: the robot goes straight to the star, game after game, in a room without a wall](../images/from-scratch/play-open.gif)

Click **Stop** when you have seen enough. From now on, the player also opens during a training: you see the agent
learn.

Without Studio, open the player in one terminal, and make the agent play in another one:

```sh
ppokit-viewer --view starbot_visualiser
```

```sh
ppokit-run play --project . --realtime
```

It plays 5 games, then stops.

## 11. Make it hard: the curriculum

### Close the door

In `environment.cpp`, piece 7, make the door much narrower than the room, 0.3 instead of 2:

```cpp
    double narrowest_ = 0.3;
    double widest_ = 0.3;
```

Stop everything that runs, and build:

```sh
cmake --build build --config Release
```

The previous agent learned in a room without a wall. Let a new one try: in Studio, open **Launch settings...**, set
**Start** to **From scratch**, click **Done**, then click **Train**. **From scratch** is for one training: choose it
again each time you want a new agent. In a terminal: `ppokit-run train --project . --updates 200 --fresh
--history-every 10`.

![Without a curriculum the reward goes up to -0.5 and stays there: the robot learned to avoid the wall, and never found the star](../images/from-scratch/stuck.png)

The curve goes up to -0.5, then stays there. Under it, **Star caught** is 0. Click **Play**: the robot does not cross
any more. Click **Evaluate**: `caught.rate 0`.

**Click Evaluate before you read the page Evaluation.** Until then, its line *Last evaluation on demand: passed* is
still the result of the previous agent, the one of step 9. Both are "update 200", so nothing else tells them apart.

**Why?** Put yourself in its place. It moves at random. Going to the right almost always ends in the wall: -1. Moving
back and forth on the left until the time is out costs only 100 × 0.005 = 0.5. So it learned, correctly, that
**staying at home is better than trying**. It never reached the star, so it cannot know that the star pays.

Studio says *Goal not reached* and *Press Train to continue*. Here, training longer does not help: we let it train for
1200 updates, with 4 different seeds, and it caught no star at all in the 256 games of the confirmation.

### The idea

You do not teach a child to swim in the ocean. A **curriculum** is a list of stages, from easy to hard. The agent
starts with a wide door, and the door closes little by little, only when it succeeds.

![The four stages: the door is open, medium, small, then narrow](../images/from-scratch/stages.png)

### Let a stage change the door

Three small changes. In `task.json`, say that a stage may change the width of the door. Add a comma after the `}` that
closes `world`, then add, before the last `}`:

```json
  "scenario": {
    "door_width": { "type": "float", "range": [0.2, 2.0], "default": 0.3 }
  }
```

It is a number (`float`), that a stage may set between 0.2 and 2 (`range`), and that is 0.3 without a curriculum
(`default`, the value you wrote in piece 7).

In `environment.cpp`, piece 1, add this line below `#include "ppokit/environment/sdk.hpp"`. It reads JSON:

```cpp

#include <nlohmann/json.hpp>
```

Still in piece 1, add this line below `#include <random>`. It is for the error message:

```cpp
#include <stdexcept>
```

And at the end of piece 5, just above `private:`, add the function that PPOStudio calls when a stage begins:

```cpp
    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        nlohmann::json const stage = nlohmann::json::parse(payload);
        nlohmann::json const width = stage.value("door_width", nlohmann::json());
        bool const pair = width.is_array() && width.size() == 2 && width[0].is_number() && width[1].is_number();
        double const low = pair ? width[0].get<double>() : 0.0;
        double const high = pair ? width[1].get<double>() : 0.0;
        if (low < 0.2 || high < low || high > 2.0)
        {
            throw std::invalid_argument("stage " + name + ": door_width must be two numbers between 0.2 and 2.0, "
                "the smaller one first, such as [0.3, 0.3]");
        }
        narrowest_ = low;
        widest_ = high;
    }

```

`payload` is the part of the stage that is yours: here, the two limits of the width. `Reset` already draws the door
between them. The `if` is there for you: with a wrong number in the file, the training stops when it reaches this
stage, and names it. Without it, a mistake such as a door of 0.02 would train for nothing, and nobody would say why.

In `CMakeLists.txt`, the game now uses the JSON library, which comes with PPOStudio. Replace its
`target_link_libraries` line with:

```cmake
target_link_libraries(starbot_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
```

Build again:

```sh
cmake --build build --config Release
```

### Write the stages: curriculum.json

Create `curriculum.json`:

```json
{
  "schema": "ppokit.curriculum/1",
  "id": "starbot-door",
  "stages": [
    {
      "name": "open",
      "payload": { "door_width": [1.6, 2.0] },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "medium",
      "payload": { "door_width": [0.8, 1.6] },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "small",
      "payload": { "door_width": [0.3, 0.8] },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "narrow",
      "payload": { "door_width": [0.3, 0.3] },
      "promotion": { "source": "evaluation", "suite": "starbot_validation", "metric": "caught.rate", "threshold": 0.95 }
    }
  ]
}
```

| Part | What it says |
|---|---|
| `payload` | what the stage changes in the game: the door is between these two widths |
| `promotion` | when to go to the next stage |
| `"source": "episode"` | look at the training games: when 80 % of 100 games in a row catch the star, go on |
| `"source": "evaluation"` | for the last stage, ask your evaluation of step 8: 95 % of its games |

**How to choose the stages?** The first one must be so easy that chance is enough to win sometimes. Each next one must
be only a little harder, so that the agent already succeeds in it now and then: here the ranges touch each other. The
last one is the real game. 80 % is a good rule: much more, and it wastes time on easy games; much less, and it moves
on before it has understood.

### Plug it in

In `project.json`, change `"200"` to `"1500"` in the line `train`: it needs more time, and it stops by itself when the
last stage is passed. Then add a comma after the `}` that closes `libraries`, and these two lines before the last `}`:

```json
  "externalCurriculum": "curriculum.json",
  "externalCurriculumProgress": "checkpoints/curriculum-status.json"
```

The first line names your file. The second one is where the training writes the stage it has reached.

In Studio, **Environment → Curriculum** now shows your four stages:

![The Curriculum page: four stages, and the rule of the first one](../images/from-scratch/curriculum-page.png)

In **Launch settings...**, set **Start** to **From scratch** again, click **Done**, then click **Train**. In a
terminal: `ppokit-run train --project . --updates 1500 --fresh --history-every 10`.

![The same training with the curriculum: the agent passes the four stages one after the other, and the door closes](../images/from-scratch/curriculum.gif)

When a stage is much harder than the one before, the curve drops, then climbs again: look at the third one, from
update 48. This training passed its stages at updates 30, 48 and 248, and the last one at update 730. Click
**Evaluate**:

```
evaluation 'starbot_confirmation' at update 730: 256 episodes, passed  [caught.rate 0.941406 ok]
evaluation 'starbot_validation' at update 730: 64 episodes, passed  [caught.rate 0.96875 ok]
```

**Your updates may be other ones**, even far from these: with the same files and the same seed, another
computer finished at update 400. What must be the same is the end: the four stages are passed.

**The curriculum is completed, but the confirmation does not pass?** It happens: 230 stars of 256, for example, one too
few. The training stops at the first validation that reaches 61 of 64, and that one may have been a little lucky. This
is exactly why you have a confirmation. The agent plays well, but not well enough: try another `"seed"` in
`training.json`, or the settings of step 12. And once you have used the confirmation to choose, it has chosen something
too: take new seeds for the last word (`"first": 8001`).

**Which door does an evaluation play?** During a curriculum, the validation of the training plays the stage being
learned. So its score falls when a new stage begins: this is normal. When **you** ask, **Evaluate** and `ppokit-run
eval` judge LATEST on the real game, the door of 0.3. In the middle of the curriculum the two scores can be far apart:
at update 40, the same agent catches 40 stars of 64 at the stage *medium*, and 9 of 64 with the narrow door. **Play**
shows BEST with the door of the stage where it became the best. To judge an agent on another door, name the stage:

```sh
ppokit-run eval --project . --suite starbot_validation --curriculum-stage medium
```

Now click **Play**:

![The player: the robot lines up with the narrow door, goes through it, then goes to the star](../images/from-scratch/play-narrow.gif)

Nobody told it to line up with the door first. **Same game, same brain, same settings: only the order of the lessons
changed.**

| 4 trainings with 4 seeds | Stars caught in the 256 games of the confirmation |
|---|---|
| narrow door at once, 1200 updates | 0 %, 0 %, 0 %, 0 % |
| with the curriculum, 730 to 1060 updates | 94 %, 94 %, 99 %, 94 % |

## 12. Learn faster: change the settings

It works, so now you can improve it. **Change one thing at a time, and always compare the same measure.** Here the
measure is the update at which the last stage is passed.

In Studio, open **Training → Settings**: click **once** in a number, which selects it, type the new one, press Enter,
check it, then click **Save**. The buttons **/2** and **x2** halve it and double it. Or edit `training.json`. First,
bigger corrections of the actor (**Learning rate**):

```json
    "actor_learning_rate": 0.001,
```

![In Settings: click in Learning rate, type 0.001, press Enter, click Save; then choose From scratch in Launch settings, and click Train](../images/from-scratch/settings.gif)

Then keep it, and ask for more games before the corrections (**Data per update**):

```json
    "rollout_steps": 2048,
```

After each change, choose **From scratch** and click **Train**. We finished at update 630 after the first change, and
at update 270 with both. To know what each change is worth, we also tried the second one alone, and each line with 4
seeds (`"seed"` in `training.json`):

| Settings | Curriculum completed at update, with seeds 1, 2, 3, 4 | Steps played |
|---|---|---|
| those of step 7 | 730, 1060, 790, 740 | 750 000 to 1 090 000 |
| `actor_learning_rate` 0.001 | 630, 510, 370, 510 | 380 000 to 650 000 |
| `rollout_steps` 2048 | 430, 400, 440, 260 | 530 000 to 900 000 |
| both | **270, 170, 230, 250** | **350 000 to 550 000** |

With both, the agent needs about three and a half times fewer updates. But an update of 2048 steps is twice as long.
In steps played, the honest price, it is 1.8 times cheaper on average. Look at the last column before you believe a
table of updates: `rollout_steps` alone gives far fewer updates, and saves few steps.

Look also at how much the results of one line differ: only the seed changed. **One training proves nothing.** On
another computer the same 16 trainings gave other numbers, from 180 to 880 updates, and two of them ended with a
confirmation just under its 90 %. But the last line was still the cheapest: 1.7 times fewer steps than the first one,
instead of 1.8. Compare the averages of several seeds, never one training with one training.

**To make this table yourself**, do this for each line, with `"seed"` at 1, then 2, 3 and 4 in `training.json`:

```sh
ppokit-run train --project . --updates 1500 --fresh --history-every 10
ppokit-run eval --project . --suite starbot_confirmation
```

Write down the last update (a training that reaches 1500 has not finished: say so), multiply it by `rollout_steps` to
get the steps, and note whether the confirmation passes. A setting that is fast and fails is not better.

**Training → Settings → Try a change...** trains several seeds for you, at least 6: with fewer, it cannot tell a
difference from luck. It answers another question: which value has the best **score** after the same number of updates,
not which one ends the curriculum first. It does not try **Data per update**, because an update would no longer cost
the same.

| You see in Progress | Try |
|---|---|
| the curve climbs slowly but surely | a larger `actor_learning_rate`, ×2 or ×3 |
| the curve climbs, then collapses | a smaller `actor_learning_rate` |
| the curve is jagged | more `rollout_steps` |
| the curve is flat from the start | not a setting: the agent never finds the reward. Make the game easier first, with a curriculum |

[My agent does not learn](why-not-learning.md) goes further, step by step.

## 13. You are done: what you can do now

You started with an empty folder. You wrote a game, drew an actor and a critic, set a training, decided what "good"
means, saw a training fail, understood why, and fixed it with a curriculum.

| You want to | Read |
|---|---|
| **change this game**: try a second door, a moving star, a smaller stride | [Write your own game](write-your-own-game.md): what to change in each file |
| put the agent in your own program: `ppokit-run export --project . --output robot.h` writes it as one C file | [Ship your agent](ship-your-agent.md) |
| know what happens inside one update, with the formulas | [PPO step by step](../tutorial-ppo.md) |
| train a team that plays together | [MAPPO step by step](../tutorial-mappo.md) |
| know every block, or every field of every file | [Network blocks](blocks.md), [Project files](project-files.md) |

## Something goes wrong

| You see | Do this |
|---|---|
| `ppokit-run: command not found`, or *not recognized* | type the last line of step 0 again in this terminal |
| `Could not find a package configuration file provided by "PPOStudio"` | the folder after `CMAKE_PREFIX_PATH` is not the one where you installed PPOStudio |
| `starbot_layout.hpp: No such file` in your editor | normal before the first build |
| the compiler gives errors and line numbers | look at the first error only, and compare this line and the one above it with this page. Is it the same? Then a `}` is missing higher up: compare each piece |
| `invalid JSON`, `parse error at line 4`, or CMake that cannot read `task.json` | a comma is missing, or there is one too many. Look at the end of the line **before** the one it names |
| `compiled task contract differs from task.json`, or `rebuild the libraries` | you changed `task.json`: build again |
| on Windows, the build cannot write a `.dll` that is in use | click **Stop**, close the player and Studio, then build again |
| `network.json: cannot open the file` | you clicked **Train** before step 6: draw the brain first |
| `network.json changed on disk` | your drawing and your file differ: see the end of step 6 before you click **Save** again |
| `door_width must be two numbers` | correct the stage it names in `curriculum.json` |
| `has no snapshot`, or an empty **Time machine** | the training ran without `--history-every 10`: train again with it |
| the curriculum is completed, and the confirmation is `not passed` | see the end of step 11 |
| **Train** is dimmed | the two libraries are not in your folder: build again (step 4) |
| a page of Studio has an amber dot | hover over it: it names the file and the line |
| `training.json was not saved`, or `Not saved: the file changed on disk` | you changed it in Studio and in your editor: open **Training → Settings** and click **Revert** to keep the file |
| no **Curriculum** page | the two lines of `project.json` in step 11 are missing, or Studio has unsaved changes: click **Save** |
| in step 11, the agent still catches some stars without a curriculum | you continued the previous agent: **Launch settings...**, **From scratch** |
| the curriculum stops at the third stage | it needs more updates: `1500` in `project.json`, or `--updates 1500` |
| it learned with the settings of step 7, and learns nothing after step 12 | read the numbers again in **Training → Settings**: one zero too many makes it ten times slower |
| `task.json changed its shapes or names` | the previous agent does not fit this game: **Launch settings...**, **From scratch** |
| **Play** shows nothing, or says that it waits for a frame | the lines of `network.json` in step 10 are missing, or another player is already open |
| **Progress** says *Worth a look: skipped actor steps* | normal from time to time, above all with a large `actor_learning_rate`: `target_kl` does its job (step 7). Lower the learning rate only if the curve does not climb |
| another message | [Troubleshooting](troubleshooting.md) |
