# From scratch, part 2: your first team

[Documentation](../README.md) › Tutorials

In [part 1](from-scratch.md), one robot learned to reach a star. Now there are **two robots**, and the door is locked.
A button opens it, only while somebody stands on it. One robot must hold the button so that the other one can go
through. Alone, nobody can win.

![Left: before the training, the two robots wander and crash. Right: after it, one robot holds the button while the other goes through the door and takes the star](../images/from-scratch-team/team-before-after.gif)

You will never say who holds the button. **They share the work by themselves**, and you will see why. This way of
learning is called *MAPPO*: PPO for a team.

As in part 1, you start with an empty folder, every line is on this page, and nothing is hidden. Allow about one hour.
Do part 1 first: what it explains is only named here.

Two short words on this page: a **lesson** is a stage of the curriculum, and an **exam** is an evaluation.

| Step | You write | You will |
|---|---|---|
| [1](#1-the-idea-ppo-for-a-team) | | understand what changes with a team |
| [2](#2-describe-the-game-taskjson) | `task.json` | say what each robot sees, does and wins |
| [3](#3-write-the-game-environmentcpp) | `environment.cpp` | write the rules, for two robots |
| [4](#4-draw-the-picture-visualisercpp) | `visualiser.cpp` | draw the game |
| [5](#5-build-it-and-open-it) | `CMakeLists.txt`, `project.json` | build, and open Studio |
| [6](#6-build-the-brains) | `network.json` | draw one actor for two robots, and a critic that sees the team |
| [7](#7-set-the-training-and-the-lessons) | `training.json`, `eval/*.json`, `curriculum.json` | set the training, the exam and the lessons |
| [8](#8-train-the-team) | | train, and watch the team form |
| [9](#9-break-it-to-understand-it) | | remove one idea at a time, and see what it was for |
| [10](#10-you-are-done-what-you-can-do-now) | | make your own team |

Stuck, or a letter wrong somewhere? The finished files are in [examples/starteam](../../examples/starteam): compare
yours with them. [Something goes wrong](#something-goes-wrong) lists the usual messages.

## 1. The idea: PPO for a team

![The room: two robots and a button on the left, the locked door in the middle, the star on the right](../images/from-scratch-team/team-room.png)

The rules are those of part 1, with a button:

- the door is **red and closed** when nobody is on the button, and **open** while a robot stands on it;
- the team wins as soon as **one** of the two robots takes the star;
- a robot that touches a wall, an edge or the closed door ends the game for both.

You could train two separate agents, each with its own brain. Here we do something simpler, with three ideas. The first
two are MAPPO. The third one is a choice you make in the rules of the game:

![One step: each robot gives what it sees to the same actor, and gets its own move. During the training only, the critic looks at both robots](../images/from-scratch-team/team-mappo.gif)

| Idea | Here | Why |
|---|---|---|
| **One actor for all** | the two robots use the *same* brain, each with its own eyes | what one robot learns, the other one knows at once |
| **A critic that sees the team** | the coach looks at the two robots together | it guesses how many points will come. "The mate is on the button" is good news: a coach that knows it guesses better, and corrects the actor better |
| **A shared reward** | when one takes the star, *both* earn +1 | the robot on the button never touches the star. If only the other one were paid, why would it stay there? |

**How can one brain play two roles?** A brain is a calculation: numbers go in, a move comes out. The two robots stand in
different places, so different numbers go in, and different moves can come out. "The button is near me, my mate is at
the door": it learns to stay. "The door is near me, my mate is on the button": it learns to go. Same brain, used
twice at each step.

The critic is only a coach: when the game is played, it is gone. Each robot decides alone, from what it sees. This is
called *centralized training, decentralized execution*.

## 2. Describe the game: task.json

Open a terminal. If it is a new one, type the line of [step 0 of part 1](from-scratch.md#0-install-ppostudio) that sets
`PATH`. Then create a new empty folder, beside `starbot`:

```sh
cd "$HOME"
mkdir starteam
cd starteam
mkdir eval
```

**Every file of this page goes in `starteam`.** Create `task.json`:

```json
{
  "schema": "ppokit.task/1",
  "name": "starteam",
  "namespace": "starteam",
  "agents": { "min": 2, "max": 2 },
  "observation": {
    "me": { "fields": ["my_x", "my_y"] },
    "mate": { "fields": ["mate_dx", "mate_dy"] },
    "room": { "fields": ["star_dx", "star_dy", "door_dy", "door_open", "button_dx", "button_dy"] }
  },
  "actions": {
    "move": { "head": "categorical", "names": ["direction"], "categories": 5 }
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
  "critic": {
    "own": { "size": 10 },
    "team_mean": { "size": 10 },
    "team_max": { "size": 10 },
    "living": { "size": 1 },
    "team": { "size": 1 }
  },
  "world": {
    "robot": { "fields": ["robot_x", "robot_y"] },
    "scene": {
      "fields": ["star_x", "star_y", "door_y", "door_width", "door_open", "button_x", "button_y", "button_size"]
    }
  },
  "scenario": {
    "door_width": { "type": "float", "range": [0.2, 2.0], "default": 0.4 },
    "button_size": { "type": "float", "range": [0.1, 3.0], "default": 0.15 }
  }
}
```

What is new since part 1:

| Part | What it says |
|---|---|
| `agents` | the size of the team: 2 robots, always (`min` and `max`) |
| `observation` | what **each** robot sees, from where it is: 10 numbers. Its own place (`me`), how far its mate, the other robot, is (`mate`), and the `room`: how far the star, the door and the button are, and whether the door is open |
| `actions` | 5 choices instead of 4: left, right, down, up, and **stay**. A robot that holds a button must be able to stand still |
| `critic` | what the critic sees of the team. Step 6 fills it; for now, remember that 10 is the number of values that one robot sees |
| `world` | the picture: the place of each robot, then the 8 values of the `scene`, the same for both |
| `scenario` | what a lesson may change: the width of the door and the size of the button. You know it from step 11 of part 1 |

`mate_dx` and `mate_dy` matter most. A robot that does not see its mate cannot share the work with it.

## 3. Write the game: environment.cpp

One C++ class again, in eight pieces. **Each piece goes at the end of the file**, below the previous one.

![The file environment.cpp grows piece by piece, and the room appears beside it](../images/from-scratch-team/team-code-environment.gif)

### Piece 1: the tools

Create `environment.cpp`:

```cpp
#include "starteam_layout.hpp"

#include "ppokit/environment/sdk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>

using Layout = starteam::TaskLayout;
using ppokit::runtime::StepEnd;
```

These are the tools of part 1, curriculum included.

### Piece 2: the robots, and the class

```cpp

constexpr std::size_t WorldSize = 10;

struct Robot
{
    double x = 0.0;
    double y = 0.0;
};

class Starteam final
{
public:
    static constexpr std::size_t Agents = 2;
    static constexpr std::size_t MetricCount = 2;

    Starteam(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }
```

Part 1 kept `robotX_` and `robotY_`. Now there are two robots, so we make a small type: a `Robot` holds one `x` and one
`y`.

**`Agents = 2` is the line that makes a team.** PPOStudio sees it, and gives your functions room for two robots.
`WorldSize` is the number of values of `world` for one robot: 2 + 8.

### Piece 3: start a game

```cpp

    void Reset(float* observations, std::uint8_t* available, float* world)
    {
        for (Robot& robot : robots_)
        {
            robot.x = Between(-0.9, -0.3);
            robot.y = Between(-0.9, 0.9);
        }
        starX_ = Between(0.3, 0.9);
        starY_ = Between(-0.9, 0.9);
        buttonX_ = Between(-0.8, -0.6);
        buttonY_ = Between(-0.8, 0.8);
        doorWidth_ = Between(narrowest_, widest_);
        doorY_ = Between(-1.0 + doorWidth_ / 2.0, 1.0 - doorWidth_ / 2.0);
        steps_ = 0;
        caught_ = false;
        doorOpen_ = SomeoneOnButton();
        Show(observations, available, world);
    }
```

Both robots start on the left, anywhere. The button is on the left too, the star on the right. `available` is new: it
says which robots are playing. You fill it in piece 7.

### Piece 4: play one step

```cpp

    StepEnd Step(float const* actions, float* observations, std::uint8_t* available, float* world,
        double* rewards, double* channels)
    {
        bool crashed = false;
        for (std::size_t i = 0; i < Agents; ++i)
        {
            if (Move(robots_[i], static_cast<int>(actions[i]))) crashed = true;
            if (Distance(robots_[i], starX_, starY_) < CatchDistance) caught_ = true;
        }
        doorOpen_ = SomeoneOnButton();
        ++steps_;

        for (std::size_t i = 0; i < Agents; ++i)
        {
            double* const mine = channels + i * Layout::Reward::Count;
            mine[0] = weights_[0] * (caught_ ? 1.0 : 0.0);
            mine[1] = weights_[1] * (crashed ? -1.0 : 0.0);
            mine[2] = weights_[2] * -0.005;
            rewards[i] = mine[0] + mine[1] + mine[2];
        }

        Show(observations, available, world);
        if (caught_ || crashed) return StepEnd::Terminated;
        return steps_ == StepLimit ? StepEnd::Truncated : StepEnd::Running;
    }
```

1. **Each robot moves.** `actions` holds one choice for each robot. `Move` answers `true` for a crash; you write it in
   piece 6.
2. **Then we look at the button.** During this step, the robots moved with the door as it was before. Now the button
   opens or closes it, for the next step. So the robot on the button must stay there until its mate is through.
3. **Each robot gets its rewards.** `channels` is new: it keeps the three rewards apart (star, crash, time), so that
   Studio can draw one curve for each. It holds 3 numbers for the first robot, then 3 for the second. `mine` points at
   the 3 numbers of robot `i`, and `rewards[i]` is their sum.

Look at `mine[0]`. It asks `caught_`: did *somebody* take the star? It does not ask *who*. **This is the shared
reward**, and it is what makes them a team. In step 9 you will change this line, and see what the team loses.

### Piece 5: judge the game, and change the lesson

```cpp

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = caught_ ? 1.0 : 0.0;
        metrics[1] = static_cast<double>(steps_);
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

    void ApplyCurriculumStage(std::string const& name, std::string const& payload)
    {
        nlohmann::json const stage = nlohmann::json::parse(payload);
        nlohmann::json const width = stage.value("door_width", nlohmann::json());
        nlohmann::json const size = stage.value("button_size", nlohmann::json());
        bool const pair = width.is_array() && width.size() == 2 && width[0].is_number() && width[1].is_number();
        double const low = pair ? width[0].get<double>() : 0.0;
        double const high = pair ? width[1].get<double>() : 0.0;
        double const button = size.is_number() ? size.get<double>() : 0.0;
        if (low < 0.2 || high < low || high > 2.0 || button < 0.1 || button > 3.0)
        {
            throw std::invalid_argument("stage " + name + ": door_width must be two numbers between 0.2 and 2.0, "
                "the smaller one first, and button_size one number between 0.1 and 3.0");
        }
        narrowest_ = low;
        widest_ = high;
        buttonSize_ = button;
    }
```

You know these four functions from part 1. The lesson now has two settings: the two limits of the door, and the size
of the button.

### Piece 6: the button and the moves

```cpp

private:
    static constexpr double Stride = 0.05;
    static constexpr double CatchDistance = 0.1;
    static constexpr int StepLimit = 100;

    double Between(double low, double high) { return std::uniform_real_distribution<double>(low, high)(random_); }

    static double Distance(Robot const& robot, double x, double y) { return std::hypot(x - robot.x, y - robot.y); }

    bool SomeoneOnButton() const
    {
        return Distance(robots_[0], buttonX_, buttonY_) < buttonSize_
            || Distance(robots_[1], buttonX_, buttonY_) < buttonSize_;
    }

    bool Move(Robot& robot, int direction) const
    {
        double const previousX = robot.x;
        if (direction == 0) robot.x -= Stride;
        if (direction == 1) robot.x += Stride;
        if (direction == 2) robot.y -= Stride;
        if (direction == 3) robot.y += Stride;
        bool const outside = std::abs(robot.x) > 1.0 || std::abs(robot.y) > 1.0;
        bool const crossed = (previousX < 0.0) != (robot.x < 0.0);
        bool const throughDoor = doorOpen_ && std::abs(robot.y - doorY_) <= doorWidth_ / 2.0;
        return outside || (crossed && !throughDoor);
    }
```

`SomeoneOnButton` does not care which robot it is. In `Move`, a choice of 4 matches no line, so the robot stays where
it is. A robot goes through the wall only if the door is open **and** it is in front of it.

### Piece 7: what each robot sees

```cpp

    void Show(float* observations, std::uint8_t* available, float* world) const
    {
        for (std::size_t i = 0; i < Agents; ++i)
        {
            Robot const& me = robots_[i];
            Robot const& mate = robots_[1 - i];
            available[i] = 1;
            float* const seen = observations + i * Layout::Observation::Size;
            seen[0] = static_cast<float>(me.x);
            seen[1] = static_cast<float>(me.y);
            seen[2] = static_cast<float>(mate.x - me.x);
            seen[3] = static_cast<float>(mate.y - me.y);
            seen[4] = static_cast<float>(starX_ - me.x);
            seen[5] = static_cast<float>(starY_ - me.y);
            seen[6] = static_cast<float>(doorY_ - me.y);
            seen[7] = doorOpen_ ? 1.0F : 0.0F;
            seen[8] = static_cast<float>(buttonX_ - me.x);
            seen[9] = static_cast<float>(buttonY_ - me.y);
            if (world == nullptr) continue;
            float* const drawn = world + i * WorldSize;
            drawn[0] = static_cast<float>(me.x);
            drawn[1] = static_cast<float>(me.y);
            drawn[2] = static_cast<float>(starX_);
            drawn[3] = static_cast<float>(starY_);
            drawn[4] = static_cast<float>(doorY_);
            drawn[5] = static_cast<float>(doorWidth_);
            drawn[6] = doorOpen_ ? 1.0F : 0.0F;
            drawn[7] = static_cast<float>(buttonX_);
            drawn[8] = static_cast<float>(buttonY_);
            drawn[9] = static_cast<float>(buttonSize_);
        }
    }
```

This is the heart of the team. The loop writes the same ten things twice, **each time from the eyes of one robot**:
`me` is robot `i`, `mate` is the other one (`1 - i` is 1 for 0, and 0 for 1).

`available[i] = 1` means "this robot plays". In a game where a robot can be lost, you would write 0 for it.

### Piece 8: what the game remembers

```cpp

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    std::array<Robot, Agents> robots_;
    double narrowest_ = 0.4;
    double widest_ = 0.4;
    double buttonSize_ = 0.15;
    double starX_ = 0.0;
    double starY_ = 0.0;
    double buttonX_ = 0.0;
    double buttonY_ = 0.0;
    double doorY_ = 0.0;
    double doorWidth_ = 0.0;
    bool doorOpen_ = false;
    int steps_ = 0;
    bool caught_ = false;
};

PPOKIT_ENVIRONMENT(Starteam, "starteam", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count,
    WorldSize)
```

Without a lesson, the game is the real one: a door of 0.4, and a button of 0.15. The nearest the button can be to the
door is 0.6. **Nobody can hold the button and reach the door at the same time**: this game cannot be won alone.

## 4. Draw the picture: visualiser.cpp

This time, the picture comes before the training: you will watch the team learn. Create `visualiser.cpp`. It is the
one of part 1, with a button and a second robot:

```cpp
#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

using ppokit::view::Canvas;
using ppokit::view::Frame;

constexpr std::uint32_t RobotCount = 2;

class StarteamWatch final : public ppokit::sdk::Component
{
public:
    static ppokit::sdk::Manifest Describe()
    {
        ppokit::sdk::Manifest manifest("starteam_watch", 1);
        manifest.Input("robot", {2}).Input("scene", {8});
        manifest.Observer();
        manifest.Integer("port", 47000, 1024, 65535).Number("rate", 30.0, 1.0, 240.0);
        return manifest;
    }

    StarteamWatch(ppokit::sdk::Config const& config, ppokit::sdk::Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{"robot", 2}, {"scene", 8}}, RobotCount)
    {
    }

    void Forward(ppokit::sdk::Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

class StarteamView final
{
public:
    static char const* Name() { return "starteam"; }

    explicit StarteamView(std::string const& /*config*/) {}

    void Receive(Frame const& frame) { frame_ = frame; }
    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(0x14171CFFU);
        Frame::Port const* const scene = frame_.Find("scene");
        Frame::Port const* const robots = frame_.Find("robot");
        if (scene == nullptr || robots == nullptr || scene->values.size() < 8 || robots->values.size() < 4) return;

        float const scale = std::min(canvas.Width(), canvas.Height()) * 0.45F;
        float const middleX = canvas.Width() / 2.0F;
        float const middleY = canvas.Height() / 2.0F;
        auto const pixelX = [&](float x) { return middleX + x * scale; };
        auto const pixelY = [&](float y) { return middleY - y * scale; };

        bool const open = scene->values[4] > 0.5F;
        PpokitColor const buttonColor = open ? 0x57C78560U : 0xE5534B60U;
        float const left = pixelX(-1.0F);
        float const top = pixelY(1.0F);
        float const side = 2.0F * scale;
        if (scene->values[7] > 1.5F) canvas.Rectangle(left, top, side, side, true, buttonColor);
        else canvas.Circle(pixelX(scene->values[5]), pixelY(scene->values[6]), scene->values[7] * scale, true, buttonColor);
        canvas.Rectangle(0.0F, 0.0F, left, canvas.Height(), true, 0x14171CFFU);
        canvas.Rectangle(0.0F, 0.0F, canvas.Width(), top, true, 0x14171CFFU);
        canvas.Rectangle(0.0F, top + side, canvas.Width(), top, true, 0x14171CFFU);

        float const doorTop = scene->values[2] + scene->values[3] / 2.0F;
        float const doorBottom = scene->values[2] - scene->values[3] / 2.0F;
        canvas.Rectangle(left, top, side, side, false, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), top, pixelX(0.0F), pixelY(doorTop), 6.0F, 0x8A93A3FFU);
        canvas.Line(pixelX(0.0F), pixelY(doorBottom), pixelX(0.0F), top + side, 6.0F, 0x8A93A3FFU);
        if (!open) canvas.Line(pixelX(0.0F), pixelY(doorTop), pixelX(0.0F), pixelY(doorBottom), 6.0F, 0xE5534BFFU);

        float const starX = pixelX(scene->values[0]);
        float const starY = pixelY(scene->values[1]);
        float const tip = 0.08F * scale;
        canvas.Triangle(starX, starY - tip, starX - tip, starY + tip / 2.0F, starX + tip, starY + tip / 2.0F, 0xF2C14EFFU);
        canvas.Triangle(starX, starY + tip, starX - tip, starY - tip / 2.0F, starX + tip, starY - tip / 2.0F, 0xF2C14EFFU);

        canvas.Circle(pixelX(robots->values[0]), pixelY(robots->values[1]), 0.05F * scale, true, 0x4EA1F2FFU);
        canvas.Circle(pixelX(robots->values[2]), pixelY(robots->values[3]), 0.05F * scale, true, 0xC77DFFFFU);
    }

private:
    Frame frame_;
};

PPOKIT_COMPONENTS(StarteamWatch)
PPOKIT_VIEWS(StarteamView)
```

Four things are new:

- There are two inputs, `robot` and `scene`, and `RobotCount` tells the sender that each picture holds two robots.
  The values of `robot` arrive one after the other: x and y of the blue robot, then x and y of the purple one.
- The door is a red line while it is closed. When it opens, the line is not drawn.
- The star is a real star: two triangles, one up and one down.
- The button is red while it is free, and green while a robot stands on it. The `60` at the end of its color makes it
  see-through. In the first lessons it is larger than the room: then the whole room is painted. The three rectangles
  below it, in the color of the background, hide what sticks out of the room.

## 5. Build it, and open it

`CMakeLists.txt` is the one of part 1, with another name:

```cmake
cmake_minimum_required(VERSION 3.21)
project(Starteam LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio CONFIG REQUIRED)

# The game.
add_library(starteam_environment SHARED environment.cpp)
target_link_libraries(starteam_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(starteam_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET starteam_environment TASK task.json HEADER starteam_layout.hpp)

# The picture.
add_library(starteam_visualiser MODULE visualiser.cpp)
target_link_libraries(starteam_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
set_target_properties(starteam_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")

# Copy the libraries beside project.json, where PPOStudio looks for them.
add_custom_target(starteam_libraries ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "$<TARGET_FILE:starteam_environment>" "$<TARGET_FILE:starteam_visualiser>"
        "$<TARGET_FILE:ppokit_graph_network>" "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS starteam_environment starteam_visualiser
    VERBATIM)
```

So is `project.json`:

```json
{
  "schema": "ppokit.project/1",
  "name": "starteam",
  "controlProtocol": "udp/1",
  "program": {
    "executable": "ppokit-run",
    "train": ["train", "--project", "{project}", "--updates", "1500", "--history-every", "10"],
    "evaluate": ["eval", "--project", "{project}"],
    "inference": ["play", "--project", "{project}"]
  },
  "libraries": { "environment": "starteam_environment", "network": "ppokit_graph_network" },
  "externalCurriculum": "curriculum.json",
  "externalCurriculumProgress": "checkpoints/curriculum-status.json"
}
```

Build:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
```

Your folder has three new files: `starteam_environment`, `starteam_visualiser` and `ppokit_graph_network`, with `.so`
or `.dll` at the end. Then start Studio:

```sh
ppokit-studio .
```

Some pages have an amber dot: their files are not written yet. The dots go away in steps 6 and 7. Studio keeps this
terminal busy. For the next commands, open a second one, type the line that sets `PATH`, then `cd "$HOME/starteam"`.

## 6. Build the brains

You draw **one** actor, not two: both robots use it. And the critic looks at the whole team.

### Draw the actor

In Studio, click **Network**. If a gesture is not clear, [part 1](from-scratch.md#draw-the-actor) details each of them.
As there, a block that is not finished shows an amber message, which moves its dots: wait for the message to change
before you aim at the next dot.

![In Studio, the actor is built from an empty page: three inputs, a concat, an MLP and a categorical head](../images/from-scratch-team/team-network-actor.gif)

1. Click **+ Add block**. Drag three **Input** blocks: name them `me`, `mate` and `room`, with the groups
   `observation.me`, `observation.mate` and `observation.room`.
2. Drag **Concat**, name it `features`. Wire `me` to `in1`, `mate` to `in2`, `room` to `in3`: 2 + 2 + 6 = 10 numbers.
   **Keep this name**: the critic will use this block.
3. Drag **MLP**, name it `trunk`, set **Width** to 32. Wire `features` to it.
4. Drag **Categorical head**, name it `move`. Wire `trunk` to it. It reads in `task.json` that there are 5 choices.

It is the actor of part 1, with other inputs. Nothing in it says "two robots": PPOStudio runs it once for each.

### Draw the critic

Click **Critic**, at the top.

![The critic is built the same way, from two inputs: what this robot sees, and the average of the team](../images/from-scratch-team/team-network-critic.gif)

1. Drag two **Input** blocks: `own`, with the group `critic.own`, and `mean`, with the group `critic.team_mean`.
2. Drag **Concat**, name it `together`. Wire `own` to `in1` and `mean` to `in2`.
3. Drag **MLP**, name it `trunk`, **Width** 32. Wire `together` to it.
4. Drag **Value**, name it `value`. Wire `trunk` to it.

Click **Save**. Studio saves a draft, and the line at the bottom says that `team_critic` is missing. This is normal: it
cannot be drawn. You write it by hand, now.

### Tell the critic what to see of the team

Open `network.json` in your editor. The drawing is there, as text. Add a comma after the `}` that closes `critic`,
then these lines before the very last `}`:

```json
  "team_critic": {
    "features": "features",
    "own": "critic.own",
    "mean": "critic.team_mean",
    "max": "critic.team_max",
    "living_fraction": "critic.living",
    "team_fraction": "critic.team"
  },
  "components": ["starteam_visualiser"],
  "observers": {
    "nodes": {
      "robot": { "type": "input", "from": "world.robot" },
      "scene": { "type": "input", "from": "world.scene" },
      "watch": { "type": "component:starteam_watch@1", "config": { "port": 47000, "rate": 30 } }
    },
    "edges": [ ["robot", "watch.robot"], ["scene", "watch.scene"] ]
  }
```

The end of the file plugs in the picture, as in part 1. The new part is `team_critic`:

| Line | What it says |
|---|---|
| `features` | which block of the actor describes one robot: `features`, your Concat of 10 numbers |
| `own` | the 10 numbers of the robot being judged |
| `mean` | the average of these 10 numbers over the team |
| `max` | the largest of each |
| `living_fraction` | how much of the team still plays: 1 for both robots, 0.5 for one. Always 1 here |
| `team_fraction` | how much of the largest possible team is in this game. Always 1 here: we always play with 2 |

Each line fills one group of `critic` in `task.json`, and all five must be there. We only wired `own` and `mean`: with
two robots, "me" and "the average of us two" already say everything. The others are for larger teams, or for teams
that lose members.

**Why an average, and not simply the two lists side by side?** So that the critic does not change when the team grows.
With 2 robots or 9, the average is still 10 numbers.

Save the file: Studio reads it a second later, and says **Ready to train**.

**You prefer to type, or your drawing does not work?** This is the whole file, with shorter lines:

```json
{
  "schema": "ppokit.graph/2",
  "actor": {
    "nodes": {
      "me":       { "type": "input", "from": "observation.me" },
      "mate":     { "type": "input", "from": "observation.mate" },
      "room":     { "type": "input", "from": "observation.room" },
      "features": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
      "move":     { "type": "categorical_head" }
    },
    "edges": [
      ["me", "features.in1"], ["mate", "features.in2"], ["room", "features.in3"],
      ["features", "trunk"], ["trunk", "move"]
    ]
  },
  "critic": {
    "nodes": {
      "own":      { "type": "input", "from": "critic.own" },
      "mean":     { "type": "input", "from": "critic.team_mean" },
      "together": { "type": "concat" },
      "trunk":    { "type": "mlp", "layers": 2, "width": 32, "activation": "tanh" },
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
  },
  "components": ["starteam_visualiser"],
  "observers": {
    "nodes": {
      "robot": { "type": "input", "from": "world.robot" },
      "scene": { "type": "input", "from": "world.scene" },
      "watch": { "type": "component:starteam_watch@1", "config": { "port": 47000, "rate": 30 } }
    },
    "edges": [ ["robot", "watch.robot"], ["scene", "watch.scene"] ]
  }
}
```

## 7. Set the training, and the lessons

### training.json

```json
{
  "schema": "ppokit.train/1",
  "ppo": {
    "rollout_steps": 4096,
    "minibatch": 128,
    "epochs": 4,
    "actor_learning_rate": 0.001,
    "critic_learning_rate": 0.001,
    "gamma": 0.99,
    "entropy_coefficient": 0.01,
    "target_kl": 0.02,
    "seed": 1
  }
}
```

The settings are those that won in step 12 of part 1, with two changes. **Twice as many steps for each update**, 4096:
two robots learn at the same time, and when one changes its way of playing, the game changes for the other. It takes
more games to know whether a move was good. And **packs twice as large**, 128, because there is more data to cut.

At each step, both robots play, so the actor gets two examples to learn from. One update has 2 × 4096 = 8192 examples.
In packs of 128, that is 64 packs, studied 4 times: up to 256 small corrections (`target_kl` may stop the actor before,
as in part 1).

### eval/

The two exams are those of part 1. Create `eval/starteam_validation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "starteam_validation",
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

And `eval/starteam_confirmation.json`:

```json
{
  "schema": "ppokit.eval/1",
  "suite": "starteam_confirmation",
  "seeds": { "first": 7001, "count": 32 },
  "episodes": 8,
  "policy": "deterministic",
  "gates": { "caught.rate": ">= 0.9" }
}
```

### curriculum.json

You know the trap from part 1: if the game is too hard at first, the agents learn to do nothing. Here it is worse. An
agent learns only from what happens to it, and at first it moves at random. To win once by chance, one robot must stay
on a small button **while** the other one finds the door, then the star. That almost never happens, so the robots
never learn that the star pays. So we start with a button larger than the room: the door is always open, and chance is
enough. Then we make the button smaller:

![The five lessons: the door gets narrow, then the button gets small](../images/from-scratch-team/team-stages.png)

```json
{
  "schema": "ppokit.curriculum/1",
  "id": "starteam-button",
  "stages": [
    {
      "name": "open",
      "payload": { "door_width": [1.2, 2.0], "button_size": 3.0 },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "narrow",
      "payload": { "door_width": [0.4, 1.2], "button_size": 3.0 },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "large-button",
      "payload": { "door_width": [0.4, 0.8], "button_size": 0.8 },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "medium-button",
      "payload": { "door_width": [0.4, 0.4], "button_size": 0.4 },
      "promotion": { "source": "episode", "metric": "caught", "window": 100, "threshold": 0.8 }
    },
    {
      "name": "small-button",
      "payload": { "door_width": [0.4, 0.4], "button_size": 0.15 },
      "promotion": { "source": "evaluation", "suite": "starteam_validation", "metric": "caught.rate", "threshold": 0.95 }
    }
  ]
}
```

| Lesson | What is new | Can one robot win alone? |
|---|---|---|
| `open` | any robot opens the door from anywhere, and the door is wide | yes |
| `narrow` | aim at the door | yes |
| `large-button` | the door closes when both robots are far from the button | sometimes |
| `medium-button` | one must hold, the other must go | **no** |
| `small-button` | the real game | **no** |

**One new difficulty at a time**: first aim at the door, then hold the button. (The door still gets a little narrower in
lessons 3 and 4.) The robots already know the way to the star when they have to learn to help each other.

## 8. Train the team

In Studio, open **Environment → Curriculum**: your five lessons are there, and no page has an amber dot any more. Click
**Train**. The player opens beside it.

![In Studio the lessons pass one after the other, and in the player the two robots learn to share the work](../images/from-scratch-team/team-training.gif)

The same in the second terminal:

```sh
ppokit-run train --project . --updates 1500 --fresh --history-every 10
ppokit-run eval --project .
```

It stops by itself when the last lesson is passed. Ours took about one minute, on 4 cores.

```
evaluation 'starteam_confirmation' at update 270: 256 episodes, passed  [caught.rate 0.960938 ok]
evaluation 'starteam_validation' at update 270: 64 episodes, passed  [caught.rate 0.984375 ok]
```

The team takes the star in 96 % of the 256 games it never met. The curve looks like a saw: **each tooth is a new
lesson**. The return falls because the game got harder, then climbs again. This training passed its lessons at updates
31, 71, 91 and 121, and the last one at update 270.

As in part 1, **your numbers may differ**, even a lot. What must be the same is the end: the five lessons are passed. If
the confirmation is a little under 0.9, see [the end of step 11 of part 1](from-scratch.md#plug-it-in-1).

Now click **Play**:

![The player: one robot holds the button, the other one goes through the door to the star, and the roles change from game to game](../images/from-scratch-team/team-play.gif)

Watch a few games. **The roles change from one game to the next.** In the 246 games that this team won, the blue robot
held the button 112 times and the purple one 134 times. There is a rule behind it: in 94 % of these games, the robot
that starts **farther left** takes the button, and the other one goes. Nobody wrote this rule. One brain found it,
because the two robots look at the same room from two places. It is not the only good rule: with another seed, ours
followed it in 73 % of the games only.

## 9. Break it, to understand it

It works, but what made it work? Take one idea away, train again, and look. This is how you learn what each part is
for, in this game and in yours.

First click **Stop** and close the player: it would go on showing the good team. If Windows says that a `.dll` is in use
when you build, close Studio too, and open it again after. After each test, **put everything back** as it was.

### Each one for itself

In `environment.cpp`, piece 4, give the star only to the robot that takes it. Replace the line `mine[0] = ...` with:

```cpp
            bool const tookIt = Distance(robots_[i], starX_, starY_) < CatchDistance;
            mine[0] = weights_[0] * (tookIt ? 1.0 : 0.0);
```

Build, then train from scratch, for 800 updates at most:

```sh
cmake --build build --config Release
ppokit-run train --project . --updates 800 --fresh --history-every 10
ppokit-run eval --project . --suite starteam_confirmation
```

![Left, the star pays only the robot that takes it: in these lost games nobody holds the button, or not long enough. Right, the star pays the whole team: one robot holds the button, and the other takes the star](../images/from-scratch-team/team-selfish.gif)

We chose lost games on the left, to show how it fails.

Ours did not pass its last lesson in 800 updates, where the team needed 270. It took the star in 48 % of the games of
the confirmation, against 96 %. In half of the games it lost, the door never opened.

It is not always that bad: luck plays a bigger part than before. With three other seeds we got 98 %, 58 % and 91 %, and
only one of the four trainings passed its last lesson.

The robot on the button never earns the star. All it gains is that the game ends sooner, and `Time` stops costing it: a
very weak reason to stay there. Some trainings hold the button all the same, most do not. **What you reward is what you
get**: if you want a team, reward the team.

### No lessons

Put the line `mine[0]` back as it was in piece 4, and build. Then train on the real game at once:

```sh
cmake --build build --config Release
ppokit-run train --project . --updates 500 --fresh --history-every 10 --no-curriculum
```

Nothing: not one star in 500 updates. The return stays near -0.5, the price of 100 steps. This is the trap of step 7:
without a first star, there is nothing to learn from.

### A critic that sees one robot

Now the coach looks only at the robot it judges. In Studio, **Network → Critic**, click the block `mean`, then
**Remove**, and **Save**. Then **Launch settings… → Start → From scratch → Done**, and **Train**.

A surprise: here, it changes little. Ours passed its last lesson at update 370 instead of 270, and with other seeds
the two are close. The reason is in piece 7: each robot already sees its mate, so the critic of one robot already knows
nearly everything. The critic of the team matters when **a robot does not see all that its mates see**: a mate behind a
wall, or far away. It costs nothing when the game is played, so keep it.

To put the block back, click the arrow **Undo** and **Save**. Your files are those of the good team again, but the agent
is the one of the last test. Train once more **From scratch**, one minute, to get your team back.

### The table

| 4 trainings with 4 seeds | Last lesson passed at update | Stars caught in the 256 games of the confirmation |
|---|---|---|
| **the team, as in this guide** (1500 updates at most) | 270, 330, 350, 250 | 96 %, 92 %, 92 %, 93 % |
| a critic that sees one robot (1500 at most) | 370, 280, 390, 310 | 93 %, 91 %, 96 %, 91 % |
| each one for itself (800 at most) | never, never, never, 400 | 48 %, 98 %, 58 %, 91 % |
| no lessons (500 updates) | no lesson to pass | 0 %, 0 %, 0 %, 0 % |

One training never passed its last lesson, and still has 98 %. These are two exams: the lesson asks for 95 % of 64 games
while the team is training, the confirmation counts 256 other games at the end.

## 10. You are done: what you can do now

You wrote a game for two, gave one brain to two robots, gave them a coach that sees both, and rewarded the team. They
found by themselves who does what. Then you removed each idea, and saw what it was for.

| You want to | Do this |
|---|---|
| **a harder game** | make the button smaller, or give each game two buttons that must be held together |
| **three robots or more** | `Agents`, `agents` in `task.json`, `SomeoneOnButton`, which looks at two robots, `RobotCount` and the circles in `visualiser.cpp`, and `mate`: a list of mates is a *set*. [MAPPO step by step](mappo-step-by-step.md) shows a team of 2 or 3 with sets and attention |
| see what each robot saw when it decided | the Decision X-ray, in [MAPPO step by step](mappo-step-by-step.md#6-what-to-watch): the key Tab goes from one robot to the other |
| put the team in your own program | [Ship your agent](../guides/ship-your-agent.md): each robot runs the same exported actor |
| know every block, or every field of every file | [Network blocks](../reference/blocks.md#the-team-critic-mappo), [Project files](../reference/project-files.md) |

## Something goes wrong

Part 1 has [a longer list](from-scratch.md#something-goes-wrong): installation, compiler, Studio. These belong to the
team:

| You see | Do this |
|---|---|
| `team_critic: missing`, or in a terminal `a "team_critic" section in network.json are required` | the lines after the critic in `network.json`: [step 6](#tell-the-critic-what-to-see-of-the-team) |
| `team_critic.features: 'features' must be a vector block of the actor` | the Concat of the actor has another name: rename it `features` |
| `critic.own must be a vector of ... values` | an Input block of the actor is missing (`me`, `mate` or `room`), or the sizes of `critic` in `task.json` are not 10 |
| `output is not used by any node`, or `has no port 'in3'` | a wire is missing: look at the block it names |
| `trained for another network` | the agent was trained before you changed the network: train **From scratch** |
| the return stays near -0.5 and **Star caught** is 0 | the training runs without its lessons: check the last two lines of `project.json`, and `curriculum.json` |
| it stops at `medium-button`, and one robot never helps | look at `mine[0]` in piece 4: it must ask `caught_`. Then at `mate` in piece 7: a robot must see its mate |
| both robots go to the button, or both to the door | normal at the start of a lesson. If it lasts, check the signs in piece 7: it is always *the thing* minus `me` |
| `door_width must be two numbers` | correct the stage it names in `curriculum.json` |
| **Play** shows nothing | `components` and `observers` are missing at the end of `network.json` |
| another message | [Troubleshooting](../guides/troubleshooting.md) |

---

← [From scratch](from-scratch.md) · [All the documentation](../README.md) · [Flappy Bird, in Python](python-games.md) →

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
