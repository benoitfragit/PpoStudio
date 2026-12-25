# Bring your own loop

[Documentation](../README.md) › Tutorials

You already have a program: a game with its `main`, a simulator, a robot. It runs its own loop and you do not want to turn it
into a library. This page puts an agent inside it. **Your program stays in charge**, and PPOStudio learns from it.

A larger example is a robot in a physics engine: [Teach a robot to walk, then to run](walking-robot.md).

You need to read simple C++. You do not need to know machine learning.

| Your program | Use |
|---|---|
| keeps its own loop, in C++ | this page |
| can be cut into "restart" and "one step" | [Write your own game](write-your-own-game.md): PPOStudio runs the loop, which also gives curricula, evaluations and replays |
| is in Python | [Teach an AI to play Flappy Bird](python-games.md) |

## 1. See it work

[examples/catch](../../examples/catch) is a small game: a ball falls, a paddle must be under it. Ten balls win, one miss loses.
Copy it, build it, run it. Here PPOStudio is installed in `$HOME/ppostudio` (see [Install](../install.md)):

```sh
cp -r $HOME/ppostudio/share/PPOStudio/examples/catch my_catch
cd my_catch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build --config Release
./catch .
```

After a few seconds it prints:

```text
100 games: 1000 balls caught out of 1000
```

The agent learned during the first games, then the same loop played 100 more games with what it knew.
`./catch . --play` plays again with the saved agent, without learning. Run `./catch .` again: it is already trained, so it
only plays. Delete the `checkpoints` folder to learn from nothing.

## 2. The three lines in your loop

This is the loop of the game, in [main.cpp](../../examples/catch/main.cpp). `Act`, `Learn` and `Learning` are the only calls
to PPOStudio:

```cpp
while (games < 100)
{
    float key = 0.F;
    agent.Act(game.Look().data(), &key); // instead of the keyboard
    game.Step(static_cast<int>(key));
    agent.Learn(game.Rewards().data(),
        game.Over() ? ppokit::host::StepEnd::Terminated : ppokit::host::StepEnd::Running, game.Look().data());
    if (!game.Over())
    {
        continue;
    }
    if (!agent.Learning())
    {
        ++games;
        caught += game.Caught();
    }
    game.Restart();
}
```

| Call | When | What it does |
|---|---|---|
| `Act(look, action)` | before the step | reads what the program shows, writes what to do |
| `Learn(rewards, end, look)` | after the step, **before** a restart | tells what the step gave. Every 512 steps here (`rollout_steps` in `training.json`, 2048 without it) it also trains the networks: this is one **update** |

`end` is `Running` while the game goes on, `Terminated` when it is really over (won, lost, fallen), and `Truncated` when you cut it
yourself, for example after 1000 steps.

The arrays have the sizes and the order of `task.json`. C++ cannot check them: compare your sizes with
`agent.ObservationSize()`, `agent.ActionSize()` and `agent.RewardCount()` when you start.
To see the learning go, print `agent.Updates()` when `Learn` returns `true`.

The agent is created once, before the loop:

```cpp
ppokit::host::AgentOptions options;
options.project = "."; // the folder of the next section
options.control = ppokit::host::ControlArgument(argc, argv); // section 4
ppokit::host::Agent agent(options);
```

| Option | Without it | Meaning |
|---|---|---|
| `project` | `.` | the folder with the files of section 3 |
| `learn` | `true` | `false` plays with the saved agent, and writes nothing |
| `resume` | `true` | goes on from the last save. `false` puts the former run in `checkpoints/archive/` and starts again |
| `updates` | 0, no limit | the learning ends by itself after so many updates |
| `saveEvery` | 10 | updates between two saves; the end of the learning saves too |
| `control` | empty | the address the Studio gives |

If your program ends before the learning does, call `agent.Finish()` first: it saves. After a Ctrl+C you only lose what was
learned since the last save. Start the program again, and it goes on.

The whole `CMakeLists.txt`. It puts the program beside `project.json`, where the Studio looks for it, and on Windows
`ppokit_graph_network.dll`, which holds the agent, beside the program:

```cmake
cmake_minimum_required(VERSION 3.21)
project(MyProgram LANGUAGES CXX)
find_package(PPOStudio CONFIG REQUIRED)

add_executable(my_program main.cpp)
target_link_libraries(my_program PRIVATE PPOKit::Host)
set_target_properties(my_program PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}>")
if (WIN32)
    add_custom_command(TARGET my_program POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different $<TARGET_RUNTIME_DLLS:my_program> $<TARGET_FILE_DIR:my_program> COMMAND_EXPAND_LISTS)
endif()
```

To give your program to someone, give that library with it: `ppokit_graph_network.dll` beside the program on Windows. On Linux
the program looks for `ppokit_graph_network.so` in the `bin` folder of PPOStudio: to move it, copy the library beside the program and
link with `set_target_properties(my_program PROPERTIES BUILD_RPATH "$ORIGIN")`.

## 3. The files beside your program

They are the files of any PPOStudio project. There is no `environment` library: your program is the environment.

| File | What it says |
|---|---|
| [task.json](../../examples/catch/task.json) | the numbers the agent sees, what it can do, the rewards and their weights. The order is the one of your arrays |
| [network.json](../../examples/catch/network.json) | the two networks. Open it in the Studio to draw another one |
| [training.json](../../examples/catch/training.json) | the settings of the learning; optional |
| [project.json](../../examples/catch/project.json) | the name of your program, for the Studio |

What the agent does is a choice between keys here: `"head": "categorical"` in `task.json`, with a `categorical_head` block in
`network.json`. For a push between -1 and 1, write this action, with a `gaussian_head` block:

```json
"push": {"head": "gaussian", "names": ["force"], "bounds": [-1, 1], "map": "clip"}
```

[Project files](../reference/project-files.md) explains every key, and [Network blocks](../reference/blocks.md) every block. Three rules make learning easier:

- Give numbers between about -1 and 1. A distance of 800 pixels becomes 0.8.
- Give the raw reward to `Learn` ("1 ball caught"). The weight is in `task.json`, and the Studio can change it live.
- What the agent needs to decide must be in what it sees.

## 4. Watch and steer it from the Studio

Open the folder in `ppokit-studio`. While your program learns, the **Progress** tab draws its curves live, wherever you started it.

To pause it, stop it or change a reward while it runs, connect it:

1. On the Progress tab, choose **Connect a terminal run** (in the **...** menu once there are curves).
2. Click **Copy --control argument**.
3. Start your program with that argument: `./catch . --endless --control ...`. With `--endless` this game learns until you stop
   it: it sets `options.updates` to 0.

![The Progress tab of the Studio, connected to the game: its curve rises live, and it can be paused or stopped](../images/your-own-loop/own-loop-live.png)

`ControlArgument(argc, argv)` finds it. The Studio offers the connection because `project.json` says
`"controlProtocol": "udp/1"`.

**Your loop never waits for the Studio:**

| In the Studio | The learning | Your program |
|---|---|---|
| **Pause** | is held | goes on with the best actions known so far |
| **Resume** | goes on | goes on |
| **Stop attached run** | is saved, and is over | goes on with what was learned |
| Closing the Studio | goes on | goes on |

A new reward weight counts from the next step, also during a pause.

The **Train** button works too: it starts the `train` command of `project.json`. After Stop, the Studio waits for your program to
end by itself, then closes it. **Launch settings > Wait when stopping** says how long. Start your program yourself when it must
go on after its training.

## 5. What to know before you use it

- **An update takes time.** The `Learn` that ends the `rollout_steps` steps trains the networks
  before it returns: about 30 ms in this example, more with larger networks. A game shows a short freeze. To act in real time on a
  machine, train in a simulator, then play with `learn = false`.
- **One agent, one world.** A team, or several copies of the game at once, needs an [environment library](write-your-own-game.md).
- **No lessons of growing difficulty (curriculum), no exam (evaluation), no replay.** Your program decides what comes next and
  when the agent is good enough. The progress of a curriculum that `ppokit-run` trained before is kept, paused.
- Rewards marked `potential` are refused with a message: compute them in your program.
- A resumed run keeps the reward weights it was saved with, as with `ppokit-run`. To use new weights of `task.json`, change
  them live in the Studio, or start again with `resume = false`.
- Two programs cannot train the same folder at once: the second one stops with a message.

## 6. Something goes wrong

| Message or symptom | Cause | Fix |
|---|---|---|
| `Act needs the Learn of the previous action` | `Act` was called twice | call `Learn` after each step, also after the last one of a game |
| `reward "Catch" is not finite` | a division by zero in your program | correct the value; the step was not recorded |
| `no saved agent at ...` | `learn` is `false` and nothing was learned yet | learn once first |
| `the task has no categorical action` | `network.json` does not end with the block of the action | `gaussian_head` for `"head": "gaussian"`, `categorical_head` for a choice |
| the agent does not improve | often the order of the arrays, which no message can find | `ppokit-run rewards --project .` shows each reward: a rare one that is there at every step is in the wrong place. Then [My agent does not learn](../guides/why-not-learning.md); `ppokit-run report --project .` works on this folder |
| **Connect a terminal run** is not there | `project.json` has no `"controlProtocol": "udp/1"` | add it, then open the project again |

The reference of the class is in [agent.hpp](../../PPOKit/include/ppokit/host/agent.hpp).

---

← [Write your own game](write-your-own-game.md) · [All the documentation](../README.md) · [Teach a robot to walk](walking-robot.md) →

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
