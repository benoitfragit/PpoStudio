# PPOStudio documentation

Three kinds of pages. **Tutorials** teach: follow them from top to bottom. **Guides** solve one problem. The **reference** is
where you look up a detail.

## Where do I start?

First, [install PPOStudio](install.md). Then:

![Four starting points: never trained an agent, want to understand everything, a game in Python, a C++ program](images/overview/where-to-start.png)

| You are here | Follow this |
|---|---|
| I never trained an agent | [Your first agent, in pictures](tutorials/first-agent.md) |
| I prefer a terminal | [Quickstart](tutorials/quickstart.md) |
| I want to understand every line | [From scratch](tutorials/from-scratch.md), then [part 2, a team](tutorials/from-scratch-team.md) |
| My game is in Python | [Flappy Bird](tutorials/python-games.md) |
| My game is in C++, or not written yet | [Write your own game](tutorials/write-your-own-game.md) |
| My program must keep its own loop | [Bring your own loop](tutorials/your-own-loop.md), then [the robot that walks](tutorials/walking-robot.md) |

## Tutorials

| Tutorial | You make | You write | Time, about |
|---|---|---|---|
| [Quickstart](tutorials/quickstart.md) | Pong, from a terminal | nothing | 5 minutes |
| [Your first agent, in pictures](tutorials/first-agent.md) | Pong in the Studio, then in a C program | a few lines of C++ and C | 15 minutes |
| [From scratch](tutorials/from-scratch.md) | a robot that goes through a door, with a curriculum | everything, in C++ | 1 hour |
| [From scratch, part 2: a team](tutorials/from-scratch-team.md) | two robots that help each other (MAPPO) | everything, in C++ | 1 hour |
| [Flappy Bird, in Python](tutorials/python-games.md) | one bird, then two that fly together | a little Python | 30 minutes |
| [Write your own game](tutorials/write-your-own-game.md) | a ship that lands, then your game | C++, from an example | 30 minutes |
| [Bring your own loop](tutorials/your-own-loop.md) | an agent inside a program that stays in charge | three lines of C++ | 15 minutes |
| [Teach a robot to walk, then to run](tutorials/walking-robot.md) | a MuJoCo robot that limps, walks, runs | nothing, you read the code | 30 minutes |

Two pages explain the algorithms on a project that you ran:

- [PPO step by step on Pong](tutorials/ppo-step-by-step.md): what one update does, and how to read a training.
- [MAPPO step by step on a team](tutorials/mappo-step-by-step.md): one actor for all, and a critic that sees the team.

## Guides

| You want to | Read |
|---|---|
| find out why the agent does not learn | [My agent does not learn](guides/why-not-learning.md) |
| make a training steadier, or find better settings | [Training stability](guides/training-stability.md) |
| train faster | [Performance](guides/performance.md) |
| put the agent in your game, or on an embedded board | [Ship your agent](guides/ship-your-agent.md) |
| fix an error message | [Troubleshooting](guides/troubleshooting.md) |

## Reference

| You look for | Read |
|---|---|
| a page or a button of the Studio | [The Studio](reference/studio.md) |
| a command or an option | [Command line](reference/cli.md) |
| a file of a project, or one of its keys | [Project files](reference/project-files.md) |
| a block of the network | [Network blocks](reference/blocks.md) |
| a ready-made project to start from | [Templates](reference/templates.md) |
| how to use PPOStudio from CMake | [CMake package](reference/cmake-package.md) |
| what a new version may change | [Compatibility promise](reference/compatibility.md) |
| a class or a function in C++ | [C++ interface](reference/cpp-api.md) |
| where things are in the repository | [Repository layout](reference/repository.md) |

What changed in each version: [releases](releases). What works today and what is known not to: [current state](PROGRESS.md).

## Licence

Free for any noncommercial use. Any commercial use needs the agreement of the author first. Details: [README](../README.md#licence).

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
