// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file main.cpp
 * @brief A MuJoCo program with its own loop, where a robot learns to walk, then to run.
 * @details walker [PROJECT] [--gait limp|walk|run] [--updates N] [--fresh] [--watch] [--control ADDRESS]
 */
#include "robot.hpp"
#if defined(WALKER_WINDOW)
#include "window.hpp"
#endif

#include <ppokit/host/agent.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

struct Command
{
    std::string project = ".";
    std::string gait = "run";
    std::uint64_t updates = 200; // in all, those of a resumed training included; 0 for no limit
    bool fresh = false;
    bool watch = false;
};

Command Read(int argc, char** argv)
{
    Command command;
    for (int index = 1; index < argc; ++index)
    {
        std::string const word = argv[index];
        bool const hasValue = index + 1 < argc;
        if (word == "--gait" && hasValue) command.gait = argv[++index];
        else if (word == "--updates" && hasValue) command.updates = std::stoull(argv[++index]);
        else if (word == "--control" && hasValue) ++index; // read by ppokit::host::ControlArgument
        else if (word == "--fresh") command.fresh = true;
        else if (word == "--watch") command.watch = true;
        else if (index == 1 && word.rfind("--", 0) != 0) command.project = word;
        else throw std::runtime_error("unknown word: " + word);
    }
    return command;
}

/** What is asked of the robot: the three tries of the tutorial. */
Gait GaitNamed(std::string const& name)
{
    if (name == "limp") return {1.5, 0.0}; // only "go forward": no metronome, no mirror
    if (name == "walk") return {1.2, 0.8};
    if (name == "run") return {6.0, 1.6};
    throw std::runtime_error("--gait is limp, walk or run");
}

/** The program's own loop: one robot, one agent, until the learning is over. */
void Learn(ppokit::host::Agent& agent, Robot& robot)
{
    Robot::Motors motors{};
    double best = 0.0;
    while (agent.Learning())
    {
        agent.Act(robot.Look().data(), motors.data());
        Robot::Rewards const rewards = robot.Step(motors);
        Robot::State const state = robot.Now();
        ppokit::host::StepEnd const end = state == Robot::State::Fallen ? ppokit::host::StepEnd::Terminated
            : state == Robot::State::TimeIsUp                           ? ppokit::host::StepEnd::Truncated
                                                                        : ppokit::host::StepEnd::Running;
        bool const updated = agent.Learn(rewards.data(), end, robot.Look().data());
        best = std::max(best, robot.Distance());
        if (state != Robot::State::Up)
        {
            robot.Restart();
        }
        if (updated && agent.Updates() % 10 == 0)
        {
            std::printf("update %d: up to %.0f m\n", static_cast<int>(agent.Updates()), best);
            std::fflush(stdout);
            best = 0.0;
        }
    }
}

/** Ten tries of 25 seconds with the best actions known. */
void Measure(ppokit::host::Agent& agent, Robot& robot)
{
    double distance = 0.0;
    int upright = 0;
    int steps = 0;
    int rightAhead = 0;
    for (int attempt = 0; attempt < 10; ++attempt)
    {
        robot.Restart();
        while (robot.Now() == Robot::State::Up)
        {
            Robot::Motors motors{};
            agent.Act(robot.Look().data(), motors.data());
            robot.Step(motors);
            ++steps;
            rightAhead += robot.RightAhead();
        }
        distance += robot.Distance() / 10.0;
        upright += robot.Now() == Robot::State::TimeIsUp;
    }
    std::printf("10 tries of 25 seconds: %.0f m on average, still up at the end %d times\n", distance, upright);
    double const share = 100.0 * rightAhead / steps;
    std::printf("the same leg is in front %.0f %% of the time\n", std::max(share, 100.0 - share));
}

int main(int argc, char** argv)
try
{
    Command const command = Read(argc, argv);
    ppokit::host::AgentOptions options;
    options.project = command.project;
    options.control = ppokit::host::ControlArgument(argc, argv);
    options.updates = command.updates;
    options.resume = !command.fresh;
    options.learn = !command.watch;
    ppokit::host::Agent agent(options);
    std::string const body = command.project + "/walker.xml";
    Gait const gait = GaitNamed(command.gait);
    if (command.watch)
    {
#if defined(WALKER_WINDOW)
        Robot robot(body, gait, 1000);
        Window window(robot);
        Robot::Motors motors{};
        while (window.Draw())
        {
            agent.Act(robot.Look().data(), motors.data());
            robot.Step(motors);
            if (robot.Now() != Robot::State::Up)
            {
                robot.Restart();
            }
        }
        return 0;
#else
        throw std::runtime_error("this walker was built without its window: configure with -DWALKER_WINDOW=ON");
#endif
    }
    Robot robot(body, gait, 1);
    Learn(agent, robot);
    Robot unseen(body, gait, 1000);
    Measure(agent, unseen);
    return 0;
}
catch (std::exception const& error)
{
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
