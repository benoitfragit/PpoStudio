// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file main.cpp
 * @brief A game with its own main and its own loop, where an agent takes the place of the keyboard.
 */
#include "ppokit/host/agent.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <string>

/** A ball falls, a paddle must be under it: ten balls win the game, one miss loses it. */
class Game
{
public:
    explicit Game(unsigned seed) : dice_(seed) { Restart(); }

    void Restart()
    {
        paddle_ = 0.F;
        caught_ = 0;
        over_ = false;
        DropBall();
    }

    /** One picture of the game: key 0 goes left, key 1 goes right. */
    void Step(int key)
    {
        paddle_ += key == 1 ? 0.1F : -0.1F;
        height_ -= 0.05F;
        rewards_ = {0.0, 0.0};
        if (height_ > 0.F)
        {
            return;
        }
        if (std::fabs(paddle_ - ball_) > 0.2F)
        {
            rewards_[1] = 1.0;
            over_ = true;
            return;
        }
        rewards_[0] = 1.0;
        over_ = ++caught_ == 10;
        DropBall();
    }

    /** What the agent sees: the "observation" of task.json, in order. */
    std::array<float, 3> Look() const { return {paddle_, ball_, height_}; }
    /** What the last step gave: the "rewards" of task.json, in order, without their weights. */
    std::array<double, 2> const& Rewards() const { return rewards_; }
    bool Over() const { return over_; }
    int Caught() const { return caught_; }

private:
    void DropBall()
    {
        ball_ = std::uniform_real_distribution<float>(-1.F, 1.F)(dice_);
        height_ = 1.F;
    }

    std::mt19937 dice_;
    float paddle_ = 0.F;
    float ball_ = 0.F;
    float height_ = 1.F;
    std::array<double, 2> rewards_{};
    int caught_ = 0;
    bool over_ = false;
};

/** The game's own loop. It goes on when the learning ends, and leaves 100 games later. */
int Play(ppokit::host::Agent& agent)
{
    Game game(1);
    int games = 0;
    int caught = 0;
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
    return caught;
}

int main(int argc, char** argv)
try
{
    ppokit::host::AgentOptions options;
    options.project = argc > 1 ? argv[1] : ".";
    options.control = ppokit::host::ControlArgument(argc, argv);
    options.updates = 100; // enough for this game; 0 learns until the Studio stops it
    for (int index = 1; index < argc; ++index)
    {
        if (std::strcmp(argv[index], "--play") == 0)
        {
            options.learn = false;
        }
        if (std::strcmp(argv[index], "--endless") == 0)
        {
            options.updates = 0;
        }
    }
    ppokit::host::Agent agent(options);
    std::printf("100 games: %d balls caught out of 1000\n", Play(agent));
    return 0;
}
catch (std::exception const& error)
{
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
