// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file robot.hpp
 * @brief A robot with two legs in the MuJoCo physics engine. It knows nothing about PPOStudio.
 */
#pragma once

#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

/** How the robot is asked to move. */
struct Gait
{
    double speed;   // metres a second: going faster is paid less and less
    double strides; // full strides a second of the metronome; 0 for no metronome
};

class Robot
{
public:
    using View = std::array<float, 19>;    // "observation" of task.json
    using Motors = std::array<float, 6>;   // "actions": right leg, then left leg, between -1 and 1
    using Rewards = std::array<double, 4>; // "rewards": forward, upright, effort, rhythm

    enum class State
    {
        Up,
        Fallen,
        TimeIsUp,
    };

    Robot(std::string const& file, Gait gait, unsigned seed) : gait_(gait), dice_(seed)
    {
        char error[500] = "";
        model_.reset(mj_loadXML(file.c_str(), nullptr, error, sizeof error));
        if (!model_)
        {
            throw std::runtime_error(error);
        }
        data_.reset(mj_makeData(model_.get()));
        Restart();
    }

    void Restart()
    {
        mj_resetData(model_.get(), data_.get());
        std::uniform_real_distribution<double> small(-0.05, 0.05);
        for (int joint = Lean; joint < Joints; ++joint)
        {
            data_->qpos[joint] += small(dice_);
        }
        mj_forward(model_.get(), data_.get());
        steps_ = 0;
    }

    /** 25 milliseconds of physics with these motors. */
    Rewards Step(Motors const& motors)
    {
        double const before = data_->qpos[Forward];
        double effort = 0.0;
        for (int motor = 0; motor < 6; ++motor)
        {
            data_->ctrl[Swap(motor)] = motors[motor];
            effort += motors[motor] * motors[motor];
        }
        double const beat = std::sin(Beat());
        for (int part = 0; part < 10; ++part)
        {
            mj_step(model_.get(), data_.get());
        }
        ++steps_;
        double const speed = (data_->qpos[Forward] - before) / StepSeconds;
        // The metronome: the right leg in front on one beat, the left leg on the next.
        double const ahead = data_->qpos[RightHip] - data_->qpos[LeftHip];
        return {speed <= gait_.speed ? speed : 2.0 * gait_.speed - speed, 1.0, effort, std::clamp(2.0 * ahead * beat, -1.0, 1.0)};
    }

    View Look() const
    {
        View view{};
        view[0] = static_cast<float>(data_->qpos[Height]);
        view[1] = static_cast<float>(data_->qpos[Lean]);
        for (int joint = 0; joint < 6; ++joint)
        {
            view[2 + joint] = static_cast<float>(data_->qpos[RightHip + Swap(joint)]);
            view[11 + joint] = Bounded(data_->qvel[RightHip + Swap(joint)]);
        }
        for (int joint = 0; joint < 3; ++joint)
        {
            view[8 + joint] = Bounded(data_->qvel[joint]);
        }
        view[17] = static_cast<float>(std::sin(2.0 * Beat()));
        view[18] = static_cast<float>(std::cos(2.0 * Beat()));
        return view;
    }

    State Now() const
    {
        if (data_->qpos[Height] < -0.5 || std::fabs(data_->qpos[Lean]) > 1.0)
        {
            return State::Fallen;
        }
        return steps_ == 1000 ? State::TimeIsUp : State::Up;
    }

    /** Whether the right leg is in front of the left one. */
    bool RightAhead() const { return data_->qpos[RightHip] > data_->qpos[LeftHip]; }
    double Distance() const { return data_->qpos[Forward]; }
    double Seconds() const { return steps_ * StepSeconds; }
    mjModel const* Model() const { return model_.get(); }
    mjData* Data() const { return data_.get(); }

    static constexpr double StepSeconds = 0.025;

private:
    /** The joints of walker.xml, in order: three for the body, three for each leg. */
    enum Joint
    {
        Height = 0,
        Forward = 1,
        Lean = 2,
        RightHip = 3,
        LeftHip = 6,
        Joints = 9,
    };

    double Beat() const { return gait_.strides * 2.0 * 3.14159265358979 * Seconds(); }

    /**
     * The mirror: on one beat "leg 1" of the agent is the right leg, on the next beat the left one.
     * The agent learns one step, and both legs do it.
     */
    int Swap(int joint) const { return std::sin(Beat()) >= 0.0 ? joint : (joint + 3) % 6; }

    static float Bounded(double speed) { return static_cast<float>(std::clamp(speed, -10.0, 10.0)); }

    struct Free
    {
        void operator()(mjModel* model) const { mj_deleteModel(model); }
        void operator()(mjData* data) const { mj_deleteData(data); }
    };

    Gait gait_;
    std::mt19937 dice_;
    std::unique_ptr<mjModel, Free> model_;
    std::unique_ptr<mjData, Free> data_;
    int steps_ = 0;
};
