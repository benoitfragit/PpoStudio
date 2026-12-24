// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file window.hpp
 * @brief A window that follows the robot in real time, drawn by MuJoCo.
 */
#pragma once

#include "robot.hpp"

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>

class Window
{
public:
    explicit Window(Robot const& robot) : robot_(robot)
    {
        if (!glfwInit())
        {
            throw std::runtime_error("no screen to open a window on");
        }
        window_ = glfwCreateWindow(1200, 500, "walker", nullptr, nullptr);
        if (window_ == nullptr)
        {
            glfwTerminate();
            throw std::runtime_error("the window could not be opened (OpenGL)");
        }
        glfwMakeContextCurrent(window_);
        mjv_defaultOption(&option_);
        mjv_defaultScene(&scene_);
        mjr_defaultContext(&context_);
        mjv_makeScene(robot.Model(), &scene_, 1000);
        mjr_makeContext(robot.Model(), &context_, mjFONTSCALE_150);
        camera_.type = mjCAMERA_FIXED;
        camera_.fixedcamid = mj_name2id(robot.Model(), mjOBJ_CAMERA, "side");
        next_ = std::chrono::steady_clock::now();
    }

    ~Window()
    {
        mjr_freeContext(&context_);
        mjv_freeScene(&scene_);
        glfwDestroyWindow(window_);
        glfwTerminate();
    }

    Window(Window const&) = delete;
    Window& operator=(Window const&) = delete;

    /** Draws the robot when its time has come. False once the window is closed. */
    bool Draw()
    {
        // After a pause of the window (moved, hidden) the robot goes on, it does not catch up.
        next_ = std::max(next_ + std::chrono::milliseconds(static_cast<int>(1000.0 * Robot::StepSeconds)),
            std::chrono::steady_clock::now());
        std::this_thread::sleep_until(next_);
        mjrRect view{0, 0, 0, 0};
        glfwGetFramebufferSize(window_, &view.width, &view.height);
        mjv_updateScene(robot_.Model(), robot_.Data(), &option_, nullptr, &camera_, mjCAT_ALL, &scene_);
        mjr_render(view, &scene_, &context_);
        std::string const distance = std::to_string(static_cast<int>(robot_.Distance())) + " m";
        mjr_overlay(mjFONT_BIG, mjGRID_TOPLEFT, view, distance.c_str(), nullptr, &context_);
        glfwSwapBuffers(window_);
        glfwPollEvents();
        return !glfwWindowShouldClose(window_);
    }

private:
    Robot const& robot_;
    GLFWwindow* window_ = nullptr;
    mjvCamera camera_{};
    mjvOption option_{};
    mjvScene scene_{};
    mjrContext context_{};
    std::chrono::steady_clock::time_point next_;
};
