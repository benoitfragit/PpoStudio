// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/instance_gate.hpp
 * @brief Lets one thread create or destroy an environment while the others wait between two steps.
 * @details An environment library only promises that its environments may be stepped together:
 * they are created and destroyed one at a time, while no other one is called
 * (environment_abi.h). Threads that play each their own environment hold a Playing and call
 * Pass before each step; a thread that needs the others to wait holds a Change.
 *
 * @code
 * { InstanceGate::Change const alone(gate); instance = Create(seed); }
 * InstanceGate::Playing playing(gate);
 * while (Step(instance)) playing.Pass();   // costs one atomic read when nobody asks to be alone
 * @endcode
 */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>

namespace ppokit::tools {

class InstanceGate final
{
public:
    InstanceGate() = default;
    InstanceGate(InstanceGate const&) = delete;
    InstanceGate& operator=(InstanceGate const&) = delete;

    /** @brief A thread that calls its environment, from construction to destruction. */
    class Playing final
    {
    public:
        explicit Playing(InstanceGate& gate) : gate_(gate) { gate_.Enter(); }
        ~Playing() { gate_.Leave(); }
        Playing(Playing const&) = delete;
        Playing& operator=(Playing const&) = delete;

        /** @brief Between two calls of the environment: waits for the threads that must be alone. */
        void Pass()
        {
            if (gate_.wanted_.load(std::memory_order_relaxed)) StepAside([] {});
        }

        /** @brief Runs `work` as a thread that plays nothing, which may then hold a Change; plays again after it. */
        template<typename Work>
        void StepAside(Work const& work)
        {
            Return const back{gate_};
            work();
        }

    private:
        /** @brief Leaves the gate, then enters it again however `work` ends. */
        struct Return final
        {
            explicit Return(InstanceGate& left) : gate(left) { gate.Leave(); }
            ~Return() { gate.Enter(); }
            Return(Return const&) = delete;
            Return& operator=(Return const&) = delete;
            InstanceGate& gate;
        };
        InstanceGate& gate_;
    };

    /** @brief A thread that is alone: no other one plays or holds a Change until it is destroyed. */
    class Change final
    {
    public:
        explicit Change(InstanceGate& gate) : gate_(gate)
        {
            std::unique_lock<std::mutex> lock(gate_.mutex_);
            ++gate_.changes_;
            gate_.wanted_.store(true, std::memory_order_relaxed);
            gate_.moved_.wait(lock, [this] { return gate_.playing_ == 0 && !gate_.changing_; });
            gate_.changing_ = true;
        }
        ~Change()
        {
            {
                std::lock_guard<std::mutex> const lock(gate_.mutex_);
                gate_.changing_ = false;
                --gate_.changes_;
                if (gate_.changes_ == 0) gate_.wanted_.store(false, std::memory_order_relaxed);
            }
            gate_.moved_.notify_all();
        }
        Change(Change const&) = delete;
        Change& operator=(Change const&) = delete;

    private:
        InstanceGate& gate_;
    };

private:
    void Enter()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        moved_.wait(lock, [this] { return changes_ == 0; });
        ++playing_;
    }
    void Leave()
    {
        {
            std::lock_guard<std::mutex> const lock(mutex_);
            --playing_;
        }
        moved_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable moved_;
    std::size_t playing_ = 0;
    /** @brief Changes held or waited for: nobody starts to play before they are all done. */
    std::size_t changes_ = 0;
    bool changing_ = false;
    /** @brief changes_ is not 0, read without the mutex at each step. */
    std::atomic<bool> wanted_{false};
};

} // namespace ppokit::tools
