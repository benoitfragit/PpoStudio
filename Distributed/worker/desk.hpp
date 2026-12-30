// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/desk.hpp
 * @brief One job at a time, and the questions to the user of this computer: what the window shows and the connections share.
 */
#pragma once

#include "protocol/greeting.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace ppokit::distributed::worker {

struct Question final
{
    std::uint64_t number = 0;
    /** @brief The name of the main computer. */
    std::string main;
    std::string project;
    /** @brief The project was allowed before, and its programs are no longer the same. */
    bool changed = false;
};

enum class Decision
{
    Refuse,
    /** @brief Until its programs change. */
    Allow,
    AllowAlways,
};

/** @brief Who decides what may run here. */
enum class Permission
{
    Ask,
    /** @brief Everything that a computer with the code sends. */
    Always,
    /** @brief Nobody can be asked: only what was allowed before runs. */
    Nobody,
};

/** @brief Any thread. */
class Desk final
{
public:
    using Clock = std::chrono::steady_clock;
    /** @brief A question nobody answers is dropped after it. */
    static constexpr std::chrono::minutes Patience{5};
    /** @brief A project that was just refused is refused again without a question. */
    static constexpr std::chrono::seconds RefusalLasts{60};

    explicit Desk(Permission permission) noexcept : permission_(permission) {}
    Desk(Desk const&) = delete;
    Desk& operator=(Desk const&) = delete;

    Permission Asked() const noexcept { return permission_; }

    /** @brief The place of the one main program that works here; destroying it frees the place. */
    class Job final
    {
    public:
        explicit Job(Desk& desk) noexcept : desk_(desk) {}
        ~Job();
        Job(Job const&) = delete;
        Job& operator=(Job const&) = delete;
        void Show(std::string const& project);

    private:
        Desk& desk_;
    };
    /** @return Nothing when another main program has it. */
    std::unique_ptr<Job> Take(std::string const& main);

    struct Status final
    {
        bool busy = false;
        /** @brief The main computer that is helped, and the project; empty before one is accepted. */
        std::string main;
        std::string project;
        std::optional<Question> question;
    };
    Status Now() const;

    /**
     * @brief Asks the user, and waits. One question at a time: the job asks.
     * @param id The main computer, whose refusal is remembered for a while.
     * @param gone Whether the answer is no longer of use.
     * @return Nothing when nobody answered.
     */
    std::optional<Decision> Ask(protocol::Identity const& id, Question question, std::function<bool()> const& gone);
    /** @brief The answer of the user; ignored when it is not for the question on the screen. */
    void Answer(std::uint64_t number, Decision decision);

private:
    Permission const permission_;
    mutable std::mutex mutex_;
    std::condition_variable answered_;
    Status status_;
    std::uint64_t asked_ = 0;
    std::optional<Decision> decision_;
    std::map<std::pair<protocol::Identity, std::string>, Clock::time_point> refused_;
};

} // namespace ppokit::distributed::worker
