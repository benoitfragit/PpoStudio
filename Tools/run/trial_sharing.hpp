// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/trial_sharing.hpp
 * @brief Trials carried out several at once: by threads of this computer, and by other computers when there are some.
 * @details Each one is carried out once: who is free takes the next one, and a trial that a computer did not finish goes back
 * to those that wait, to be done from its beginning by another.
 */
#pragma once

#include "trials.hpp"

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief A trial, and the folder it leaves here wherever it is carried out. */
struct TrialJob final
{
    TrialOrder order;
    std::filesystem::path folder;
};

/** @brief How a trial went. */
struct TrialOutcome final
{
    editor::TuneSeedScore score;
    /** @brief Why it could not be carried out; empty when it was. */
    std::string problem;
    /** @brief The computer that did it; empty for this one. */
    std::string computer;
};

/** @brief What a command does as its trials go: one call at a time, from any thread. */
struct TrialEvents final
{
    /** @param computer Its name; empty for this one. */
    std::function<void(std::size_t trial, std::string const& computer)> started;
    /** @return False to start no other trial; those that are being done end first. */
    std::function<bool(std::size_t trial, TrialOutcome const& outcome)> finished;
    /** @brief A line about the computers. */
    std::function<void(std::string const& line)> say;
};

/** @brief The trials that wait, shared between those that carry them out. */
class TrialBoard final
{
public:
    TrialBoard(std::size_t trials, TrialEvents const& events);

    /**
     * @brief The next trial for `computer` (empty: this one), waiting for one that another may give back.
     * @return Nothing once all are finished, or no other is to be started.
     */
    std::optional<std::size_t> Take(std::string const& computer);
    /** @brief The same without waiting: nothing when none waits now. */
    std::optional<std::size_t> TryTake(std::string const& computer);
    /** @brief A trial that was not finished waits again, before the others. */
    void GiveBack(std::size_t trial);
    /** @brief The same for one that another computer could not carry out: only this one takes it, and says what is wrong. */
    void KeepHere(std::size_t trial);
    void Finish(std::size_t trial, TrialOutcome const& outcome);
    void Say(std::string const& line);

private:
    std::optional<std::size_t> Next(std::string const& computer);
    /** @brief Whether a trial waits that `computer` may take. */
    bool Waits(std::string const& computer) const { return !waiting_.empty() || (computer.empty() && !here_.empty()); }

    TrialEvents const& events_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::size_t> waiting_;
    /** @brief Those that wait for this computer. */
    std::deque<std::size_t> here_;
    /** @brief Trials that are not finished, waiting or not. */
    std::size_t left_;
    bool closed_ = false;
};

/** @brief The other computers, as the commands know them: PPOSTUDIO_BUILD_DISTRIBUTED=OFF leaves none. */
class TrialHelpers
{
public:
    virtual ~TrialHelpers() = default;
    virtual std::size_t Computers() const noexcept = 0;
    /**
     * @brief Carries out trials of `board` on the computer `computer` until none is left, or it is lost.
     * @details Called on a thread of its own for each computer. What it does not finish is given back.
     */
    virtual void Work(std::size_t computer, std::vector<TrialJob> const& jobs, TrialBoard& board) noexcept = 0;
};

/**
 * @brief Carries out every trial, at most `parallel` at once on this computer, and returns once none is being done.
 * @param base The project in the base snapshot (StagedSnapshot, ProjectIn).
 * @param helpers May be null.
 */
void RunTrials(std::vector<TrialJob> const& jobs, std::size_t parallel, TrialProgram const& program,
    std::filesystem::path const& base, TrialHelpers* helpers, TrialEvents const& events);

} // namespace ppokit::tools
