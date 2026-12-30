// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "trial_sharing.hpp"

#include <algorithm>
#include <exception>
#include <system_error>
#include <thread>

namespace ppokit::tools {

TrialBoard::TrialBoard(std::size_t trials, TrialEvents const& events) : events_(events), left_(trials)
{
    for (std::size_t trial = 0; trial < trials; ++trial) waiting_.push_back(trial);
}

std::optional<std::size_t> TrialBoard::Next(std::string const& computer)
{
    if (closed_ || !Waits(computer)) return std::nullopt;
    std::deque<std::size_t>& from = computer.empty() && !here_.empty() ? here_ : waiting_;
    std::size_t const trial = from.front();
    from.pop_front();
    if (events_.started) events_.started(trial, computer);
    return trial;
}

std::optional<std::size_t> TrialBoard::Take(std::string const& computer)
{
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [&] { return closed_ || left_ == 0 || Waits(computer); });
    return Next(computer);
}

std::optional<std::size_t> TrialBoard::TryTake(std::string const& computer)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return Next(computer);
}

void TrialBoard::GiveBack(std::size_t trial)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    waiting_.push_front(trial);
    changed_.notify_all();
}

void TrialBoard::KeepHere(std::size_t trial)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    here_.push_back(trial);
    changed_.notify_all();
}

void TrialBoard::Finish(std::size_t trial, TrialOutcome const& outcome)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    --left_;
    if (events_.finished && !events_.finished(trial, outcome)) closed_ = true;
    changed_.notify_all();
}

void TrialBoard::Say(std::string const& line)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    if (events_.say) events_.say(line);
}

namespace {

/** @brief Joins the threads of a vector when it goes, however the scope ends: none is left joinable. */
class JoinAll final
{
public:
    explicit JoinAll(std::vector<std::thread>& threads) noexcept : threads_(threads) {}
    ~JoinAll()
    {
        for (std::thread& thread : threads_)
        {
            if (thread.joinable()) thread.join();
        }
    }
    JoinAll(JoinAll const&) = delete;
    JoinAll& operator=(JoinAll const&) = delete;

private:
    std::vector<std::thread>& threads_;
};

/** @brief The trials of one thread of this computer. */
void WorkHere(std::vector<TrialJob> const& jobs, TrialProgram const& program, std::filesystem::path const& base, TrialBoard& board)
{
    while (std::optional<std::size_t> const trial = board.Take({}))
    {
        TrialJob const& job = jobs[*trial];
        TrialOutcome outcome;
        outcome.score.seed = job.order.seed;
        try
        {
            outcome.score = ExecuteTrial(program, base, job.order, job.folder);
        }
        catch (std::exception const& error)
        {
            outcome.problem = error.what();
        }
        board.Finish(*trial, outcome);
    }
}

} // namespace

void RunTrials(std::vector<TrialJob> const& jobs, std::size_t parallel, TrialProgram const& program,
    std::filesystem::path const& base, TrialHelpers* helpers, TrialEvents const& events)
{
    TrialBoard board(jobs.size(), events);
    std::size_t const computers = helpers == nullptr ? 0 : helpers->Computers();
    std::size_t const here = std::min(parallel, jobs.size());
    std::vector<std::thread> threads;
    JoinAll const joined(threads);
    try
    {
        threads.reserve(computers + here);
        for (std::size_t computer = 0; computer < computers; ++computer)
            threads.emplace_back([&, computer] { helpers->Work(computer, jobs, board); });
        for (std::size_t thread = 1; thread < here; ++thread) threads.emplace_back([&] { WorkHere(jobs, program, base, board); });
    }
    catch (std::system_error const&)
    {
        // Fewer threads only take longer: those started and this one carry out every trial.
    }
    WorkHere(jobs, program, base, board);
}

} // namespace ppokit::tools
