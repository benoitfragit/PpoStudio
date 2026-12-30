// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/desk.cpp
 * @brief The place and the question.
 */
#include "worker/desk.hpp"

namespace ppokit::distributed::worker {

Desk::Job::~Job()
{
    std::lock_guard<std::mutex> const lock(desk_.mutex_);
    desk_.status_ = Status();
}

void Desk::Job::Show(std::string const& project)
{
    std::lock_guard<std::mutex> const lock(desk_.mutex_);
    desk_.status_.project = project;
}

std::unique_ptr<Desk::Job> Desk::Take(std::string const& main)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    if (status_.busy) return nullptr;
    auto job = std::make_unique<Job>(*this);
    status_.main = main;
    status_.busy = true;
    return job;
}

Desk::Status Desk::Now() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return status_;
}

std::optional<Decision> Desk::Ask(protocol::Identity const& id, Question question, std::function<bool()> const& gone)
{
    std::unique_lock<std::mutex> lock(mutex_);
    auto const now = Clock::now();
    for (auto entry = refused_.begin(); entry != refused_.end();) entry = now - entry->second < RefusalLasts ? std::next(entry) : refused_.erase(entry);
    std::pair<protocol::Identity, std::string> const subject(id, question.project);
    if (refused_.count(subject) != 0) return Decision::Refuse;

    question.number = ++asked_;
    decision_.reset();
    status_.question = std::move(question);
    while (!decision_ && Clock::now() < now + Patience)
    {
        // `gone` may take its own locks: it is asked without this one.
        lock.unlock();
        bool const useless = gone();
        lock.lock();
        if (useless) break;
        answered_.wait_for(lock, std::chrono::milliseconds(100), [this] { return decision_.has_value(); });
    }
    status_.question.reset();
    if (decision_ == Decision::Refuse) refused_[subject] = Clock::now();
    return std::exchange(decision_, std::nullopt);
}

void Desk::Answer(std::uint64_t number, Decision decision)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    if (!status_.question || status_.question->number != number) return;
    decision_ = decision;
    answered_.notify_all();
}

} // namespace ppokit::distributed::worker
