// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "trial_computers.hpp"

#include "program_silence.hpp"
#include "project_copy.hpp"
#include "trial_messages.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ppokit::tools {
namespace {

using distributed::Bytes;
using distributed::FolderReceiver;
using distributed::FolderSender;
using distributed::KnownFiles;

/** @brief How often a computer that has room for another trial is asked whether one came back. */
constexpr std::chrono::milliseconds AskEvery{200};

/** @brief Trials that a computer may fail to carry out one after the other: more are its own doing. */
constexpr int FailuresInARow = 2;

/** @brief The trials that one computer carries out. */
class RemoteTrials final
{
public:
    RemoteTrials(std::string computer, std::size_t threads, distributed::RemoteProgram& program, KnownFiles const& known,
        std::vector<TrialJob> const& jobs, TrialBoard& board)
        : computer_(std::move(computer)), threads_(threads), program_(program), heard_(program, AllowedSilence()), known_(known), jobs_(jobs), board_(board)
    {
    }
    /** @brief What was not finished is given back. */
    ~RemoteTrials()
    {
        // The folders that were arriving go before another thread writes there.
        std::vector<std::uint64_t> unfinished;
        for (auto const& entry : running_) unfinished.push_back(entry.first);
        running_.clear();
        for (std::uint64_t const trial : unfinished) board_.GiveBack(static_cast<std::size_t>(trial));
    }
    RemoteTrials(RemoteTrials const&) = delete;
    RemoteTrials& operator=(RemoteTrials const&) = delete;

    /** @throws std::exception when the computer is lost, or carries out no trial it is given. */
    void Work()
    {
        for (;;)
        {
            while (running_.empty() || running_.size() < AtOnce())
            {
                std::optional<std::size_t> const trial = running_.empty() ? board_.Take(computer_) : board_.TryTake(computer_);
                if (!trial) break;
                Start(*trial);
            }
            if (running_.empty()) return;
            if (std::optional<Bytes> const message = heard_.Receive(AskEvery)) Hear(ReadTrialMessage(*message));
        }
    }

private:
    /** @brief The trials of a command all ask the same threads. */
    std::size_t AtOnce() const { return std::max<std::size_t>(threads_ / std::max<std::size_t>(jobs_.front().order.rules.threads, 1), 1); }

    void Start(std::size_t trial)
    {
        TrialJob const& job = jobs_[trial];
        running_[trial];
        program_.Send(Encode(TrialMessage{TrialMessageKind::Order, trial, OrderContents(job.order)}));
        if (job.order.kind == TrialKind::NextRung)
        {
            // The copy of the project in it, made for this computer, holds what PackProject leaves out.
            FolderSender sender(job.folder, known_, MayBeSecret);
            while (std::optional<Bytes> part = sender.Next()) program_.Send(Encode(TrialMessage{TrialMessageKind::Folder, trial, std::move(*part)}));
        }
    }

    void Hear(TrialMessage const& message)
    {
        if (message.kind == TrialMessageKind::Working) return;
        auto const entry = running_.find(message.trial);
        if (entry == running_.end()) throw std::runtime_error("it answered a trial that it was not asked.");
        TrialJob const& job = jobs_[static_cast<std::size_t>(message.trial)];
        Running& running = entry->second;
        if (message.kind == TrialMessageKind::Failed)
        {
            std::string const reason = job.order.name + ": " + distributed::ShownText({message.contents.begin(), message.contents.end()});
            // The folder that was arriving goes before another thread writes there.
            running_.erase(entry);
            board_.KeepHere(static_cast<std::size_t>(message.trial));
            if (++failures_ == FailuresInARow) throw std::runtime_error(reason);
            board_.Say(computer_ + " could not carry out a trial, which this computer does. " + reason);
            return;
        }
        if (message.kind == TrialMessageKind::Done && !running.score)
        {
            running.score = ReadTrialScore(message.contents);
            if (running.score->seed != job.order.seed) throw std::runtime_error("it answered with another trial.");
            running.folder = std::make_unique<FolderReceiver>(job.folder, known_);
            return;
        }
        if (message.kind != TrialMessageKind::Folder || !running.score) throw std::runtime_error("it said something unexpected of a trial.");
        // The folder is replaced at once, with the last part: a trial that is given back finds the one it started from.
        if (!running.folder->Take(message.contents)) return;
        TrialOutcome outcome;
        outcome.score = *running.score;
        outcome.computer = computer_;
        running_.erase(entry);
        failures_ = 0;
        board_.Finish(static_cast<std::size_t>(message.trial), outcome);
    }

    struct Running final
    {
        /** @brief Once it is done; its folder arrives next. */
        std::optional<editor::TuneSeedScore> score;
        std::unique_ptr<FolderReceiver> folder;
    };

    std::string computer_;
    std::size_t threads_;
    distributed::RemoteProgram& program_;
    /** @brief A program that hangs is lost: its trials start again elsewhere. */
    ProgramSilence heard_;
    KnownFiles const& known_;
    std::vector<TrialJob> const& jobs_;
    TrialBoard& board_;
    std::map<std::uint64_t, Running> running_;
    /** @brief Trials it could not carry out since the last one it did. */
    int failures_ = 0;
};

} // namespace

TrialComputers::TrialComputers(std::filesystem::path const& base, distributed::ProgressListener const& listener)
    : session_(base, listener), folder_(session_.Folder()), helpers_(session_.Gather(ComputersSession::Patience))
{
    if (!helpers_.empty()) known_ = std::make_unique<KnownFiles>(session_.Packed().folder);
}

void TrialComputers::Work(std::size_t computer, std::vector<TrialJob> const& jobs, TrialBoard& board) noexcept
{
    Helper& helper = helpers_[computer];
    if (!helper.computer) return;
    std::string const name = helper.Name();
    try
    {
        std::unique_ptr<distributed::RemoteProgram> const program = helper.computer->Start(helper.project, "serve-trial", {});
        RemoteTrials(name, helper.computer->Threads(), *program, *known_, jobs, board).Work();
    }
    catch (std::exception const& error)
    {
        helper.computer.reset();
        board.Say(name + " carries out no other trial: " + ReasonOf(name, error.what()) + " What it had not finished starts again elsewhere.");
    }
}

} // namespace ppokit::tools
