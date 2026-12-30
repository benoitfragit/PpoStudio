// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "trial_server.hpp"

#include "json_files.hpp"
#include "ppokit_run_tools.hpp"
#include "trial_messages.hpp"
#include "ppokit/distributed/folder_transfer.hpp"
#include "ppokit/distributed/program_messages.hpp"
#include "ppokit/editor/program_failure.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ppokit::tools {
namespace {

namespace fs = std::filesystem;
using distributed::Bytes;

class TrialServer final
{
public:
    /**
     * @param offered The folder that the main program offered.
     * @param project The project in it, which may be that folder itself.
     */
    TrialServer(fs::path const& offered, fs::path project, TrialProgram program, distributed::ProgramMessages& messages)
        : project_(std::move(project)), program_(std::move(program)), folder_(fs::current_path() / "trials"), known_(offered), messages_(messages)
    {
        program_.stopping = &stopping_;
        // What a program that was killed left.
        fs::remove_all(folder_);
    }
    ~TrialServer()
    {
        stopping_ = true;
        for (auto& [number, trial] : trials_)
            if (trial.thread.joinable()) trial.thread.join();
    }
    TrialServer(TrialServer const&) = delete;
    TrialServer& operator=(TrialServer const&) = delete;

    void Take(TrialMessage const& message)
    {
        // Those that are done leave their place.
        for (auto entry = trials_.begin(); entry != trials_.end();)
        {
            if (!entry->second.done)
            {
                ++entry;
                continue;
            }
            entry->second.thread.join();
            entry = trials_.erase(entry);
        }
        auto const known = trials_.find(message.trial);
        if (message.kind == TrialMessageKind::Order && known == trials_.end())
        {
            Trial& trial = trials_[message.trial];
            trial.order = ReadTrialOrder(message.contents);
            trial.folder = folder_ / std::to_string(message.trial);
            if (trial.order.kind == TrialKind::NextRung) trial.arrival.emplace(trial.folder, known_);
            else Start(message.trial, trial);
        }
        else if (message.kind == TrialMessageKind::Folder && known != trials_.end() && known->second.arrival)
        {
            if (!known->second.arrival->Take(message.contents)) return;
            known->second.arrival.reset();
            Start(message.trial, known->second);
        }
        else throw std::runtime_error("a message of a trial that is not expected");
    }

private:
    struct Trial final
    {
        TrialOrder order;
        fs::path folder;
        /** @brief While the folder of a former rung arrives. */
        std::optional<distributed::FolderReceiver> arrival;
        std::thread thread;
        std::atomic<bool> done{false};
    };

    void Start(std::uint64_t number, Trial& trial)
    {
        trial.thread = std::thread([this, number, &trial] {
            try
            {
                editor::TuneSeedScore const score = ExecuteTrial(program_, project_, trial.order, trial.folder);
                RequireTrained(trial);
                distributed::FolderSender sender(trial.folder, known_);
                Send({TrialMessageKind::Done, number, ScoreContents(score)});
                while (std::optional<Bytes> part = sender.Next()) Send({TrialMessageKind::Folder, number, std::move(*part)});
            }
            catch (std::exception const& error)
            {
                std::string const reason = error.what();
                // The main program may be gone: the loop that reads its messages sees it too.
                try { Send({TrialMessageKind::Failed, number, Bytes(reason.begin(), reason.end())}); }
                catch (std::exception const&) {}
            }
            std::error_code ignored;
            fs::remove_all(trial.folder, ignored);
            trial.done = true;
        });
    }

    /** @brief A run of a sweep that this computer killed, for lack of memory, says nothing of its settings: another may do it. */
    static void RequireTrained(Trial const& trial)
    {
        if (trial.order.kind != TrialKind::Sweep) return;
        Json const result = ReadJson(trial.folder / "result.json");
        int const trained = result.value("train_exit", 0);
        if (trained != 0 && !editor::EndedByItself(trained)) throw std::runtime_error("its training was ended by the system (exit code " + std::to_string(trained) + ")");
    }

    void Send(TrialMessage const& message)
    {
        std::lock_guard<std::mutex> const lock(sending_);
        messages_.Send(Encode(message));
    }

    fs::path project_;
    TrialProgram program_;
    fs::path folder_;
    distributed::KnownFiles known_;
    distributed::ProgramMessages& messages_;
    std::mutex sending_;
    std::atomic<bool> stopping_{false};
    std::map<std::uint64_t, Trial> trials_;
};

} // namespace

int ServeTrials(int argc, char** argv)
{
    // First of all: what is printed from here on is no message.
    distributed::ProgramMessages messages;
    fs::path project;
    std::size_t threads = 1;
    for (int index = 2; index + 1 < argc; index += 2)
    {
        std::string const option = argv[index];
        if (option == "--project") project = fs::u8path(argv[index + 1]);
        else if (option == "--threads") threads = std::max<std::size_t>(std::stoul(argv[index + 1]), 1);
        else throw ToolUsageError("unknown argument '" + option + "'");
    }
    if (project.empty()) throw ToolUsageError("serve-trial requires --project DIR");
    // "<offered>/Game" beside its companions, "<offered>/" alone.
    fs::path const offered = project.parent_path();
    TrialServer server(offered, project.filename().empty() ? offered : project, {SelfPath(argv[0]), threads, nullptr}, messages);
    while (std::optional<Bytes> const message = messages.Receive()) server.Take(ReadTrialMessage(*message));
    return 0;
}

} // namespace ppokit::tools
