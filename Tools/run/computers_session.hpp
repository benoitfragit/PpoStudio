// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/computers_session.hpp
 * @brief The computers that help one command of ppokit-run, each with a copy of its project.
 * @details What `--computers` starts with, whatever is shared afterwards:
 *
 * @code
 * ComputersSession session(setup.project.root, listener);
 * for (Helper const& helper : session.Gather(ComputersSession::Patience))
 *     programs.push_back(helper.computer->Start(helper.project, "serve-episodes", {}));
 * @endcode
 *
 * Without a computer, the session says so and gives none: the command works alone.
 */
#pragma once

#include "project_copy.hpp"
#include "temporary_folder.hpp"
#include "ppokit/distributed/computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"

#include <chrono>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief A computer that holds the project of the session. */
struct Helper final
{
    std::shared_ptr<distributed::Computer> computer;
    /** @brief How its programs name the project: for Computer::Start. */
    std::string project;

    std::string const& Name() const noexcept { return computer->Description().name; }
};

/**
 * @brief `why` as the end of a sentence that names the computer: "PC-1 no longer helps: " + ReasonOf("PC-1", "PC-1: it is gone") is
 *        "PC-1 no longer helps: it is gone."
 */
std::string ReasonOf(std::string const& computer, std::string const& why);

class ComputersSession final
{
public:
    /** @brief How long the first Gather waits at most for a computer that was added: a worker announces itself each second. */
    static constexpr std::chrono::milliseconds Patience{5000};

    /**
     * @brief Uses the computers of the network that the user added.
     * @param project The folder of project.json. It is copied when a first computer is there, and never written.
     * @param listener Hears what happens, one line at a time; may be called by several threads, never two at once.
     * @throws std::runtime_error as distributed::NetworkComputers.
     */
    ComputersSession(std::filesystem::path project, distributed::ProgressListener listener);
    /** @brief Uses other computers, such as those a test plays. */
    ComputersSession(std::filesystem::path project, distributed::ProgressListener listener,
        std::unique_ptr<distributed::Computers> computers);
    ~ComputersSession();

    /**
     * @brief The computers that are there and hold the project, waiting at most `patience` for those expected.
     * @details Says who helps and who does not, with what to do, each time it changes. Called again, it also gives those
     * that came back. The user of a computer may have to allow the project there: this waits for the answer.
     * @throws std::runtime_error naming the file, for a project that cannot be sent to another computer.
     */
    std::vector<Helper> Gather(std::chrono::milliseconds patience);

    /** @brief The temporary folder of what is sent, removed with the session. */
    std::filesystem::path const& Folder() const noexcept { return folder_.Path(); }
    /** @brief What was sent: the project and its companions. @pre Gather gave a computer. */
    PackedProject const& Packed() const { return packed_.value(); }

private:
    void Say(std::string const& line);
    /** @brief Sends the project to `computer`; nothing when it does not take it. */
    std::optional<Helper> Prepare(std::shared_ptr<distributed::Computer> const& computer);

    std::filesystem::path project_;
    distributed::ProgressListener listener_;
    std::mutex saying_;
    std::vector<std::string> said_;
    TemporaryFolder folder_{"computers"};
    std::optional<PackedProject> packed_;
    std::vector<Helper> helpers_;
    /** @brief The user was told that nobody helps. */
    bool alone_ = false;
    std::unique_ptr<distributed::Computers> computers_;
};

} // namespace ppokit::tools
