// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/computers_session.hpp
 * @brief The programs `ppokit-run computers ...` the studio starts: the one that watches, those that change something,
 *        and the one that estimates (docs/reference/computers.md).
 * @details Nothing here waits: Poll takes what the programs wrote. They all end with this object. Which computers are
 * added is read in the file ppokit-run keeps, without a program: a launch needs it while nobody watches. No GUI.
 */
#pragma once

#include "ppokit/editor/computers.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/process.hpp"

#include <chrono>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief How a change that was asked ended. */
struct ComputersAnswer final
{
    /** @brief The arguments of the request ("add", "K7QM4TXB9RWD2HPC"). */
    std::vector<std::string> request;
    bool done = false;
    /** @brief What the program said: its last line, a sentence. */
    std::string text;
};

class ComputersSession final
{
public:
    /** @brief @param listFile Where ppokit-run keeps the computers that were added. */
    explicit ComputersSession(std::filesystem::path listFile = DefaultListFile());

    /** @brief computers/computers.json of the user, or of PPOKIT_COMPUTERS_DIR. */
    static std::filesystem::path DefaultListFile();

    /** @brief The ppokit-run to start; nothing is offered without one. Another one is asked again what it can do. */
    void SetRunner(std::filesystem::path const& runner);
    /** @brief Takes what the programs wrote; to call at every frame. */
    void Poll();

    /** @brief Whether this ppokit-run has the command `computers`: false until it has answered. */
    bool Available() const noexcept { return available_; }
    /** @brief Whether it answered that it has not. */
    bool Missing() const noexcept { return missing_; }

    /** @brief Starts or ends the program that watches the computers. */
    void Watch(bool wanted);
    bool Watching() { return watch_.Running(); }
    /** @brief The computers as they are known now: as watched, else as the file of ppokit-run lists them (OthersEnabled reads it). */
    ComputersSeen const& Seen() const noexcept { return seen_; }
    /** @brief Whether the program that watches has said what it sees. */
    bool Heard() const noexcept { return heard_; }
    /**
     * @brief Whether another computer is added and enabled.
     * @param now Looks at the file whatever the time, for a launch; else once a second, as the pages ask at every frame.
     */
    bool OthersEnabled(bool now = false);

    /** @brief Asks for a change (`computers` and these arguments). They are made one after the other. */
    void Request(std::vector<std::string> arguments);
    /** @brief The request being made, or null. */
    std::vector<std::string> const* Requested() const noexcept { return requests_.empty() ? nullptr : &requests_.front(); }
    /** @brief The answer to a request, once. */
    std::optional<ComputersAnswer> TakeAnswer();
    /** @brief Drops the requests, also the one being made. */
    void CancelRequests();

    /**
     * @brief Asks what the other computers bring to a project, unless it is known or being asked.
     * @param state Everything the answer depends on: another one makes it asked again.
     */
    void Estimate(std::filesystem::path const& project, std::string const& state);
    bool Estimating() { return estimating_.Running(); }
    /** @brief The last answer; empty before. */
    std::optional<ComputersEstimate> const& Estimated() const noexcept { return estimate_; }
    /** @brief Why there is no answer; empty otherwise. */
    std::string const& EstimateProblem() const noexcept { return estimateProblem_; }
    /** @brief The answer an estimate in progress awaits from the user of another computer; empty otherwise. */
    std::string const& EstimateWaits() const noexcept { return estimateWaits_; }
    /** @brief Ends an estimate in progress: a launch needs the computers. It may be asked again. */
    void StopEstimate();

private:
    void Start(Process& process, std::vector<std::string> const& arguments);
    void PollSupport();
    void PollWatch();
    void PollRequest();
    void PollEstimate();
    /** @brief Reads the list of the computers added again if it changed, and what it says into seen_. */
    void ReadList();

    std::filesystem::path listFile_;
    std::filesystem::path runner_;
    Process support_;
    bool asked_ = false;
    bool available_ = false;
    bool missing_ = false;

    Process watch_;
    bool watchWanted_ = false;
    bool watchStarted_ = false;
    bool heard_ = false;
    ComputersSeen seen_;
    FileTexts listText_;
    /** @brief When OthersEnabled looks at the file again. */
    std::chrono::steady_clock::time_point listDue_{};

    Process change_;
    std::deque<std::vector<std::string>> requests_;
    bool changing_ = false;
    std::deque<ComputersAnswer> answers_;

    Process estimating_;
    /** @brief An answer was asked for estimateState_: it is awaited, or known. */
    bool estimateAsked_ = false;
    std::string estimateState_;
    std::optional<ComputersEstimate> estimate_;
    std::string estimateProblem_;
    std::string estimateWaits_;
    std::vector<std::string> estimateLines_;
};

/** @brief Whether a line of ppokit-run says that the user of another computer must allow the project there. */
bool AwaitsPermission(std::string_view line) noexcept;

} // namespace ppokit::editor
