// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/computers.hpp
 * @brief The other computers as ppokit-run describes them, and what the studio says of them (no GUI, no network).
 * @details The formats are those of docs/reference/computers.md: the lines of `computers watch --json`, the answer of
 * `computers estimate --json` and checkpoints/computers.json. A key that is missing takes its default and one that is
 * not known is ignored: a more recent ppokit-run stays readable.
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief Under this gain, the other computers are not said to make a training faster. */
inline constexpr double WorthwhileSpeedup = 1.05;

enum class ComputerState : std::uint8_t
{
    Ready,
    Busy,
    Offline,
    NotAdded,
    CodeChanged,
    OtherVersion,
    OtherVariant,
    /** @brief Nothing was heard yet, or a state this studio does not know. */
    Unknown,
};

/** @brief The color of the dot of a computer. */
enum class ComputerDot : std::uint8_t
{
    Grey,
    Green,
    Orange,
    Red,
};

/** @brief One computer of `computers watch --json`. */
struct Computer final
{
    std::string id;
    std::string name;
    ComputerState state = ComputerState::Unknown;
    /** @brief What the user can do, in a sentence; empty when there is nothing to do. */
    std::string advice;
    bool added = false;
    bool enabled = false;
    /** @brief The most used there; 0 for all. */
    std::size_t threads = 0;
    /** @brief What it lends; 0 when it is not known. */
    std::size_t offeredThreads = 0;
    std::string address;
    std::string variant;
    std::string version;

    /** @brief Threads it helps with; 0 when it is not known. */
    std::size_t UsedThreads() const noexcept;
    ComputerDot Dot() const noexcept;
    /** @brief What its dot means, in a sentence. */
    std::string StateText() const;
};

/** @brief One line of `computers watch --json`. */
struct ComputersSeen final
{
    std::vector<Computer> computers;
    /** @brief Those of this computer, to type on one that does not find it. */
    std::vector<std::string> addresses;
    /** @brief Why nothing can be seen; empty when all is well. */
    std::string problem;

    /** @brief Those added here, in their order. */
    std::vector<Computer> Added() const;
    /** @brief "This computer", "This computer and PC-Salon", "This computer and 2 others": those a training uses. */
    std::string Summary() const;
};

/** @brief Reads a line of `computers watch --json`; nothing for another line or another event. */
std::optional<ComputersSeen> ParseComputersSeen(std::string_view line);

/** @brief How many environments a computer plays. */
struct ComputerPart final
{
    std::string id;
    std::string name;
    std::size_t environments = 0;
};

/** @brief The answer of `computers estimate --json`. */
struct ComputersEstimate final
{
    double speedup = 0.0;
    /** @brief "With PC-Salon: about 1.6x faster." */
    std::string sentence;
    bool needsRandomKey = false;
    /** @brief Why this project cannot be shared; empty otherwise. */
    std::string refused;
    std::vector<ComputerPart> parts;

    /** @brief What to tell the user: why it is refused, else the sentence. */
    std::string const& Text() const noexcept { return refused.empty() ? sentence : refused; }
    /** @brief The first sentence of the text, then why: all that follows it. */
    std::string Headline() const;
    std::string Reasons() const;
    /** @brief Whether this computer plays a part of the work. */
    bool Counts(std::string const& id) const noexcept;
};

std::optional<ComputersEstimate> ParseComputersEstimate(std::string_view line);

/** @brief One computer of checkpoints/computers.json. */
struct ComputerAtWork final
{
    ComputerPart part;
    /** @brief The main one, where the studio runs. */
    bool here = false;
    bool working = false;
    bool lost = false;
    double collectSeconds = 0.0;
    double networkSeconds = 0.0;
    double waitSeconds = 0.0;
};

/** @brief checkpoints/computers.json: how the computers share the training. */
struct ComputersStatus final
{
    std::uint64_t update = 0;
    /** @brief 0 before it is known. */
    double speedup = 0.0;
    /** @brief The last thing that happened, what was done and what to do; empty when all is well. */
    std::string message;
    std::vector<ComputerAtWork> computers;

    /** @brief The first sentence of the message: what happened. */
    std::string Event() const;
    /** @brief The rest of the message: what was done and what to do. */
    std::string EventDetail() const;
    /** @brief "1.6x faster with PC-Salon": what the other computers bring. */
    std::string Headline() const;
    /** @brief "This computer 50 %, PC-Salon 50 %", then who makes the others wait, if one does; empty for one that works alone. */
    std::string Parts() const;
    /** @brief One line per computer: the seconds of the last update it spent playing, sending and waiting. */
    std::string Times() const;
    /** @brief The computer the others wait for, or null when nobody waits long enough to matter. */
    ComputerAtWork const* Slowest() const noexcept;
};

std::optional<ComputersStatus> ParseComputersStatus(std::string_view text);

/** @brief Follows checkpoints/computers.json: looks at it once a second, reads it only when it changed. */
class ComputersStatusFile final
{
public:
    explicit ComputersStatusFile(std::filesystem::path const& checkpoints);
    /** @brief The status now, or null without the file. A file that does not read keeps the last one that did. */
    ComputersStatus const* Read();

private:
    std::filesystem::path file_;
    std::optional<ComputersStatus> status_;
    std::optional<std::filesystem::file_time_type> written_;
    std::optional<std::chrono::steady_clock::time_point> lookedAt_;
};

/** @brief The part of the environments each computer plays, in whole percents that add up to 100; all 0 without environments. */
std::vector<int> Percentages(std::vector<ComputerPart> const& parts);

/** @brief Characters of the code of a computer. */
inline constexpr std::size_t PairingCodeLength = 16;
/** @brief The letters and digits of a code as it was typed or pasted, in capitals: spaces and dashes do not count. */
std::string TypedCode(std::string_view typed);

/** @brief How the next launch uses the other computers. */
enum class ComputersUse : std::uint8_t
{
    /** @brief No other computer is enabled: the command is left as it is. */
    Alone,
    Shared,
    /** @brief Others are enabled, but this training cannot be shared as it is: it runs here, and the studio says so. */
    TrainingNotReady,
};

/**
 * @brief Whether a command is given `--computers`.
 * @param command The word after ppokit-run: "train", "eval", "tune" or "sweep"; no other one is shared.
 * @param enabled Other computers are enabled.
 * @param trainingReady The project trains with PPO or MAPPO, and has one generator per environment.
 */
ComputersUse UseOfComputers(std::string_view command, bool enabled, bool trainingReady) noexcept;

} // namespace ppokit::editor
