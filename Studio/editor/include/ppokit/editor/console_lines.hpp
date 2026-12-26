// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/console_lines.hpp
 * @brief What a line of the console is about: an evaluation, a warning, good news.
 * @details The studio shows what the launched program writes. The program is not known in
 * advance, so the lines are sorted by the words they use: rules of thumb that say where to
 * look, tested on what ppokit-run writes. No GUI: the studio filters and colors, the tests
 * check the sorting.
 */
#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ppokit::editor {

/** @brief What one line of the console is about. A line may be several things at once. */
struct ConsoleLine final
{
    /** @brief Written by the studio itself: the command it started ("> ...") or its end ("< exit code 0"). */
    bool command = false;
    /** @brief About an evaluation campaign or the BEST policy. */
    bool evaluation = false;
    /** @brief A warning, an error or a refusal; also a program that ended with a failure code. */
    bool warning = false;
    /** @brief Good news to see at a glance: a campaign that passed, a policy promoted to BEST. */
    bool good = false;
};

/**
 * @brief Sorts one line of the console.
 * @param line The line, without its end of line.
 * @return What the line is about.
 */
ConsoleLine ClassifyConsoleLine(std::string_view line) noexcept;

/**
 * @brief Whether a line contains a text searched, whatever the case.
 * @param line The line.
 * @param search The text typed in the search field; empty matches every line.
 * @return True when `line` contains `search`.
 */
bool ConsoleLineContains(std::string_view line, std::string_view search) noexcept;

/** @brief What the console lists: every line, those about evaluations, or the warnings. */
enum class ConsoleFilter
{
    All,
    Evaluations,
    Warnings,
};

/**
 * @brief The lines of the console and those each filter shows.
 * @details Each line is sorted once, when Shown first needs it, and searched once per text searched:
 * a page that asks at every frame costs nothing while the program is silent.
 */
class ConsoleLog final
{
public:
    /** @param capacity Lines kept by Trim. */
    explicit ConsoleLog(std::size_t capacity) : capacity_(capacity) {}

    std::vector<std::string> const& Lines() const noexcept { return lines_; }
    void Add(std::string line) { lines_.push_back(std::move(line)); }
    /** @brief Drops the oldest lines beyond the capacity. */
    void Trim();
    void Clear();

    /**
     * @brief The lines a filter shows.
     * @param filter The tab chosen.
     * @param search Text the lines contain, whatever the case; empty for every line.
     * @return Positions in Lines(), in order; valid until the next call of a member that is not const, or of Shown.
     */
    std::vector<std::size_t> const& Shown(ConsoleFilter filter, std::string_view search) const;

private:
    std::size_t capacity_;
    std::vector<std::string> lines_;
    /** @brief The text shown_ was searched with, the lines it covers, and what each filter shows of them. */
    mutable std::string search_;
    mutable std::size_t sorted_ = 0;
    mutable std::array<std::vector<std::size_t>, 3> shown_;
};

} // namespace ppokit::editor
