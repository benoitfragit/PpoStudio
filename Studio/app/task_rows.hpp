// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief One list of a task being typed: its observations, its rewards or its actions, one row each.
 */
#pragma once

#include "ppokit/editor/task_draft.hpp"

#include <imgui.h>

#include <array>
#include <string>
#include <vector>

namespace ppokit::studio {

class TaskRows final
{
public:
    /** @param section What the rows are; the list starts with one empty row. */
    explicit TaskRows(editor::TaskSection section);

    /** @brief One row as it is typed. */
    struct Row final
    {
        std::array<char, 48> name{};
        /** @brief The names of its values, separated by commas: an observation, and an action that is not a choice. Empty: one value named like the row. */
        std::array<char, 512> values{};
        double weight = 1.0;
        schema::ActionHead head = schema::ActionHead::Gaussian;
        int choices = 3;
        /** @brief What is wrong with the row; empty when it can be written or is still as it was added. */
        std::string problem;
    };

    /** @brief Replaces the rows, as typing them does. */
    void Fill(std::vector<Row> rows);
    std::vector<Row> const& Rows() const noexcept { return rows_; }

    /** @brief The entries typed; a row still as it was added is left out. */
    void AddTo(editor::TaskDraft& draft) const;
    /** @brief What keeps the list from being used, as a short instruction; empty when nothing does. */
    std::string Problem() const;

    /** @brief Gives the keyboard to the row that waits to be typed, if there is one, at the next frame. */
    void Focus() noexcept { focus_ = true; }
    /** @brief Draws the rows and the button that adds one. */
    void Draw();
    /** @brief Middle of the button that adds a row, in screen coordinates. */
    ImVec2 AddCenter() const noexcept { return addCenter_; }
    /** @brief Middle of the Kind of the last row, in screen coordinates; (-1, -1) for rows that have none. */
    ImVec2 KindCenter() const noexcept { return kindCenter_; }

private:
    bool DrawRow(Row& row, bool focus);
    bool DrawValues(Row& row, bool focus);
    /** @brief Looks at every row again: one that changes may free or take the name of another. */
    void Check();

    editor::TaskSection section_;
    std::vector<Row> rows_;
    bool focus_ = false;
    /** @brief One more row was asked for: it is there, with the keyboard, at the next frame. */
    bool add_ = false;
    ImVec2 addCenter_{-1.F, -1.F};
    ImVec2 kindCenter_{-1.F, -1.F};
};

} // namespace ppokit::studio
