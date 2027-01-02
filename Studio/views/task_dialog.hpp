// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The dialog that adds, edits or deletes one entry of the task, and what the questions about the task share.
 * @details Its fields have the words and the order of the guide of a new project: Name, Kind, Values, Weight.
 */
#pragma once

#include "ppokit/editor/task_edit.hpp"

#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/**
 * @brief The selector of the kind of an action, on its line and in its editor.
 * @param blocked Why it cannot change, its tooltip; null when it can.
 */
bool TaskActionSelector(schema::ActionHead& head, char const* blocked = nullptr);

/** @brief One line on the saved models a change of the task makes useless, their names in its tooltip; nothing without any. */
void DrawTaskModelImpact(schema::Project const& project);

/** @brief Own the draft and the original bytes until Cancel or a successful save. */
class TaskDialog final
{
public:
    TaskDialog(editor::TaskEdit entry, std::string text);
    enum class Result { Editing, Cancelled, Saved };
    Result Draw(schema::Project const& project, schema::TaskSchema const& task,
        editor::FileTexts const& projectOnDisk, char const* blocked);
    editor::TaskEdit const& Entry() const { return entry_; }

private:
    /** @brief The title of the step shown: the entry, or the question about it. */
    std::string Title() const;
    void Open(schema::TaskSchema const& task);
    /** @brief The fields of the entry. @return What keeps it from being saved, as a short instruction; empty when nothing does. */
    std::string DrawFields(schema::TaskSchema const& task);
    std::string DrawName(schema::TaskSchema const& task);
    std::string DrawReward();
    std::string DrawAction();
    std::string DrawObservation();
    /** @brief The names of the values, a line each. */
    std::string DrawNames(schema::TaskSchema const& task);
    std::string DrawPresence();
    /** @brief Why the bin of a value is dimmed; null when it is not. */
    char const* KeepsName(std::size_t row) const;
    void DrawConfirmation(schema::Project const& project) const;
    Result Apply(schema::Project const& project, editor::FileTexts const& projectOnDisk);

    editor::TaskEdit entry_;
    std::string before_;
    std::string error_;
    std::string capacity_, features_, choices_, lower_, upper_, weight_;
    std::vector<std::string> hiddenNames_;
    bool fixedFields_ = false;
    bool originallyUnmasked_ = false;
    bool opening_ = true;
    bool confirming_ = false;
    bool normalizationOnly_ = false;
    /** @brief Whether something was typed: what is missing is said from then on. */
    bool touched_ = false;
    bool focusFirst_ = true;
    bool focusNew_ = false;
};

} // namespace ppokit::studio
