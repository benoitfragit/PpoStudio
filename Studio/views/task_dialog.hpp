// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/task_edit.hpp"

#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief The same selector on an action row and in its editor. */
bool TaskActionSelector(schema::ActionHead& head);

/** @brief Name the models affected by a structural edit, including a change of mapping. */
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
    bool DrawFields(schema::TaskSchema const& task);
    bool DrawNames(schema::TaskSchema const& task);
    void DrawConfirmation(schema::Project const& project) const;
    Result Apply(schema::Project const& project, editor::FileTexts const& projectOnDisk);

    editor::TaskEdit entry_;
    std::string before_;
    std::string title_;
    std::string error_;
    std::string capacity_, features_, choices_, lower_, upper_, weight_;
    std::vector<std::string> hiddenNames_;
    std::optional<std::size_t> removing_;
    bool fixedFields_ = false;
    bool originallyUnmasked_ = false;
    bool opening_ = true;
    bool confirming_ = false;
    bool focusNew_ = false;
    bool selectorOpen_ = false;
};

} // namespace ppokit::studio
