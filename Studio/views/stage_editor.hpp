// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/stage_editor.hpp
 * @brief The controls that build a curriculum on its page: stages added, copied, moved, removed and named, the values a
 *        stage sets, what passes it, and the replay of former stages (ppokit/editor/curriculum_stages.hpp).
 * @details Each control asks for one edit; the page takes it with TakeEdit once it is drawn. Drawing needs a current
 * ImGui context, nothing else.
 */
#pragma once

#include "ppokit/editor/curriculum_stages.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief The curriculum shown and what its stages may use. */
struct StageContext final
{
    editor::SettingsJson const& document;
    schema::TaskSchema const& task;
    /** @brief Names of the evaluation suites that run during the training. */
    std::vector<std::string> const& suites;
    std::size_t stage = 0;
};

/** @brief A curriculum changed, or why it cannot be. */
struct StageEdit final
{
    editor::SettingsJson document;
    /** @brief The stage to show from now on. */
    std::size_t stage = 0;
    std::string problem;
};

class StageEditor final
{
public:
    /** @brief "+ Stage", after the row of stages. */
    void DrawAdd(StageContext const& context);
    /** @brief The name of the stage, its place, "Copy" and "Remove". */
    void DrawIdentity(StageContext const& context);
    /** @brief What passes the stage: its episodes, an evaluation or updates, and on which metric. */
    void DrawRule(StageContext const& context);
    /** @brief A name of the task as a list; false when the value is not one: the caller draws it. */
    bool DrawChoice(StageContext const& context, std::string const& key);
    /** @brief After a value of the stage: one number or a range, and the button that removes it. */
    void DrawValueActions(StageContext const& context, std::string const& key);
    /** @brief The values of task.json "scenario" the stage does not set yet. */
    void DrawAddValue(StageContext const& context);
    /** @brief The blocks each former stage gets while this one is learned. */
    void DrawShares(StageContext const& context);
    /** @brief The replay of former stages, for every stage. */
    void DrawRehearsal(StageContext const& context);

    /** @brief What the user asked for since the last call. */
    std::optional<StageEdit> TakeEdit();

    /** @brief The middle of a control drawn last ("add", "copy", "remove"...), for the tests; (0, 0) when not drawn. */
    ImVec2 Center(std::string const& control) const;

private:
    void Ask(StageContext const& context, std::size_t shown, std::function<editor::SettingsJson()> const& change);
    void Note(char const* control);

    std::optional<StageEdit> asked_;
    std::array<char, 128> name_{};
    /** @brief The name in the file that name_ was filled with. */
    std::string named_;
    std::map<std::string, ImVec2> centers_;
};

} // namespace ppokit::studio
