// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The settings of an evaluation suite: a name in the first column, a sentence with blanks in the second.
 * @details Its name, the episodes played (seeds, episodes per seed), the conditions to pass, one per line (a metric among
 * the built-in ones and the episode metrics of task.json, "is at least" or "is at most", a threshold), whether the suite
 * runs every N updates during training and the further conditions for the training to be finished, then whether the
 * best agent that passes is kept, and the ordered criteria that say which one is the best. What is wrong is said beside
 * the name, or under the last line: a message moves no field.
 */
#pragma once

#include "ppokit/editor/evaluation_document.hpp"

#include <imgui.h>

#include <cstddef>
#include <string>
#include <vector>

namespace ppokit::studio {

class SuiteSettings final
{
public:
    /** @param document The suites, edited in place; it outlives this object. */
    explicit SuiteSettings(editor::EvaluationDocument& document) : document_(document) {}

    /**
     * @brief Draws the settings of a suite in a card.
     * @return True when the metrics of the task were asked for: they are on another page.
     */
    bool Draw(std::size_t suite);

    /** @brief What is wrong with the name of a suite, in a few words; empty for nothing. */
    std::string NameProblem(std::size_t suite) const;
    /** @brief What keeps a suite from being saved, its name first; empty for nothing. */
    std::string Problem(std::size_t suite) const;

    /** @brief Where the last frame drew its fields, in screen coordinates: the tests click there. */
    struct Hotspots final
    {
        ImVec2 name;
        ImVec2 addCondition;
        ImVec2 removeCondition;
        ImVec2 duringTraining;
        ImVec2 keepBest;
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    void DrawName(std::size_t suite);
    void DrawEpisodes(editor::EditableSuite& suite) const;
    void DrawGates(editor::EditableSuite& suite);
    void DrawTraining(editor::EditableSuite& suite);
    void DrawBest(editor::EditableSuite& suite);
    /** @brief The criteria the box "Keep as BEST" starts with: those it had when it was unchecked, else one on what the suite asks. */
    std::vector<editor::EditableRank> CriteriaToKeep(editor::EditableSuite const& suite) const;
    /** @brief A line per condition under the name `label` ("and" from the second one on), then "+ Add a condition". */
    void DrawConditions(char const* label, std::vector<editor::EditableGate>& conditions);
    /** @brief One condition: metric, comparison, threshold and its bin. @return True when the bin was clicked. */
    bool DrawCondition(editor::EditableGate& condition, bool first);
    /** @brief One criterion: metric, what is better, its place and its bin. */
    void DrawCriterion(std::vector<editor::EditableRank>& ranking, std::size_t index, std::size_t& removed);
    /** @brief A list of the metrics, `width` pixels wide. */
    void MetricChoice(std::string& metric, float width) const;

    /** @brief The criteria of the box "Keep as BEST" last unchecked, and the name of its suite. */
    struct UncheckedBest final
    {
        std::string suite;
        std::vector<editor::EditableRank> ranking;
    };

    editor::EvaluationDocument& document_;
    bool metricsAsked_ = false;
    UncheckedBest unchecked_;
    Hotspots hotspots_;
};

} // namespace ppokit::studio
