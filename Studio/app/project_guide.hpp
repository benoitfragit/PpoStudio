// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "New project": a game of one's own, one question at a time: its name, what the agent sees, what earns
 *        points and what it can do.
 * @details Nothing is written before Create: Cancel leaves no trace, and the guide opened again still holds what was typed.
 */
#pragma once

#include "project_place.hpp"
#include "task_rows.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace ppokit::studio {

/** @brief The project the guide asks for. */
struct GuidedProject final
{
    std::string name;
    /** @brief The folder it is created in. */
    std::filesystem::path parent;
    /** @brief Its task.json: the observations, the rewards and the actions typed. */
    std::string task;
};

class ProjectGuide final
{
public:
    /** @param projects Folder proposed for the project; empty for the current one. */
    explicit ProjectGuide(std::filesystem::path const& projects = {});

    enum class Step : std::size_t
    {
        Project,
        Observations,
        Rewards,
        Actions,
    };
    static constexpr std::size_t StepCount = 4;

    /** @brief The guide opens where it was left, or on a step before that now misses something. */
    void Open();
    /** @brief The project now exists: the next one starts from nothing. */
    void Forget();

    Step Shown() const noexcept { return step_; }
    /** @brief Shows `step`, unless a step before it still misses something. */
    bool GoTo(Step step);

    ProjectPlace& Place() noexcept { return place_; }
    /** @brief The rows of a step; those of the observations for the first one, which has none. */
    TaskRows& Rows(Step step) noexcept { return rows_[RowsAt(step)]; }
    TaskRows const& Rows(Step step) const noexcept { return rows_[RowsAt(step)]; }

    /** @brief The project described; nothing while a step misses something. */
    std::optional<GuidedProject> Project() const;

    /** @brief What the user asked of the guide in this frame. */
    enum class Answer
    {
        None,
        /** @brief Create the project (Project). */
        Create,
        Cancel,
    };
    Answer Draw(float width);
    /** @brief Height kept for the guide, in pixels: the same at every step, so that it stays in place. It grows down after four rows. */
    static float Height();

private:
    /** @brief The rows of the steps that have some, in order. */
    using RowsOfSteps = std::array<TaskRows, StepCount - 1>;
    static RowsOfSteps EmptyRows();
    static constexpr std::size_t RowsAt(Step step) noexcept
    {
        return step == Step::Project ? 0 : static_cast<std::size_t>(step) - 1;
    }
    /** @brief What `step` still misses, as a short instruction; empty when nothing. */
    std::string Problem(Step step) const;
    /** @brief Steps that can be shown: those complete, and the one after them. */
    std::size_t Reachable() const;
    /** @brief The first step that misses something; the last one when none does. */
    Step FirstToComplete() const;
    void Show(Step step);

    ProjectPlace place_;
    RowsOfSteps rows_ = EmptyRows();
    Step step_ = Step::Project;
};

} // namespace ppokit::studio
