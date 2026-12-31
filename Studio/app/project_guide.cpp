// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The steps of a new project and what each one asks.
 */
#include "project_guide.hpp"

#include "form_panel.hpp"
#include "stepper.hpp"
#include "studio_theme.hpp"

#include <algorithm>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief The question of each step. */
constexpr std::array<char const*, ProjectGuide::StepCount> Questions{
    "New project", "What does the agent see?", "What earns points?", "What can the agent do?"};

/** @brief Lines kept for every step: the names of the columns, four rows and the button that adds one. */
constexpr float LinesOfAStep = 6.F;

float StepHeight()
{
    return ImGui::GetFrameHeightWithSpacing() * LinesOfAStep;
}

std::size_t PositionOf(ProjectGuide::Step step) noexcept
{
    return static_cast<std::size_t>(step);
}

} // namespace

ProjectGuide::ProjectGuide(std::filesystem::path const& projects) : place_(projects)
{
}

void ProjectGuide::Open()
{
    // Another project may have taken the name since.
    Show(std::min(step_, FirstToComplete()));
}

void ProjectGuide::Forget()
{
    place_.ForgetName();
    rows_ = EmptyRows();
    step_ = Step::Project;
}

ProjectGuide::RowsOfSteps ProjectGuide::EmptyRows()
{
    return {TaskRows(editor::TaskSection::Observation), TaskRows(editor::TaskSection::Reward), TaskRows(editor::TaskSection::Action)};
}

void ProjectGuide::Show(Step step)
{
    step_ = step;
    if (step == Step::Project) place_.Focus();
    else Rows(step).Focus();
}

std::string ProjectGuide::Problem(Step step) const
{
    return step == Step::Project ? place_.Problem() : Rows(step).Problem();
}

std::size_t ProjectGuide::Reachable() const
{
    std::size_t complete = 0;
    while (complete < StepCount && Problem(static_cast<Step>(complete)).empty()) ++complete;
    return complete == StepCount ? StepCount : complete + 1;
}

ProjectGuide::Step ProjectGuide::FirstToComplete() const
{
    return static_cast<Step>(Reachable() - 1);
}

bool ProjectGuide::GoTo(Step step)
{
    if (PositionOf(step) >= Reachable()) return false;
    Show(step);
    return true;
}

std::optional<GuidedProject> ProjectGuide::Project() const
{
    for (std::size_t step = 0; step < StepCount; ++step)
        if (!Problem(static_cast<Step>(step)).empty()) return std::nullopt;
    editor::TaskDraft draft;
    for (TaskRows const& rows : rows_) rows.AddTo(draft);
    return GuidedProject{place_.Name(), place_.Parent(), editor::DraftTaskText(draft, place_.Name())};
}

float ProjectGuide::Height()
{
    return FormFrameHeight() + StepperHeight() + StepHeight();
}

ProjectGuide::Answer ProjectGuide::Draw(float width)
{
    static std::vector<std::string> const Names{"Project", "Observations", "Rewards", "Actions"};
    std::size_t const shown = PositionOf(step_);
    BeginForm("guide", Questions[shown], width);
    if (auto const step = Stepper(Names, shown, Reachable())) Show(static_cast<Step>(*step));
    float const top = ImGui::GetCursorPosY();
    bool entered = false;
    if (step_ == Step::Project) entered = place_.Draw();
    else Rows(step_).Draw();
    // A short step takes the same room as the others: the buttons stay where they are from one to the next.
    ImGui::Dummy(ImVec2(0.F, std::max(0.F, top + StepHeight() - ImGui::GetCursorPosY())));
    bool const last = step_ == Step::Actions;
    // Create writes what every step says, Next only leaves this one.
    std::string const problem = Problem(last ? FirstToComplete() : step_);
    char const* const done = last ? "Write the project, with its C++ files to fill in, and open it." : nullptr;
    FormAnswer const answer = FormButtons({last ? "Create" : "Next", last ? StudioIcon::New : StudioIcon::Folded,
        problem.empty() ? done : problem.c_str(), problem.empty()},
        step_ != Step::Project ? FormOther{"Back"} : FormOther{});
    EndForm();
    if (answer == FormAnswer::Cancel) return Answer::Cancel;
    if (answer == FormAnswer::Other) Show(static_cast<Step>(PositionOf(step_) - 1));
    else if ((answer == FormAnswer::Accept || entered) && problem.empty())
    {
        if (last) return Answer::Create;
        Show(static_cast<Step>(PositionOf(step_) + 1));
    }
    return Answer::None;
}

} // namespace ppokit::studio
