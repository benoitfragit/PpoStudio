// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Progress > Compare: the run beside the one of another project.
 */
#include "training_dashboard_view.hpp"

#include "file_dialogs.hpp"
#include "plot_curve.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/schema/project.hpp"

#include <imgui.h>

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace ppokit::studio {
namespace {

/** @brief Width of the field of the suite, in font sizes: the folder takes the rest of the line. */
constexpr float SuiteFieldInEms = 14.F;
constexpr char CompareLabel[] = "Compare";

} // namespace

void TrainingDashboardView::DrawCompare()
{
    BeginCard("reference", "Compare with another project", nullptr,
        "A is the other project, B the run of this page. The comparison is made once: compare again after more updates.");
    if (DrawReference()) CompareWithReference();
    if (!comparisonError_.empty()) StatusLine(editor::Health::Watch, "Nothing to compare.", comparisonError_.c_str());
    EndCard();
    if (comparison_ && error_.empty())
    {
        DrawComparison(*comparison_);
        return;
    }
    BeginCard("no-comparison");
    EmptyState(StudioIcon::Curve, "Nothing compared yet", "Give the folder of another trained project.");
    EndCard();
}

bool TrainingDashboardView::DrawReference()
{
    bool const browse = NativeDialogsAvailable();
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const fields = ImGui::GetContentRegionAvail().x - ButtonWidth(CompareLabel) - spacing * (browse ? 3.F : 2.F)
        - (browse ? ImGui::GetFrameHeight() : 0.F);
    float const suite = std::min(ImGui::GetFontSize() * SuiteFieldInEms, fields * 0.4F);
    auto const input = [this](char const* label, char const* hint, auto& buffer, float width) {
        ImGui::SetNextItemWidth(width);
        bool const entered = ImGui::InputTextWithHint(label, hint, buffer.data(), buffer.size(), ImGuiInputTextFlags_EnterReturnsTrue);
        if (ImGui::IsItemEdited()) ForgetComparison();
        return entered;
    };
    bool const projectEntered = input("##reference", "Folder of the other project", referenceProject_, fields - suite);
    if (browse)
    {
        ImGui::SameLine();
        if (IconButton("choose-reference", StudioIcon::Open, "Choose the folder."))
        {
            if (auto const folder = PickFolder(project_ ? project_->root.parent_path() : path_.parent_path(), L"Project to compare with"))
            {
                std::string const path = folder->u8string();
                if (path.size() < referenceProject_.size())
                {
                    std::copy_n(path.c_str(), path.size() + 1, referenceProject_.begin());
                    ForgetComparison();
                }
            }
        }
    }
    ImGui::SameLine();
    bool const suiteEntered = input("##suite", "Test suite (optional)", comparisonSuite_, suite);
    ItemTooltip("Compares the results of this suite of Evaluation too.");
    bool const ready = referenceProject_.front() != '\0' && error_.empty();
    ImGui::SameLine();
    ImGui::BeginDisabled(!ready);
    bool const compare = ImGui::Button(CompareLabel);
    ImGui::EndDisabled();
    ItemTooltip(ready ? "Reads the training of the other project beside this one." : "Give the folder of the other project first.");
    return ready && (compare || projectEntered || suiteEntered);
}

void TrainingDashboardView::ForgetComparison()
{
    comparison_.reset();
    comparisonError_.clear();
    auditText_.clear();
    discardAudit_ = true;
}

void TrainingDashboardView::CompareWithReference()
{
    ForgetComparison();
    try
    {
        auto const project = schema::LoadProject(editor::TypedPath(referenceProject_.data()));
        if (!std::filesystem::is_regular_file(project.Journal()))
            throw std::runtime_error("This project has no training yet.");
        auto const reference = runtime::LoadRunLog(project.Journal());
        comparison_ = editor::CompareRuns(reference, *log_, project.Checkpoints(), checkpoints_, comparisonSuite_.data());
    }
    catch (std::exception const& failure)
    {
        comparisonError_ = failure.what();
    }
}

void TrainingDashboardView::DrawComparison(editor::RunComparison const& comparison)
{
    if (!comparison.messages.empty())
    {
        BeginCard("comparison", "What the comparison says");
        for (std::string const& message : comparison.messages) ImGui::TextWrapped("%s", message.c_str());
        EndCard();
    }
    int index = 0;
    for (auto const& curve : comparison.curves)
    {
        ImGui::PushID(index++);
        BeginCard("curve", curve.a.label.c_str());
        if (BeginCurvePlot("##comparison", {CurveHeightInEms, true, false}))
        {
            // A missing value leaves its gap, and a lone point is seen.
            PlotCurve("A", curve.a, ImPlotLineFlags_None, ImPlotMarker_Circle);
            PlotCurve("B", curve.b, ImPlotLineFlags_None, ImPlotMarker_Square);
            EndCurvePlot();
        }
        EndCard();
        ImGui::PopID();
    }
}

} // namespace ppokit::studio
