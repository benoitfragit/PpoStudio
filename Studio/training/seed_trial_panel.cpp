// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/seed_trial_panel.cpp
 * @brief Implementation of the "Try one change on several seeds" section (studio/seed_trial_panel.hpp).
 */
#include "seed_trial_panel.hpp"

#include "studio_theme.hpp"
#include "train_settings_view.hpp"
#include "view_layout.hpp"

#include <imgui_internal.h> // Scrolls the page that holds the column: the public header only scrolls the column.

#include <algorithm>
#include <cmath>

namespace ppokit::studio {
namespace {

constexpr float FieldWidthInEms = 12.F;
constexpr float ProgressBarWidthInEms = 16.F;
constexpr int MostSeeds = 100;
constexpr int MostUpdates = 1000000;
/** @brief Frames before the page knows the height of a form just opened: its column, then the page around it. */
constexpr int FramesToSettle = 3;
constexpr char WhatItDoes[] =
    "One training proves little: another seed can say the opposite. This trains the current value and another one on "
    "the same seeds, then says whether the difference is more than luck. Your settings do not change.";

ImVec2 LastItemCenter()
{
    ImVec2 const from = ImGui::GetItemRectMin();
    ImVec2 const to = ImGui::GetItemRectMax();
    return {0.5F * (from.x + to.x), 0.5F * (from.y + to.y)};
}

/** @brief A value worth trying first: twice the current one, or the other choice, within the range. */
double Suggested(core::PpoParameter parameter, double current)
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    if (spec.choices != nullptr) return current == 0.0 ? 1.0 : 0.0;
    if (parameter == core::PpoParameter::EntropyCoefficient && current == 0.0) return 0.01;
    // Values close to 1 set a horizon: a longer one, not twice the number.
    if (parameter == core::PpoParameter::Gamma || parameter == core::PpoParameter::Lambda)
        return std::round((1.0 - (1.0 - current) / 3.0) * 10000.0) / 10000.0;
    if (current == 0.0) return current;
    return 2.0 * current <= spec.maximum ? 2.0 * current : current;
}

void WholeNumber(char const* id, int& value, int most)
{
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * FieldWidthInEms);
    ImGui::InputInt(id, &value, 1, 10);
    value = std::clamp(value, 1, most);
}

bool TimesSuite(TuneContext const& context, std::string const& suite)
{
    return context.speedSuites.count(suite) != 0;
}

} // namespace

void SeedTrialPanel::SetTrial(editor::SeedTrial trial)
{
    trial_ = std::move(trial);
    chosen_ = true;
    open_ = true;
}

std::optional<SeedTrialAction> SeedTrialPanel::Draw(TuneContext const& context, core::PpoParameterValues const& values,
    std::vector<core::PpoParameter> const& offered)
{
    // Read again when the page comes back: the project may have changed on another one.
    int const frame = ImGui::GetFrameCount();
    if (!read_ || frame > lastFrame_ + 1)
    {
        result_ = editor::ReadLastSeedTrial(checkpoints_, inputs_);
        read_ = true;
    }
    lastFrame_ = frame;
    hotspots_ = Hotspots{};
    std::optional<SeedTrialAction> action;
    ImGui::PushID("seed-trial");
    // At rest the button says it all; a title only opens a form, a trial in progress or its result.
    if (open_ || context.tryingChange || result_.state != editor::SeedTrialResult::State::None)
        SectionHeader("Try a change on several seeds");
    if (context.tryingChange)
    {
        auto const progress = context.console != nullptr ? editor::ParseSeedTrialProgress(*context.console)
                                                         : editor::SeedTrialProgress{};
        std::string const text = progress.total == 0 ? "Trying: the program is starting."
            : "Trying: " + std::to_string(progress.done) + " of " + std::to_string(progress.total) + " trainings done.";
        StatusLine(editor::Health::Good, text.c_str());
        ThinBar(progress.total == 0 ? 0.F : static_cast<float>(progress.done) / static_cast<float>(progress.total),
            ImGui::GetFontSize() * ProgressBarWidthInEms);
        ImGui::PopID();
        return action;
    }
    action = DrawResult(context, values);
    if (action == std::optional<SeedTrialAction>(SeedTrialAction::Start))
    {
        ImGui::PopID();
        return action;
    }
    if (!open_)
    {
        open_ = ImGui::Button("Try a change...");
        if (open_) reveal_ = FramesToSettle;
        hotspots_.open = LastItemCenter();
        ItemTooltip(WhatItDoes);
        ImGui::PopID();
        return action;
    }
    if (std::find(offered.begin(), offered.end(), trial_.parameter) == offered.end() && !offered.empty())
    {
        trial_.parameter = offered.front();
        chosen_ = false;
    }
    trial_.current = values[trial_.parameter];
    if (!chosen_)
    {
        trial_.tried = Suggested(trial_.parameter, trial_.current);
        chosen_ = true;
    }
    if (std::find(context.suites.begin(), context.suites.end(), trial_.suite) == context.suites.end())
        trial_.suite = context.suites.empty() ? std::string{} : context.suites.front();
    if (!TimesSuite(context, trial_.suite)) trial_.speed = false;
    ImVec2 const top = ImGui::GetCursorScreenPos();
    DrawFields(context, offered);
    auto const timed = context.speedSuites.find(trial_.suite);
    trial_.suiteInterval = timed == context.speedSuites.end() ? 0 : timed->second;
    if (DrawStart(context))
    {
        trial_.firstSeed = result_.unusedSeed;
        action = SeedTrialAction::Start;
    }
    if (reveal_ > 0)
    {
        --reveal_;
        ImGui::ScrollToRect(ImGui::GetCurrentWindow(), ImRect(top, ImGui::GetItemRectMax()), ImGuiScrollFlags_KeepVisibleEdgeY);
    }
    ImGui::PopID();
    return action;
}

void SeedTrialPanel::DrawFields(TuneContext const& context, std::vector<core::PpoParameter> const& offered)
{
    if (!BeginSettings("trial")) return;
    float const width = ImGui::GetFontSize() * FieldWidthInEms;
    SettingLabel("Setting", "The one thing that changes.");
    ImGui::SetNextItemWidth(width);
    if (ImGui::BeginCombo("##setting", TrainSettingsView::Label(trial_.parameter)))
    {
        for (core::PpoParameter const parameter : offered)
        {
            if (ImGui::Selectable((std::string(TrainSettingsView::Label(parameter)) + "##" + core::SpecOf(parameter).name).c_str(),
                    parameter == trial_.parameter)
                && parameter != trial_.parameter)
            {
                trial_.parameter = parameter;
                chosen_ = false;
            }
        }
        ImGui::EndCombo();
    }
    SettingState(SettingMark::None);

    std::string const now = "now " + editor::SeedTrialValue(trial_.parameter, trial_.current);
    SettingLabel("Value to try", "Compared with the current value.");
    (void)TrainSettingsView::DrawValue(core::SpecOf(trial_.parameter), trial_.tried);
    SettingState(SettingMark::None, now.c_str());

    SettingLabel("Seeds", "Trainings per value. At least 6; more seeds show smaller differences.");
    int seeds = static_cast<int>(trial_.seeds);
    WholeNumber("##seeds", seeds, MostSeeds);
    trial_.seeds = static_cast<std::size_t>(seeds);
    SettingState(SettingMark::None);

    SettingLabel("Updates", "Length of each training: enough for the current value to learn.");
    int updates = static_cast<int>(std::min<std::uint64_t>(trial_.updates, MostUpdates));
    WholeNumber("##updates", updates, MostUpdates);
    trial_.updates = static_cast<std::uint64_t>(updates);
    SettingState(SettingMark::None);

    if (context.suites.size() > 1)
    {
        SettingLabel("Scored on", "The evaluation suite that gives the scores. Keep the confirmation suite for the final check.");
        ImGui::SetNextItemWidth(width);
        if (ImGui::BeginCombo("##suite", trial_.suite.c_str()))
        {
            for (std::string const& suite : context.suites)
                if (ImGui::Selectable(suite.c_str(), suite == trial_.suite)) trial_.suite = suite;
            ImGui::EndCombo();
        }
        SettingState(SettingMark::None);
    }
    if (TimesSuite(context, trial_.suite))
    {
        SettingLabel("Compare", "How good the agent is after these updates, or how soon it first passes the suite. Give enough updates "
                               "for most trainings to pass.");
        ImGui::SetNextItemWidth(width);
        if (ImGui::BeginCombo("##compare", trial_.speed ? "how soon it passes" : "score at the end"))
        {
            if (ImGui::Selectable("score at the end", !trial_.speed)) trial_.speed = false;
            if (ImGui::Selectable("how soon it passes", trial_.speed)) trial_.speed = true;
            ImGui::EndCombo();
        }
        SettingState(SettingMark::None);
    }
    EndSettings();
}

bool SeedTrialPanel::DrawStart(TuneContext const& context)
{
    std::string blocked;
    if (!context.runner) blocked = "The trial is made by ppokit-run: this project trains with its own program.";
    else if (!context.idle) blocked = "A program is running: the trial can start when it has ended.";
    else blocked = editor::SeedTrialProblem(trial_);
    std::string const label = "Try it on " + std::to_string(trial_.seeds) + (trial_.seeds == 1 ? " seed" : " seeds");
    ImGui::BeginDisabled(!blocked.empty());
    bool const clicked = AccentButton((label + "###start").c_str());
    ImGui::EndDisabled();
    hotspots_.start = LastItemCenter();
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) open_ = false;
    hotspots_.cancel = LastItemCenter();
    std::string const cost = std::to_string(2 * trial_.seeds) + " trainings of " + std::to_string(trial_.updates) + " updates.";
    MutedWrapped(blocked.empty() ? cost.c_str() : blocked.c_str());
    return clicked;
}

std::optional<SeedTrialAction> SeedTrialPanel::DrawResult(TuneContext const& context, core::PpoParameterValues const& values)
{
    using State = editor::SeedTrialResult::State;
    if (result_.state == State::None) return std::nullopt;
    auto const text = editor::DescribeSeedTrial(result_, TrainSettingsView::Label(result_.trial.parameter));
    bool const verdict = result_.state == State::Better || result_.state == State::Worse || result_.state == State::NoDifference;
    bool const lost = result_.earlier == State::Better && result_.state != State::Better;
    StatusLine(verdict && !lost && !result_.outdated ? editor::Health::Good : editor::Health::Watch, text.headline.c_str(), text.detail.c_str());
    if (DrawConfirm(context, values)) return SeedTrialAction::Start;
    if (result_.state != State::Better || result_.outdated || values[result_.trial.parameter] == result_.trial.tried)
        return std::nullopt;
    // Beside Confirm, unless the reason that blocks it is written below.
    if (hotspots_.confirm.x > 0.F && !context.unsaved && values[result_.trial.parameter] == result_.trial.current) ImGui::SameLine();
    ImGui::BeginDisabled(!context.idle);
    std::string const label = "Use " + editor::SeedTrialValue(result_.trial.parameter, result_.trial.tried);
    bool const clicked = ImGui::Button((label + "###use").c_str());
    ImGui::EndDisabled();
    hotspots_.use = LastItemCenter();
    ItemTooltip("Puts the value in the settings. Save keeps it; Ctrl+Z takes it back.");
    return clicked ? std::optional<SeedTrialAction>(SeedTrialAction::UseValue) : std::nullopt;
}

bool SeedTrialPanel::DrawConfirm(TuneContext const& context, core::PpoParameterValues const& values)
{
    std::optional<editor::SeedTrial> const next = editor::ConfirmationTrial(result_);
    if (!next || !context.runner
        || std::find(context.suites.begin(), context.suites.end(), next->suite) == context.suites.end())
        return false;
    if (next->speed && !TimesSuite(context, next->suite)) return false;
    // The same question only: the current value is the one compared, and nothing else changes.
    std::string blocked;
    if (values[next->parameter] != next->current)
        blocked = "To confirm, set " + std::string(TrainSettingsView::Label(next->parameter)) + " back to "
            + editor::SeedTrialValue(next->parameter, next->current) + " and save: the trial compares both values again.";
    else if (context.unsaved)
        blocked = "Save or revert your changes first: a confirmation repeats the trial with the same settings.";
    ImGui::BeginDisabled(!context.idle || !blocked.empty());
    std::string const label = "Confirm on " + std::to_string(next->seeds) + " new seeds";
    bool const clicked = AccentButton((label + "###confirm").c_str());
    ImGui::EndDisabled();
    hotspots_.confirm = LastItemCenter();
    std::string const help = "The same comparison on seeds " + std::to_string(next->firstSeed) + " to "
        + std::to_string(next->firstSeed + next->seeds - 1) + ", which no trial used: "
        + std::to_string(2 * next->seeds) + " trainings of " + std::to_string(next->updates) + " updates.";
    ItemTooltip(help.c_str());
    if (!blocked.empty()) MutedWrapped(blocked.c_str());
    if (clicked)
    {
        trial_ = *next;
        chosen_ = true;
    }
    return clicked;
}

} // namespace ppokit::studio
