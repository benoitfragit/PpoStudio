// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of "Try a change..." (seed_trial_panel.hpp).
 */
#include "seed_trial_panel.hpp"

#include "form_panel.hpp"
#include "step_field.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "train_settings_view.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <algorithm>
#include <cmath>

namespace ppokit::studio {
namespace {

/** @brief The button that opens the dialog, and the dialog. */
constexpr char OpenLabel[] = "Try a change...";
constexpr char DialogTitle[] = "Try a change on several seeds";
constexpr float DialogWidthInEms = 37.F;
constexpr SettingsColumns DialogColumns{8.F, 15.F};
constexpr double MostSeeds = 100.;
constexpr double MostUpdates = 1e6;
constexpr char WhatItDoes[] =
    "One training proves little: another seed can say the opposite. This trains the current value and another one on "
    "the same seeds, then says whether the difference is more than luck. Your settings do not change.";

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

/** @brief A whole number of at least 1, in the width of the row. */
template <typename Whole>
void WholeNumber(char const* id, Whole& value, double most, NumberStep step)
{
    double number = std::min(static_cast<double>(value), most);
    StepField(id, number, {1., most, step, true});
    value = static_cast<Whole>(number);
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
    opening_ = true;
}

float SeedTrialPanel::ButtonWidth()
{
    return IconLabelButtonWidth(OpenLabel);
}

void SeedTrialPanel::DrawButton(TuneContext const& context)
{
    hotspots_ = Hotspots{};
    if (context.searching || context.tryingChange) return;
    if (IconLabelButton(OpenLabel, StudioIcon::Edit, WhatItDoes)) opening_ = true;
    hotspots_.open = ItemCenter();
}

void SeedTrialPanel::ReadWhenNeeded()
{
    // Read again when the page comes back: the project may have changed on another one.
    int const frame = ImGui::GetFrameCount();
    if (!read_ || frame > lastFrame_ + 1)
    {
        result_ = editor::ReadLastSeedTrial(checkpoints_, inputs_);
        read_ = true;
    }
    lastFrame_ = frame;
}

std::optional<SeedTrialAction> SeedTrialPanel::Draw(TuneContext const& context, core::PpoParameterValues const& values,
    std::vector<core::PpoParameter> const& offered)
{
    ReadWhenNeeded();
    if (context.tryingChange)
    {
        DrawToolProgress(context);
        return std::nullopt;
    }
    ImGui::PushID("seed-trial");
    std::optional<SeedTrialAction> action = DrawResult(context, values);
    if (DrawForm(context, values, offered)) action = SeedTrialAction::Start;
    ImGui::PopID();
    return action;
}

bool SeedTrialPanel::DrawForm(TuneContext const& context, core::PpoParameterValues const& values,
    std::vector<core::PpoParameter> const& offered)
{
    if (std::exchange(opening_, false)) OpenDialog(DialogTitle);
    if (!BeginDialog(DialogTitle, DialogWidthInEms)) return false;
    Complete(context, values, offered);
    DrawFields(context, offered);
    std::string const blocked = Blocked(context);
    std::string const cost = std::to_string(2 * trial_.seeds) + " trainings of " + std::to_string(trial_.updates) + " updates.";
    // The room of the longest reason: the buttons do not move when it changes.
    float const top = ImGui::GetCursorPosY();
    MutedWrapped(blocked.empty() ? cost.c_str() : blocked.c_str());
    float const room = 2.F * ImGui::GetTextLineHeightWithSpacing() - (ImGui::GetCursorPosY() - top);
    if (room > 0.F) ImGui::Dummy(ImVec2(0.F, room));
    std::string const label = "Try it on " + editor::CountText(trial_.seeds, "seed") + "###start";
    FormAnswer const answer = FormButtons({label.c_str(), StudioIcon::Train, blocked.empty() ? WhatItDoes : blocked.c_str(), blocked.empty()});
    hotspots_.start = FormButtonCenter(FormAnswer::Accept);
    hotspots_.cancel = FormButtonCenter(FormAnswer::Cancel);
    if (answer != FormAnswer::None) CloseDialog();
    EndDialog();
    if (answer != FormAnswer::Accept) return false;
    trial_.firstSeed = result_.unusedSeed;
    return true;
}

void SeedTrialPanel::Complete(TuneContext const& context, core::PpoParameterValues const& values, std::vector<core::PpoParameter> const& offered)
{
    if (std::find(offered.begin(), offered.end(), trial_.parameter) == offered.end() && !offered.empty())
    {
        trial_.parameter = offered.front();
        chosen_ = false;
    }
    trial_.current = values[trial_.parameter];
    if (!std::exchange(chosen_, true)) trial_.tried = Suggested(trial_.parameter, trial_.current);
    if (std::find(context.suites.begin(), context.suites.end(), trial_.suite) == context.suites.end())
        trial_.suite = context.suites.empty() ? std::string{} : context.suites.front();
    auto const timed = context.speedSuites.find(trial_.suite);
    trial_.suiteInterval = timed == context.speedSuites.end() ? 0 : timed->second;
    if (timed == context.speedSuites.end()) trial_.speed = false;
}

void SeedTrialPanel::DrawFields(TuneContext const& context, std::vector<core::PpoParameter> const& offered)
{
    if (!BeginSettings("trial", DialogColumns)) return;
    DrawSetting(offered);

    SettingLabel("Value to try", "Compared with the current value.");
    (void)TrainSettingsView::DrawValue(core::SpecOf(trial_.parameter), trial_.tried);
    SettingState(SettingMark::None, ("now " + editor::SeedTrialValue(trial_.parameter, trial_.current)).c_str());

    SettingLabel("Seeds", "Trainings per value. At least 6; more seeds show smaller differences.");
    WholeNumber("##seeds", trial_.seeds, MostSeeds, NumberStep::One);
    SettingState(SettingMark::None);

    SettingLabel("Length", "Length of each training: enough for the current value to learn.");
    WholeNumber("##updates", trial_.updates, MostUpdates, NumberStep::Factor);
    SettingUnit("updates");
    SettingState(SettingMark::None);

    DrawScoring(context);
    EndSettings();
}

void SeedTrialPanel::DrawSetting(std::vector<core::PpoParameter> const& offered)
{
    SettingLabel("Setting", "The one thing that changes.");
    if (ImGui::BeginCombo("##setting", TrainSettingsView::Label(trial_.parameter)))
    {
        for (core::PpoParameter const parameter : offered)
        {
            bool const shown = parameter == trial_.parameter;
            std::string const label = std::string(TrainSettingsView::Label(parameter)) + "##" + core::SpecOf(parameter).name;
            if (!ImGui::Selectable(label.c_str(), shown) || shown) continue;
            trial_.parameter = parameter;
            chosen_ = false;
        }
        ImGui::EndCombo();
    }
    SettingState(SettingMark::None);
}

void SeedTrialPanel::DrawScoring(TuneContext const& context)
{
    if (context.suites.size() > 1)
    {
        SettingLabel("Scored on", "The evaluation suite that gives the scores. Keep the confirmation suite for the final check.");
        if (ImGui::BeginCombo("##suite", trial_.suite.c_str()))
        {
            for (std::string const& suite : context.suites)
                if (ImGui::Selectable(suite.c_str(), suite == trial_.suite)) trial_.suite = suite;
            ImGui::EndCombo();
        }
        SettingState(SettingMark::None);
    }
    if (!TimesSuite(context, trial_.suite)) return;
    SettingLabel("Compare", "How good the agent is after these updates, or how soon it first passes the suite. Give enough updates "
                           "for most trainings to pass.");
    if (ImGui::BeginCombo("##compare", trial_.speed ? "how soon it passes" : "score at the end"))
    {
        if (ImGui::Selectable("score at the end", !trial_.speed)) trial_.speed = false;
        if (ImGui::Selectable("how soon it passes", trial_.speed)) trial_.speed = true;
        ImGui::EndCombo();
    }
    SettingState(SettingMark::None);
}

std::string SeedTrialPanel::Blocked(TuneContext const& context) const
{
    if (!context.runner) return "The trial is made by ppokit-run: this project trains with its own program.";
    if (!context.idle) return "A program is running: the trial can start when it has ended.";
    return editor::SeedTrialProblem(trial_);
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
    hotspots_.use = ItemCenter();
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
    hotspots_.confirm = ItemCenter();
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
