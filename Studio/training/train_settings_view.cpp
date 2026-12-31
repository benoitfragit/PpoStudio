// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the settings of a training (documented in the header).
 */
#include "train_settings_view.hpp"

#include "help_tooltip.hpp"
#include "page_keys.hpp"
#include "step_field.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

using core::PpoParameter;

/** @brief The settings of PPO that matter most, in reading order; the others are advanced. */
constexpr std::array<PpoParameter, 5> MainPpoSettings{PpoParameter::ActorLearningRate, PpoParameter::Gamma,
    PpoParameter::RolloutSteps, PpoParameter::EntropyCoefficient, PpoParameter::Environments};

/** @brief Room the title of the card keeps before a remark, in font sizes. */
constexpr float TitleRoomInEms = 11.F;
/** @brief Diameter of the dot of a remark, in font sizes. */
constexpr float RemarkDotInEms = 0.42F;
/** @brief Width of the interval of the probes, in font sizes. */
constexpr float IntervalWidthInEms = 7.F;
/** @brief Probe interval proposed when the probes are switched on, and the longest one. */
constexpr std::size_t DefaultProbeEvery = 10;
constexpr double LongestProbeInterval = 1e6;

template <std::size_t Count>
bool OneOf(std::string_view name, std::array<std::string_view, Count> const& names) noexcept
{
    return std::find(names.begin(), names.end(), name) != names.end();
}

/** @brief What gamma means: how many steps ahead a reward still counts (1 / (1 - gamma)). */
std::string HorizonExplanation(double gamma)
{
    if (gamma >= 1.0) return "How far ahead the agent plans: the whole episode.";
    return "How far ahead the agent plans: about " + std::to_string(std::lround(1.0 / (1.0 - gamma))) + " steps.";
}

/** @brief What a setting that matters most does, in plain words; empty for the others. */
std::string PlainExplanation(std::string_view name, double value)
{
    if (name == "actor_learning_rate" || name == "learning_rate") return "Size of each learning step. Lower it if the curves jump around.";
    if (name == "gamma") return HorizonExplanation(value);
    if (name == "rollout_steps") return "Steps collected before each update. More is steadier but slower.";
    if (name == "entropy_coefficient") return "Higher keeps the agent trying new actions for longer.";
    if (name != "environments") return {};
    // More environments than threads do not collect faster. Asked once: the system reads a file.
    static std::string const threads = std::to_string(std::thread::hardware_concurrency());
    return "Episodes run at the same time while collecting. This PC has " + threads + " threads.";
}

/** @brief What a number counts, written after its field; nullptr for one that counts nothing. */
char const* UnitOf(std::string_view name) noexcept
{
    if (OneOf<4>(name, {"rollout_steps", "replay_steps", "random_steps", "sequence_length"})) return "steps";
    if (OneOf<2>(name, {"entropy_schedule_updates", "exploration_updates"})) return "updates";
    return nullptr;
}

/** @brief The title of a group of advanced settings. "Data per update" is already the name of a setting. */
char const* GroupTitle(std::string_view group, char const* title) noexcept
{
    return group == "Data per update" ? "Data" : title;
}

/** @brief Whether a parameter does something with the other values: false when its schedule is off. */
bool UsedWith(PpoParameter parameter, core::PpoParameterValues const& values) noexcept
{
    bool const adaptiveRate = values[PpoParameter::LearningRateSchedule]
        == static_cast<double>(core::LearningRateSchedule::KlAdaptive);
    bool const entropySchedule =
        values[PpoParameter::EntropySchedule] != static_cast<double>(core::EntropySchedule::Constant);
    switch (parameter)
    {
    case PpoParameter::MinimumActorLearningRate:
    case PpoParameter::MaximumActorLearningRate:
        return adaptiveRate;
    case PpoParameter::FinalEntropyCoefficient:
    case PpoParameter::EntropyScheduleUpdates:
        return entropySchedule;
    default:
        return true;
    }
}

/** @brief The numbers a setting takes, and what its "-" and "+" do. */
NumberRange RangeOf(core::PpoParameterSpec const& spec) noexcept
{
    // Sizes are usually powers of two; a rate is changed by factors.
    bool const factor = spec.logarithmic
        || OneOf<5>(spec.name, {"rollout_steps", "minibatch", "replay_steps", "gradient_steps", "random_steps"});
    NumberStep const step = factor           ? NumberStep::Factor
        : OneOf<2>(spec.name, {"gamma", "lambda"}) ? NumberStep::Horizon
        : spec.integral                      ? NumberStep::One
                                             : NumberStep::Digit;
    return {spec.minimum, spec.maximum, step, spec.integral};
}

/** @brief The default value of a setting, as its field writes it. */
std::string DefaultText(core::PpoParameterSpec const& spec)
{
    char const* const choice = core::ChoiceName(spec, spec.defaultValue);
    return choice != nullptr ? std::string(choice) : editor::NumberAsTyped(spec.defaultValue);
}

/** @brief "training.json key: gamma, default 0.99, range [0, 1]": the footer of the tooltip of a setting. */
std::string Footer(core::PpoParameterSpec const& spec)
{
    std::string const key = std::string("training.json key: ") + spec.name + "\nDefault " + DefaultText(spec);
    if (spec.choices == nullptr)
        return key + ", range [" + editor::NumberAsTyped(spec.minimum) + ", " + editor::NumberAsTyped(spec.maximum) + "]";
    std::string choices;
    for (std::size_t index = 0; index < spec.choiceCount; ++index)
        choices += (index == 0 ? "" : ", ") + std::string(spec.choices[index]);
    return key + ", one of: " + choices;
}

/** @brief What is to look at, at the end of the line of the title of the card: the settings do not move when it comes. */
void DrawRemarks(std::vector<std::string> const& remarks)
{
    if (remarks.empty()) return;
    float const em = ImGui::GetFontSize();
    ImVec2 const below = ImGui::GetCursorScreenPos();
    float const dot = em * RemarkDotInEms;
    float const gap = ImGui::GetStyle().ItemInnerSpacing.x;
    std::string const first = remarks.front() + (remarks.size() > 1 ? "  (+" + std::to_string(remarks.size() - 1) + ")" : "");
    float const room = std::max(em, ImGui::GetContentRegionAvail().x - em * TitleRoomInEms - dot - gap);
    float const width = std::min(ImGui::CalcTextSize(first.c_str()).x, room);
    CardTitleEnd(ImVec2(dot + gap + width, em));
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + dot * 0.5F, corner.y + em * 0.5F), dot * 0.5F,
        ImGui::GetColorU32(HealthColor(editor::Health::Watch)));
    ImGui::SetCursorScreenPos(ImVec2(corner.x + dot + gap, corner.y));
    TrimmedText(first.c_str(), width, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    // Cut, the first one is already whole in the tooltip.
    std::string others;
    for (std::size_t index = 1; index < remarks.size(); ++index) others += (others.empty() ? "" : "\n\n") + remarks[index];
    bool const cut = width >= room;
    ItemTooltip(others.empty() || cut ? others.c_str() : (remarks.front() + "\n\n" + others).c_str());
    ImGui::SetCursorScreenPos(below);
}

} // namespace

TrainSettingsView::TrainSettingsView(std::filesystem::path path, bool separateTeamNetworks)
    : path_(std::move(path)), onDisk_(editor::TextsOnDisk({path_})), document_(editor::TrainSettingsDocument::Load(path_)),
      separateTeamNetworks_(separateTeamNetworks)
{
}

void TrainSettingsView::Draw()
{
    (void)DrawPage(nullptr);
}

std::optional<TuneAction> TrainSettingsView::Draw(TuneContext const& context)
{
    return DrawPage(&context);
}

std::optional<TuneAction> TrainSettingsView::DrawPage(TuneContext const* tune)
{
    std::optional<TuneAction> asked;
    if (document_.Text() != analysedText_) Analyse();
    HandleShortcuts();
    bool const save = editingAllowed_ && SavePressed();
    if (BeginViewColumn("training"))
    {
        DrawHeader(tune);
        DrawSettings();
        if (document_.Improves()) DrawImprovement();
        if (editor::CopiesATeacher(document_.Algorithm()) && demonstrationContext_) demonstrations_.Draw(*demonstrationContext_);
        // The two tools change settings of PPO.
        if (document_.Algorithm() == nullptr && tune != nullptr && tune_) asked = DrawTools(*tune);
    }
    EndViewColumn();
    if (save && document_.Dirty()) Save();
    if (scrollToFocused_ && focusedRowY_)
    {
        // The column does not scroll: the window that holds it does.
        ImGui::SetScrollFromPosY(*focusedRowY_ - ImGui::GetWindowPos().y, 0.3F);
        scrollToFocused_ = false;
        focusedRowY_.reset();
    }
    return asked;
}

std::string TrainSettingsView::HeaderNote(TuneContext const* tune) const
{
    if (!editingAllowed_)
    {
        // A search or a trial says how far it is at the top of the page too: its card may be out of sight.
        return tune != nullptr && (tune->searching || tune->tryingChange) ? ReadToolProgress(*tune).text : ReadOnlyWhileRunning;
    }
    return document_.Dirty() || statusIsError_ ? std::string() : status_;
}

void TrainSettingsView::DrawHeader(TuneContext const* tune)
{
    using Place = ViewAction::Place;
    bool const exists = std::filesystem::exists(path_);
    bool const toSave = editingAllowed_ && document_.Dirty();
    std::string const note = HeaderNote(tune);
    std::string const saveHelp = (exists ? "Writes " : "Creates ") + path_.lexically_normal().string() + " (Ctrl+S).";
    std::string const purpose = std::string("How ") + (document_.Algorithm() != nullptr ? document_.Algorithm()->label : "PPO")
        + " learns. The settings that matter most come first; the others keep working values.";
    std::optional<std::size_t> const action = ViewHeader("Training", purpose.c_str(),
        {{"Revert", "Drop the unsaved changes and read the file again.", true, false, toSave && exists ? Place::Header : Place::Hidden},
            {"Save", saveHelp.c_str(), true, true, toSave ? Place::Header : Place::Hidden},
            {"Reset to defaults", "Every setting back to its default. Ctrl+Z undoes it.", editingAllowed_, false, Place::Menu}},
        note.empty() ? nullptr : note.c_str());
    if (!action) return;
    if (*action == 0) Revert();
    else if (*action == 1) Save();
    else document_.ResetAll();
}

std::vector<std::string> TrainSettingsView::Remarks() const
{
    std::vector<std::string> remarks;
    if (statusIsError_) remarks.push_back(status_);
    if (editor::AlgorithmEntry const* const algorithm = document_.Algorithm())
    {
        if (std::string warning = algorithm->check(document_.OwnValues()); !warning.empty()) remarks.push_back(std::move(warning));
        return remarks;
    }
    for (editor::PpoAdvice const& entry : advice_)
        if (entry.level == editor::AdviceLevel::Warning) remarks.push_back(entry.message);
    return remarks;
}

std::string TrainSettingsView::WhatTheyAddUpTo() const
{
    std::string together;
    if (document_.Algorithm() != nullptr) return together;
    for (editor::PpoAdvice const& entry : advice_)
        if (entry.level == editor::AdviceLevel::Info) together += (together.empty() ? "" : "\n\n") + entry.message;
    return together;
}

void TrainSettingsView::DrawSettings()
{
    std::string const together = WhatTheyAddUpTo();
    BeginCard("settings", "Main settings", nullptr, together.empty() ? nullptr : together.c_str());
    DrawRemarks(Remarks());
    if (BeginSettings("main"))
    {
        editor::AlgorithmEntry const* const algorithm = document_.Algorithm();
        if (!separateTeamNetworks_) DrawAlgorithm();
        // The choice just made shows its settings from the next frame.
        if (document_.Algorithm() == algorithm)
            for (std::size_t const index : Main()) DrawRow(index);
        EndSettings();
    }
    std::size_t const probes = document_.Algorithm() == nullptr ? 1 : 0;
    if (AdvancedSettingsFold(Advanced().size() + probes, advancedShown_)) DrawAdvanced();
    EndCard();
}

void TrainSettingsView::DrawAdvanced()
{
    if (!BeginSettings("advanced")) return;
    std::vector<std::size_t> const settings = Advanced();
    std::vector<std::string_view> groups;
    for (std::size_t const index : settings)
        if (std::find(groups.begin(), groups.end(), SpecAt(index).group) == groups.end()) groups.emplace_back(SpecAt(index).group);
    for (std::string_view const group : groups)
    {
        SettingGroup(GroupTitle(group, group.data()));
        for (std::size_t const index : settings)
            if (group == SpecAt(index).group) DrawRow(index);
    }
    if (document_.Algorithm() == nullptr)
    {
        SettingGroup("Measures");
        DrawProbes();
    }
    EndSettings();
}

std::size_t TrainSettingsView::SettingCount() const noexcept
{
    return document_.Algorithm() != nullptr ? document_.Algorithm()->count : core::PpoParameterCount;
}

core::PpoParameterSpec const& TrainSettingsView::SpecAt(std::size_t index) const noexcept
{
    return document_.Algorithm() != nullptr ? document_.Algorithm()->specs[index] : core::SpecOf(static_cast<PpoParameter>(index));
}

editor::HelpEntry const* TrainSettingsView::HelpAt(std::size_t index) const
{
    return document_.Algorithm() != nullptr ? &document_.Algorithm()->help()[index] : editor::FindHelp(SpecAt(index).name);
}

double TrainSettingsView::ValueAt(std::size_t index) const
{
    return document_.Algorithm() != nullptr ? document_.OwnValue(index) : document_.Values()[static_cast<PpoParameter>(index)];
}

bool TrainSettingsView::ChangedAt(std::size_t index) const
{
    // A value written in the file but equal to the default changes nothing: it reads as the default.
    bool const set = document_.Algorithm() != nullptr ? document_.OwnIsSet(index) : document_.IsSet(static_cast<PpoParameter>(index));
    return set && ValueAt(index) != SpecAt(index).defaultValue;
}

void TrainSettingsView::SetAt(std::size_t index, double value)
{
    bool const same = SameGesture();
    if (document_.Algorithm() != nullptr) document_.SetOwn(index, value, same);
    else document_.Set(static_cast<PpoParameter>(index), value, same);
    // Changed: the mark of a link has done its work.
    if (Marked(index)) focused_.reset();
}

void TrainSettingsView::ResetAt(std::size_t index)
{
    if (document_.Algorithm() != nullptr) document_.ResetOwn(index);
    else document_.Reset(static_cast<PpoParameter>(index));
}

bool TrainSettingsView::Applies(std::size_t index) const
{
    if (document_.Algorithm() != nullptr) return true;
    PpoParameter const parameter = static_cast<PpoParameter>(index);
    // A team actor and critic have separate optimizers: the value coefficient is unused.
    if (parameter == PpoParameter::ValueCoefficient && separateTeamNetworks_) return false;
    // A value the file sets stays visible and resettable, even when its schedule is off.
    return UsedWith(parameter, document_.Values()) || document_.IsSet(parameter);
}

std::vector<std::size_t> TrainSettingsView::Main() const
{
    if (document_.Algorithm() != nullptr) return document_.Algorithm()->main;
    std::vector<std::size_t> main;
    for (PpoParameter const parameter : MainPpoSettings) main.push_back(static_cast<std::size_t>(parameter));
    return main;
}

std::vector<std::size_t> TrainSettingsView::Advanced() const
{
    std::vector<std::size_t> const main = Main();
    std::vector<std::size_t> others;
    for (std::size_t index = 0; index < SettingCount(); ++index)
        if (std::find(main.begin(), main.end(), index) == main.end() && Applies(index)) others.push_back(index);
    return others;
}

void TrainSettingsView::DrawRow(std::size_t index)
{
    core::PpoParameterSpec const& spec = SpecAt(index);
    ImGui::PushID(spec.name);
    DrawName(index);
    ImGui::BeginDisabled(!editingAllowed_);
    double value = ValueAt(index);
    if (DrawValue(spec, value)) SetAt(index, value);
    if (char const* const unit = UnitOf(spec.name)) SettingUnit(unit);
    bool const back = ChangedAt(index) && editingAllowed_ ? SettingState(SettingMark::Changed, DefaultText(spec).c_str()) : SettingState(SettingMark::Default);
    ImGui::EndDisabled();
    if (back) ResetAt(index);
    ImGui::PopID();
}

void TrainSettingsView::DrawName(std::size_t index)
{
    core::PpoParameterSpec const& spec = SpecAt(index);
    editor::HelpEntry const* const help = HelpAt(index);
    // Why the name is in amber comes first.
    std::string plain;
    if (document_.Algorithm() == nullptr)
        for (editor::PpoAdvice const& entry : advice_)
            if (entry.level == editor::AdviceLevel::Warning
                && std::find(entry.parameters.begin(), entry.parameters.end(), static_cast<PpoParameter>(index)) != entry.parameters.end())
                plain += entry.message + "\n\n";
    bool const focused = Marked(index);
    BeginSettingRow(help != nullptr ? help->title : spec.name, !plain.empty() || focused);
    if (focused && scrollToFocused_) focusedRowY_ = ImGui::GetItemRectMin().y;
    plain += PlainExplanation(spec.name, ValueAt(index));
    if (help != nullptr)
    {
        // The same explanation on the name and on its "?": what it does in plain words, then the detail.
        std::string const what = plain.empty() ? help->what : plain + "\n" + help->what;
        editor::HelpEntry entry = *help;
        entry.what = what.c_str();
        std::string const footer = Footer(spec);
        HelpTooltip(entry, footer);
        HelpMark(nullptr);
        HelpTooltip(entry, footer);
    }
    SettingExplanation(help == nullptr ? plain.c_str() : nullptr);
}

std::optional<TuneAction> TrainSettingsView::DrawTools(TuneContext const& tune)
{
    BeginCard("better", "Find better settings");
    std::optional<TuneAction> asked;
    if (DrawToolButtons(tune)) asked = TuneAction::Search;
    if (!tune.tryingChange)
        if (std::optional<TuneAction> const action = tune_->Draw(tune)) asked = action;
    if (!tune.searching)
    {
        if (!tune.tryingChange && !tune_->AtRest() && !trial_->AtRest()) ImGui::Separator();
        std::optional<SeedTrialAction> const trial = trial_->Draw(tune, document_.Values(), ActingSettings(tune.idleSettings));
        if (trial == std::optional<SeedTrialAction>(SeedTrialAction::Start)) asked = TuneAction::TryChange;
        else if (trial && editingAllowed_)
        {
            editor::SeedTrial const& tried = trial_->LastResult().trial;
            document_.Set(tried.parameter, tried.tried);
            Focus(tried.parameter);
        }
    }
    EndCard();
    return asked;
}

bool TrainSettingsView::DrawToolButtons(TuneContext const& tune)
{
    bool const running = tune.searching || tune.tryingChange;
    ImVec2 const below = ImGui::GetCursorScreenPos();
    float const buttons = TunePanel::ButtonWidth() + ImGui::GetStyle().ItemSpacing.x + SeedTrialPanel::ButtonWidth();
    // At the end of the title when both fit there, else under it.
    bool const beside = !running && ImGui::GetFontSize() * TitleRoomInEms + buttons <= ImGui::GetContentRegionAvail().x;
    if (beside) CardTitleEnd(ImVec2(buttons, ImGui::GetFrameHeight()));
    bool const search = tune_->DrawButton(tune);
    if (!running) ImGui::SameLine();
    trial_->DrawButton(tune);
    if (beside)
    {
        ImGui::SetCursorScreenPos(below);
        ImGui::Dummy(ImVec2(0.F, 0.F));
    }
    return search;
}

std::vector<PpoParameter> TrainSettingsView::ActingSettings(std::vector<PpoParameter> const& idle) const
{
    std::vector<PpoParameter> acting;
    std::vector<std::size_t> settings = Main();
    std::vector<std::size_t> const others = Advanced();
    settings.insert(settings.end(), others.begin(), others.end());
    for (std::size_t const index : settings)
    {
        PpoParameter const parameter = static_cast<PpoParameter>(index);
        if (editor::CanTry(parameter) && UsedWith(parameter, document_.Values()) && std::find(idle.begin(), idle.end(), parameter) == idle.end())
            acting.push_back(parameter);
    }
    return acting;
}

void TrainSettingsView::FocusOn(std::size_t index)
{
    focused_ = index;
    focusedAlgorithm_ = document_.Algorithm();
    scrollToFocused_ = true;
    focusedRowY_.reset();
    std::vector<std::size_t> const main = Main();
    advancedShown_ = advancedShown_ || std::find(main.begin(), main.end(), index) == main.end();
}

void TrainSettingsView::Focus(core::PpoParameter parameter)
{
    if (document_.Algorithm() == nullptr) FocusOn(static_cast<std::size_t>(parameter));
}

void TrainSettingsView::Focus(std::string const& setting)
{
    for (std::size_t index = 0; index < SettingCount(); ++index)
        if (setting == SpecAt(index).name) FocusOn(index);
    if (setting == "probe_every" && document_.Algorithm() == nullptr) FocusOn(ProbesPlace);
}

void TrainSettingsView::SetTask(schema::TaskSchema const& task)
{
    refusals_.clear();
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog()) refusals_.push_back(entry.refusal(task));
}

bool TrainSettingsView::Save()
{
    if (!editingAllowed_)
    {
        status_ = "Not saved: a process is running.";
        statusIsError_ = true;
        return false;
    }
    try
    {
        if (ChangedOnDisk()) throw std::runtime_error(editor::ChangedOnDiskText);
        document_.Save(path_);
        onDisk_ = editor::TextsOnDisk({path_});
        if (trial_) trial_->Refresh();
        status_ = "Saved " + path_.filename().string() + ".";
        statusIsError_ = false;
        return true;
    }
    catch (std::exception const& error)
    {
        Analyse();
        status_ = std::string("Not saved: ") + error.what();
        statusIsError_ = true;
        return false;
    }
}

void TrainSettingsView::Revert()
{
    if (!editingAllowed_) return;
    try
    {
        // Read before the document: a change made in between is seen as one, never missed.
        editor::FileTexts texts = editor::TextsOnDisk({path_});
        document_ = editor::TrainSettingsDocument::Load(path_);
        onDisk_ = std::move(texts);
        status_ = "Reloaded " + path_.filename().string() + ".";
        statusIsError_ = false;
    }
    catch (std::exception const& error)
    {
        // The file was broken by hand meanwhile: keep the edits on screen, say why.
        Analyse();
        status_ = std::string("Cannot reload: ") + error.what();
        statusIsError_ = true;
    }
}

void TrainSettingsView::HandleShortcuts()
{
    if (!ImGui::IsAnyItemActive()) changing_ = 0;
    if (!editingAllowed_ || ImGui::GetIO().WantTextInput)
    {
        return; // Ctrl+Z in a text field edits the text, not the document.
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z))
    {
        document_.Undo();
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y))
    {
        document_.Redo();
    }
}

char const* TrainSettingsView::Label(PpoParameter parameter)
{
    char const* const name = core::SpecOf(parameter).name;
    editor::HelpEntry const* const help = editor::FindHelp(name);
    return help != nullptr ? help->title : name;
}

bool TrainSettingsView::SameGesture()
{
    // The field that changed something and was not left since. A click on a button ends with none active.
    ImGuiID const field = ImGui::IsItemActive() ? ImGui::GetItemID() : 0;
    return std::exchange(changing_, field) == field && field != 0;
}

bool TrainSettingsView::DrawValue(core::PpoParameterSpec const& spec, double& value)
{
    if (spec.choices == nullptr) return StepField("##value", value, RangeOf(spec));
    int choice = static_cast<int>(value);
    if (!ImGui::Combo("##value", &choice, spec.choices, static_cast<int>(spec.choiceCount))) return false;
    value = static_cast<double>(choice);
    return true;
}

void TrainSettingsView::DrawProbes()
{
    std::size_t const every = document_.ProbeEvery();
    bool enabled = every != 0;
    ImGui::PushID("probes");
    bool const focused = Marked(ProbesPlace);
    BeginSettingRow("Probe the network blocks", focused);
    if (focused && scrollToFocused_) focusedRowY_ = ImGui::GetItemRectMin().y;
    SettingExplanation("Measures every block of the actor and critic during a probed update: what it outputs and how much "
                       "gradient reaches it. Shown in Progress > Probes; a probed update is a little slower.\n"
                       "Teams (MAPPO) only. For a single agent, use Launch settings > Probes.");
    ImGui::BeginDisabled(!editingAllowed_);
    if (ImGui::Checkbox("##enabled", &enabled)) document_.SetProbeEvery(enabled ? DefaultProbeEvery : 0);
    if (enabled)
    {
        ImGui::SameLine();
        double interval = static_cast<double>(std::max<std::size_t>(every, 1));
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * IntervalWidthInEms);
        if (StepField("##every", interval, {1., LongestProbeInterval, NumberStep::One, true}))
            document_.SetProbeEvery(static_cast<std::size_t>(interval));
        ItemTooltip("Updates between two probed updates: 1 probes every update; 10 is enough to follow a long run.");
        SettingUnit("updates");
    }
    bool const back = SettingState(enabled && editingAllowed_ ? SettingMark::Changed : SettingMark::Default, enabled && editingAllowed_ ? "off" : nullptr);
    ImGui::EndDisabled();
    if (back) document_.SetProbeEvery(0);
    if (focused && document_.ProbeEvery() != every) focused_.reset();
    ImGui::PopID();
}

void TrainSettingsView::DrawAlgorithm()
{
    std::vector<editor::AlgorithmEntry> const& others = editor::AlgorithmCatalog();
    editor::AlgorithmEntry const* const current = document_.Algorithm();
    std::string help = "PPO: works with every kind of action and network, and with teams (it then becomes MAPPO). When in doubt, start "
                       "here.\n\n";
    for (editor::AlgorithmEntry const& entry : others) help += std::string(entry.purpose) + "\n\n";
    help += "A trained model does not pass from one to another: start a new training after a change.\ntraining.json key: algorithm";
    ImGui::PushID("algorithm");
    SettingLabel("Learning algorithm", help.c_str());
    ImGui::BeginDisabled(!editingAllowed_);
    if (ImGui::BeginCombo("##value", current != nullptr ? current->label : "PPO"))
    {
        if (ImGui::Selectable("PPO", current == nullptr)) document_.UseAlgorithm(nullptr);
        for (std::size_t index = 0; index < others.size(); ++index)
        {
            editor::AlgorithmEntry const& entry = others[index];
            std::string const refusal = Refusal(index);
            ImGui::BeginDisabled(!refusal.empty() && current != &entry);
            if (ImGui::Selectable(entry.label, current == &entry)) document_.UseAlgorithm(&entry);
            ImGui::EndDisabled();
            if (!refusal.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", refusal.c_str());
        }
        ImGui::EndCombo();
    }
    bool const changed = current != nullptr && editingAllowed_;
    bool const back = SettingState(changed ? SettingMark::Changed : SettingMark::Default, changed ? "PPO" : nullptr);
    ImGui::EndDisabled();
    if (back) document_.UseAlgorithm(nullptr);
    ImGui::PopID();
}

void TrainSettingsView::DrawImprovement()
{
    constexpr char FromZero[] = "Start from zero instead";
    BeginCard("start", "Starting point", nullptr,
        "The copy already does about as well as its teacher. From there the agent tries small changes and keeps those that "
        "bring more reward: this is how it can pass its teacher.\n\n"
        "First its critic, the network that judges decisions, learns alone what the copy is worth. The start is therefore "
        "calm: the score should not fall much below that of the copy.\n\n"
        "The copy is in demonstrations/copy.ppokit.\ntraining.json key: improve");
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(document_.RemembersDemonstrations()
            ? "The agent starts from the copy, and learns from the demonstrations as if it had lived them."
            : "The agent starts from the copy.");
    ContinueLine(ButtonWidth(FromZero));
    ImGui::BeginDisabled(!editingAllowed_);
    if (ImGui::Button(FromZero)) document_.StartFromZero();
    ImGui::EndDisabled();
    ItemTooltip("The next new training forgets the copy and learns everything by itself. Ctrl+Z brings it back.");
    EndCard();
}

void TrainSettingsView::Analyse()
{
    // A Save refused was about the values before.
    if (statusIsError_ && !analysedText_.empty())
    {
        status_.clear();
        statusIsError_ = false;
    }
    advice_ = editor::CheckPpoParameters(document_.Values());
    analysedText_ = document_.Text();
}

} // namespace ppokit::studio
