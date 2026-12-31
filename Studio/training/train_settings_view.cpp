// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the parameter editor of train.json.
 */
#include "train_settings_view.hpp"

#include "help_tooltip.hpp"
#include "page_keys.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

using core::PpoParameter;

/** @brief One of the settings shown first, with its explanation in plain words. */
struct MainSetting final
{
    PpoParameter parameter;
    /** @brief One sentence; the horizon writes its own (HorizonExplanation). */
    char const* explanation;
    /** @brief Unit written after the value, or nullptr. */
    char const* unit;
};

/** @brief The five settings that matter most, in reading order; the others are advanced. */
constexpr std::array<MainSetting, 5> MainSettings{{
    {PpoParameter::ActorLearningRate, "Size of each learning step. Lower it if the curves jump around.",
        nullptr},
    {PpoParameter::Gamma, nullptr, nullptr},
    {PpoParameter::RolloutSteps, "Steps collected before each update. More is steadier but slower.",
        "steps"},
    {PpoParameter::EntropyCoefficient, "Higher keeps the agent trying new actions for longer.", nullptr},
    {PpoParameter::Environments, "Episodes run at the same time while collecting.", nullptr},
}};

/** @brief The main setting of a parameter, or null for an advanced one. */
MainSetting const* FindMain(PpoParameter parameter) noexcept
{
    for (MainSetting const& setting : MainSettings)
    {
        if (setting.parameter == parameter)
        {
            return &setting;
        }
    }
    return nullptr;
}

/** @brief What gamma means: how many steps ahead a reward still counts (1 / (1 - gamma)). */
std::string HorizonExplanation(double gamma)
{
    if (gamma >= 1.0)
    {
        return "How far ahead the agent plans: the whole episode.";
    }
    return "How far ahead the agent plans: about " + std::to_string(std::lround(1.0 / (1.0 - gamma))) + " steps.";
}
/** @brief A drag over the whole range takes about this many pixels. */
constexpr double DragPixelsPerRange = 2000.0;
/** @brief Width of the widget of a value, in font sizes: it fits the value column of the page. */
constexpr float ValueWidthInEms = 8.F;
/** @brief Room of the buttons that halve and double a value, in font sizes. */
constexpr float FactorButtonsInEms = 4.F;
/** @brief Probe interval proposed when the probes are switched on. */
constexpr std::size_t DefaultProbeEvery = 10;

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

/** @brief Sizes that are usually powers of two get halve/double buttons. */
bool IsSize(core::PpoParameterSpec const& spec) noexcept
{
    constexpr std::array<std::string_view, 5> Sizes{
        "rollout_steps", "minibatch", "replay_steps", "gradient_steps", "random_steps"};
    return std::find(Sizes.begin(), Sizes.end(), spec.name) != Sizes.end();
}

/** @brief "key gamma · default 0.99 · range [0, 1]", the footer of a parameter's tooltip. */
std::string Footer(core::PpoParameterSpec const& spec, char const* gesture)
{
    if (spec.choices != nullptr)
    {
        std::string choices;
        for (std::size_t index = 0; index < spec.choiceCount; ++index)
        {
            choices += (index == 0 ? "" : ", ") + std::string(spec.choices[index]);
        }
        return std::string("training.json key: ") + spec.name + "\nDefault "
            + spec.choices[static_cast<std::size_t>(spec.defaultValue)] + ", one of: " + choices + "\n" + gesture;
    }
    return std::string("training.json key: ") + spec.name + "\nDefault " + editor::NumberAsTyped(spec.defaultValue) + ", range ["
        + editor::NumberAsTyped(spec.minimum) + ", " + editor::NumberAsTyped(spec.maximum) + "]\n" + gesture;
}

char const* GestureHint(core::PpoParameterSpec const& spec) noexcept
{
    if (spec.choices != nullptr)
    {
        return "Pick one in the list.";
    }
    if (IsSize(spec))
    {
        return "Type a whole number, or halve / double it with the buttons.";
    }
    if (spec.logarithmic)
    {
        return "Click to type a value and press Enter, or halve / double it with the buttons.";
    }
    if (spec.integral)
    {
        return "Type a whole number, or use the - / + buttons.";
    }
    return "Drag to adjust, or click to type a value.";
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
    if (document_.Text() != analysedText_)
    {
        Analyse();
    }
    HandleShortcuts();
    bool const save = editingAllowed_ && SavePressed();
    if (BeginViewColumn("training"))
    {
        DrawHeader();
        ImGui::BeginDisabled(!editingAllowed_);
        if (document_.Algorithm() == nullptr) DrawVerdict();
        // A search or a trial in progress is what matters now: first. At rest the settings come first.
        bool const running = tune != nullptr && (tune->searching || tune->tryingChange);
        if (running) asked = DrawTools(*tune);
        if (document_.Algorithm() != nullptr)
        {
            DrawOwnSettings(*document_.Algorithm());
            if (editor::CopiesATeacher(document_.Algorithm()) && demonstrationContext_)
            {
                // While the teacher plays the page is read only, but says so here: the section stays live.
                ImGui::EndDisabled();
                demonstrations_.Draw(*demonstrationContext_);
                ImGui::BeginDisabled(!editingAllowed_);
            }
        }
        else if (BeginSettings("main"))
        {
            if (!separateTeamNetworks_) DrawAlgorithm();
            for (MainSetting const& setting : MainSettings)
            {
                DrawRow(setting.parameter);
            }
            EndSettings();
        }
        if (document_.Improves()) DrawImprovement();
        ImGui::Spacing();
        if (document_.Algorithm() == nullptr && AdvancedSettingsFold(AdvancedCount(), advancedShown_) && BeginSettings("advanced"))
        {
            for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
            {
                if (FindMain(static_cast<PpoParameter>(index)) == nullptr)
                {
                    DrawRow(static_cast<PpoParameter>(index));
                }
            }
            DrawProbes();
            EndSettings();
        }
        // The two tools change PPO parameters.
        if (document_.Algorithm() == nullptr && tune != nullptr && !running) asked = DrawTools(*tune);
        ImGui::EndDisabled();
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

std::optional<TuneAction> TrainSettingsView::DrawTools(TuneContext const& tune)
{
    if (!tune_) return std::nullopt;
    // They run while the page is read only: they stay live.
    ImGui::EndDisabled();
    ImGui::Spacing();
    std::optional<TuneAction> asked = tune_->Draw(tune);
    // At rest they are two buttons side by side.
    if (tune_->AtRest() && trial_->AtRest()) ImGui::SameLine();
    std::optional<SeedTrialAction> const trial = trial_->Draw(tune, document_.Values(), ActingSettings(tune.idleSettings));
    if (trial == std::optional<SeedTrialAction>(SeedTrialAction::Start)) asked = TuneAction::TryChange;
    else if (trial && editingAllowed_)
    {
        editor::SeedTrial const& tried = trial_->LastResult().trial;
        document_.Set(tried.parameter, tried.tried);
        Focus(tried.parameter);
    }
    ImGui::BeginDisabled(!editingAllowed_);
    return asked;
}

std::vector<PpoParameter> TrainSettingsView::ActingSettings(std::vector<PpoParameter> const& idle) const
{
    std::vector<PpoParameter> acting;
    auto const add = [&](PpoParameter parameter) {
        bool const shared = parameter == PpoParameter::ValueCoefficient && separateTeamNetworks_;
        if (!shared && editor::CanTry(parameter) && std::find(idle.begin(), idle.end(), parameter) == idle.end()
            && UsedWith(parameter, document_.Values())) acting.push_back(parameter);
    };
    for (MainSetting const& setting : MainSettings) add(setting.parameter);
    for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
        if (FindMain(static_cast<PpoParameter>(index)) == nullptr) add(static_cast<PpoParameter>(index));
    return acting;
}

void TrainSettingsView::Focus(core::PpoParameter parameter)
{
    focused_ = parameter;
    scrollToFocused_ = true;
    focusedRowY_.reset();
    if (FindMain(parameter) == nullptr)
    {
        advancedShown_ = true;
    }
}

void TrainSettingsView::Focus(std::string const& setting)
{
    editor::AlgorithmEntry const* const algorithm = document_.Algorithm();
    if (algorithm == nullptr)
    {
        if (std::optional<PpoParameter> const parameter = core::FindPpoParameter(setting)) Focus(*parameter);
        return;
    }
    for (std::size_t index = 0; index < algorithm->count; ++index)
    {
        if (setting != algorithm->specs[index].name) continue;
        focusedOwn_ = index;
        scrollToFocused_ = true;
        focusedRowY_.reset();
        advancedShown_ = advancedShown_
            || std::find(algorithm->main.begin(), algorithm->main.end(), index) == algorithm->main.end();
    }
}

void TrainSettingsView::SetTask(schema::TaskSchema const& task)
{
    refusals_.clear();
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog()) refusals_.push_back(entry.refusal(task));
}

std::string TrainSettingsView::HeaderNote() const
{
    if (!editingAllowed_)
    {
        return ReadOnlyWhileRunning;
    }
    if (!std::filesystem::exists(path_))
    {
        return "New file: Save creates it.";
    }
    if (document_.Dirty())
    {
        return "Unsaved changes";
    }
    return statusIsError_ ? std::string() : status_;
}

void TrainSettingsView::DrawHeader()
{
    bool const exists = std::filesystem::exists(path_);
    std::string const note = HeaderNote();
    std::string const file = path_.lexically_normal().string();
    std::string const saveHelp = "Write " + file + " (Ctrl+S). Only the parameters you set are written.";
    std::string const purpose = std::string("How ") + (document_.Algorithm() != nullptr ? document_.Algorithm()->label : "PPO")
        + " learns. The settings that matter most come first; the rest keeps working values.";
    std::optional<std::size_t> const action = ViewHeader("Training",
        purpose.c_str(),
        {{"Reset to defaults", "Every parameter back to its default (Ctrl+Z undoes it).", editingAllowed_},
            {"Revert", "Drop the unsaved changes and read the file again.", editingAllowed_ && document_.Dirty() && exists},
            {"Save", saveHelp.c_str(), editingAllowed_ && document_.Dirty(), true}},
        note.empty() ? nullptr : note.c_str());
    if (action == std::optional<std::size_t>(0))
    {
        document_.ResetAll();
    }
    else if (action == std::optional<std::size_t>(1))
    {
        Revert();
    }
    else if (action == std::optional<std::size_t>(2))
    {
        Save();
    }
    if (statusIsError_)
    {
        StatusLine(editor::Health::Watch, status_.c_str());
    }
}

void TrainSettingsView::DrawVerdict()
{
    bool warned = false;
    for (editor::PpoAdvice const& entry : advice_)
    {
        if (entry.level == editor::AdviceLevel::Warning)
        {
            // What to change: the settings concerned are written in amber below.
            StatusLine(editor::Health::Watch, entry.message.c_str());
            warned = true;
        }
    }
    if (warned || !ready_) return;
    StatusLine(editor::Health::Good, "These values work together.");
    // What they add up to is for who asks.
    std::string together;
    for (editor::PpoAdvice const& entry : advice_)
    {
        if (entry.level == editor::AdviceLevel::Info) together += (together.empty() ? "" : "\n\n") + entry.message;
    }
    if (!together.empty()) HelpMark(together.c_str());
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

bool TrainSettingsView::Applies(PpoParameter parameter) const
{
    // A team actor and critic have separate optimizers: the value coefficient is unused.
    if (parameter == PpoParameter::ValueCoefficient && separateTeamNetworks_)
    {
        return false;
    }
    // A value the file sets stays visible and resettable, even when its schedule is off.
    return UsedWith(parameter, document_.Values()) || document_.IsSet(parameter);
}

std::size_t TrainSettingsView::AdvancedCount() const
{
    std::size_t count = 1; // the probes
    for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
    {
        PpoParameter const parameter = static_cast<PpoParameter>(index);
        count += FindMain(parameter) == nullptr && Applies(parameter) ? 1U : 0U;
    }
    return count;
}

void TrainSettingsView::DrawRow(PpoParameter parameter)
{
    if (!Applies(parameter))
    {
        return;
    }
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    editor::HelpEntry const* const help = editor::FindHelp(spec.name);
    MainSetting const* const main = FindMain(parameter);
    ImGui::PushID(spec.name);
    // Name: in amber when a warning above is about it; its tooltip keeps the detail.
    char const* const title = Label(parameter);
    // A setting a link of Run asked to show is marked like one a warning is about.
    bool const focused = focused_ == parameter;
    BeginSettingRow(title, warned_[static_cast<std::size_t>(parameter)] || focused);
    if (focused && scrollToFocused_)
    {
        focusedRowY_ = ImGui::GetItemRectMin().y;
    }
    // The same explanation on the name and on its "?": what it does in plain words, then the detail.
    std::string const plain = parameter == PpoParameter::Gamma ? HorizonExplanation(document_.Values()[parameter])
        : main != nullptr ? main->explanation : "";
    if (help != nullptr)
    {
        std::string const what = plain.empty() ? help->what : plain + "\n" + help->what;
        editor::HelpEntry entry = *help;
        entry.what = what.c_str();
        std::string const footer = Footer(spec, GestureHint(spec));
        HelpTooltip(entry, footer);
        HelpMark(nullptr);
        HelpTooltip(entry, footer);
    }
    SettingExplanation(help == nullptr ? plain.c_str() : nullptr);

    double value = document_.Values()[parameter];
    if (DrawValue(spec, value))
    {
        document_.Set(parameter, value, SameGesture());
        if (focused)
        {
            focused_.reset(); // changed: the mark has done its work
        }
    }
    if (main != nullptr && main->unit != nullptr)
    {
        SettingUnit(main->unit);
    }

    // State: the default applies, or the file sets the value and Reset removes it from the file.
    // A value written in the file but equal to the default changes nothing: it reads as the default.
    if (document_.IsSet(parameter) && document_.Values()[parameter] != spec.defaultValue)
    {
        char const* const choice = core::ChoiceName(parameter, spec.defaultValue);
        std::string const fallback = "default " + (choice != nullptr ? std::string(choice) : editor::NumberAsTyped(spec.defaultValue));
        if (SettingState(SettingMark::Changed, fallback.c_str()))
        {
            document_.Reset(parameter);
        }
    }
    else if (parameter == PpoParameter::Environments)
    {
        // A useful comparison: more environments than threads do not collect faster. Asked once: the system reads a file.
        static std::string const threads = "this PC has " + std::to_string(std::thread::hardware_concurrency()) + " threads";
        SettingState(SettingMark::Default, threads.c_str());
    }
    else
    {
        SettingState(SettingMark::Default);
    }
    ImGui::PopID();
}

char const* TrainSettingsView::Label(PpoParameter parameter)
{
    char const* const name = core::SpecOf(parameter).name;
    editor::HelpEntry const* const help = editor::FindHelp(name);
    return help != nullptr ? help->title : name;
}

namespace {

/** @brief A number typed, halved or doubled; true when it changed. */
bool DrawFactorField(double& value, float width, char const* format)
{
    // A long number, a replay memory of a million steps, widens its field rather than being cut.
    std::array<char, 32> text{};
    std::snprintf(text.data(), text.size(), format, value);
    float const needed = ImGui::CalcTextSize(text.data()).x + ImGui::GetStyle().FramePadding.x * 2.F;
    ImGui::SetNextItemWidth(std::max(width - ImGui::GetFontSize() * FactorButtonsInEms, needed));
    bool changed = NumberField("##value", value, format);
    ImGui::SameLine();
    if (ImGui::SmallButton("/2"))
    {
        value /= 2.0;
        changed = true;
    }
    ImGui::SetItemTooltip("Halve");
    ImGui::SameLine();
    if (ImGui::SmallButton("x2"))
    {
        value *= 2.0;
        changed = true;
    }
    ImGui::SetItemTooltip("Double");
    return changed;
}

/** @brief The field of a setting, and its buttons if it has any; true when the value changed. */
bool DrawValueField(core::PpoParameterSpec const& spec, double& value)
{
    float const width = ImGui::GetFontSize() * ValueWidthInEms;
    if (spec.choices != nullptr)
    {
        int choice = static_cast<int>(value);
        ImGui::SetNextItemWidth(width);
        if (!ImGui::Combo("##value", &choice, spec.choices, static_cast<int>(spec.choiceCount)))
        {
            return false;
        }
        value = static_cast<double>(choice);
        return true;
    }
    if (spec.logarithmic)
    {
        // A rate is changed by factors: a slider over six powers of ten cannot be aimed.
        bool const changed = DrawFactorField(value, width, "%.6g");
        if (changed) value = std::clamp(value, spec.minimum, spec.maximum);
        return changed;
    }
    if (spec.integral)
    {
        double const one = 1.0;
        double const ten = 10.0;
        if (IsSize(spec))
        {
            // Sizes are usually powers of two: halve and double are one click away.
            bool const changed = DrawFactorField(value, width, "%.0f");
            if (changed) value = std::floor(value);
            return changed;
        }
        ImGui::SetNextItemWidth(width);
        return ImGui::InputScalar("##value", ImGuiDataType_Double, &value, &one, &ten, "%.0f");
    }
    ImGui::SetNextItemWidth(width);
    float const speed = static_cast<float>((spec.maximum - spec.minimum) / DragPixelsPerRange);
    return ImGui::DragScalar("##value", ImGuiDataType_Double, &value, speed, &spec.minimum, &spec.maximum, "%.4g",
        ImGuiSliderFlags_AlwaysClamp);
}

} // namespace

bool TrainSettingsView::SameGesture()
{
    // The field that changed something and was not left since. A click on a button ends with none active.
    ImGuiID const field = ImGui::IsItemActive() ? ImGui::GetItemID() : 0;
    return std::exchange(changing_, field) == field && field != 0;
}

bool TrainSettingsView::DrawValue(core::PpoParameterSpec const& spec, double& value)
{
    // One item with its buttons: what is typed until the field is left is one change, undone at once.
    ImGui::BeginGroup();
    bool const changed = DrawValueField(spec, value);
    ImGui::EndGroup();
    return changed;
}

void TrainSettingsView::DrawProbes()
{
    std::size_t const every = document_.ProbeEvery();
    bool enabled = every != 0;
    ImGui::PushID("probes");
    SettingLabel("Probe the network blocks",
        "Measures every block of the actor and critic during a probed update: what it outputs and how much "
        "gradient reaches it. Shown in Progress > Probes; a probed update is a little slower.\n"
        "Teams (MAPPO) only. For a single agent, use Launch settings > Probes.");
    if (ImGui::Checkbox("##enabled", &enabled))
    {
        document_.SetProbeEvery(enabled ? DefaultProbeEvery : 0);
    }
    if (enabled)
    {
        ImGui::SameLine();
        int interval = static_cast<int>(every);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 5.F);
        if (ImGui::InputInt("##every", &interval, 0, 0))
        {
            document_.SetProbeEvery(static_cast<std::size_t>(std::max(interval, 1)));
        }
        ImGui::SetItemTooltip("Updates between two probed updates: 1 probes every update; 10 is enough to follow a long run.");
        SettingUnit("updates");
    }
    if (SettingState(enabled ? SettingMark::Changed : SettingMark::Default, enabled ? "default off" : "off by default"))
    {
        document_.SetProbeEvery(0);
    }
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
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ValueWidthInEms);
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
            if (!refusal.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            {
                ImGui::SetTooltip("%s", refusal.c_str());
            }
        }
        ImGui::EndCombo();
    }
    if (current != nullptr ? SettingState(SettingMark::Changed, "default PPO") : SettingState(SettingMark::Default))
    {
        document_.UseAlgorithm(nullptr);
    }
    ImGui::PopID();
}

void TrainSettingsView::DrawImprovement()
{
    ImGui::Spacing();
    SectionHeader("Starting point", "the copy of the teacher");
    StatusLine(editor::Health::Good, document_.RemembersDemonstrations()
            ? "The agent starts from the copy, and learns from the demonstrations as if it had lived them."
            : "The agent starts from the copy.");
    HelpMark("The copy already does about as well as its teacher. From there the agent tries small changes and keeps those that "
             "bring more reward: this is how it can pass its teacher.\n\n"
             "First its critic, the network that judges decisions, learns alone what the copy is worth. The start is therefore "
             "calm: the score should not fall much below that of the copy.\n\n"
             "The copy is in demonstrations/copy.ppokit.\ntraining.json key: improve");
    if (ImGui::TextLink("Start from zero instead")) document_.StartFromZero();
    ItemTooltip("The next new training forgets the copy and learns everything by itself. Undo brings it back.");
}

void TrainSettingsView::DrawOwnSettings(editor::AlgorithmEntry const& algorithm)
{
    std::string const warning = algorithm.check(document_.OwnValues());
    if (!warning.empty()) StatusLine(editor::Health::Watch, warning.c_str());
    else if (ready_) StatusLine(editor::Health::Good, "These values work together.");
    if (BeginSettings("main"))
    {
        DrawAlgorithm();
        // The choice just made shows its settings from the next frame.
        if (document_.Algorithm() == &algorithm)
        {
            for (std::size_t const index : algorithm.main) DrawOwnRow(algorithm, index);
        }
        EndSettings();
    }
    ImGui::Spacing();
    if (document_.Algorithm() == &algorithm && AdvancedSettingsFold(algorithm.count - algorithm.main.size(), advancedShown_)
        && BeginSettings("advanced"))
    {
        for (std::size_t index = 0; index < algorithm.count; ++index)
        {
            bool const main = std::find(algorithm.main.begin(), algorithm.main.end(), index) != algorithm.main.end();
            if (!main) DrawOwnRow(algorithm, index);
        }
        EndSettings();
    }
}

void TrainSettingsView::DrawOwnRow(editor::AlgorithmEntry const& algorithm, std::size_t index)
{
    core::PpoParameterSpec const& spec = algorithm.specs[index];
    editor::HelpEntry const& help = algorithm.help()[index];
    std::string const footer = Footer(spec, GestureHint(spec));
    ImGui::PushID(spec.name);
    bool const focused = focusedOwn_ == index;
    BeginSettingRow(help.title, focused);
    if (focused && scrollToFocused_) focusedRowY_ = ImGui::GetItemRectMin().y;
    HelpTooltip(help, footer);
    HelpMark(nullptr);
    HelpTooltip(help, footer);
    SettingExplanation(nullptr);
    double value = document_.OwnValue(index);
    if (DrawValue(spec, value))
    {
        document_.SetOwn(index, value, SameGesture());
        if (focused) focusedOwn_.reset();
    }
    bool const changed = document_.OwnIsSet(index) && document_.OwnValue(index) != spec.defaultValue;
    char const* const choice = core::ChoiceName(spec, spec.defaultValue);
    std::string const fallback = "default " + (choice != nullptr ? std::string(choice) : editor::NumberAsTyped(spec.defaultValue));
    if (changed ? SettingState(SettingMark::Changed, fallback.c_str()) : SettingState(SettingMark::Default))
    {
        document_.ResetOwn(index);
    }
    ImGui::PopID();
}

void TrainSettingsView::Analyse()
{
    advice_ = editor::CheckPpoParameters(document_.Values());
    warned_.fill(false);
    for (editor::PpoAdvice const& entry : advice_)
    {
        if (entry.level != editor::AdviceLevel::Warning)
        {
            continue;
        }
        for (PpoParameter const parameter : entry.parameters)
        {
            warned_[static_cast<std::size_t>(parameter)] = true;
        }
    }
    analysedText_ = document_.Text();
}

} // namespace ppokit::studio
