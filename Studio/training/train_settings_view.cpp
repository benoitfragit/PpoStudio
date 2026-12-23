/**
 * @file studio/train_settings_view.cpp
 * @brief Drawing of the PPO parameter editor of train.json.
 */
#include "train_settings_view.hpp"

#include "help_tooltip.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/ppo_help.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iomanip>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

using core::PpoParameter;

/** @brief One of the settings shown first: its name and its explanation in plain words. */
struct MainSetting final
{
    PpoParameter parameter;
    char const* label;
    /** @brief One sentence; the horizon writes its own (HorizonExplanation). */
    char const* explanation;
    /** @brief Unit written after the value, or nullptr. */
    char const* unit;
};

/** @brief The five settings that matter most, in reading order; the others are advanced. */
constexpr std::array<MainSetting, 5> MainSettings{{
    {PpoParameter::ActorLearningRate, "Learning rate", "Size of each learning step. Lower it if the curves jump around.",
        nullptr},
    {PpoParameter::Gamma, "Horizon (gamma)", nullptr, nullptr},
    {PpoParameter::RolloutSteps, "Data per update", "Steps collected before each update. More is steadier but slower.",
        "steps"},
    {PpoParameter::EntropyCoefficient, "Exploration", "Higher keeps the agent trying new actions for longer.", nullptr},
    {PpoParameter::Environments, "Parallel environments", "Episodes run at the same time while collecting.", nullptr},
}};

/** @brief Number of advanced settings: every parameter that is not a main one, and the probes. */
constexpr std::size_t AdvancedCount = core::PpoParameterCount - MainSettings.size() + 1;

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

/** @brief A number as a user would read it (0.0003, 4096, 0.99). */
std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(10) << value;
    return text.str();
}

/**
 * @brief Why a parameter does nothing with the other values (the schedule it belongs to is
 *        off), or null when it is used.
 */
char const* UnusedBecause(PpoParameter parameter, core::PpoParameterValues const& values) noexcept
{
    bool const adaptiveRate = values[PpoParameter::LearningRateSchedule]
        == static_cast<double>(core::LearningRateSchedule::KlAdaptive);
    bool const entropySchedule =
        values[PpoParameter::EntropySchedule] != static_cast<double>(core::EntropySchedule::Constant);
    switch (parameter)
    {
    case PpoParameter::MinimumActorLearningRate:
    case PpoParameter::MaximumActorLearningRate:
        return adaptiveRate ? nullptr : "Bounds of the KL-adaptive learning rate: learning_rate_schedule is constant.";
    case PpoParameter::FinalEntropyCoefficient:
    case PpoParameter::EntropyScheduleUpdates:
        return entropySchedule ? nullptr : "Used by an entropy schedule: entropy_schedule is constant.";
    default:
        return nullptr;
    }
}

/** @brief Sizes that are usually powers of two get halve/double buttons. */
bool IsSize(PpoParameter parameter) noexcept
{
    return parameter == PpoParameter::RolloutSteps || parameter == PpoParameter::Minibatch;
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
    return std::string("training.json key: ") + spec.name + "\nDefault " + Shown(spec.defaultValue) + ", range ["
        + Shown(spec.minimum) + ", " + Shown(spec.maximum) + "]\n" + gesture;
}

char const* GestureHint(PpoParameter parameter) noexcept
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
    if (spec.choices != nullptr)
    {
        return "Pick one in the list.";
    }
    if (IsSize(parameter))
    {
        return "Type a whole number, or halve / double it with the buttons.";
    }
    if (spec.logarithmic)
    {
        return "Drag the slider (logarithmic scale), or Ctrl+click to type a value.";
    }
    if (spec.integral)
    {
        return "Type a whole number, or use the - / + buttons.";
    }
    return "Drag to adjust, or double-click to type a value.";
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
    if (BeginViewColumn("training"))
    {
        DrawHeader();
        ImGui::BeginDisabled(!editingAllowed_);
        DrawVerdict();
        // A search or a trial in progress is what matters now: first. At rest the settings come first.
        bool const running = tune != nullptr && (tune->searching || tune->tryingChange);
        if (running) asked = DrawTools(*tune);
        if (BeginSettings("main"))
        {
            for (MainSetting const& setting : MainSettings)
            {
                DrawRow(setting.parameter);
            }
            EndSettings();
        }
        ImGui::Spacing();
        if (AdvancedSettingsLink(AdvancedCount, advancedShown_) && BeginSettings("advanced"))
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
        if (tune != nullptr && !running) asked = DrawTools(*tune);
        ImGui::EndDisabled();
    }
    EndViewColumn();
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
            && UnusedBecause(parameter, document_.Values()) == nullptr) acting.push_back(parameter);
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

std::string TrainSettingsView::HeaderNote() const
{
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

void TrainSettingsView::DrawHeaderState()
{
    if (statusIsError_)
    {
        StatusLine(editor::Health::Watch, status_.c_str());
    }
    if (!editingAllowed_)
    {
        MutedWrapped("Read-only while a process is running.");
    }
}

void TrainSettingsView::DrawHeader()
{
    bool const exists = std::filesystem::exists(path_);
    std::string const note = HeaderNote();
    std::string const file = path_.lexically_normal().string();
    std::string const saveHelp = "Write " + file + " (Ctrl+S). Only the parameters you set are written.";
    std::optional<std::size_t> const action = ViewHeader("Training",
        "How PPO learns. The settings that matter most come first; the rest keeps working values.",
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
    DrawHeaderState();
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
    if (warned) return;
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
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S))
    {
        Save();
    }
}

void TrainSettingsView::DrawRow(PpoParameter parameter)
{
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
        std::string const footer = Footer(spec, GestureHint(parameter));
        HelpTooltip(entry, footer);
        HelpMark(nullptr);
        HelpTooltip(entry, footer);
    }
    SettingExplanation(help == nullptr ? plain.c_str() : nullptr);

    if (parameter == PpoParameter::ValueCoefficient && separateTeamNetworks_)
    {
        ImGui::TextDisabled("Not applicable");
        ImGui::SetItemTooltip("The team actor and critic have separate optimizers; this coefficient is unused.");
        SettingState(SettingMark::None);
        ImGui::PopID();
        return;
    }
    // A value the file sets stays visible and resettable, even when its schedule is off.
    char const* const unused = UnusedBecause(parameter, document_.Values());
    if (unused != nullptr && !document_.IsSet(parameter))
    {
        ImGui::TextDisabled("Not applicable");
        ImGui::SetItemTooltip("%s", unused);
        SettingState(SettingMark::None);
        ImGui::PopID();
        return;
    }
    double value = document_.Values()[parameter];
    if (DrawValue(parameter, value))
    {
        document_.Set(parameter, value, ImGui::IsItemActive() && !ImGui::IsItemActivated());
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
        std::string const fallback = "default " + (choice != nullptr ? std::string(choice) : Shown(spec.defaultValue));
        if (SettingState(SettingMark::Changed, fallback.c_str()))
        {
            document_.Reset(parameter);
        }
    }
    else if (parameter == PpoParameter::Environments)
    {
        // A useful comparison: more environments than threads do not collect faster.
        std::string const threads = "this PC has " + std::to_string(std::thread::hardware_concurrency()) + " threads";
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
    if (MainSetting const* const main = FindMain(parameter)) return main->label;
    char const* const name = core::SpecOf(parameter).name;
    editor::HelpEntry const* const help = editor::FindHelp(name);
    return help != nullptr ? help->title : name;
}

namespace {

/** @brief A number typed, halved or doubled; true when it changed. */
bool DrawFactorField(double& value, float width, char const* format)
{
    ImGui::SetNextItemWidth(width - ImGui::GetFontSize() * FactorButtonsInEms);
    bool changed = ImGui::InputScalar("##value", ImGuiDataType_Double, &value, nullptr, nullptr, format);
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

} // namespace

bool TrainSettingsView::DrawValue(PpoParameter parameter, double& value)
{
    core::PpoParameterSpec const& spec = core::SpecOf(parameter);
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
        if (IsSize(parameter))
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
