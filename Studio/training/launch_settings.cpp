// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file
 * @brief Show the effective project defaults and replace selected arguments when launching.
 */
#include "launch_settings.hpp"

#include "ppokit/editor/number_text.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"
#include "page_keys.hpp"
#include "step_field.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <imgui_internal.h> // The frames a panel stays hidden while it is measured: the public header does not give them.
#include <algorithm>
#include <cfloat>
#include <charconv>
#include <filesystem>
#include <initializer_list>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ppokit::studio {
namespace {
/** @brief Bounds of the graceful stop timeout, in seconds. */
constexpr double MinimumStopSeconds = 1.;
constexpr double MaximumStopSeconds = 300.;
/** @brief Most collection threads one can ask for. */
constexpr double MaximumCollectionThreads = 256.;
/** @brief Bounds of the period of the learning history and of the probes, in updates. */
constexpr int MinimumHistoryEvery = 1;
constexpr int MaximumHistoryEvery = 1000000;
constexpr int MaximumProbeEvery = 1000000;
/** @brief Longest training one can ask for, in updates. */
constexpr double MostUpdates = 1e9;
/** @brief Updates of a training when neither the project nor the user says it (ppokit-run). */
constexpr std::uint64_t UsualUpdates = 100;
/** @brief Width of the panel, in font sizes: the rows of its widest list. */
constexpr float PanelWidthInEms = 44.F;
/** @brief Width of the list that says what the length counts, in font sizes. */
constexpr float LengthKindWidthInEms = 6.5F;
/** @brief Frames before the panel knows the height of what was just opened. */
constexpr int FramesToSettle = 3;
constexpr char NothingToContinue[] = "Nothing to continue: this project is not trained yet.";
/** @brief The start and the length of a project whose environment gives them (schema::Project::environmentRunProfile). */
constexpr char EnvironmentDecides[] = "As the environment decides";
/** @brief The button that opens the panel, named in the messages that send there. */
constexpr char OpenerLabel[] = "Launch settings";
constexpr char PanelId[] = "launch-settings";

void EraseOptions(std::vector<std::string>& args, std::initializer_list<std::string_view> flags, bool withValue)
{
    for (auto it = args.begin(); it != args.end();)
    {
        bool matched = false;
        for (auto const flag : flags) matched = matched || *it == flag;
        if (matched)
        {
            it = args.erase(it);
            if (withValue && it != args.end()) it = args.erase(it);
        }
        else ++it;
    }
}

/** @brief Throws when the interval of the probes in the command cannot be replaced: a missing one must never consume --resume or --fresh. */
void CheckProbeInterval(std::vector<std::string> const& args)
{
    for (std::size_t i = 0; i < args.size(); ++i)
    {
        if (args[i] != "--probe-every") continue;
        if (++i == args.size()) throw std::runtime_error("Missing project value for --probe-every.");
        auto const& value = args[i];
        auto const end = value.data() + value.size();
        std::uint32_t interval = 0;
        auto const parsed = std::from_chars(value.data(), end, interval);
        if (parsed.ec != std::errc{} || parsed.ptr != end || interval == 0)
            throw std::runtime_error("Cannot override an invalid or ambiguous --probe-every in the project command.");
    }
}

void Option(std::string const& label, std::string const& value, std::string& selected)
{
    if (ImGui::Selectable(label.c_str(), selected == value)) selected = value;
}

/** @brief The agent a command of the project takes when nothing else is chosen, or why it cannot be read. */
std::string OwnPolicy(schema::Project const& project, schema::ProjectCommand command)
{
    try
    {
        auto const declared = schema::DeclaredPolicy(project, command);
        if (!declared.role.empty()) return declared.role;
        // Without a selection, inference plays the BEST when there is one (ppokit-run play).
        if (declared.file.empty() && command == schema::ProjectCommand::Inference) return "BEST, else LATEST";
        return (declared.file.empty() ? project.Policy() : declared.file).filename().u8string();
    }
    catch (std::exception const& error) { return error.what(); }
}

/** @brief The agent a command plays with: that of the project first, by its name. */
void DrawPolicy(char const* label, std::string const& own, LaunchSettings::PolicyChoice& choice, std::vector<schema::PolicyReference> const& references)
{
    ImGui::PushID(label);
    SettingLabel(label, "BEST is the best agent an evaluation kept, LATEST the last one trained.");
    if (ImGui::BeginCombo("##policy", choice.role.empty() ? own.c_str() : choice.role.c_str()))
    {
        Option(own + "##own", "", choice.role);
        for (std::string const role : {"LATEST", "BEST"})
            if (role != own) Option(role, role, choice.role);
        for (auto const& ref : references)
            if (ref.role != own) Option(ref.role, ref.role, choice.role);
        Option("Custom file", "CUSTOM", choice.role);
        ImGui::EndCombo();
    }
    SettingState(SettingMark::None);
    if (choice.role == "CUSTOM")
    {
        SettingLabel("Policy file", "A .ppokit file: its path from the folder of the project, or the whole path.");
        ImGui::InputText("##file", choice.customFile.data(), choice.customFile.size());
        SettingState(SettingMark::None);
        if (!choice.customFile.front()) StatusLine(editor::Health::Watch, "Enter a file.");
    }
    ImGui::PopID();
}

/**
 * @brief Puts the next window under the button just drawn, their right edges aligned, inside the window of the studio.
 * @return The greatest height it can have.
 */
float PlaceUnderButton()
{
    ImGuiViewport const& viewport = *ImGui::GetMainViewport();
    float const gap = ImGui::GetStyle().ItemSpacing.y;
    float const width = std::min(ImGui::GetFontSize() * PanelWidthInEms, viewport.WorkSize.x - 2.F * gap);
    ImVec2 const button = ImGui::GetItemRectMax();
    ImVec2 const corner(std::max(viewport.WorkPos.x + gap, button.x - width), button.y + gap);
    float const height = std::max(1.F, viewport.WorkPos.y + viewport.WorkSize.y - corner.y - gap);
    ImGui::SetNextWindowPos(corner);
    ImGui::SetNextWindowSizeConstraints(ImVec2(width, 0.F), ImVec2(width, height));
    return height;
}

/** @brief A number of updates in `width` pixels. */
bool UpdatesField(char const* id, int& every, float width)
{
    double number = every;
    ImGui::SetNextItemWidth(width);
    if (!StepField(id, number, {1., MaximumHistoryEvery, NumberStep::One, true})) return false;
    every = static_cast<int>(number);
    return true;
}

/** @brief A box and, once it is checked, the updates between two records: both in the width of a field. */
bool DrawEvery(char const* box, bool& on, int& every)
{
    float const left = ImGui::GetCursorPosX();
    bool const changed = ImGui::Checkbox(box, &on);
    if (on)
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "every");
        ImGui::SameLine();
        (void)UpdatesField("##every", every, left + SettingFieldWidth() - ImGui::GetCursorPosX());
        SettingUnit("updates");
    }
    SettingState(SettingMark::None);
    return changed;
}

/** @brief Whether the last training is there to continue. */
bool Trained(schema::Project const& project)
{
    std::error_code error;
    return std::filesystem::is_regular_file(project.LatestCheckpoint(), error);
}

/** @brief How the train command of a project starts when nothing else is asked; Project when only its environment knows. */
LaunchSettings::Start StartOf(schema::Project const& project)
{
    editor::TrainStart const asked = project.program.train
        ? editor::TrainStartOf(project.program.train->arguments, project.environmentRunProfile) : editor::TrainStart::Default;
    if (asked == editor::TrainStart::Environment) return LaunchSettings::Start::Project;
    // Without an option, the last training is continued when there is one.
    bool const continues = asked == editor::TrainStart::Resume || (asked == editor::TrainStart::Default && Trained(project));
    return continues ? LaunchSettings::Start::Resume : LaunchSettings::Start::Fresh;
}

/** @brief How long the train command of a project trains when nothing else is asked. */
struct OwnLength final
{
    /** @brief Additional, Absolute, or Project for a training that ends without a number of updates. */
    LaunchSettings::Budget kind = LaunchSettings::Budget::Additional;
    std::uint64_t updates = UsualUpdates;
    /** @brief The choice of a kind Project, and the words of the way back to it. */
    char const* text = nullptr;
    char const* back = nullptr;
};

OwnLength LengthOf(schema::Project const& project)
{
    OwnLength length;
    if (!project.program.train) return length;
    bool numbered = false;
    bool curriculum = false;
    std::vector<std::string> const& arguments = project.program.train->arguments;
    for (auto argument = arguments.begin(); argument != arguments.end(); ++argument)
    {
        curriculum = curriculum || *argument == "--until-curriculum";
        bool const total = *argument == "--until-update";
        if ((!total && *argument != "--updates") || std::next(argument) == arguments.end()) continue;
        std::string const& value = *std::next(argument);
        std::uint64_t updates = 0;
        if (std::from_chars(value.data(), value.data() + value.size(), updates).ec != std::errc{} || updates == 0) continue;
        numbered = true;
        length = {total ? LaunchSettings::Budget::Absolute : LaunchSettings::Budget::Additional, updates};
    }
    if (numbered) return length;
    if (curriculum) return {LaunchSettings::Budget::Project, UsualUpdates, "Until the curriculum ends", "the end of the curriculum"};
    if (project.environmentRunProfile) return {LaunchSettings::Budget::Project, UsualUpdates, EnvironmentDecides, "the length of the environment"};
    return length;
}

/** @brief How a number of updates counts. */
char const* LengthText(LaunchSettings::Budget kind)
{
    return kind == LaunchSettings::Budget::Additional ? "more" : "in total";
}

/** @brief What the length counts, in the next item width. @return The other choice just made. */
std::optional<LaunchSettings::Budget> PickLength(LaunchSettings::Budget shown, OwnLength const& own)
{
    std::optional<LaunchSettings::Budget> picked;
    if (!ImGui::BeginCombo("##length", shown == LaunchSettings::Budget::Project ? own.text : LengthText(shown))) return picked;
    for (LaunchSettings::Budget const kind : {LaunchSettings::Budget::Project, LaunchSettings::Budget::Additional, LaunchSettings::Budget::Absolute})
    {
        if (kind == LaunchSettings::Budget::Project && own.text == nullptr) continue;
        if (ImGui::Selectable(kind == LaunchSettings::Budget::Project ? own.text : (std::string("Updates ") + LengthText(kind)).c_str(), kind == shown)
            && kind != shown) picked = kind;
    }
    ImGui::EndCombo();
    return picked;
}

char const* StartText(LaunchSettings::Start start)
{
    if (start == LaunchSettings::Start::Project) return EnvironmentDecides;
    return start == LaunchSettings::Start::Resume ? "Continue the last training" : "Start from scratch";
}
} // namespace

void LaunchSettings::ConfigureProbes(schema::Project const& project, std::size_t maximumAgents)
{
    // Use the loaded manifest only. The runner checks the actual extension before training.
    auto const& train = project.program.train;
    bool const graph = train && !train->arguments.empty() && train->arguments.front() == "train"
        && std::filesystem::path(schema::CommandExecutable(project, schema::ProjectCommand::Train)).stem() == "ppokit-run"
        && std::filesystem::path(project.networkLibrary).stem() == "ppokit_graph_network";
    offerProbes_ = graph && maximumAgents == 1;
    if (!offerProbes_) recordProbes = false;
    auto const slots = graph && maximumAgents > 1 ? maximumAgents : 0;
    if (slots != teamSlots_)
    {
        recordTeam = false;
        // 64 characters and a separator per agent, plus room to detect an overlong entry.
        std::size_t const bytes = 65 * std::min<std::size_t>(slots, 256) + 1;
        teamRoles.assign(bytes, 0);
        teamIdentities.assign(bytes, 0);
        teamLabelError_.clear();
    }
    teamSlots_ = slots;
}

void LaunchSettings::ConfigureHistory(schema::Project const& project)
{
    // The files of a project may be read again while it is open: the choice of the user stays.
    if (projectHistory_ || !project.program.train) return;
    std::vector<std::string> const& arguments = project.program.train->arguments;
    auto const flag = std::find(arguments.begin(), arguments.end(), "--history-every");
    if (flag == arguments.end() || std::next(flag) == arguments.end()) return;
    std::string const& value = *std::next(flag);
    int every = 0;
    auto const parsed = std::from_chars(value.data(), value.data() + value.size(), every);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || every < MinimumHistoryEvery) return;
    projectHistory_ = true;
    keepHistory = true;
    historyEvery = std::min(every, MaximumHistoryEvery);
}

std::vector<std::string> LaunchSettings::Arguments(schema::ProjectCommand command, std::vector<std::string> args) const
{
    competition_.Apply(command, args);
    if (command == schema::ProjectCommand::Train)
    {
        ReplaceTrainArguments(args);
        return args;
    }
    auto const& policy = command == schema::ProjectCommand::Evaluate ? evaluation : inference;
    if (policy.role.empty()) return args;
    EraseOptions(args, {"--best"}, false);
    EraseOptions(args, {"--policy", "--model"}, true);
    if (policy.role == "CUSTOM")
    {
        if (!policy.customFile.front()) throw std::runtime_error("Choose a custom policy file.");
        args.insert(args.end(), {"--policy", editor::TypedPath(policy.customFile.data()).u8string()});
    }
    else args.insert(args.end(), {"--model", policy.role});
    return args;
}

void LaunchSettings::ReplaceTrainArguments(std::vector<std::string>& args) const
{
    bool const probes = offerProbes_ && recordProbes;
    // Validate before any rewrites.
    if (probes) CheckProbeInterval(args);
    if (teamSlots_ && recordTeam) AddTeamDiagnostics(args);
    if (start != Start::Project)
    {
        EraseOptions(args, {"--fresh", "--resume"}, false);
        args.push_back(start == Start::Fresh ? "--fresh" : "--resume");
    }
    if (budget != Budget::Project)
    {
        if (!updates) throw std::runtime_error("The update budget must be positive.");
        EraseOptions(args, {"--updates", "--until-update"}, true);
        args.insert(args.end(), {budget == Budget::Additional ? "--updates" : "--until-update", std::to_string(updates)});
    }
    // Automatic is ppokit-run's own default: only an explicit number becomes an argument.
    if (collectionThreads != 0)
    {
        EraseOptions(args, {"--threads"}, true);
        args.insert(args.end(), {"--threads", std::to_string(collectionThreads)});
    }
    // Without a history the box knows of, unchecked leaves the command of the project as it is.
    if (keepHistory || projectHistory_) EraseOptions(args, {"--history-every"}, true);
    if (keepHistory)
    {
        args.insert(args.end(), {"--history-every",
            std::to_string(std::clamp(historyEvery, MinimumHistoryEvery, MaximumHistoryEvery))});
    }
    if (probes)
    {
        EraseOptions(args, {"--probe-every"}, true);
        args.insert(args.end(), {"--probe-every", std::to_string(std::clamp(probeEvery, 1, MaximumProbeEvery))});
    }
}

void LaunchSettings::AddTeamDiagnostics(std::vector<std::string>& args) const
{
    for (auto const& arg : args)
        if (arg == "--team-diagnostics-every" || arg == "--team-roles" || arg == "--team-identities")
            throw std::runtime_error("The project already sets MAPPO diagnostics. Uncheck the launch override.");
    CheckTeamLabels();
    args.insert(args.end(), {"--team-diagnostics-every", std::to_string(std::clamp(teamEvery, 1, MaximumProbeEvery))});
    if (teamRoles.front()) args.insert(args.end(), {"--team-roles", teamRoles.data()});
    if (teamIdentities.front()) args.insert(args.end(), {"--team-identities", teamIdentities.data()});
}

float LaunchSettings::OpenerWidth()
{
    return IconLabelButtonWidth(OpenerLabel);
}

void LaunchSettings::Draw(schema::Project const& project, std::vector<schema::PolicyReference> const& references,
    bool runnerOptions, std::vector<std::filesystem::path> const& programs, std::function<void()> const& computers)
{
    if (IconLabelButton(OpenerLabel, StudioIcon::Settings, "How the next Train, Evaluate or Play starts.")) ImGui::OpenPopup(PanelId);
    float const height = PlaceUnderButton();
    if (!ImGui::BeginPopup(PanelId)) return;
    // One frame measures the choices, the next one the panel around them: it is then shown at its size and place.
    if (ImGui::IsWindowAppearing()) ImGui::GetCurrentWindow()->HiddenFramesCannotSkipItems = 2;
    // Escape in the window that adds a computer closes that window, not this panel with it.
    bool const focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows | ImGuiFocusedFlags_NoPopupHierarchy);
    // In a field it gives the text back first.
    bool const typing = ImGui::GetIO().WantTextInput;
    TitleText("Launch settings");
    HelpMark("For the launches of this window. Only explicit Save buttons write files.");
    // Done stays in view under the choices.
    ImGuiStyle const& style = ImGui::GetStyle();
    float const below = 2.F * style.ItemSpacing.y + ImGui::GetFrameHeight() + style.WindowPadding.y;
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.F, 0.F),
        ImVec2(FLT_MAX, std::max(ImGui::GetFrameHeight(), height - ImGui::GetCursorPosY() - below)));
    if (ImGui::BeginChild("choices", ImVec2(0.F, 0.F), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_NavFlattened))
    {
        if (runnerOptions)
        {
            DrawRunnerOptions(project, references, programs, computers);
        }
        else if (BeginSettings("stop", LaunchColumns))
        {
            DrawStopTimeout();
            EndSettings();
        }
    }
    ImGui::EndChild();
    ImGui::Spacing();
    constexpr char Done[] = "Done";
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - ButtonWidth(Done));
    if (ImGui::Button(Done) || (focused && !typing && CancelPressed())) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void LaunchSettings::DrawRunnerOptions(schema::Project const& project,
    std::vector<schema::PolicyReference> const& references, std::vector<std::filesystem::path> const& programs,
    std::function<void()> const& computers)
{
    if (BeginSettings("launch", LaunchColumns))
    {
        DrawStart(project);
        DrawLength(project);
        SettingLabel("Learning history", "Snapshots of the agent along the training: the Time machine replays the same episodes with each of "
                                         "them. The training gives the same result with and without.");
        DrawEvery("Keep##history", keepHistory, historyEvery);
        EndSettings();
    }
    competition_.Draw(project, programs);
    if (computers) computers();
    bool const before = advancedShown_;
    AdvancedSettingsFold(offerProbes_ || teamSlots_ ? 5 : 4, advancedShown_);
    if (advancedShown_ && !before) reveal_ = FramesToSettle;
    // Just opened, it is in sight: its line goes up as far as something under it needs the room.
    if (reveal_ > 0)
    {
        --reveal_;
        ImGui::SetScrollHereY(0.F);
    }
    if (advancedShown_) DrawAdvanced(project, references);
}

void LaunchSettings::DrawStart(schema::Project const& project)
{
    bool const trained = Trained(project);
    Start const own = StartOf(project);
    Start const shown = start == Start::Project ? own : start;
    SettingLabel("Start", "Continue goes on with the last agent. Start from scratch makes a new one and archives the former run.");
    if (ImGui::BeginCombo("##start", StartText(shown)))
    {
        for (Start const choice : {Start::Project, Start::Resume, Start::Fresh})
        {
            if (choice == Start::Project && own != Start::Project) continue;
            bool const offered = choice != Start::Resume || trained;
            if (ImGui::Selectable(StartText(choice), choice == shown, offered ? ImGuiSelectableFlags_None : ImGuiSelectableFlags_Disabled))
                start = choice == own ? Start::Project : choice;
            if (!offered) ItemTooltip(NothingToContinue);
        }
        ImGui::EndCombo();
    }
    if (shown == Start::Resume && !trained) StatusLine(editor::Health::Watch, NothingToContinue);
    SettingState(SettingMark::None);
}

void LaunchSettings::DrawLength(schema::Project const& project)
{
    OwnLength const own = LengthOf(project);
    bool const changed = budget != Budget::Project;
    Budget const kind = changed ? budget : own.kind;
    std::uint64_t const number = changed || own.kind == Budget::Project ? updates : own.updates;
    auto const set = [&](Budget asked, std::uint64_t count) {
        updates = std::max<std::uint64_t>(1, count);
        // The length of the project: its command is left as it is.
        budget = asked == own.kind && (asked == Budget::Project || updates == own.updates) ? Budget::Project : asked;
    };
    SettingLabel("Length", "The updates of the next training. It also ends when its curriculum is completed or its goal is reached.");
    if (kind != Budget::Project)
    {
        double typed = static_cast<double>(number);
        if (StepField("##updates", typed, {1., MostUpdates, NumberStep::Factor, true})) set(kind, static_cast<std::uint64_t>(typed));
        SettingUnit("updates");
        SettingState(SettingMark::None);
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * LengthKindWidthInEms);
    }
    if (std::optional<Budget> const picked = PickLength(kind, own))
    {
        // "100 more" after 500 updates is "600 in total", and "100 in total" from scratch.
        bool const fromScratch = (start == Start::Project ? StartOf(project) : start) == Start::Fresh;
        auto const checkpoint = fromScratch ? std::nullopt : editor::ReadTrainCheckpoint(project.LatestCheckpoint());
        std::uint64_t const done = checkpoint ? checkpoint->update.value_or(0) : 0;
        if (*picked == Budget::Absolute) set(*picked, number + (kind == Budget::Additional ? done : 0));
        else set(*picked, kind == Budget::Absolute && number > done ? number - done : number);
    }
    if (kind == Budget::Project) SettingState(SettingMark::None);
    if (!changed) return;
    ContinueLine(ImGui::GetFrameHeight());
    std::string const text = own.back != nullptr ? std::string(own.back) : editor::CountText(own.updates, "update") + ' ' + LengthText(own.kind);
    if (IconButton("own-length", StudioIcon::Undo, ("Back to " + text).c_str())) budget = Budget::Project;
}

void LaunchSettings::DrawAdvanced(schema::Project const& project, std::vector<schema::PolicyReference> const& references)
{
    if (!BeginSettings("advanced", LaunchColumns)) return;
    DrawPolicy("Evaluate with", OwnPolicy(project, schema::ProjectCommand::Evaluate), evaluation, references);
    DrawPolicy("Play with", OwnPolicy(project, schema::ProjectCommand::Inference), inference, references);
    if (offerProbes_)
    {
        SettingLabel("Probes", "Measures the blocks of the network during the training, for Progress > Probes. Unchecked, the project decides.");
        DrawEvery("Record##probes", recordProbes, probeEvery);
    }
    if (teamSlots_) DrawTeamDiagnostics();
    DrawCollectionThreads();
    DrawStopTimeout();
    EndSettings();
}

void LaunchSettings::DrawStopTimeout()
{
    SettingLabel("Wait when stopping", "Stop asks the training to save its checkpoint and end. A training that has not ended "
                                       "after this many seconds is ended by the Studio.");
    double seconds = stopTimeoutSeconds;
    if (StepField("##stop-timeout", seconds, {MinimumStopSeconds, MaximumStopSeconds, NumberStep::One, true}))
        stopTimeoutSeconds = static_cast<int>(seconds);
    SettingUnit("seconds");
    SettingState(SettingMark::None);
}

bool LaunchSettings::DrawHistory()
{
    bool changed = ImGui::Checkbox("Keep learning history", &keepHistory);
    ItemTooltip("The next trainings keep a snapshot of the policy along the way (ppokit-run --history-every): "
                "the Time machine then replays the same episodes with each of them. The training itself is "
                "unchanged, and gives the same result.");
    if (keepHistory)
    {
        constexpr float WidthInEms = 9.F;
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "every");
        ImGui::SameLine();
        changed = UpdatesField("##history-every", historyEvery, ImGui::GetFontSize() * WidthInEms) || changed;
        ItemTooltip("Updates between two snapshots. Their number stays bounded: over a long training the older "
                    "ones are thinned, dense at the start and sparser later.");
        SettingUnit("updates");
    }
    return changed;
}

void LaunchSettings::DrawCollectionThreads()
{
    SettingLabel("Threads", "Threads that step the parallel environments. Automatic uses what the processor allows when it "
                            "pays. They change the speed only: the result is the same with any number.");
    float const left = ImGui::GetCursorPosX();
    bool automatic = collectionThreads == 0;
    if (ImGui::Checkbox("Automatic", &automatic)) collectionThreads = automatic ? 0 : 1;
    if (!automatic)
    {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(left + SettingFieldWidth() - ImGui::GetCursorPosX());
        double threads = std::max(1, collectionThreads);
        StepField("##threads", threads, {1., MaximumCollectionThreads, NumberStep::One, true});
        collectionThreads = static_cast<int>(threads);
    }
    SettingState(SettingMark::None);
}

void LaunchSettings::CheckTeamLabels() const
{
    if (teamSlots_ > 256) throw std::invalid_argument("MAPPO diagnostics support at most 256 agents.");
    if (teamRoles.front()) runtime::ParseTeamLabels(teamRoles.data(), teamSlots_, runtime::TeamLabelList::Roles);
    if (teamIdentities.front()) runtime::ParseTeamLabels(teamIdentities.data(), teamSlots_, runtime::TeamLabelList::Identities);
}

void LaunchSettings::DrawTeamDiagnostics()
{
    SettingLabel("MAPPO diagnostics", "Samples the team in Progress > Probes. Higher intervals reduce CPU and journal cost. Unchecked, the "
                                      "project decides.");
    bool changed = DrawEvery("Record##team", recordTeam, teamEvery);
    if (!recordTeam) return;
    char const* roles = "One role per agent";
    char const* identities = "One name per agent";
    if (teamSlots_ == 2) { roles = "lead,wing"; identities = "A,B"; }
    if (teamSlots_ == 3) { roles = "lead,wing,wing"; identities = "A,B,C"; }
    std::string const agents = std::to_string(teamSlots_);
    std::string const order = "Optional. For " + agents + " agents, " + agents + " names in slot order, separated by commas. ";
    SettingLabel("Roles", (order + "Agents can share roles. Each role adds a backward pass on a sampled minibatch.").c_str());
    changed |= ImGui::InputTextWithHint("##team-roles", roles, teamRoles.data(), teamRoles.size());
    SettingState(SettingMark::None);
    SettingLabel("Identities", (order + "Use unique names. Leave empty if different agents can use the same slot.").c_str());
    changed |= ImGui::InputTextWithHint("##team-identities", identities, teamIdentities.data(), teamIdentities.size());
    if (changed)
    {
        teamLabelError_.clear();
        try { CheckTeamLabels(); }
        catch (std::invalid_argument const& error) { teamLabelError_ = error.what(); }
    }
    if (!teamLabelError_.empty()) StatusLine(editor::Health::Problem, teamLabelError_.c_str());
    SettingState(SettingMark::None);
}
} // namespace ppokit::studio
