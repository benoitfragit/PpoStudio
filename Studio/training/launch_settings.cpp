// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file
 * @brief Show the effective project defaults and replace selected arguments when launching.
 */
#include "launch_settings.hpp"

#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/runtime/team_diagnostics.hpp"
#include "page_keys.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <imgui_internal.h> // The frames a panel stays hidden while it is measured: the public header does not give them.
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string_view>

namespace ppokit::studio {
namespace {
/** @brief Bounds of the graceful stop timeout, in seconds. */
constexpr int MinimumStopSeconds = 1;
constexpr int MaximumStopSeconds = 300;
/** @brief Width of the fields of the panel, in font sizes. */
constexpr float ValueFieldInEms = 15.F;
/** @brief The same for a field whose text is longer. */
constexpr float WidestFieldInEms = 24.F;
/** @brief Bounds of an explicit number of collection threads, and the width of its field. */
constexpr int MinimumCollectionThreads = 1;
constexpr int MaximumCollectionThreads = 256;
constexpr float ThreadsFieldWidthInEms = 8.F;
/** @brief Bounds of the period of the learning history, in updates, and the width of its field. */
constexpr int MinimumHistoryEvery = 1;
constexpr int MaximumHistoryEvery = 1000000;
constexpr float HistoryFieldWidthInEms = 6.F;
constexpr int MaximumProbeEvery = 1000000;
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

void Option(std::string const& label, std::string const& value, std::string& selected)
{
    if (ImGui::Selectable(label.c_str(), selected == value)) selected = value;
}
/** @brief Name of a choice, its explanation behind a "?", then the cursor in the column of the values. */
void Field(char const* label, char const* help)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    HelpMark(help);
    ImGui::SameLine(ImGui::GetFontSize() * LaunchValueColumnInEms);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ValueFieldInEms);
}

/** @brief Show the mode's declared default next to its independent override. */
void DrawPolicy(schema::Project const& project, schema::ProjectCommand command, LaunchSettings::PolicyChoice& choice,
    std::vector<schema::PolicyReference> const& references)
{
    auto const label = command == schema::ProjectCommand::Evaluate ? "Evaluate with" : "Play with";
    std::string defaultLabel = "Project default";
    try
    {
        auto const declared = schema::DeclaredPolicy(project, command);
        auto source = declared.role;
        // Without a selection, inference plays the BEST when there is one (ppokit-run play).
        if (source.empty() && declared.file.empty() && command == schema::ProjectCommand::Inference)
            source = "BEST, else LATEST";
        if (source.empty()) source = (declared.file.empty() ? project.Policy() : declared.file).filename().string();
        defaultLabel += " (" + source + ")";
    }
    catch (std::exception const& error) { defaultLabel = error.what(); }
    Field(label, "BEST is the best agent an evaluation kept, LATEST the last one trained.");
    // The default says which agent it is: read whole.
    float const em = ImGui::GetFontSize();
    float const whole = ImGui::CalcTextSize(defaultLabel.c_str()).x + ImGui::GetFrameHeight() + 2.F * ImGui::GetStyle().FramePadding.x;
    ImGui::SetNextItemWidth(std::clamp(whole, em * ValueFieldInEms, em * WidestFieldInEms));
    ImGui::PushID(label);
    if (ImGui::BeginCombo("##policy", choice.role.empty() ? defaultLabel.c_str() : choice.role.c_str()))
    {
        Option(defaultLabel, "", choice.role);
        Option("LATEST", "LATEST", choice.role);
        Option("BEST", "BEST", choice.role);
        for (auto const& ref : references) Option(ref.role, ref.role, choice.role);
        Option("Custom file", "CUSTOM", choice.role);
        ImGui::EndCombo();
    }
    if (choice.role == "CUSTOM") ImGui::InputText("Policy file", choice.customFile.data(), choice.customFile.size());
    ImGui::PopID();
}

/** @brief Moves the current panel back inside the window: it grows after it opened (advanced settings). */
void KeepInViewport()
{
    ImGuiViewport const& viewport = *ImGui::GetMainViewport();
    ImVec2 const position = ImGui::GetWindowPos();
    ImVec2 const size = ImGui::GetWindowSize();
    ImVec2 const inside(
        std::max(viewport.WorkPos.x, std::min(position.x, viewport.WorkPos.x + viewport.WorkSize.x - size.x)),
        std::max(viewport.WorkPos.y, std::min(position.y, viewport.WorkPos.y + viewport.WorkSize.y - size.y)));
    if (inside.x != position.x || inside.y != position.y) ImGui::SetWindowPos(inside);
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
        if (offerProbes_ && recordProbes)
        {
            // Validate before any rewrites. A missing interval must never consume --resume or --fresh.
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
        if (teamSlots_ && recordTeam)
        {
            for (auto const& arg : args)
                if (arg == "--team-diagnostics-every" || arg == "--team-roles" || arg == "--team-identities")
                    throw std::runtime_error("The project already sets MAPPO diagnostics. Uncheck the launch override.");
            CheckTeamLabels();
            args.insert(args.end(), {"--team-diagnostics-every", std::to_string(std::clamp(teamEvery, 1, MaximumProbeEvery))});
            if (teamRoles.front()) args.insert(args.end(), {"--team-roles", teamRoles.data()});
            if (teamIdentities.front()) args.insert(args.end(), {"--team-identities", teamIdentities.data()});
        }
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
        if (offerProbes_ && recordProbes)
        {
            EraseOptions(args, {"--probe-every"}, true);
            args.insert(args.end(), {"--probe-every", std::to_string(std::clamp(probeEvery, 1, MaximumProbeEvery))});
        }
    }
    else
    {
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
    }
    return args;
}

float LaunchSettings::OpenerWidth()
{
    return IconLabelButtonWidth(OpenerLabel);
}

void LaunchSettings::Draw(schema::Project const& project, std::vector<schema::PolicyReference> const& references,
    bool runnerOptions, std::vector<std::filesystem::path> const& programs, std::function<void()> const& computers)
{
    if (IconLabelButton(OpenerLabel, StudioIcon::Settings, "How the next Train, Evaluate or Play starts.")) ImGui::OpenPopup(PanelId);

    // Limit the panel to the viewport; its choices scroll when the screen is small.
    ImVec2 const available = ImGui::GetMainViewport()->WorkSize;
    float const maxHeight = runnerOptions && competition_.Visible()
        ? available.y - 2.F * ImGui::GetFrameHeight() : available.y * 0.8F;
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.F, 0.F),
        ImVec2(std::max(1.F, available.x * 0.9F), std::max(1.F, maxHeight)));
    if (!ImGui::BeginPopup(PanelId)) return;
    // One frame measures the choices, the next one the panel around them: it is then shown at its size and place.
    if (ImGui::IsWindowAppearing()) ImGui::GetCurrentWindow()->HiddenFramesCannotSkipItems = 2;
    KeepInViewport();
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
        ImVec2(available.x, std::max(ImGui::GetFrameHeight(), maxHeight - ImGui::GetCursorPosY() - below)));
    if (ImGui::BeginChild("choices", ImVec2(0.F, 0.F),
            ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_NavFlattened))
    {
        if (runnerOptions) DrawRunnerOptions(project, references, programs, computers);
        if (!runnerOptions || advancedShown_) DrawStopTimeout();
    }
    ImGui::EndChild();
    ImGui::Spacing();
    if (ImGui::Button("Done") || (focused && !typing && CancelPressed()))
        ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

void LaunchSettings::DrawStopTimeout()
{
    Field("Wait when stopping", "Stop asks the training to save its checkpoint and end. A training that has not ended "
                                "after this many seconds is ended by the Studio.");
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ThreadsFieldWidthInEms);
    ImGui::InputInt("s##stop-timeout", &stopTimeoutSeconds);
    stopTimeoutSeconds = std::clamp(stopTimeoutSeconds, MinimumStopSeconds, MaximumStopSeconds);
}

bool LaunchSettings::DrawHistory()
{
    bool changed = ImGui::Checkbox("Keep learning history", &keepHistory);
    ItemTooltip("The next trainings keep a snapshot of the policy along the way (ppokit-run --history-every): "
                "the Time machine then replays the same episodes with each of them. The training itself is "
                "unchanged, and gives the same result.");
    if (keepHistory)
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "every");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * HistoryFieldWidthInEms);
        changed = ImGui::InputInt("updates##history-every", &historyEvery, 0) || changed;
        historyEvery = std::clamp(historyEvery, MinimumHistoryEvery, MaximumHistoryEvery);
        ItemTooltip("Updates between two snapshots. Their number stays bounded: over a long training the older "
                    "ones are thinned, dense at the start and sparser later.");
    }
    return changed;
}

void LaunchSettings::DrawCollectionThreads()
{
    Field("Threads", "Threads that step the parallel environments. Automatic uses what the processor allows when it "
                     "pays. They change the speed only: the result is the same with any number.");
    bool automatic = collectionThreads == 0;
    if (ImGui::Checkbox("Automatic", &automatic))
    {
        collectionThreads = automatic ? 0 : MinimumCollectionThreads;
    }
    if (automatic) return;
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ThreadsFieldWidthInEms);
    ImGui::InputInt("##threads", &collectionThreads);
    collectionThreads = std::clamp(collectionThreads, MinimumCollectionThreads, MaximumCollectionThreads);
}

void LaunchSettings::DrawProbes()
{
    Field("Probes", "Measures the blocks of the network during the training, for Progress > Probes. Unchecked, the "
                    "project decides.");
    ImGui::Checkbox("Record", &recordProbes);
    if (!recordProbes) return;
    ImGui::SameLine();
    ImGui::TextColored(MutedText, "every");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * HistoryFieldWidthInEms);
    ImGui::InputInt("updates##probe-every", &probeEvery, 0);
    probeEvery = std::clamp(probeEvery, 1, MaximumProbeEvery);
}

void LaunchSettings::CheckTeamLabels() const
{
    if (teamSlots_ > 256) throw std::invalid_argument("MAPPO diagnostics support at most 256 agents.");
    if (teamRoles.front()) runtime::ParseTeamLabels(teamRoles.data(), teamSlots_, runtime::TeamLabelList::Roles);
    if (teamIdentities.front()) runtime::ParseTeamLabels(teamIdentities.data(), teamSlots_, runtime::TeamLabelList::Identities);
}

void LaunchSettings::DrawTeamDiagnostics()
{
    Field("MAPPO diagnostics", "Samples the team in Progress > Probes. Unchecked, the project decides.");
    bool changed = ImGui::Checkbox("Record##team", &recordTeam);
    if (!recordTeam) return;
    Field("Every N updates", "Higher intervals reduce CPU and journal cost.");
    ImGui::InputInt("##team-every", &teamEvery, 0);
    teamEvery = std::clamp(teamEvery, 1, MaximumProbeEvery);
    ImGui::TextWrapped("Labels are optional. For %zu agents, enter %zu names in slot order, separated by commas.",
        teamSlots_, teamSlots_);
    char const* roles = "One role per agent";
    char const* identities = "One name per agent";
    if (teamSlots_ == 2) { roles = "lead,wing"; identities = "A,B"; }
    if (teamSlots_ == 3) { roles = "lead,wing,wing"; identities = "A,B,C"; }
    Field("Roles", "Agents can share roles. Each role adds a backward pass on a sampled minibatch.");
    changed |= ImGui::InputTextWithHint("##team-roles", roles, teamRoles.data(), teamRoles.size());
    Field("Identities", "Use unique names. Leave empty if different agents can use the same slot.");
    changed |= ImGui::InputTextWithHint("##team-identities", identities, teamIdentities.data(), teamIdentities.size());
    if (changed)
    {
        teamLabelError_.clear();
        try { CheckTeamLabels(); }
        catch (std::invalid_argument const& error) { teamLabelError_ = error.what(); }
    }
    if (!teamLabelError_.empty()) StatusLine(editor::Health::Problem, teamLabelError_.c_str());
}

void LaunchSettings::DrawRunnerOptions(schema::Project const& project,
    std::vector<schema::PolicyReference> const& references, std::vector<std::filesystem::path> const& programs,
    std::function<void()> const& computers)
{
    std::error_code error;
    bool const resumable = std::filesystem::is_regular_file(project.LatestCheckpoint(), error);
    char const* const starts[] = {"As the project says", "Continue", "From scratch"};
    char const* const budgets[] = {"As the project says", "More updates", "Up to update"};
    int startIndex = static_cast<int>(start), budgetIndex = static_cast<int>(budget);
    Field("Start", "Continue goes on with the last agent. From scratch starts a new one and archives the former run.");
    if (ImGui::Combo("##start", &startIndex, starts, 3)) start = static_cast<Start>(startIndex);
    if (start == Start::Resume && !resumable)
        ImGui::TextColored(HealthColor(editor::Health::Watch), "Nothing to continue: this project is not trained yet.");
    Field("Length", "As the project says: the length written in project.json, else 100 more updates.");
    if (ImGui::Combo("##length", &budgetIndex, budgets, 3)) budget = static_cast<Budget>(budgetIndex);
    if (budget != Budget::Project)
    {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * ThreadsFieldWidthInEms);
        ImGui::InputScalar("##updates", ImGuiDataType_U64, &updates);
        if (updates == 0) ImGui::TextColored(HealthColor(editor::Health::Problem), "Enter a positive update count.");
    }
    Field("History", "Snapshots of the agent along the training, for the Time machine.");
    DrawHistory();
    competition_.Draw(project, programs);
    if (computers) computers();
    std::size_t const advanced = offerProbes_ || teamSlots_ ? 5 : 4;
    if (!AdvancedSettingsFold(advanced, advancedShown_)) return;
    if (offerProbes_) DrawProbes();
    if (teamSlots_) DrawTeamDiagnostics();
    DrawCollectionThreads();
    DrawPolicy(project, schema::ProjectCommand::Evaluate, evaluation, references);
    DrawPolicy(project, schema::ProjectCommand::Inference, inference, references);
    if ((evaluation.role == "CUSTOM" && !evaluation.customFile.front())
        || (inference.role == "CUSTOM" && !inference.customFile.front()))
        ImGui::TextColored(HealthColor(editor::Health::Watch), "Enter a policy file for each custom selection.");
}
} // namespace ppokit::studio
