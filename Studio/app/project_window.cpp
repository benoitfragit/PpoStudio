// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/project_window.cpp
 * @brief The window of one open project: top bar, menu, section views.
 */
#include "project_window.hpp"

#include "assistant_xray.hpp"
#include "studio_icons.hpp"
#include "open_file.hpp"
#include "page_keys.hpp"
#include "studio_theme.hpp"
#include "task_header.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/console_lines.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_replay.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/learning_guide.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/task_rewards.hpp"
#include "ppokit/editor/tune_document.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/component/native_module.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <exception>
#include <fstream>
#include <random>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Width of the menu, in pixels at the studio font size. */
constexpr float NavigationWidth = 190.F;
/** @brief Least height of the lines of the Console page, in lines of text. */
constexpr float MinimumConsoleLines = 8.F;
/** @brief Width of the search field of the Console page, in font sizes. */
constexpr float ConsoleSearchWidthInEms = 16.F;
/** @brief Read-only runs and viewers never need to wait for an optimizer checkpoint. */
constexpr auto InteractiveStopTimeout = std::chrono::seconds(2);
/** @brief How often the "where Train starts from" line is read again from the disk. */
constexpr auto TrainStartPeriod = std::chrono::seconds(1);
/** @brief Time between two looks at the folder of the demonstrations. */
constexpr auto DemonstrationsPeriod = std::chrono::seconds(1);
/** @brief How often the Time machine checks again that the project has a viewer and a Visualiseur. */
constexpr auto ReplayViewerPeriod = std::chrono::seconds(2);
/** @brief Exit code of ppokit-run eval when a suite is not passed (Tools/run/main.cpp). */
constexpr int NotPassedExitCode = 3;
/** @brief How often the Overview reads the journal and the checkpoints again. */
constexpr auto OverviewPeriod = std::chrono::seconds(1);
/** @brief How often the files of the project are looked at: one changed, broken or repaired by another program shows by itself. */
constexpr auto ReadAgainPeriod = std::chrono::seconds(1);

/** @brief The component libraries network.json names ("components"); none when it does not read. */
std::vector<std::string> NetworkComponents(std::filesystem::path const& network)
{
    std::vector<std::string> components;
    std::ifstream stream(network);
    nlohmann::json const json = nlohmann::json::parse(stream, nullptr, false);
    if (!json.is_object() || !json.contains("components") || !json.at("components").is_array())
    {
        return components;
    }
    for (nlohmann::json const& component : json.at("components"))
    {
        if (component.is_string())
        {
            components.push_back(component.get<std::string>());
        }
    }
    return components;
}

/**
 * @brief The session of a program the studio starts or joins. Its signs of life do not wait for a frame: a window minimised,
 *        held by its title bar or behind a file dialog draws none, and a paused training must stay paused.
 */
std::unique_ptr<ipc::Supervisor> NewSession()
{
    auto session = std::make_unique<ipc::Supervisor>();
    session->KeepAlive();
    return session;
}

/** @brief The text of a task.json as JSON, without the weights of its rewards, its order kept (it is that of the values); discarded when it does not read. */
nlohmann::ordered_json WithoutRewardWeights(std::string const& task)
{
    nlohmann::ordered_json json = nlohmann::ordered_json::parse(task, nullptr, false);
    if (json.is_object() && json.contains("rewards") && json.at("rewards").is_object())
    {
        for (nlohmann::ordered_json& reward : json.at("rewards"))
        {
            if (reward.is_object()) reward.erase("weight");
        }
    }
    return json;
}

/** @brief Why nothing starts without the program `name`: one of PPOStudio, or the own program of a project. */
std::string MissingProgramText(std::string const& name)
{
    return name.rfind("ppokit-", 0) == 0 ? name + " is missing beside ppokit-studio: install PPOStudio again."
                                         : "Program '" + name + "' not found: put it beside project.json.";
}

/**
 * @brief Why the window of a live game closed by itself. New projects all send their game to the same port: two of them
 *        watched at once is what a user meets.
 * @param start What it means for the run: "No live view", "Play stopped".
 * @param message What the viewer said ("PPOKit datagram: port 47000 is taken"), without its name; empty when it said nothing.
 * @param again What to do once the other viewer is closed (" and press Open viewer"); empty for nothing.
 */
std::string LiveViewProblem(std::string const& start, std::string const& message, char const* again)
{
    constexpr std::string_view Port = "port ";
    constexpr std::string_view Taken = " is taken";
    std::size_t const taken = message.rfind(Taken);
    std::size_t const port = message.rfind(Port, taken);
    if (taken == std::string::npos || port == std::string::npos)
        return start + ": its game window closed with an error" + (message.empty() ? std::string(".") : ": " + message);
    std::size_t const number = port + Port.size();
    return start + ": another viewer already uses port " + message.substr(number, taken - number) + ". Close it" + again
        + ", or change \"port\" in network.json.";
}

/** @brief A number of things in words: "1 suite", "5 suites". */
std::string CountText(std::size_t count, char const* thing)
{
    return std::to_string(count) + " " + thing + (count == 1 ? "" : "s");
}

/**
 * @brief The criterion that says best how good the BEST is: the first share ("success.rate"), which reads
 *        at once, else the first criterion. A counter ranked first (a generation) says nothing alone.
 */
std::string FigureMetric(std::vector<editor::EditableRank> const& ranking)
{
    constexpr std::string_view Share = ".rate";
    for (editor::EditableRank const& rank : ranking)
    {
        std::string const& name = rank.metric;
        if (name.size() > Share.size() && name.compare(name.size() - Share.size(), Share.size(), Share) == 0) return name;
    }
    return ranking.empty() ? std::string() : ranking.front().metric;
}

/** @brief What an action holds: "heading, climb, from -1 to 1", or its components alone without bounds. */
std::string ActionComponentsText(schema::ActionGroup const& group)
{
    std::string text;
    for (std::string const& name : group.componentNames)
    {
        text += (text.empty() ? "" : ", ") + name;
    }
    if (group.head == schema::ActionHead::Gaussian && group.mapping != schema::ActionMapping::None)
    {
        char bounds[64];
        std::snprintf(bounds, sizeof bounds, " (from %g to %g)", group.lowerBound, group.upperBound);
        text += bounds;
    }
    else if (group.head == schema::ActionHead::Categorical)
    {
        text += " (" + std::to_string(group.categories) + " choices)";
    }
    return text;
}

/** @brief A game played for someone who looks: at its speed and until Stop, unless the command says how it plays. */
void PlayToBeWatched(std::vector<std::string>& arguments)
{
    auto const has = [&](char const* option) {
        return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
    };
    if (has("--realtime") || has("--episodes")) return;
    arguments.insert(arguments.end(), {"--realtime", "--episodes", "1000"});
}

/** @brief Makes an evaluation play `suite` alone, in place of the suite the project command names. */
void SelectSuite(std::vector<std::string>& arguments, std::string const& suite)
{
    auto const named = std::find(arguments.begin(), arguments.end(), "--suite");
    if (named != arguments.end())
    {
        arguments.erase(named, std::next(named) == arguments.end() ? arguments.end() : std::next(named, 2));
    }
    arguments.insert(arguments.end(), {"--suite", suite});
}

/** @brief The answer of a page to a Save, for a line that already says what was not saved. */
std::string WithoutNotSaved(std::string const& status)
{
    constexpr std::string_view Start = "Not saved: ";
    return status.rfind(Start, 0) == 0 ? status.substr(Start.size()) : status;
}

/** @brief The name of a library project.json gives by name or by path. */
std::string LibraryName(std::string const& library)
{
    return std::filesystem::path(library).stem().string();
}

using Section = ProjectWindow::Section;

/** @brief One page. */
struct PageInfo final
{
    Section section;
    /** @brief Name of its tab, when its menu entry has several pages. */
    char const* tab;
    char const* help;
};

constexpr PageInfo OverviewPages[] = {{Section::Overview, "Overview", "Where the project stands: its last training, BEST and LATEST."}};
constexpr PageInfo EnvironmentPages[] = {
    {Section::Task, "Task", "What the agent sees, controls and is rewarded for."},
    {Section::Environment, "Settings", "The settings of the simulation."},
    {Section::Curriculum, "Curriculum", "Optional: train on easy scenarios first."},
};
constexpr PageInfo NetworkPages[] = {{Section::Network, "Network", "The blocks that turn what the agent sees into actions."}};
constexpr PageInfo TrainingPages[] = {
    {Section::Training, "Settings", "How the agent learns."},
    {Section::Run, "Progress", "The curves and the health of the training, live while it runs."},
    {Section::TimeMachine, "Time machine", "Replays the same episodes with the agent of update 0, 10, 100..."},
};
constexpr PageInfo EvaluationPages[] = {{Section::Evaluation, "Evaluation", "Tests the trained agent on games it never trained on."}};
constexpr PageInfo ConsolePages[] = {{Section::Console, "Console", "What the program writes."}};

/** @brief One entry of the menu and its pages, in reading order. */
struct EntryInfo final
{
    template <std::size_t Count>
    constexpr EntryInfo(char const* name, PageInfo const (&list)[Count]) : label(name), pages(list), count(Count) {}

    PageInfo const* begin() const noexcept { return pages; }
    PageInfo const* end() const noexcept { return pages + count; }

    char const* label;
    PageInfo const* pages;
    std::size_t count;
};

/** @brief The menu follows the order of the work. */
constexpr EntryInfo Entries[] = {
    {"Overview", OverviewPages},
    {"Environment", EnvironmentPages},
    {"Network", NetworkPages},
    {"Training", TrainingPages},
    {"Evaluation", EvaluationPages},
    {"Console", ConsolePages},
};

/** @brief Position in the menu of the entry that holds a page. */
std::size_t EntryOf(Section section) noexcept
{
    for (std::size_t entry = 0; entry < std::size(Entries); ++entry)
        for (PageInfo const& page : Entries[entry])
            if (page.section == section) return entry;
    return 0;
}

PageInfo const& InfoOf(Section section) noexcept
{
    for (PageInfo const& page : Entries[EntryOf(section)])
        if (page.section == section) return page;
    return OverviewPages[0];
}

/** @brief What ppokit-new writes beside project.json for its reader: how to build the project, first. */
constexpr char ReadmeFile[] = "README.md";
/** @brief What the state of the run says while `ppokit-run timeline` runs. */
constexpr char TimelineVerb[] = "Building timeline";
/** @brief How the console echoes the command of a timeline: the start of the line and the command word. */
constexpr char ConsoleCommandPrefix[] = "> ";
constexpr char TimelineCommandWord[] = " timeline ";
constexpr char TuneVerb[] = "Searching settings";
/** @brief The word of a console command line that says it started a search of settings. */
constexpr char TuneCommandWord[] = " tune ";
constexpr char TrialVerb[] = "Trying a change";
constexpr char TrialCommandWord[] = " sweep ";
/** @brief Share of the threads of the PC a search trains on at the same time: the studio stays responsive. */
constexpr std::size_t TuneThreadDivisor = 2;

/** @brief Height of a menu entry, in text lines. */
constexpr float NavigationEntryLines = 1.7F;
/** @brief Room left of the text of a menu entry and right of its dot, in text lines. */
constexpr float NavigationPaddingInLines = 0.7F;
/** @brief Padding inside the menu, in text lines. */
constexpr float NavigationInsetInLines = 0.45F;
/** @brief Padding around the view of a section, in text lines: left and right, then top and bottom. */
constexpr ImVec2 SectionPaddingInLines{1.5F, 1.1F};
/** @brief The player of a training: its share of the width, its top under the top bar and its own title bar, in font sizes. */
constexpr float PlayerWidthShare = 0.38F;
constexpr float PlayerTopInEms = 7.F;
/** @brief Width of the weight of a reward on the Task page, in font sizes. */
constexpr float RewardWeightWidthInEms = 5.F;
/** @brief Width of the bar of a reward's estimate and of its number, in font sizes. */
constexpr float RewardBarWidthInEms = 7.F;
constexpr float RewardEstimateWidthInEms = 4.F;
/** @brief A reward given once of which less than this is left at its start is shown in amber. */
constexpr double FadedShare = 0.1;
constexpr char RewardEstimateTitle[] = "Seen from the start";
/** @brief The random play lasts two seconds; past this, the game does not answer. */
constexpr auto RewardProbeTimeout = std::chrono::seconds(15);
/** @brief Lines kept of a game that prints a lot: the measure is on one of the last. */
constexpr std::ptrdiff_t RewardProbeLinesKept = 1000;
/** @brief Narrowest window the page shares with the player; on a smaller one the player covers a part of it. */
constexpr float SharedWindowInEms = 72.F;
/** @brief Diameter of the dot before the state of the run, in font sizes. */
constexpr float RunStateDotInEms = 0.42F;
/** @brief Label of the button of the launch settings (launch_settings.cpp), to reserve its width. */
constexpr char LaunchSettingsLabel[] = "Launch settings...";
/** @brief Why the viewer cannot open: no observer of the network draws the game. */
constexpr char NoVisualiserText[] = "This project has no visualiser to show the game.";
/** @brief Width of the selector of an action's kind, in font sizes. */
constexpr float ActionKindSelectorWidthInEms = 9.F;
/** @brief Width, in font sizes, of the selector of the map of a continuous action. */
constexpr float ActionMapSelectorWidthInEms = 5.F;
/** @brief Width, in font sizes, of the selector of the environment the viewer watches. */
constexpr float WatchedEnvironmentWidthInEms = 6.F;
/** @brief Title, and identifier, of the confirmation of a change of map. */
constexpr char ActionMapPopup[] = "Change action map";
/** @brief The maps of a continuous action, in the order of the selector. */
constexpr char const* ActionMaps[] = {"clip", "tanh", "none"};
/** @brief The launch buttons of the top bar, in this order. */
struct CommandButton final
{
    schema::ProjectCommand command;
    char const* label;
};

constexpr CommandButton CommandButtons[] = {
    {schema::ProjectCommand::Train, "Train"},
    {schema::ProjectCommand::Evaluate, "Evaluate"},
    {schema::ProjectCommand::Inference, "Play"},
};

char const* Verb(schema::ProjectCommand command) noexcept
{
    switch (command)
    {
    case schema::ProjectCommand::Train:
        return "Training";
    case schema::ProjectCommand::Evaluate:
        return "Evaluating";
    case schema::ProjectCommand::Inference:
        return "Playing";
    }
    return "Running";
}

char const* CommandHelp(schema::ProjectCommand command) noexcept
{
    switch (command)
    {
    case schema::ProjectCommand::Train:
        return "Train the agent. Training > Progress shows the curves live.";
    case schema::ProjectCommand::Evaluate:
        return "Evaluate the trained policy on the seeds of the evaluation suites (eval/), which training never sees.";
    case schema::ProjectCommand::Inference:
        return "Watch the trained agent play.";
    }
    return "";
}

std::string Elapsed(std::chrono::steady_clock::time_point start)
{
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return editor::FormatDuration(seconds);
}

/** @brief Width an ordinary button takes for `label`. */
float ButtonWidth(char const* label)
{
    return ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.F;
}

/** @brief The section whose view shows the part of the project a remark is about. */
ProjectWindow::Section SectionOf(schema::ProjectPart part) noexcept
{
    switch (part)
    {
    case schema::ProjectPart::Task:
        return ProjectWindow::Section::Task;
    case schema::ProjectPart::Network:
        return ProjectWindow::Section::Network;
    case schema::ProjectPart::Settings:
        return ProjectWindow::Section::Environment;
    case schema::ProjectPart::Curriculum:
        return ProjectWindow::Section::Curriculum;
    case schema::ProjectPart::Training:
        return ProjectWindow::Section::Training;
    case schema::ProjectPart::Evaluation:
        return ProjectWindow::Section::Evaluation;
    case schema::ProjectPart::Program:
        break;
    }
    // The program belongs to the project as a whole.
    return ProjectWindow::Section::Overview;
}

/** @brief Whether `issues` holds a problem of `section`. */
bool HasIssue(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section) noexcept
{
    return std::any_of(issues.begin(), issues.end(),
        [section](ProjectWindow::SectionIssue const& issue) { return issue.section == section; });
}

/** @brief The problems of `issues` about `section`, one per line. */
std::string IssueTextOf(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section)
{
    std::string text;
    for (ProjectWindow::SectionIssue const& issue : issues)
    {
        if (issue.section == section)
        {
            text += (text.empty() ? "" : "\n") + issue.problem.Text();
        }
    }
    return text;
}

/**
 * @brief A remark of the project check as a problem. A remark reads "<what is wrong>: <what
 *        follows from it>."; the first part is the summary, the second the detail.
 */
ViewProblem ProblemOf(std::string const& remark)
{
    std::size_t const colon = remark.find(": ");
    if (colon == std::string::npos || colon + 2 >= remark.size())
    {
        return {remark, {}};
    }
    std::string detail = remark.substr(colon + 2);
    detail[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(detail[0])));
    return {remark.substr(0, colon) + ".", std::move(detail)};
}

/** @brief Environments a training of these settings steps together. */
std::size_t EnvironmentsOf(editor::TrainSettingsDocument const& settings)
{
    if (editor::AlgorithmEntry const* const algorithm = settings.Algorithm())
    {
        for (std::size_t index = 0; index < algorithm->count; ++index)
        {
            if (std::string_view(algorithm->specs[index].name) == "environments")
                return static_cast<std::size_t>(settings.OwnValue(index));
        }
    }
    // An algorithm without that setting plays one environment, whatever the "ppo" section kept in the file says.
    return settings.Algorithm() != nullptr ? std::size_t{1} : settings.Values().Environments();
}

} // namespace

ProjectWindow::ProjectWindow(std::filesystem::path const& folder, std::vector<std::filesystem::path> programs)
    : project_(schema::LoadProject(std::filesystem::absolute(folder))), projectOnDisk_(editor::TextsOnDisk({project_.Manifest()})), scenario_(project_, programs),
      timeMachine_(project_.Checkpoints()), programs_(std::move(programs))
{
    Open();
    // The Curriculum page says what the next Train does: that depends on the launch settings too.
    scenario_.SetTrainContinues([this] { return TrainContinuesCurriculum(); });
    scenario_.ReloadCurriculumStatus();
}

ProjectWindow::~ProjectWindow()
{
    TaskKeyboard(false);
}

// ImGui reads the navigation flags at NewFrame. Restore the host's setting on leaving Task.
void ProjectWindow::TaskKeyboard(bool enabled)
{
    if (!ImGui::GetCurrentContext()) return;
    auto& flags = ImGui::GetIO().ConfigFlags;
    if (enabled && !(flags & ImGuiConfigFlags_NavEnableKeyboard))
    {
        flags |= ImGuiConfigFlags_NavEnableKeyboard;
        taskKeyboardEnabled_ = true;
    }
    else if (!enabled && taskKeyboardEnabled_)
    {
        flags &= ~ImGuiConfigFlags_NavEnableKeyboard;
        taskKeyboardEnabled_ = false;
    }
}

void ProjectWindow::Open()
{
    openIssues_.clear();
    if (!projectError_.empty()) ReportUnreadable(Section::Task, "project.json", projectError_);
    for (schema::ProjectRemark const& remark : schema::CheckProjectParts(project_))
    {
        openIssues_.push_back({SectionOf(remark.part), ProblemOf(remark.message)});
    }
    try { references_ = schema::LoadPolicyReferences(project_.root); }
    catch (std::exception const& error)
    {
        ReportUnreadable(Section::Evaluation, "The policy references of the project", error.what());
    }
    // What a former reading built is kept, with its unsaved changes: only what is missing is read.
    if (!task_ && std::filesystem::exists(project_.Task()))
    {
        try
        {
            ReadTaskSnapshot();
            // The training settings read without the task did not know whether it is a team.
            if (training_ && !training_->Dirty()) training_.reset();
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Task, "task.json", error.what());
        }
    }
    // A task.json being written does not read for a moment: the choice of the user stays.
    if (task_) launchSettings_.ConfigureProbes(project_, task_->maximumAgents);
    launchSettings_.ConfigureHistory(project_);
    // A project that needs a network and has none yet opens on an empty drawing: Save writes the file.
    if (task_ && !network_ && (std::filesystem::exists(project_.Network()) || ReadsNetworkFile()))
    {
        try
        {
            editor::GraphDocument document = OpenGraphDocument(project_.Network(), project_.NetworkLayout());
            document.SetTeamCriticRequired(ReadsNetworkFile());
            network_ = std::make_unique<GraphEditorView>(*task_, std::move(document),
                GraphFiles{project_.Network(), project_.NetworkLayout()});
            network_->SetComponentFolder(project_.Components());
            if (!project_.networkEditable)
            {
                network_->SetReadOnly("This network is compiled into the program: it is shown here to read. "
                                      "Changing it needs a change of the program.");
            }
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Network, "network.json", error.what());
        }
    }
    // An explicitly declared native learner owns its settings even if an old training.json
    // is still present. Never show an editor whose values are ignored by the runtime.
    bool const ownSettings = !project_.learnerSettings.empty()
        || (!project_.settings.empty() && !std::filesystem::exists(project_.Training()));
    try
    {
        if (!ownSettings && !training_)
        {
            bool const separateTeamNetworks = task_ && task_->maximumAgents > 1
                && std::filesystem::path(project_.networkLibrary).stem() == "ppokit_graph_network";
            training_ = std::make_unique<TrainSettingsView>(project_.Training(), separateTeamNetworks);
            std::vector<editor::SeedTrialInput> inputs;
            std::vector<std::filesystem::path> files{
                project_.Training(), project_.Task(), project_.Network(), project_.Evaluations(), project_.root / "project.json"};
            if (!project_.externalCurriculum.empty()) files.push_back(project_.root / project_.externalCurriculum);
            // A rebuilt game or network is another project too.
            for (std::string const& library : {project_.environmentLibrary, project_.networkLibrary})
                for (std::filesystem::path const& file : schema::LocalLibraryFiles(project_, library)) files.push_back(file);
            for (std::filesystem::path const& file : files)
                inputs.push_back({file, file.lexically_relative(project_.root)});
            training_->ShowTune(project_.Checkpoints(), std::move(inputs));
        }
    }
    catch (std::exception const& error)
    {
        ReportUnreadable(Section::Training, "training.json", error.what());
    }
    if (training_ && task_) training_->SetTask(*task_);
    if (task_ && !evaluation_)
    {
        try
        {
            evaluation_ = std::make_unique<EvaluationView>(
                project_.Evaluations(), project_.Checkpoints(), task_->metrics, references_);
            evaluation_->SetProject({project_.TrainingPolicy(), project_.LatestCheckpoint()});
            evaluation_->SetWatchAvailable(task_->world && !CompiledEnvironment().empty()
                && std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Evaluate)).stem() == "ppokit-run");
            evaluation_->SelectSuite(suiteShown_);
        }
        catch (std::exception const& error)
        {
            ReportUnreadable(Section::Evaluation, "The evaluation suites (eval/)", error.what());
        }
    }
    if (!dashboard_)
    {
        dashboard_ = std::make_unique<TrainingDashboardView>(project_.Journal(), project_.Checkpoints(), project_);
    }
}

bool ProjectWindow::DropPagesOfChangedFiles()
{
    // While a program runs, the pages show what it was started with.
    if (ConfigurationLocked())
    {
        return false;
    }
    bool dropped = false;
    // First: the pages below may all be forgotten, and the drawing with them.
    if (network_ && (!network_->Dirty() || network_->FileRemoved()) && network_->ChangedOnDisk())
    {
        if (!std::filesystem::exists(project_.Network()) && project_.networkEditable)
        {
            network_->KeepWithoutFile(); // The drawing on the page may be the last copy.
        }
        else if (!network_->FileRemoved() || NetworkFileReads())
        {
            network_.reset();
            dropped = true;
        }
    }
    // A modal owns the bytes the user started from, including if an external editor removes the task.
    if (taskDialog_ || !actionMapSource_.empty()) return dropped;
    if (ReadChangedProject()) return true;
    if (task_ && editor::TextsOnDisk({project_.Task()}) != taskOnDisk_ && !scenario_.Dirty() && !SameTaskOnDisk())
    {
        // Every page holds the task it was built for.
        if (!Unsaved())
        {
            ForgetPages();
            return true;
        }
        // Changes wait to be saved: they stay, and the pages that judge the task judge the new one.
        dropped = TakeTaskChangedOutside() || dropped;
    }
    if (training_ && !training_->Dirty() && training_->ChangedOnDisk())
    {
        training_.reset();
        dropped = true;
    }
    if (evaluation_ && !evaluation_->Dirty() && evaluation_->ChangedOnDisk())
    {
        suiteShown_ = evaluation_->SelectedSuite();
        evaluation_.reset();
        dropped = true;
    }
    return dropped;
}

bool ProjectWindow::ReadChangedProject()
{
    editor::FileTexts texts = editor::TextsOnDisk({project_.Manifest()});
    if (texts == projectOnDisk_ || Unsaved()) return false;
    projectOnDisk_ = std::move(texts);
    schema::Project changed;
    try
    {
        changed = schema::LoadProject(project_.manifestName.empty() ? project_.root : project_.Manifest());
        projectError_.clear();
    }
    catch (std::exception const& error)
    {
        // The project goes on as it was last read, with the reason on screen until the file reads.
        projectError_ = error.what();
        return true;
    }
    project_ = std::move(changed);
    ForgetPages();
    dashboard_.reset();
    timeMachine_ = TimeMachineView(project_.Checkpoints());
    scenario_.ReadProject(programs_);
    overviewReadAt_.reset();
    curriculumReadAt_.reset();
    return true;
}

bool ProjectWindow::SameTaskOnDisk()
{
    editor::FileTexts texts = editor::TextsOnDisk({project_.Task()});
    try
    {
        if (texts.empty() || taskOnDisk_.empty()
            || WithoutRewardWeights(texts.begin()->second) != WithoutRewardWeights(TaskText()))
        {
            return false;
        }
        // Keep the draft and its conflict snapshot in sync even when a writer restored the timestamp.
        task_->rewards = schema::ParseTaskSchema(texts.begin()->second, project_.Task().filename().u8string()).rewards;
        trainStartReadAt_.reset();
    }
    catch (std::exception const&)
    {
        return false;
    }
    taskOnDisk_ = std::move(texts);
    return true;
}

void ProjectWindow::ReadAgain()
{
    readAgainAt_ = std::chrono::steady_clock::now();
    Open();
    ApplyEditingPolicy();
    trainStartReadAt_.reset();
    if (fileRefused_ && openIssues_.empty())
    {
        // The file a program refused was repaired: what the status said of it no longer holds.
        Report({}, false);
    }
}

void ProjectWindow::ReportUnreadable(Section section, std::string const& file, std::string const& error)
{
    openIssues_.push_back({section, {file + " cannot be read.",
        editor::PlainReason(error) + ". Fix the file and save it: it is read again at once."}});
    // Read again every second until it is repaired: the Console keeps each error once.
    std::string line = "! " + file + ": " + error;
    if (std::find(unreadableSaid_.begin(), unreadableSaid_.end(), line) == unreadableSaid_.end())
    {
        console_.Add(line);
        unreadableSaid_.push_back(std::move(line));
    }
}

void ProjectWindow::Reload()
{
    ForgetPages();
    Open();
}

void ProjectWindow::ForgetPages()
{
    // The views hold the task they were built for: none may outlive it.
    environmentCheck_.Stop();
    scenario_.StopStageCheck();
    if (evaluation_) suiteShown_ = evaluation_->SelectedSuite();
    network_.reset();
    training_.reset();
    evaluation_.reset();
    task_.reset();
    InvalidateRewardProbe();
}

bool ProjectWindow::Unsaved() const noexcept
{
    return (network_ && network_->Dirty()) || (training_ && training_->Dirty())
        || (evaluation_ && evaluation_->Dirty()) || scenario_.Dirty();
}

bool ProjectWindow::SaveAll()
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before saving project changes.", true);
        return false;
    }
    if (scenario_.Dirty() && !scenario_.Save())
    {
        Report(scenario_.Status(), true);
        // The page says the same: the line goes when the page says something else (a Revert, a Save).
        curriculumSaid_ = CurriculumSaid::SaveAnswer;
        return false;
    }
    if (network_ && network_->Dirty() && !network_->Save())
    {
        Report("network.json was not saved: see the Network page.", true);
        return false;
    }
    // A training needs a training.json to be compared and repeated: one is made with the defaults shown.
    std::error_code unknown;
    if (training_ && (training_->Dirty() || !std::filesystem::exists(project_.Training(), unknown)) && !training_->Save())
    {
        Report("training.json was not saved: " + WithoutNotSaved(training_->Status()), true);
        return false;
    }
    if (evaluation_ && evaluation_->Dirty() && !evaluation_->Save())
    {
        Report("The evaluation suites were not saved: " + evaluation_->Status(), true);
        return false;
    }
    return true;
}

bool ProjectWindow::ConfigurationLocked() const noexcept
{
    if (running_)
    {
        return true;
    }
    if (!control_ || !control_->Connected())
    {
        return false;
    }
    ipc::State const state = control_->LastState();
    return state != ipc::State::Stopped && state != ipc::State::Error;
}

void ProjectWindow::ApplyEditingPolicy() noexcept
{
    bool const allowed = !ConfigurationLocked();
    // Locked by a training (of this window, or of a terminal followed here) unless Evaluate or Play runs.
    bool const training = !allowed && running_ != schema::ProjectCommand::Evaluate
        && running_ != schema::ProjectCommand::Inference && !timelineRunning_;
    scenario_.SetEditingAllowed(allowed, training);
    if (network_) network_->SetEditingAllowed(allowed);
    if (training_) training_->SetEditingAllowed(allowed);
    if (evaluation_) evaluation_->SetEditingAllowed(allowed);
}

void ProjectWindow::VerifyLaunchCompatibility(schema::ProjectCommand command,
    std::vector<std::string> const& arguments) const
{
    if (!task_ || !std::filesystem::is_regular_file(project_.Network())) return;
    std::filesystem::path artifact;
    if (command != schema::ProjectCommand::Train)
        artifact = editor::SelectedAgentFile(project_, command, arguments, agents_, references_);
    else if (std::find(arguments.begin(), arguments.end(), "--fresh") == arguments.end()) artifact = project_.LatestCheckpoint();
    if (artifact.empty() || !std::filesystem::is_regular_file(artifact)) return;
    std::ifstream stream(artifact, std::ios::binary);
    std::string line;
    // A checkpoint in the program's own format is not PPOKit's to check.
    if (!std::getline(stream, line) || !artifacts::IsArtifactHeaderLine(line)) return;
    artifacts::ArtifactHeader const header = artifacts::ReadArtifactHeader(artifact);
    if (header.identity.backend != "graph") return;
    auto const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
    artifacts::RequireCompatible(header.identity,
        schema::ArtifactIdentityOf(*task_, graphs, header.identity.backend), artifact.filename().u8string());
}

void ProjectWindow::RefreshTrainStart()
{
    trainStartReadAt_ = std::chrono::steady_clock::now();
    trainStart_.clear();
    waitingWeights_.clear();
    curriculumCompleted_ = false;
    ReadRewardWeights();
    bool const wasNotBuilt = notBuilt_;
    notBuilt_ = NotBuilt();
    evaluationNotBuilt_ = NotBuilt(schema::ProjectCommand::Evaluate);
    playNotBuilt_ = NotBuilt(schema::ProjectCommand::Inference);
    bool const wasOutdated = std::exchange(environmentOutdated_, EnvironmentOutdated());
    if (wasOutdated && !environmentOutdated_ && CanUndoActionMap())
        Report("The environment is built with the new actions.", false);
    if (wasNotBuilt && !notBuilt_ && status_ == NotBuiltStatus) Report({}, false);
    if (wasNotBuilt && !notBuilt_ && network_)
    {
        // Built in a terminal meanwhile: the libraries the network names are there now.
        network_->Revalidate();
    }
    // A training of this window or of a terminal may have saved its first agent: Evaluate and Play come back.
    agents_ = ReadAgents();
    trainStartMode_ = editor::TrainStart::Default;
    std::optional<std::vector<std::string>> const arguments =
        schema::CommandArguments(project_, schema::ProjectCommand::Train);
    bool const runner = TrainsWithRunner();
    computers_.Session().SetRunner(runner ? schema::FindProgram(project_, schema::ProjectCommand::Train, programs_) : std::filesystem::path());
    if (!arguments || !runner)
    {
        return;
    }
    if (std::exchange(freshForAlgorithm_, false) && launchSettings_.start == LaunchSettings::Start::Fresh)
    {
        // Asked for another algorithm: with the former one chosen again, its agent goes on.
        std::string const chosen = !training_ || training_->Document().Algorithm() == nullptr ? "ppo" : training_->Document().Algorithm()->name;
        if (AlgorithmToContinue() == chosen) launchSettings_.start = LaunchSettings::Start::Project;
        else freshForAlgorithm_ = true;
    }
    editor::TrainStart start = editor::TrainStartOf(*arguments);
    try
    {
        start = editor::TrainStartOf(launchSettings_.Arguments(schema::ProjectCommand::Train, *arguments));
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet (an update budget of zero) say so themselves.
    }
    if (start == editor::TrainStart::Default && training_ && training_->Document().Improves() && AlgorithmToContinue() == "imitation")
    {
        // The copy is where this training starts, not a training to continue: it makes an agent of its own.
        launchSettings_.start = LaunchSettings::Start::Fresh;
        freshForAlgorithm_ = true;
        start = editor::TrainStart::Fresh;
    }
    curriculumRuns_ = project_.RunsCommonCurriculum()
        && std::find(arguments->begin(), arguments->end(), "--no-curriculum") == arguments->end();
    trainStartMode_ = start;
    waitingWeights_ = PendingWeightsText();
    // Every stage passed and a Train that would continue: it has nothing left to train, and no caption promises a resume.
    curriculumCompleted_ = TrainContinuesCurriculum()
        && editor::ResumeOfCurriculum(project_).kind == editor::CurriculumResume::Kind::Completed;
    continuedAlgorithm_ = start == editor::TrainStart::Fresh ? std::string() : AlgorithmToContinue();
    trainStart_ = editor::DescribeTrainStart(editor::ReadTrainCheckpoint(project_.LatestCheckpoint()), start,
        curriculumCompleted_, training_ && training_->Document().Improves());
    if (!waitingWeights_.empty()) trainStart_ += (trainStart_.empty() ? "" : "\n") + waitingWeights_;
}

void ProjectWindow::Report(std::string message, bool error)
{
    status_ = std::move(message);
    statusIsError_ = error;
    statusOffersFresh_ = false;
    networkRefusal_.clear();
    fileRefused_ = false;
    curriculumSaid_ = CurriculumSaid::Nothing;
    curriculumSaidAt_ = scenario_.CurriculumRevision();
}

void ProjectWindow::GiveRewardWeights(std::vector<std::string>& arguments)
{
    auto const has = [&](char const* option) {
        return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
    };
    ReadRewardWeights();
    weightsGiven_ = true;
    if (!task_ || has("--reward-weights")) return;
    bool const fresh = has("--fresh") || !std::filesystem::exists(project_.LatestCheckpoint());
    std::optional<std::filesystem::path> const file = editor::WriteRewardWeightsForTraining(project_, *task_, fresh);
    if (!file) return;
    arguments.insert(arguments.end(), {"--reward-weights", file->u8string()});
}

void ProjectWindow::ReadProgramLine(std::string line)
{
    loadedModel_.Read(line);
    // ppokit-run announces the training once its checkpoint holds the weights it was given.
    if (weightsGiven_ && line.rfind("Training '", 0) == 0)
    {
        weightsGiven_ = false;
        editor::RewardWeightsTaken(project_);
    }
    // Nothing moves until somebody answers on the other computer: said under the bar, not only in the Console.
    if (editor::AwaitsPermission(line)) Report(line, false);
    else if (editor::AwaitsPermission(status_)) Report(std::string(Verb(*running_)) + ".", false);
    console_.Add(std::move(line));
}

void ProjectWindow::ReadRewardWeights()
{
    std::error_code error;
    std::filesystem::file_time_type const written = std::filesystem::last_write_time(project_.Task(), error);
    if (!task_ || error || written == taskWrittenAt_) return;
    taskWrittenAt_ = written;
    try
    {
        std::vector<schema::RewardChannel> rewards = schema::LoadTaskSchema(project_.Task()).rewards;
        // Another list of rewards is another task: it takes the project to be opened again.
        bool const same = std::equal(rewards.begin(), rewards.end(), task_->rewards.begin(), task_->rewards.end(),
            [](schema::RewardChannel const& left, schema::RewardChannel const& right) { return left.name == right.name; });
        if (same) task_->rewards = std::move(rewards);
    }
    catch (std::exception const&)
    {
        // Being edited: read again once it is written.
    }
}

bool ProjectWindow::ChangeRewardWeight(std::string const& channel, double weight)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is running: change the weights in Training > Progress.", true);
        return false;
    }
    try
    {
        CheckTaskWrite();
        editor::SaveRewardWeight(project_, channel, weight, weightBefore_.empty() ? &TaskText() : &weightBefore_);
        // Enter on an unchanged weight may have written nothing. Only adopt a matching task.
        if (!task_ || !SameTaskOnDisk()) readAgainAt_.reset();
        trainStartReadAt_.reset();
    }
    catch (std::exception const& error)
    {
        readAgainAt_.reset();
        Report(error.what(), true);
        return false;
    }
    return true;
}

bool ProjectWindow::Running() noexcept
{
    return process_.Running();
}

std::string ProjectWindow::DropGoalWithoutTest(std::vector<std::string>& arguments) const
{
    auto const goal = std::find(arguments.begin(), arguments.end(), "--until-passed");
    if (!evaluation_ || goal == arguments.end() || std::next(goal) == arguments.end()) return {};
    auto const& suites = evaluation_->Document().Suites();
    auto const suite = std::find_if(suites.begin(), suites.end(),
        [&](editor::EditableSuite const& candidate) { return candidate.name == *std::next(goal); });
    if (suite != suites.end() && suite->duringTraining) return {};
    // Renamed, removed or taken off the training on the Evaluation page: the number of updates ends the training.
    std::string const name = *std::next(goal);
    arguments.erase(goal, std::next(goal, 2));
    return name;
}

std::optional<std::string> ProjectWindow::ContinueCurriculum(std::vector<std::string>& arguments) const
{
    // These choose themselves what the curriculum does: nothing saved is continued, another file
    // or another plan than the one of the file runs.
    if (editor::TrainChoosesCurriculum(arguments))
    {
        // The plan these make may no longer be the one of the checkpoint. ppokit-run, the only one
        // to know, then starts it again with the trained agent instead of refusing to train.
        auto const has = [&](char const* option) {
            return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
        };
        if (!has("--fresh") && !has("--no-curriculum") && !has("--restart-curriculum"))
        {
            arguments.emplace_back("--restart-curriculum");
        }
        return std::string();
    }
    bool const named = std::find(arguments.begin(), arguments.end(), "--curriculum-stage") != arguments.end();
    // Kept while the curriculum was switched off or saved while it ran: the same progress, the same answer.
    editor::CurriculumResume const resume = editor::ResumeOfCurriculum(project_);
    if (resume.kind == editor::CurriculumResume::Kind::Completed && !named)
    {
        return std::nullopt;
    }
    if (resume.kind != editor::CurriculumResume::Kind::Changed)
    {
        return std::string();
    }
    // ppokit-run refuses the progress of a curriculum that changed: the agent is kept, and it
    // starts again at the stage named, else at the one the training had reached (the rule of
    // editor::ResumeOfCurriculumState, which ppokit-run applies itself).
    arguments.emplace_back("--restart-curriculum");
    if (named)
    {
        return " The curriculum changed: its stage starts again with the trained agent.";
    }
    return " " + editor::CurriculumRestartedText(resume);
}

bool ProjectWindow::TrainContinuesCurriculum() const
{
    std::optional<std::vector<std::string>> arguments = schema::CommandArguments(project_, schema::ProjectCommand::Train);
    if (!arguments || !TrainsWithRunner())
    {
        return false;
    }
    try
    {
        *arguments = launchSettings_.Arguments(schema::ProjectCommand::Train, std::move(*arguments));
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet say so themselves.
        return false;
    }
    return !editor::TrainChoosesCurriculum(*arguments)
        && std::find(arguments->begin(), arguments->end(), "--curriculum-stage") == arguments->end();
}

bool ProjectWindow::RefuseBrokenCurriculum(std::vector<std::string> const& arguments)
{
    auto const has = [&](char const* option) {
        return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
    };
    // Switched off, or another file runs: ppokit-run does not read this one.
    if (!project_.RunsCommonCurriculum() || has("--no-curriculum") || has("--curriculum"))
    {
        return false;
    }
    // A file repaired a moment ago counts for this launch.
    scenario_.ReloadCurriculumIfChanged();
    ViewProblem const problem = scenario_.CurriculumProblem();
    if (!problem.Any())
    {
        return false;
    }
    // The page shows the whole reason, with the link that opens the file.
    Show(Section::Curriculum);
    std::string const line = editor::LineOfReason(problem.detail);
    std::string summary = problem.summary;
    if (!line.empty() && !summary.empty() && summary.back() == '.')
    {
        summary.insert(summary.size() - 1, ", " + line);
    }
    Report("Nothing was started: " + summary + " Fix the file, then press Train (Environment > Curriculum).", true);
    curriculumSaid_ = CurriculumSaid::Unreadable;
    return true;
}

void ProjectWindow::DropStaleCurriculumStatus()
{
    switch (curriculumSaid_)
    {
    case CurriculumSaid::Nothing:
        return;
    case CurriculumSaid::Unreadable:
        // Read again every second until it is repaired, whatever the page shown.
        if (!curriculumReadAt_ || std::chrono::steady_clock::now() - *curriculumReadAt_ >= OverviewPeriod)
        {
            curriculumReadAt_ = std::chrono::steady_clock::now();
            scenario_.ReloadCurriculumIfChanged();
        }
        if (scenario_.CurriculumProblem().Any()) return;
        break;
    case CurriculumSaid::Completed:
        // True while the next Train would continue a training whose stages are all passed: looked
        // at again at once when the file changes (a save, a text editor), every second with the
        // checkpoint (RefreshTrainStart), and at every frame for the launch settings.
        if (scenario_.CurriculumRevision() != curriculumSaidAt_)
        {
            curriculumSaidAt_ = scenario_.CurriculumRevision();
            RefreshTrainStart();
        }
        if (curriculumCompleted_ && TrainContinuesCurriculum()) return;
        break;
    case CurriculumSaid::SaveAnswer:
        if (scenario_.Status() == status_) return;
        break;
    case CurriculumSaid::SwitchedOn:
        // "Train continues at stage 2" was said of the file as it was: a save answers for the file as it is.
        if (scenario_.CurriculumRevision() == curriculumSaidAt_) return;
        break;
    }
    Report({}, false);
}

bool ProjectWindow::Launch(schema::ProjectCommand command, std::string const& suite)
{
    return Start(command, suite, {});
}

void ProjectWindow::RecordXray(std::string const& suite)
{
    // The page asked stays on screen: the recording is a step of its check, not an evaluation to read.
    if (std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Evaluate)).stem() != "ppokit-run")
        Report("X-rays are recorded by ppokit-run: this project evaluates with its own program.", true);
    else if (ConfigurationLocked())
        Report("Stop the running program, then check the X-ray again.", true);
    else if (Unsaved())
        // A check writes none of the user's files.
        Report("Save your changes, then check the X-ray again.", true);
    else
        recordingXray_ = Start(schema::ProjectCommand::Evaluate, suite, tools::XrayRecordArguments(project_.root.u8string(), suite));
    if (!recordingXray_) dashboard_->XrayRecorded();
}

void ProjectWindow::RecordTeacher(std::size_t episodes)
{
    if (std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Evaluate)).stem() != "ppokit-run")
    {
        Report("A teacher is recorded by ppokit-run: this project evaluates with its own program.", true);
        return;
    }
    std::vector<std::string> arguments{"demonstrate", "--project", project_.root.u8string(), "--episodes", std::to_string(episodes)};
    if (!AddTaskWeights(arguments)) return;
    recordingTeacher_ = Start(schema::ProjectCommand::Evaluate, {}, arguments);
    if (recordingTeacher_) Report("The teacher plays " + std::to_string(episodes) + " episodes and is recorded.", false);
}

bool ProjectWindow::AddTaskWeights(std::vector<std::string>& arguments)
{
    try
    {
        ReadRewardWeights();
        if (!task_) return true;
        if (std::optional<std::filesystem::path> const file = editor::WriteRewardWeightsForTraining(project_, *task_, true))
            arguments.insert(arguments.end(), {"--reward-weights", file->u8string()});
        return true;
    }
    catch (std::exception const& error)
    {
        Report(std::string("Nothing was started: ") + error.what(), true);
        return false;
    }
}

bool ProjectWindow::HasCopy() const
{
    std::error_code unknown;
    runtime::RunLog const* const log = dashboard_ ? dashboard_->Log() : nullptr;
    return log != nullptr && editor::IsImitationJournal(*log) && std::filesystem::exists(project_.TrainingPolicy(), unknown);
}

void ProjectWindow::ImproveCopy()
{
    // Train goes on from the copy, and Evaluate is the command that prepares it.
    for (schema::ProjectCommand const command : {schema::ProjectCommand::Train, schema::ProjectCommand::Evaluate})
    {
        if (std::filesystem::path(schema::CommandExecutable(project_, command)).stem() == "ppokit-run") continue;
        Report("A copy is improved by ppokit-run: this project trains or evaluates with its own program.", true);
        return;
    }
    std::vector<std::string> arguments{"improve", "--project", project_.root.u8string()};
    if (!AddTaskWeights(arguments)) return;
    improving_ = Start(schema::ProjectCommand::Evaluate, {}, arguments);
    if (improving_) Report("Preparing the training that goes on from the copy.", false);
}

bool ProjectWindow::Start(schema::ProjectCommand command, std::string const& suite, std::vector<std::string> const& instead)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (viewerStopAt_)
    {
        Report("The previous viewer is still closing.", true);
        return false;
    }
    // A file repaired a moment ago counts for this launch.
    if (ReadChangedProject() || !openIssues_.empty()) ReadAgain();
    std::optional<std::vector<std::string>> const arguments = schema::CommandArguments(project_, command);
    if (!arguments)
    {
        Report(std::string("This project has no ") + schema::CommandName(command) + " command (project.json).", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, command, programs_);
    if (program.empty())
    {
        std::string const executable = schema::CommandExecutable(project_, command);
        Report(MissingProgramText(executable), true);
        return false;
    }
    if (RefuseWithoutLibraries(command) || RefuseBrokenNetwork("Nothing was started")
        || (command == schema::ProjectCommand::Train && RefuseUnreadyAlgorithm()))
    {
        return false;
    }
    // ppokit-run would refuse and end at once: the reason is said here, in the words of the dimmed button.
    agents_ = ReadAgents();
    if (std::string const nothing = instead.empty() ? NothingToRun(command, suite) : std::string(); !nothing.empty())
    {
        Report(nothing == editor::TrainFirstHelp ? std::string(editor::NotTrainedStatus) : nothing, true);
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    std::string publicCommand;
    std::string curriculumNote;
    std::string computersNote;
    try
    {
        auto launchArguments = *arguments;
        if (!instead.empty()) launchArguments = instead;
        else if (program.stem() == "ppokit-run") launchArguments = launchSettings_.Arguments(command, std::move(launchArguments));
        if (command == schema::ProjectCommand::Inference && program.stem() == "ppokit-run" && HasObservers())
            PlayToBeWatched(launchArguments);
        weightsGiven_ = false;
        if (command == schema::ProjectCommand::Train && program.stem() == "ppokit-run") GiveRewardWeights(launchArguments);
        if (program.stem() == "ppokit-run" && !suite.empty() && instead.empty()) SelectSuite(launchArguments, suite);
        if (command == schema::ProjectCommand::Train && program.stem() == "ppokit-run") droppedGoal_ = DropGoalWithoutTest(launchArguments);
        if (command == schema::ProjectCommand::Train)
        {
            // The training keeps the change of task.json: undoing it afterwards would make its models unusable.
            actionMapAfter_.clear();
            goalSuite_ = GoalOf(launchArguments);
            trainLimit_ = editor::TrainLimitOf(launchArguments);
            limitFromLaunchSettings_ = trainLimit_ != editor::TrainLimitOf(*arguments);
            trainedFrom_ = editor::TrainStartOf(launchArguments) == editor::TrainStart::Fresh
                ? std::nullopt : editor::ReadTrainCheckpoint(project_.LatestCheckpoint());
        }
        if (command == schema::ProjectCommand::Train && program.stem() == "ppokit-run")
        {
            if (RefuseBrokenCurriculum(launchArguments))
            {
                return false;
            }
            std::optional<std::string> const note = ContinueCurriculum(launchArguments);
            if (!note)
            {
                // ppokit-run would load the agent and end at once: Train did nothing, and the line says why.
                Report(editor::CurriculumCompletedStatus, true);
                curriculumSaid_ = CurriculumSaid::Completed;
                curriculumCompleted_ = true;
                return false;
            }
            curriculumNote = *note;
        }
        // The teacher plays without any policy: an old one, of another network, does not matter.
        if (program.stem() == "ppokit-run" && launchArguments.front() != "demonstrate") VerifyLaunchCompatibility(command, launchArguments);
        if (program.stem() == "ppokit-run" && instead.empty()) computersNote = ShareWithComputers(launchArguments);
        publicCommand = editor::QuoteCommandLine(program, launchArguments);
        std::unique_ptr<ipc::Supervisor> session;
        if (program.stem() == "ppokit-run" || project_.controlProtocol == "udp/1")
        {
            session = NewSession();
            launchArguments.insert(launchArguments.end(), {"--control", session->Endpoint()});
        }
        process_.Start(program, launchArguments, project_.root);
        control_ = std::move(session);
        dashboard_->SetSupervisor(command == schema::ProjectCommand::Train ? control_.get() : nullptr);
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    running_ = command;
    std::error_code noCheckpoint;
    auto const checkpointTime = std::filesystem::last_write_time(project_.LatestCheckpoint(), noCheckpoint);
    checkpointBefore_ = noCheckpoint ? std::nullopt : std::optional(checkpointTime);
    timelineRunning_ = false;
    tuneRunning_ = false;
    trialRunning_ = false;
    // A training starts with its observers on environment 0; the saved settings say how many it steps.
    runEnvironments_ = command == schema::ProjectCommand::Train && training_
        ? EnvironmentsOf(training_->Document()) : 1;
    runObserved_ = runEnvironments_ > 1 && HasObservers();
    watchedEnvironment_ = 0;
    requestedEnvironment_ = 0;
    ApplyEditingPolicy();
    started_ = std::chrono::steady_clock::now();
    stopRequested_ = false;
    savingAt_.reset();
    escalated_ = false;
    userStopped_ = false;
    playWatched_ = false;
    gameClosed_.clear();
    consoleCommand_ = ConsoleCommandPrefix + publicCommand;
    console_.Add(consoleCommand_);
    loadedModel_.StartRun();
    Report(std::string(Verb(command)) + (unsaved ? " (changes saved first)." : ".") + curriculumNote + computersNote, false);
    if (command == schema::ProjectCommand::Train)
    {
        section_ = Section::Run;
        // What a save said about "the next Train" is this one.
        scenario_.ClearStatus();
    }
    else if (command == schema::ProjectCommand::Evaluate && instead.empty())
    {
        // The results of ppokit-run come on the Evaluation page; a program of its own only writes lines.
        section_ = program.stem() == "ppokit-run" ? Section::Evaluation : Section::Console;
    }
    // Play keeps the page: the game has its own window.
    if (command == schema::ProjectCommand::Train)
    {
        dashboard_->SetFollow(true);
        dashboard_->TrainingStarted();
    }
    // Open the world's view for training and inference when the project has a Visualiseur.
    if (command == schema::ProjectCommand::Train || command == schema::ProjectCommand::Inference)
    {
        // A replay left open gives its place to the game that starts, once it is closed (Poll).
        livePending_ = viewer_.Running() && replayViewerWatched_;
        if (livePending_)
        {
            replayViewerWatched_ = false;
            viewer_.Kill();
            viewerControl_.reset();
        }
        else if (!viewer_.Running())
        {
            OpenViewer(true);
        }
    }
    return true;
}

void ProjectWindow::StartOverOnlyOnce()
{
    std::error_code error;
    auto const written = std::filesystem::last_write_time(project_.LatestCheckpoint(), error);
    bool const trained = !error && (!checkpointBefore_ || written != *checkpointBefore_);
    if (trained && launchSettings_.start == LaunchSettings::Start::Fresh)
    {
        launchSettings_.start = LaunchSettings::Start::Project;
    }
}

bool ProjectWindow::TrainThenPlay(bool busy, std::string const& where)
{
    if (busy)
    {
        section_ = Section::Run;
        Report("Already training in another window.", false);
        return false;
    }
    LaunchSettings::Start const chosen = std::exchange(launchSettings_.start, LaunchSettings::Start::Fresh);
    playAfterTraining_ = Launch(schema::ProjectCommand::Train);
    launchSettings_.start = chosen;
    trainStartReadAt_.reset();
    demoPlace_ = playAfterTraining_ && !where.empty() ? " " + where : std::string();
    if (playAfterTraining_) Report("Learning from zero." + demoPlace_, false);
    return playAfterTraining_;
}

bool ProjectWindow::LaunchTimeline(std::string const& suite)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (!TrainsWithRunner())
    {
        Report("Timelines are built by ppokit-run: this project trains with its own program.", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, schema::ProjectCommand::Train, programs_);
    if (program.empty())
    {
        Report(MissingProgramText("ppokit-run"), true);
        return false;
    }
    if (RefuseWithoutLibraries() || RefuseBrokenNetwork("Nothing was started"))
    {
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    try
    {
        std::vector<std::string> arguments = TimelineArguments(project_.root, suite);
        std::string const publicCommand = editor::QuoteCommandLine(program, arguments);
        std::unique_ptr<ipc::Supervisor> session = NewSession();
        arguments.insert(arguments.end(), {"--control", session->Endpoint()});
        process_.Start(program, arguments, project_.root);
        control_ = std::move(session);
        dashboard_->SetSupervisor(nullptr);
        consoleCommand_ = ConsoleCommandPrefix + publicCommand;
        console_.Add(consoleCommand_);
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    // A timeline is a read-only campaign, as an evaluation is: it is stopped and ended like one.
    timelineRunning_ = true;
    BeginReadOnlyRun();
    Report(std::string("Building the timeline") + (unsaved ? " (changes saved first)." : "."), false);
    return true;
}

void ProjectWindow::BeginReadOnlyRun()
{
    running_ = schema::ProjectCommand::Evaluate;
    runEnvironments_ = 1;
    runObserved_ = false;
    watchedEnvironment_ = 0;
    requestedEnvironment_ = 0;
    ApplyEditingPolicy();
    started_ = std::chrono::steady_clock::now();
    stopRequested_ = false;
    savingAt_.reset();
    escalated_ = false;
    userStopped_ = false;
    loadedModel_.StartRun();
}

bool ProjectWindow::LaunchTune(std::uint64_t budgetUpdates)
{
    std::size_t const parallel = std::thread::hardware_concurrency() / TuneThreadDivisor;
    return LaunchSearch([&] { return TuneArguments(project_.root, parallel, budgetUpdates); }, "Searching for good settings");
}

bool ProjectWindow::LaunchTrial(editor::SeedTrial const& trial)
{
    if (std::string const problem = editor::SeedTrialProblem(trial); !problem.empty())
    {
        Report(problem, true);
        return false;
    }
    std::filesystem::path spec;
    auto const arguments = [&] {
        spec = editor::NextSeedTrialPath(project_.Checkpoints());
        std::filesystem::create_directories(spec.parent_path());
        artifacts::WriteFileAtomically(spec, [&](std::ostream& out) { out << editor::SeedTrialSpec(trial); },
            artifacts::AtomicWriteOptions::Binary(), "trial");
        std::size_t const parallel = std::max<std::size_t>(1, std::thread::hardware_concurrency() / TuneThreadDivisor);
        return std::vector<std::string>{"sweep", "--project", project_.root.u8string(), "--spec", spec.u8string(),
            "--parallel", std::to_string(parallel)};
    };
    // Refused while a trial runs: that one goes on.
    if (!LaunchSearch(arguments, "Trying one change on " + std::to_string(trial.seeds) + " seeds"))
    {
        // A trial that never started must not hide the verdict of the last one.
        std::error_code ignored;
        if (!spec.empty()) std::filesystem::remove(spec, ignored);
        return false;
    }
    trialRunning_ = true;
    return true;
}

bool ProjectWindow::LaunchSearch(std::function<std::vector<std::string>()> const& command, std::string const& what)
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is already running: stop it first.", true);
        return false;
    }
    if (!TrainsWithRunner())
    {
        Report("Settings are searched by ppokit-run: this project trains with its own program.", true);
        return false;
    }
    std::filesystem::path const program = schema::FindProgram(project_, schema::ProjectCommand::Train, programs_);
    if (program.empty())
    {
        Report(MissingProgramText("ppokit-run"), true);
        return false;
    }
    if (RefuseWithoutLibraries() || RefuseBrokenNetwork("Nothing was started"))
    {
        return false;
    }
    ApplyEditingPolicy();
    bool const unsaved = Unsaved();
    if (!SaveAll())
    {
        return false;
    }
    try
    {
        std::vector<std::string> arguments = command();
        ShareWithComputers(arguments);
        // The search supervises its own trainings: the studio has no session with it, and Stop ends it.
        process_.Start(program, arguments, project_.root);
        control_.reset();
        dashboard_->SetSupervisor(nullptr);
        consoleCommand_ = ConsoleCommandPrefix + editor::QuoteCommandLine(program, arguments);
        console_.Add(consoleCommand_);
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    // A search trains copies: the project is read, as by an evaluation, and its settings are not touched.
    tuneRunning_ = true;
    BeginReadOnlyRun();
    Report(what + (unsaved ? " (changes saved first)." : "."), false);
    return true;
}

bool ProjectWindow::ApplyTune()
{
    Poll();
    if (ConfigurationLocked())
    {
        Report("A program is running: apply the settings when it has ended.", true);
        return false;
    }
    if (!training_)
    {
        Report("This project keeps its training configuration itself: there is nothing to apply.", true);
        return false;
    }
    // Unsaved edits are written first: the winner is applied to the file, which is then read again.
    if (RefuseBrokenNetwork("Nothing was applied") || !SaveAll())
    {
        return false;
    }
    try
    {
        editor::TuneApplied const applied = editor::ApplyTuneWinner(project_, programs_);
        training_->Revert();
        training_->Tune()->Refresh();
        Report("Applied the settings of '" + applied.winner + "' to training.json (the former file is kept as "
                + applied.backup.filename().string() + ").",
            false);
    }
    catch (std::exception const& error)
    {
        Report(std::string("Not applied: ") + error.what() + ".", true);
        return false;
    }
    return true;
}

bool ProjectWindow::ReadyToClose()
{
    Poll();
    if (!process_.Running())
    {
        RequestViewerStop();
        return !viewer_.Running();
    }
    if (!stopRequested_)
    {
        RequestStop();
    }
    return false;
}

void ProjectWindow::RequestStop()
{
    if (!process_.Running())
    {
        // The training may have ended since the last Poll, which would then start the game of the demo.
        playAfterTraining_ = false;
        return;
    }
    if (stopRequested_) return;
    if (!control_)
    {
        // A program the studio does not supervise cannot be asked to save: it is ended.
        Kill();
        return;
    }
    control_->Request(ipc::Command::Stop);
    stopRequested_ = true;
    userStopped_ = true;
    stopAt_ = std::chrono::steady_clock::now();
    savingAt_.reset();
    if (viewerForRun_) RequestViewerStop();
    Report(running_ == schema::ProjectCommand::Train
        ? "Stop requested: waiting for a complete update and checkpoint."
        : "Stop requested: closing inference/evaluation and its viewer.", false);
}

void ProjectWindow::RequestViewerStop()
{
    if (!viewer_.Running() || viewerStopAt_) return;
    liveViewerWatched_ = false;
    if (viewerControl_) viewerControl_->Request(ipc::Command::Stop);
    viewerStopAt_ = std::chrono::steady_clock::now();
}

void ProjectWindow::Kill()
{
    userStopped_ = userStopped_ || process_.Running();
    playAfterTraining_ = false;
    if (viewerForRun_) RequestViewerStop();
    process_.Kill();
    Poll();
}

void ProjectWindow::WatchEnvironment(std::uint32_t environment) noexcept
{
    if (ChoosesWatchedEnvironment() && environment < runEnvironments_)
    {
        watchedEnvironment_ = environment;
    }
}

bool ProjectWindow::ChoosesWatchedEnvironment() const noexcept
{
    return running_ == schema::ProjectCommand::Train && control_ && runEnvironments_ > 1 && runObserved_;
}

bool ProjectWindow::HasObservers() const
{
    if (!task_)
    {
        return false;
    }
    try
    {
        return !schema::LoadBlockGraph(project_.Network(), *task_).observers.empty();
    }
    catch (std::exception const&)
    {
        // A network that does not load starts no training: nothing to watch.
        return false;
    }
}

void ProjectWindow::SendWatchedEnvironment()
{
    if (!ChoosesWatchedEnvironment() || watchedEnvironment_ == requestedEnvironment_ || !control_->Connected())
    {
        return;
    }
    // Refused while another command is pending: asked again at the next poll.
    if (control_->Observe(watchedEnvironment_))
    {
        requestedEnvironment_ = watchedEnvironment_;
    }
}

void ProjectWindow::PollViewerOutput()
{
    bool const ended = !viewer_.Running();
    // Its own messages only: raylib writes a page of them at each start.
    std::string const prefix = "ppokit-viewer: ";
    for (std::string& line : viewer_.TakeLines())
    {
        if (line.rfind(prefix, 0) != 0) continue;
        viewerMessage_ = line.substr(prefix.size());
        console_.Add(std::move(line));
    }
    if (!ended) return;
    bool const failed = viewer_.ExitCode().value_or(0) != 0;
    if (std::exchange(replayViewerWatched_, false) && failed)
        Report("The viewer closed with an error" + (viewerMessage_.empty() ? std::string(".") : ": " + viewerMessage_), true);
    if (std::exchange(liveViewerWatched_, false) && failed)
        Report(LiveViewProblem("No live view", viewerMessage_, " and press Open viewer"), true);
}

void ProjectWindow::Poll()
{
    SendWatchedEnvironment();
    if (control_) control_->Tick();
    if (viewerControl_) viewerControl_->Tick();
    if (viewerStopAt_ && std::chrono::steady_clock::now() - *viewerStopAt_ >= InteractiveStopTimeout)
    {
        replayViewerWatched_ = false;
        viewer_.Kill();
    }
    PollViewerOutput();
    PollRewardProbe();
    environmentCheck_.Poll();
    scenario_.PollStageCheck();
    if (dashboard_)
    {
        dashboard_->PollReport();
        dashboard_->PollElsewhere();
    }
    if (!viewer_.Running()) { viewerControl_.reset(); viewerStopAt_.reset(); }
    StartPendingReplayViewer();
    if (livePending_ && !viewer_.Running())
    {
        livePending_ = false;
        if (running_) OpenViewer(true);
    }
    StopUnwatchedPlay();
    // "improve" puts the files back when it is stopped: it is given the time to.
    auto const timeout = running_ == schema::ProjectCommand::Train || improving_
        ? std::chrono::seconds(launchSettings_.stopTimeoutSeconds) : InteractiveStopTimeout;
    if (stopRequested_ && control_ && control_->LastState() == ipc::State::Saving && !savingAt_)
    {
        // A save is forward progress, not a hung stop. Give this bounded phase its
        // own deadline so a large durable checkpoint is not killed at the old edge.
        savingAt_ = std::chrono::steady_clock::now();
    }
    auto const stopPhaseStarted = savingAt_.value_or(stopAt_);
    if (stopRequested_ && process_.Running()
        && std::chrono::steady_clock::now() - stopPhaseStarted >= timeout)
    {
        escalated_ = true;
        process_.Kill();
    }
    for (std::string& line : process_.TakeLines()) ReadProgramLine(std::move(line));
    console_.Trim();
    if (running_ && !process_.Running())
    {
        int const code = process_.ExitCode().value_or(-1);
        for (std::string& line : process_.TakeLines()) ReadProgramLine(std::move(line));
        console_.Add("< exit code " + std::to_string(code));
        if (*running_ == schema::ProjectCommand::Train) StartOverOnlyOnce();
        std::string const what = timelineRunning_ ? "The timeline build"
            : (recordingTeacher_ ? "The recording of the teacher" : improving_ ? "The preparation of the training" : trialRunning_ ? "The trial" : tuneRunning_ ? "The search of settings" : *running_ == schema::ProjectCommand::Inference ? "Play" : schema::CommandName(*running_));
        ReportEnd(what, code);
        if (escalated_) Report(what + " exceeded its stop timeout and was terminated.", true);
        playWatched_ = false;
        gameClosed_.clear();
        // The demo goes on with its best agent, in the player already open.
        bool const play = std::exchange(playAfterTraining_, false) && *running_ == schema::ProjectCommand::Train
            && code == 0 && !userStopped_ && HasBest();
        if (viewerForRun_ && !play) RequestViewerStop();
        viewerForRun_ = play && viewerForRun_ && viewer_.Running();
        dashboard_->SetSupervisor(nullptr);
        control_.reset();
        if (*running_ == schema::ProjectCommand::Train) dashboard_->TrainingEnded();
        // The user went to another page, or there is no replay: nothing opens by itself any more.
        if (std::exchange(recordingReplay_, false)
            && (section_ != Section::Evaluation || userStopped_ || (code != 0 && code != NotPassedExitCode)))
            episodeToWatch_.reset();
        if (std::exchange(recordingXray_, false)) dashboard_->XrayRecorded();
        if (std::exchange(recordingTeacher_, false)) demonstrationsReadAt_.reset();
        if (std::exchange(improving_, false) && code == 0)
        {
            // training.json is another one, and its training a new one.
            if (training_) training_->Revert();
            launchSettings_.start = LaunchSettings::Start::Fresh;
        }
        if (evaluation_ && *running_ != schema::ProjectCommand::Inference && !timelineRunning_ && !tuneRunning_)
        {
            dashboard_->Refresh();
            evaluation_->RefreshResults();
        }
        // A search just wrote its summary: the Training page reads it again.
        if (tuneRunning_ && training_ && training_->Tune() != nullptr) training_->Tune()->Refresh();
        if (trialRunning_ && training_ && training_->Trial() != nullptr) training_->Trial()->Refresh();
        tuneRunning_ = false;
        trialRunning_ = false;
        // A training may have kept snapshots, a timeline has new scores: the Time machine reads again.
        timeMachine_.Refresh();
        timelineRunning_ = false;
        running_.reset();
        stopRequested_ = false;
        savingAt_.reset();
        // The run that just ended may have written a checkpoint, and the last status of its curriculum.
        trainStartReadAt_.reset();
        curriculumReadAt_.reset();
        if (play)
        {
            Section const shown = section_;
            // Where a new demo was put is still said while its best agent plays.
            if (Launch(schema::ProjectCommand::Inference)) Report("It learned! The best agent plays." + demoPlace_, false);
            else if (viewerForRun_) RequestViewerStop();
            demoPlace_.clear();
            section_ = shown;
        }
    }
    ApplyEditingPolicy();
}

void ProjectWindow::StopUnwatchedPlay()
{
    if (running_ != schema::ProjectCommand::Inference || !process_.Running() || livePending_)
    {
        return;
    }
    if (viewerForRun_ && viewer_.Running())
    {
        playWatched_ = true;
        return;
    }
    if (!playWatched_ || stopRequested_)
    {
        return;
    }
    // Esc or the close button of the game window: nothing is left to watch, so the game ends too.
    playWatched_ = false;
    bool const failed = viewer_.ExitCode().value_or(0) != 0;
    gameClosed_ = failed ? LiveViewProblem("Play stopped", viewerMessage_, "") : "Play stopped: its game window was closed.";
    gameClosedIsError_ = failed;
    RequestStop();
}

editor::TrainedAgents ProjectWindow::ReadAgents() const
{
    std::vector<std::string> suites;
    if (evaluation_)
    {
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites()) suites.push_back(suite.name);
    }
    return editor::ReadTrainedAgents(project_, suites, references_);
}

std::string ProjectWindow::NoBestHelp(std::string const& suite) const
{
    // The BEST a suite keeps is also the one loaded for a suite that keeps none (editor::ChooseBest).
    std::vector<std::string> keeping;
    if (evaluation_)
    {
        for (editor::EditableSuite const& candidate : evaluation_->Document().Suites())
        {
            if (!candidate.ranking.empty()) keeping.push_back(candidate.name);
        }
    }
    return editor::NoBestText(suite, keeping);
}

std::string ProjectWindow::NothingToRun(schema::ProjectCommand command, std::string const& suite) const
{
    std::optional<std::vector<std::string>> arguments = schema::CommandArguments(project_, command);
    // A program of its own finds its agent itself.
    if (!arguments || std::filesystem::path(schema::CommandExecutable(project_, command)).stem() != "ppokit-run")
    {
        return {};
    }
    try
    {
        *arguments = launchSettings_.Arguments(command, std::move(*arguments));
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet (a custom file not chosen) say so themselves.
        return {};
    }
    if (!suite.empty()) SelectSuite(*arguments, suite);
    std::vector<std::string> suites;
    std::vector<std::string> keeping;
    if (evaluation_)
    {
        for (editor::EditableSuite const& candidate : evaluation_->Document().Suites())
        {
            suites.push_back(candidate.name);
            if (!candidate.ranking.empty()) keeping.push_back(candidate.name);
        }
    }
    editor::MissingAgent const missing = editor::MissingAgentOf(project_, command, *arguments, suites, keeping, agents_);
    switch (missing.kind)
    {
    case editor::MissingAgent::Kind::NotTrained:
        return editor::TrainFirstHelp;
    case editor::MissingAgent::Kind::NoBest:
        return NoBestHelp(missing.suite);
    case editor::MissingAgent::Kind::SeveralBest:
        return editor::SeveralBestText(missing.candidates);
    case editor::MissingAgent::Kind::None:
        break;
    }
    return {};
}

bool ProjectWindow::HasBest() const
{
    if (!evaluation_)
    {
        return false;
    }
    std::vector<editor::EditableSuite> const& suites = evaluation_->Document().Suites();
    return std::any_of(suites.begin(), suites.end(), [this](editor::EditableSuite const& suite) {
        try
        {
            return eval::ReadBest(project_.Checkpoints(), suite.name).has_value();
        }
        catch (std::exception const&)
        {
            return false; // Evaluation reports a BEST that does not read.
        }
    });
}

OverviewFigure ProjectWindow::BestOfProject(std::optional<runtime::EvaluationRecord> const& lastEvaluation) const
{
    std::vector<std::string> bestSuites;
    if (evaluation_)
    {
        // The first suite that keeps a BEST speaks for the project.
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
        {
            if (!suite.ranking.empty())
            {
                bestSuites.push_back(suite.name);
            }
            try
            {
                if (std::optional<eval::BestRecord> const best = eval::ReadBest(project_.Checkpoints(), suite.name))
                {
                    return BestFigure(best, FigureMetric(suite.ranking));
                }
            }
            catch (std::exception const&)
            {
                // A BEST manifest that does not read is reported by Evaluation, where it is shown.
            }
        }
    }
    return NoBestFigure(bestSuites, lastEvaluation);
}

std::string ProjectWindow::AlgorithmToContinue()
{
    std::error_code error;
    auto const written = std::filesystem::last_write_time(project_.LatestCheckpoint(), error);
    if (error) return {};
    // A checkpoint is read once: it may hold a large network.
    if (checkpointRead_ != written)
    {
        checkpointRead_ = written;
        checkpointAlgorithm_ = editor::AlgorithmOfCheckpoint(project_.LatestCheckpoint());
    }
    return checkpointAlgorithm_;
}

std::vector<std::string> ProjectWindow::MissingLibraries(schema::ProjectCommand command) const
{
    std::vector<std::string> missing;
    if (std::filesystem::path(schema::CommandExecutable(project_, command)).stem() != "ppokit-run")
    {
        // A command with a program of its own: it finds its libraries itself.
        return missing;
    }
    for (std::string const& name : {project_.environmentLibrary, project_.networkLibrary})
    {
        if (!name.empty() && schema::FindLibrary(project_, name, programs_).empty())
        {
            missing.push_back(name);
        }
    }
    for (std::string const& component : NetworkComponents(project_.Network()))
    {
        try
        {
            component::ResolveNativeModule(component, project_.root, "component library");
        }
        catch (std::exception const&)
        {
            missing.push_back(component);
        }
    }
    return missing;
}

bool ProjectWindow::RefuseWithoutLibraries(schema::ProjectCommand command)
{
    if (!NotBuilt(command))
    {
        return false;
    }
    // The Overview speaks for Train: a library that only another command misses is named here.
    Report(NotBuilt() ? std::string(NotBuiltStatus) : NotBuiltTooltip + std::string(" Missing: ") + MissingLibraries(command).front(), true);
    return true;
}

bool ProjectWindow::RefuseBrokenNetwork(char const* refused)
{
    // A network compiled into the program is only shown: the program does not read this file.
    if (!network_ || !project_.networkEditable)
    {
        return false;
    }
    // The libraries the network names may have been built since it was last checked.
    network_->Revalidate();
    std::string problem = network_->ValidationText();
    if (!network_->Dirty())
    {
        // Nothing of the editor would be written: what counts is the files the program reads,
        // which may have been changed outside the studio since the project was opened.
        std::optional<schema::TaskSchema> task;
        try
        {
            task = schema::LoadTaskSchema(project_.Task());
        }
        catch (std::exception const&)
        {
            return false; // Not a problem of the network: the program says it.
        }
        try
        {
            schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task);
            if (ReadsNetworkFile()) editor::RequireTeamCritic(graphs, *task);
            return false;
        }
        catch (std::exception const& error)
        {
            if (problem.empty()) problem = editor::PlainReason(error.what()) + ".";
        }
    }
    else if (problem.empty())
    {
        return false;
    }
    // The page says which block, with a link to it; the draft and its history stay as they are.
    Show(Section::Network);
    Report(std::string(refused) + (Unsaved() ? " and nothing was saved" : "") + ": the network has a problem. " + problem,
        true);
    // The sentence goes away with the problem it names, when the editor is the one that saw it.
    networkRefusal_ = network_->ValidationText();
    return true;
}

OverviewGuide ProjectWindow::GuideOfProject(runtime::RunLog const& log) const
{
    std::size_t teamAgents = 0;
    if (task_)
    {
        // A graph the studio reads says whether it has a team critic; a compiled network leaves it to the task.
        nlohmann::ordered_json const* const teamCritic = network_ ? &network_->Document().TeamCritic() : nullptr;
        if (editor::IsTeamProject(task_->maximumAgents, task_->critic.has_value(), teamCritic))
        {
            teamAgents = task_->maximumAgents;
        }
    }
    if (training_)
    {
        constexpr char const* Source = "Numbers from training.json: the settings of the next training.";
        editor::TrainSettingsDocument const& document = training_->Document();
        if (editor::AlgorithmEntry const* const algorithm = document.Algorithm(); algorithm != nullptr && teamAgents == 0)
        {
            return GuideOf(*algorithm, document.OwnValues(), Source);
        }
        return GuideOf(editor::NumbersOf(document.Values()), teamAgents, Source);
    }
    return GuideOf(editor::NumbersOf(log), teamAgents, "Numbers from the journal of the last training.");
}

std::vector<OverviewPart> ProjectWindow::PartsOfProject() const
{
    std::vector<OverviewPart> parts;
    bool const built = !TrainsWithRunner() || project_.environmentLibrary.empty()
        || !schema::FindLibrary(project_, project_.environmentLibrary, programs_).empty();
    if (!project_.environmentLibrary.empty())
    {
        parts.push_back({"Environment", LibraryName(project_.environmentLibrary) + (built ? "" : ", not built yet"), !built});
    }
    if (task_)
    {
        parts.push_back({"Task", "sees " + CountText(task_->observation.size, "value") + ", controls "
                + CountText(task_->actionSize, "output") + ", " + CountText(task_->rewards.size(), "reward"), false});
    }
    if (network_)
    {
        editor::GraphDocument const& network = network_->Document();
        parts.push_back({"Network", CountText(network.At(editor::Network::Actor).nodes.size(), "actor block") + ", "
                + CountText(network.At(editor::Network::Critic).nodes.size(), "critic block"), false});
    }
    if (project_.RunsCommonCurriculum())
    {
        std::size_t const stages = scenario_.CurriculumStageCount();
        if (stages > 0) parts.push_back({"Curriculum", CountText(stages, "stage"), false});
    }
    if (evaluation_)
    {
        std::size_t const suites = evaluation_->Document().Suites().size();
        parts.push_back({"Evaluation", suites == 0 ? "no test yet" : CountText(suites, "test suite"), false});
    }
    return parts;
}

OverviewModel ProjectWindow::Overview() const
{
    OverviewModel model;
    runtime::RunLog const* const log = dashboard_->Log();
    runtime::RunLog const none;
    std::optional<editor::TrainCheckpoint> const latest = editor::ReadTrainCheckpoint(project_.LatestCheckpoint());
    std::optional<runtime::EvaluationRecord> const lastEvaluation = log == nullptr || log->evaluations.empty()
        ? std::nullopt : std::optional<runtime::EvaluationRecord>(log->evaluations.back());
    model.journal = log != nullptr && !log->updates.empty();
    model.best = BestOfProject(lastEvaluation);
    // A project copied with its models has no journal: it is trained all the same.
    model.trained = model.journal || latest || HasBest();
    model.notBuilt = NotBuilt();
    model.readme = std::filesystem::exists(project_.root / ReadmeFile);
    model.parts = PartsOfProject();
    model.networkUnfinished = network_ && project_.networkEditable && !network_->LastValidation().valid;
    model.guide = GuideOfProject(model.journal ? *log : none);
    if (!model.trained)
    {
        return model;
    }
    if (model.journal)
    {
        std::error_code error;
        std::filesystem::file_time_type const written = std::filesystem::last_write_time(project_.Journal(), error);
        if (!error)
        {
            // C++17 does not convert the clock of files to the system clock: the age of the file is the same on both.
            auto const age = std::chrono::duration_cast<std::chrono::seconds>(std::filesystem::file_time_type::clock::now() - written);
            std::time_t const now = std::time(nullptr);
            model.when = WhenText(now - static_cast<std::time_t>(age.count()), now);
        }
        model.duration = editor::FormatDuration(log->updates.back().elapsedSeconds);
        if (editor::IsImitationJournal(*log))
        {
            model.meanReturn = editor::MetricSeries(*log, "agreement");
            model.curveTitle = "Agreement with the teacher";
        }
        else
        {
            model.meanReturn = editor::ReturnSeries(*log);
        }
    }
    model.latest = LatestFigure(latest, trainStartMode_, curriculumCompleted_);
    model.evaluation = EvaluationFigure(model.journal ? *log : none);
    // A curriculum that is switched off is not part of where the project stands.
    if (!project_.externalCurriculum.empty() && project_.curriculumEnabled)
    {
        // The words of the Progress page, also once the curriculum changed since its status.
        std::string const restart = scenario_.CurriculumRestartLine();
        model.curriculum = restart.empty() ? CurriculumLine(scenario_.CurriculumStatus())
                                           : OverviewCurriculum{"Changed: " + restart, {}, {}};
    }
    return model;
}

std::vector<ProjectWindow::SectionIssue> ProjectWindow::Issues() const
{
    std::vector<SectionIssue> issues = openIssues_;
    // A view adds its own problem only where opening the project found none: the remark
    // made at opening already says it in plain words.
    if (network_ && !network_->LastValidation().valid && !HasIssue(issues, Section::Network))
    {
        // The view says it itself, under the graph, with a link to the block concerned.
        issues.push_back({Section::Network, {"The network cannot train yet.", network_->ValidationText()}, true});
    }
    ViewProblem environment = scenario_.EnvironmentProblem();
    if (environment.Any() && !HasIssue(issues, Section::Environment))
    {
        issues.push_back({Section::Environment, std::move(environment)});
    }
    ViewProblem curriculum = scenario_.CurriculumProblem();
    if (curriculum.Any() && !HasIssue(issues, Section::Curriculum))
    {
        issues.push_back({Section::Curriculum, std::move(curriculum)});
    }
    for (editor::ReadinessProblem& problem : ProblemsOfAlgorithm())
    {
        issues.push_back({Section::Training, {std::move(problem.summary), std::move(problem.detail)}, false, problem.fix, true});
    }
    if (EnvironmentOutdated())
    {
        std::string command = RebuildCommand();
        issues.push_back({Section::Training, {OutdatedSummary, "The actions changed in task.json, but the compiled "
            "environment still uses the old ones. Build it again: open a terminal in the folder of the project and run\n\n"
            + command + "\n\nThis line goes away once it is built."}, false, editor::ReadinessFix::None, true, command});
    }
    // The problem of a page the project does not have is said on the Task page.
    for (SectionIssue& issue : issues)
    {
        if (!HasPage(issue.section)) issue.section = Section::Task;
    }
    return issues;
}

std::string ProjectWindow::IssueText(Section section) const
{
    return IssueTextOf(Issues(), section);
}

ImVec2 ProjectWindow::NavigationEntryCenter(Section section) const noexcept
{
    return navigationCenters_[static_cast<std::size_t>(section)];
}

void ProjectWindow::Follow()
{
    Poll();
    if (section_ == Section::Run) dashboard_->FollowJournal();
}

void ProjectWindow::Draw()
{
    Poll();
    computers_.Poll();
    if (!networkRefusal_.empty() && network_ && network_->ValidationText() != networkRefusal_)
    {
        // The network was repaired, or has another problem now: the refusal no longer says what is true.
        Report({}, false);
    }
    DropStaleCurriculumStatus();
    // A file another program changed, broke or repaired: its page follows, without opening the project again.
    if (!readAgainAt_ || std::chrono::steady_clock::now() - *readAgainAt_ >= ReadAgainPeriod)
    {
        readAgainAt_ = std::chrono::steady_clock::now();
        if (DropPagesOfChangedFiles() || !openIssues_.empty()) ReadAgain();
        if (network_) network_->WatchFile();
        // A curriculum written, or repaired, after the project was opened: whatever the page shown.
        if (scenario_.CurriculumProblem().Any()) scenario_.ReloadCurriculumIfChanged();
    }
    frameIssues_ = Issues();
    DrawTopBar();
    float const line = ImGui::GetTextLineHeight();
    float const height = ImGui::GetContentRegionAvail().y;
    float const inset = line * NavigationInsetInLines;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(inset, inset));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild("navigation", ImVec2(NavigationWidth * ImGui::GetFontSize() / StudioFontSize, height),
        ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    DrawNavigation();
    ImGui::EndChild();
    // One line separates the menu from the view.
    ImGui::GetWindowDrawList()->AddLine(ImVec2(ImGui::GetItemRectMax().x, ImGui::GetItemRectMin().y),
        ImGui::GetItemRectMax(), ImGui::GetColorU32(Hairline));
    ImGui::SameLine(0.F, 0.F);
    ImGuiWindowFlags const flags = ImGuiWindowFlags_NoBackground;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(line * SectionPaddingInLines.x, line * SectionPaddingInLines.y));
    // The page leaves its place to the player.
    bool const shared = viewer_.Running() && PlayerFits();
    float const player = shared ? ImGui::GetIO().DisplaySize.x - PlayerPlace().x : 0.F;
    ImGui::BeginChild("section", ImVec2(-player, height), ImGuiChildFlags_AlwaysUseWindowPadding, flags);
    ImGui::PopStyleVar();
    DrawSection();
    TaskKeyboard(section_ == Section::Task);
    ImGui::EndChild();
    if (evaluation_)
    {
        if (auto const action = evaluation_->TakeExportRequest())
            exportPanel_ = std::make_unique<ExportPanel>(project_, programs_, *action, agents_);
        else if (exportPanel_) exportPanel_->SetAgents(agents_);
    }
    if (exportPanel_)
    {
        auto const& play = project_.program.inference;
        bool const canSelect = play && !play->arguments.empty() && play->arguments.front() == "play"
            && std::find(play->arguments.begin(), play->arguments.end(), "--teacher") == play->arguments.end()
            && TrainsWithRunner()
            && std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Inference)).stem() == "ppokit-run";
        if (!exportPanel_->Draw(canSelect ? &launchSettings_ : nullptr, lastOnnxExport_)) exportPanel_.reset();
    }
    CloseMenuOnEscape();
}

bool ProjectWindow::PlayerFits() const
{
    // Once this window moves or changes size, the player is not where the page left it the room.
    ImVec2 const window = ImGui::GetIO().DisplaySize;
    return playerWindow_ && desktopPosition_ && playerWindow_->x == desktopPosition_->x && playerWindow_->y == desktopPosition_->y
        && playerWindow_->z == window.x && playerWindow_->w == window.y && window.x >= ImGui::GetFontSize() * SharedWindowInEms;
}

ImVec4 ProjectWindow::PlayerPlace() const
{
    ImVec2 const window = ImGui::GetIO().DisplaySize;
    float const em = ImGui::GetFontSize();
    float const top = em * PlayerTopInEms;
    float const width = std::max(em, window.x * PlayerWidthShare);
    // About square, as most games are, with a line of text above and below.
    float const height = std::max(em, std::min(width + em * 4.F, window.y - top - em));
    return {window.x - width - em, top, width, height};
}

void ProjectWindow::DrawTopBar()
{
    if (IconButton("back", StudioIcon::Back, "Back to the start screen (unsaved changes must be saved or discarded "
                                             "first)."))
    {
        closeRequested_ = true;
    }
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    TitleText(project_.name.c_str());
    ItemTooltip(project_.root.u8string().c_str());
    float const nameEnd = ImGui::GetItemRectMax().x;

    std::string const state = RunStateText();
    bool const running = running_.has_value();
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float const width = RunStateWidth(state) + spacing + (running ? RunningActionsWidth() : LaunchActionsWidth());
    // The state and the actions end the line of the project; on a narrow window they go under it.
    float const available = ImGui::GetContentRegionAvail().x;
    if (nameEnd + spacing + width <= ImGui::GetCursorScreenPos().x + available)
    {
        ImGui::SameLine(ImGui::GetCursorPosX() + available - width);
    }
    DrawRunState(state);
    ImGui::SameLine();
    if (running)
    {
        DrawRunningActions();
    }
    else
    {
        DrawLaunchActions();
    }
    DrawMessages();
    ImGui::Separator();
}

std::string ProjectWindow::RunStateText() const
{
    if (running_)
    {
        char const* verb = timelineRunning_ ? TimelineVerb : (trialRunning_ ? TrialVerb : tuneRunning_ ? TuneVerb : Verb(*running_));
        if (stopRequested_)
        {
            verb = "Stopping";
        }
        else if (editor::AwaitsPermission(status_))
        {
            verb = "Waiting";
        }
        else if (control_ && control_->Connected() && control_->LastState() == ipc::State::Paused)
        {
            verb = "Paused";
        }
        return std::string(verb) + " \xC2\xB7 " + Elapsed(started_);
    }
    if (control_)
    {
        // A run started from a terminal and followed here (Progress > ... > Connect a terminal run).
        return control_->Connected() ? std::string("Terminal run \xC2\xB7 ") + ipc::Name(control_->LastState())
                                     : std::string("Waiting for the terminal run");
    }
    if (dashboard_ && dashboard_->TrainsElsewhere()) return "Training elsewhere";
    return "Idle";
}

float ProjectWindow::RunStateWidth(std::string const& text) const
{
    return ImGui::GetFontSize() * RunStateDotInEms + ImGui::GetStyle().ItemInnerSpacing.x
        + ImGui::CalcTextSize(text.c_str()).x;
}

void ProjectWindow::DrawRunState(std::string const& text) const
{
    float const diameter = ImGui::GetFontSize() * RunStateDotInEms;
    float const height = ImGui::GetFrameHeight();
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::Dummy(ImVec2(diameter, height));
    // Green while nothing is wrong, whether a program runs or not; the messages under the bar say the rest.
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + height * 0.5F),
        diameter * 0.5F, ImGui::GetColorU32(HealthColor(editor::Health::Good)));
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", text.c_str());
}

bool ProjectWindow::Pausable() const noexcept
{
    return control_ && control_->Connected() && !stopRequested_;
}

void ProjectWindow::DrawPauseButton()
{
    bool const paused = control_->LastState() == ipc::State::Paused;
    if (ImGui::Button(paused ? "Resume" : "Pause"))
    {
        control_->Request(paused ? ipc::Command::Resume : ipc::Command::Pause);
    }
    ItemTooltip(paused ? "Continue the run where it paused." : "Hold the run after its current step; nothing is lost.");
}

float ProjectWindow::LaunchActionsWidth() const
{
    float const spacing = ImGui::GetStyle().ItemSpacing.x;
    float width = ButtonWidth(LaunchSettingsLabel);
    for (CommandButton const& button : CommandButtons)
    {
        bool const primary = button.command == schema::ProjectCommand::Train;
        width += (primary ? IconLabelButtonWidth(button.label) : ButtonWidth(button.label)) + spacing;
    }
    if (Pausable())
    {
        width += ButtonWidth("Resume") + spacing;
    }
    return width;
}

bool ProjectWindow::CanLaunch(schema::ProjectCommand command) const
{
    // Two trainings never write in one project.
    bool const taken = command == schema::ProjectCommand::Train && dashboard_ && dashboard_->TrainsElsewhere();
    return schema::CommandArguments(project_, command).has_value() && !ConfigurationLocked() && !viewerStopAt_ && !taken;
}

std::string ProjectWindow::UnreadyText() const
{
    std::string text;
    for (SectionIssue const& issue : frameIssues_)
    {
        if (issue.readiness) text += "\n- " + issue.problem.summary;
    }
    return text.empty() ? text : "Before training, on the Training page:" + text;
}

void ProjectWindow::DrawLaunchActions()
{
    // The checkpoint changes on disk (a run from a terminal) and the launch settings in their
    // panel: where Train starts from is read again every second while nothing runs.
    if (!trainStartReadAt_ || std::chrono::steady_clock::now() - *trainStartReadAt_ >= TrainStartPeriod)
    {
        RefreshTrainStart();
    }
    if (Pausable())
    {
        // A terminal run followed here can be paused; its own terminal stops it.
        DrawPauseButton();
        ImGui::SameLine();
    }
    for (CommandButton const& button : CommandButtons)
    {
        bool const offered = schema::CommandArguments(project_, button.command).has_value();
        // A project not built yet starts nothing, a project not trained yet has nothing to evaluate
        // or to play: the buttons are dimmed and say what to do.
        bool const notBuilt = button.command == schema::ProjectCommand::Train ? notBuilt_
            : button.command == schema::ProjectCommand::Evaluate ? evaluationNotBuilt_ : playNotBuilt_;
        std::string const nothing = offered && !notBuilt ? NothingToRun(button.command) : std::string();
        bool const primary = button.command == schema::ProjectCommand::Train;
        std::string const unready = primary ? UnreadyText() : std::string();
        bool const enabled = CanLaunch(button.command) && !notBuilt && nothing.empty() && unready.empty();
        std::string help = offered ? CommandHelp(button.command) : "project.json has no such command.";
        if (offered && notBuilt)
        {
            help = NotBuiltTooltip;
        }
        else if (!nothing.empty())
        {
            help = nothing;
        }
        else if (primary && !unready.empty())
        {
            help = unready;
        }
        else if (primary && dashboard_ && dashboard_->TrainsElsewhere())
        {
            help = "A training already runs in this project, in a terminal or another window.";
        }
        else if (primary && offered && !trainStart_.empty())
        {
            help += "\n\n" + trainStart_;
        }
        if (std::string const promise = primary && offered ? computers_.Promise() : std::string(); !promise.empty()) help += "\n\n" + promise;
        bool pressed = false;
        if (primary)
        {
            // The only filled button of the window.
            pressed = IconLabelButton(button.label, StudioIcon::Train, help.c_str(), enabled, true);
        }
        else
        {
            ImGui::BeginDisabled(!enabled);
            pressed = ImGui::Button(button.label);
            ImGui::EndDisabled();
            ItemTooltip(help.c_str());
        }
        if (pressed)
        {
            Launch(button.command);
        }
        ImGui::SameLine();
    }
    launchSettings_.Draw(project_, references_, TrainsWithRunner(), programs_, [this] { DrawComputers(); });
}

bool ProjectWindow::AlgorithmShares() const
{
    return training_ && training_->Document().Algorithm() == nullptr;
}

void ProjectWindow::DrawComputers()
{
    ComputersContext context;
    context.project = project_.root;
    for (std::filesystem::path const& file : {project_.Manifest(), project_.Training(), project_.Task(), project_.Network()})
    {
        std::error_code missing;
        auto const written = std::filesystem::last_write_time(file, missing);
        context.projectState += missing ? "-" : std::to_string(written.time_since_epoch().count());
        context.projectState += ' ';
    }
    context.idle = !ConfigurationLocked() && !notBuilt_;
    context.lacksRandomKey = AlgorithmShares() && !training_->Document().RandomPerEnvironment();
    if (dashboard_) context.helping = dashboard_->ComputersHelping();
    if (!computers_.Draw(context) || ConfigurationLocked()) return;
    bool const unsaved = training_->Dirty();
    training_->Document().SetRandomPerEnvironment(true);
    // Other changes that wait to be saved keep waiting, this one with them: Train saves them all.
    if (!unsaved && !training_->Save()) Report(training_->Status(), true);
    else Report("The next trainings can be shared.", false);
}

std::string ProjectWindow::ShareWithComputers(std::vector<std::string>& arguments)
{
    editor::ComputersSession& computers = computers_.Session();
    // The launch needs the processor, and the other computers.
    computers.StopEstimate();
    if (arguments.empty() || computers.Missing() || std::find(arguments.begin(), arguments.end(), "--computers") != arguments.end()) return {};
    bool const ready = AlgorithmShares() && training_->Document().RandomPerEnvironment();
    switch (editor::UseOfComputers(arguments.front(), computers.OthersEnabled(true), ready))
    {
    case editor::ComputersUse::Shared:
        arguments.emplace_back("--computers");
        return {};
    case editor::ComputersUse::TrainingNotReady:
        return " On this computer only: see Computers in Launch settings.";
    case editor::ComputersUse::Alone:
        break;
    }
    return {};
}

float ProjectWindow::RunningActionsWidth() const
{
    float width = ButtonWidth(StopLabel());
    if (Pausable())
    {
        width += ButtonWidth("Resume") + ImGui::GetStyle().ItemSpacing.x;
    }
    return width;
}

void ProjectWindow::DrawRunningActions()
{
    if (Pausable())
    {
        DrawPauseButton();
        ImGui::SameLine();
    }
    char const* stopHelp = "Stop the run and its automatically opened viewer.";
    if (stopRequested_) stopHelp = "End the program at once (the last complete checkpoint stays).";
    else if (running_ == schema::ProjectCommand::Train)
        stopHelp = "Ask training to save a checkpoint and stop after the current update.";
    bool const pressed = ImGui::Button(StopLabel());
    ItemTooltip(stopHelp);
    stopButtonCenter_ = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    stopButtonCenter_.x = (stopButtonCenter_.x + maximum.x) * 0.5F;
    stopButtonCenter_.y = (stopButtonCenter_.y + maximum.y) * 0.5F;
    if (pressed) StopOrKill();
}

void ProjectWindow::DrawMessages()
{
    // The line of the status is kept when there is none, so that a message does not push the page down.
    if (status_.empty())
    {
        ImGui::Dummy(ImVec2(0.F, ImGui::GetTextLineHeight()));
    }
    else
    {
        ImGui::BeginGroup();
        if (statusIsError_)
        {
            StatusLine(editor::Health::Watch, status_.c_str());
            if (statusOffersFresh_)
            {
                ContinueLine(ImGui::CalcTextSize("From scratch").x + 2.F * ImGui::GetStyle().FramePadding.x);
                if (ImGui::SmallButton("From scratch")) Repair(editor::ReadinessFix::StartFresh);
            }
        }
        else
        {
            MutedWrapped(status_.c_str());
        }
        ImGui::EndGroup();
    }
    if (control_)
    {
        if (!control_->LastError().empty())
        {
            StatusLine(editor::Health::Watch, control_->LastError().c_str());
        }
        auto const command = control_->LastCommandResult();
        if (command && command->state == ipc::CommandState::Indeterminate)
        {
            StatusLine(editor::Health::Watch, "The run did not confirm the last command.", command->message.c_str());
        }
    }
    if (std::optional<editor::LoadedModel> const& model = loadedModel_.Model())
    {
        // What the program itself reported: the model really loaded, not the one selected. On the line
        // of the status, so that the page does not move.
        ImGui::SameLine();
        ImGui::TextColored(FaintText, "%s", ("Model: " + model->role + ", update " + model->update).c_str());
        std::string const details = "Role " + model->role + "\nFile " + model->file + "\nCheckpoint update " + model->update
            + "\nSHA-256 " + model->sha256 + "\n\nReported by the program after it verified the file.";
        ItemTooltip(details.c_str());
    }
}

void ProjectWindow::DrawWatchedEnvironment()
{
    if (!ChoosesWatchedEnvironment())
    {
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "The viewer shows");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * WatchedEnvironmentWidthInEms);
    std::string const current = "Env " + std::to_string(watchedEnvironment_);
    if (ImGui::BeginCombo("##watched-environment", current.c_str()))
    {
        for (std::uint32_t environment = 0; environment < runEnvironments_; ++environment)
        {
            std::string const label = "Env " + std::to_string(environment);
            if (ImGui::Selectable(label.c_str(), environment == watchedEnvironment_))
            {
                WatchEnvironment(environment);
            }
        }
        ImGui::EndCombo();
    }
    std::string const help = "Environment the viewer shows. This training steps " + std::to_string(runEnvironments_)
        + " environments together and the viewer watches one of them; choose another at any time, the view "
          "starts over on it at the next step. Watching changes nothing in the training.";
    ItemTooltip(help.c_str());
}

namespace {

/** @brief The registered ppokit-viewer, or empty. */
std::filesystem::path FindViewer(std::vector<std::filesystem::path> const& programs)
{
    for (std::filesystem::path const& program : programs)
    {
        if (program.stem() == "ppokit-viewer")
        {
            return program;
        }
    }
    return {};
}

/** @brief The "port" an observer's configuration sends to, if it has one. */
std::optional<int> ObserverPort(schema::ObserverSpec const& observer)
{
    nlohmann::json const config = nlohmann::json::parse(observer.config, nullptr, false);
    if (!config.is_object() || !config.contains("port") || !config.at("port").is_number())
    {
        return std::nullopt;
    }
    double const port = config.at("port").get<double>();
    if (!(port >= 0.0 && port <= 65535.0)) return std::nullopt;
    return static_cast<int>(port);
}

} // namespace

void ProjectWindow::OpenViewer(bool const quietWithoutVisualiseur)
{
    if (!task_)
    {
        if (!quietWithoutVisualiseur)
        {
            Report("The visualiser cannot be found: task.json has an error.", true);
        }
        return;
    }
    try
    {
        schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
        for (schema::ObserverSpec const& observer : graphs.observers)
        {
            std::optional<int> const port = ObserverPort(observer);
            if (!port)
            {
                continue;
            }
            std::filesystem::path const viewer = FindViewer(programs_);
            if (viewer.empty())
            {
                Report(MissingProgramText("ppokit-viewer"), true);
                return;
            }
            auto session = NewSession();
            std::vector<std::string> arguments{"--view", observer.component.library->Path().u8string(), "--port",
                std::to_string(*port), "--control", session->Endpoint()};
            // A training is watched beside its curves; Play and "Open viewer" have a window of their own.
            bool const beside = quietWithoutVisualiseur && running_ == schema::ProjectCommand::Train && desktopPosition_
                && ImGui::GetIO().DisplaySize.x > 0.F;
            if (beside)
            {
                ImVec4 const place = PlayerPlace();
                arguments.push_back("--place");
                arguments.push_back(std::to_string(static_cast<int>(desktopPosition_->x + place.x)) + ","
                    + std::to_string(static_cast<int>(desktopPosition_->y + place.y)) + ","
                    + std::to_string(static_cast<int>(place.z)) + "," + std::to_string(static_cast<int>(place.w)));
            }
            viewer_.Start(viewer, arguments, project_.root);
            liveViewerWatched_ = true;
            viewerMessage_.clear();
            viewerControl_ = std::move(session);
            viewerStopAt_.reset();
            viewerForRun_ = quietWithoutVisualiseur;
            playerWindow_.reset();
            if (beside)
            {
                ImVec2 const window = ImGui::GetIO().DisplaySize;
                playerWindow_ = ImVec4(desktopPosition_->x, desktopPosition_->y, window.x, window.y);
            }
            if (!quietWithoutVisualiseur) Report("Viewer opened.", false);
            return;
        }
        if (!quietWithoutVisualiseur)
        {
            Report(NoVisualiserText, true);
        }
    }
    catch (std::exception const& error)
    {
        if (!quietWithoutVisualiseur)
        {
            Report(error.what(), true);
        }
    }
}

char const* ProjectWindow::StopLabel() const noexcept
{
    // A search of settings has no session but ends cleanly when stopped: it is a Stop for the user.
    bool const unmanaged = running_ && !control_ && !tuneRunning_;
    return stopRequested_ || unmanaged ? "Kill" : "Stop";
}

std::string ProjectWindow::GoalReached() const
{
    // ppokit-run says it on a line of its own: "Suite 'x' passed at update 45, checkpoint saved."
    constexpr std::string_view Marker = "' passed at update ";
    for (std::string const& line : ConsoleSince(" train "))
    {
        std::size_t const found = line.find(Marker);
        if (line.rfind("Suite '", 0) != 0 || found == std::string::npos) continue;
        std::size_t const start = found + Marker.size();
        return line.substr(start, line.find_first_not_of("0123456789", start) - start);
    }
    return {};
}

std::string ProjectWindow::CurriculumCompletedAt() const
{
    // ppokit-run says it on a line of its own: "The curriculum ended the training at update 53, checkpoint saved."
    constexpr std::string_view Start = "The curriculum ended the training at update ";
    for (std::string const& line : ConsoleSince(" train "))
    {
        if (line.rfind(Start, 0) != 0) continue;
        return line.substr(Start.size(), line.find_first_not_of("0123456789", Start.size()) - Start.size());
    }
    return {};
}

std::string ProjectWindow::GoalOf(std::vector<std::string> const& arguments)
{
    auto const goal = std::find(arguments.begin(), arguments.end(), "--until-passed");
    return goal != arguments.end() && std::next(goal) != arguments.end() ? *std::next(goal) : std::string();
}

std::vector<std::string> ProjectWindow::NextArguments(schema::ProjectCommand command) const
{
    std::vector<std::string> const arguments =
        schema::CommandArguments(project_, command).value_or(std::vector<std::string>{});
    try
    {
        return launchSettings_.Arguments(command, arguments);
    }
    catch (std::exception const&)
    {
        // Launch settings that cannot launch yet say so themselves.
        return arguments;
    }
}

std::string ProjectWindow::BestPlayWouldShow() const
{
    std::vector<std::string> keeping;
    if (evaluation_)
    {
        for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
        {
            if (!suite.ranking.empty()) keeping.push_back(suite.name);
        }
    }
    try
    {
        std::string const suite =
            editor::BestPlayed(project_, NextArguments(schema::ProjectCommand::Inference), keeping, ReadAgents());
        std::optional<eval::BestRecord> const best =
            suite.empty() ? std::nullopt : eval::ReadBest(project_.Checkpoints(), suite);
        return best ? "BEST (update " + std::to_string(best->update) + ")" : std::string();
    }
    catch (std::exception const&)
    {
        return {}; // Evaluation reports a BEST that does not read.
    }
}

std::string ProjectWindow::TrainingEndText(std::string const& what, bool goalMissed)
{
    std::string const goal = GoalReached();
    if (!goal.empty())
    {
        return "Goal reached at update " + goal + ". Press Play to watch it.";
    }
    std::string const withoutGoal = droppedGoal_.empty() ? std::string()
        : " Test '" + droppedGoal_ + "' no longer runs during training, so it did not stop it.";
    std::optional<editor::TrainCheckpoint> const checkpoint = editor::ReadTrainCheckpoint(project_.LatestCheckpoint());
    // The journal of the run that just ended holds its last tests: how far they were is said with the end.
    std::string shortfall;
    if (TrainsWithRunner())
    {
        dashboard_->Refresh();
        if (runtime::RunLog const* const log = dashboard_->Log()) shortfall = editor::GoalShortfall(*log, goalSuite_);
    }
    // ppokit-run found every stage passed and trained nothing: "finished" would hide that nothing happened.
    constexpr std::string_view NothingLeft = "The curriculum is completed: nothing is left to train.";
    for (std::string const& line : ConsoleSince(" train "))
    {
        if (line.rfind(NothingLeft, 0) == 0) return editor::CurriculumCompletedStatus;
    }
    // The run passed the last stage of its curriculum: said with the end. Train has nothing left to
    // continue, so a test that falls short is followed by the two ways to train further.
    if (std::string const completed = CurriculumCompletedAt(); !completed.empty())
    {
        std::string const start = "Curriculum completed at update " + completed;
        return (shortfall.empty() ? start + ". Press Play to watch it."
                   : start + ", goal not reached: " + shortfall
                       + ". To train further, change a stage or switch off \"Use a curriculum\".")
            + withoutGoal;
    }
    // The length was reached before it started: its journal and its tests are those of the run before.
    if (TrainsWithRunner() && trainedFrom_ && trainedFrom_->update && checkpoint && checkpoint->update == trainedFrom_->update)
    {
        return editor::NothingTrainedText(trainLimit_, limitFromLaunchSettings_);
    }
    if (shortfall.empty() && !goalMissed)
    {
        return what + " finished." + withoutGoal;
    }
    std::vector<std::string> const next = NextArguments(schema::ProjectCommand::Train);
    return editor::GoalNotReachedText(shortfall,
               editor::TrainFurtherStep(editor::TrainStartOf(next), editor::TrainLimitOf(next),
                   checkpoint ? checkpoint->update : std::nullopt),
               BestPlayWouldShow())
        + withoutGoal;
}

editor::ProgramFailure ProjectWindow::Failure(std::string const& what, int code) const
{
    editor::ProgramFailure failure = editor::ExplainFailure(what, code, ConsoleSince(""), project_.root);
    if (failure.cause == editor::FailureCause::NoBest)
    {
        failure.text = NoBestHelp(failure.detail);
    }
    else if (failure.cause == editor::FailureCause::Killed && running_ == schema::ProjectCommand::Train && TrainsWithRunner()
        && !tuneRunning_ && !timelineRunning_)
    {
        failure.text += " " + editor::TrainAgainStep(editor::TrainStartOf(NextArguments(schema::ProjectCommand::Train)),
            editor::ReadTrainCheckpoint(project_.LatestCheckpoint()));
    }
    else if (failure.cause == editor::FailureCause::NoPolicy)
    {
        // The policy of the project itself is missing before any training; another file was chosen by the user.
        std::filesystem::path const file = (project_.root / std::filesystem::u8path(failure.detail)).lexically_normal();
        if (file == project_.Policy().lexically_normal() || file == project_.TrainingPolicy().lexically_normal())
        {
            failure.text = editor::NotTrainedStatus;
        }
    }
    return failure;
}

std::string ProjectWindow::ScoreOfPlay() const
{
    if (running_ != schema::ProjectCommand::Inference || viewerForRun_) return {};
    std::vector<std::string> const lines = ConsoleSince("");
    // "mean return over 5 episodes: 3.2", as ppokit-run writes it.
    constexpr std::string_view Start = "mean return over ";
    auto const score = std::find_if(lines.rbegin(), lines.rend(),
        [&](std::string const& line) { return line.rfind(Start, 0) == 0; });
    std::size_t const value = score == lines.rend() ? std::string::npos : score->rfind(": ");
    if (value == std::string::npos) return {};
    return ": return per episode " + score->substr(value + 2) + " over " + score->substr(Start.size(), value - Start.size());
}

void ProjectWindow::ReportEnd(std::string const& what, int code)
{
    bool const training = running_ == schema::ProjectCommand::Train && !tuneRunning_;
    if (userStopped_ && !gameClosed_.empty())
    {
        Report(gameClosed_, gameClosedIsError_);
    }
    else if (recordingReplay_ && !userStopped_ && (code == 0 || code == NotPassedExitCode))
    {
        Report("Replay ready. Choose Watch next to an episode.", false);
    }
    else if (recordingXray_ && !userStopped_ && (code == 0 || code == NotPassedExitCode))
    {
        // Whether the test passed is not the question: the page says what the X-ray shows.
        Report("X-ray recorded.", false);
    }
    else if (recordingTeacher_ && !userStopped_ && code == 0)
    {
        Report("The teacher is recorded: Train copies it.", false);
    }
    // Asked to stop too late, it is ready all the same.
    else if (improving_ && code == 0)
    {
        Report("Ready: Train goes on from the copy.", false);
    }
    else if (code == 0)
    {
        Report(userStopped_ ? what + " stopped, as you asked."
                : training ? TrainingEndText(what, false) : what + " finished" + ScoreOfPlay() + ".",
            false);
    }
    else if (userStopped_ && tuneRunning_)
    {
        // Ended at the user's request: the exit code of a killed program is not an error.
        Report(trialRunning_ ? "Trial stopped; your settings are unchanged." : "Search stopped; your settings are unchanged.", false);
    }
    else if (userStopped_)
    {
        Report(what + " stopped.", false);
    }
    else if (code == NotPassedExitCode && running_ == schema::ProjectCommand::Evaluate && TrainsWithRunner() && !tuneRunning_)
    {
        // The program did its work: the agent missed a condition, which is a result and not an error.
        Report(what + " finished: the conditions are not all met. See the results in Evaluation.", false);
    }
    else if (code == NotPassedExitCode && training && TrainsWithRunner())
    {
        Report(TrainingEndText(what, true), false);
    }
    else
    {
        // The cause in plain words, from what the program wrote last; the Console keeps every line.
        editor::ProgramFailure const failure = Failure(what, code);
        Report(failure.text, true);
        // Said of a file whose page shows the same problem: the line goes once the file reads again (ReadAgain).
        fileRefused_ = failure.cause == editor::FailureCause::UnreadableFile;
        statusOffersFresh_ = training && failure.cause == editor::FailureCause::NeedsFreshStart;
    }
}

void ProjectWindow::StopOrKill()
{
    if (stopRequested_)
    {
        Kill();
        return;
    }
    RequestStop();
}

void ProjectWindow::DrawNavigation()
{
    for (std::size_t entry = 0; entry < std::size(Entries); ++entry)
    {
        DrawNavigationEntry(entry);
    }
}

bool ProjectWindow::HasPage(Section section) const
{
    if (section == Section::Environment) return project_.SettingsFile().has_value();
    if (section == Section::Curriculum) return project_.HasDeclaredCurriculum();
    return true;
}

std::vector<ProjectWindow::Section> ProjectWindow::PagesOfEntry(std::size_t entry) const
{
    std::vector<Section> pages;
    for (PageInfo const& page : Entries[entry])
    {
        if (HasPage(page.section)) pages.push_back(page.section);
    }
    return pages;
}

ProjectWindow::Section ProjectWindow::PageOfEntry(std::size_t entry) const
{
    if (lastPages_[entry]) return *lastPages_[entry];
    // A project already trained opens Training on its curves, a new one on its settings.
    bool const curves = dashboard_->Log() != nullptr && !dashboard_->Log()->updates.empty();
    if (entry == EntryOf(Section::Run) && curves) return Section::Run;
    return Entries[entry].pages[0].section;
}

void ProjectWindow::Open(Section section)
{
    if (section == Section::Curriculum) scenario_.Reload();
    section_ = section;
}

PageMark ProjectWindow::MarkOf(Section section) const
{
    if (!IssueTextOf(frameIssues_, section).empty()) return PageMark::Problem;
    if (section == Section::Run && running_ == schema::ProjectCommand::Train) return PageMark::Live;
    return SectionUnsaved(section) ? PageMark::Unsaved : PageMark::None;
}

std::string ProjectWindow::HelpOf(Section section) const
{
    char const* const help = InfoOf(section).help;
    switch (MarkOf(section))
    {
    case PageMark::Problem: return IssueTextOf(frameIssues_, section);
    case PageMark::Live: return "A training is running: its curves are live here.";
    case PageMark::Unsaved: return std::string(help) + "\n\nUnsaved changes.";
    case PageMark::None: break;
    }
    return help;
}

/**
 * @brief One entry: its name, a tinted background when one of its pages is shown, and at most
 *        one dot, the most pressing of its pages; the tooltip says what it is about.
 */
void ProjectWindow::DrawNavigationEntry(std::size_t entry)
{
    char const* const label = Entries[entry].label;
    float const line = ImGui::GetTextLineHeight();
    float const height = line * NavigationEntryLines;
    float const width = ImGui::GetContentRegionAvail().x;
    ImVec2 const topLeft = ImGui::GetCursorScreenPos();
    bool const selected = EntryOf(section_) == entry;
    if (ImGui::InvisibleButton(label, ImVec2(width, height)) && !selected)
    {
        Open(PageOfEntry(entry));
    }
    bool const hovered = ImGui::IsItemHovered();
    ImVec2 const bottomRight(topLeft.x + width, topLeft.y + height);
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    if (selected || hovered)
    {
        drawList.AddRectFilled(topLeft, bottomRight, ImGui::GetColorU32(RaisedSurface), ImGui::GetStyle().FrameRounding);
    }
    drawList.AddText(ImVec2(topLeft.x + line * NavigationPaddingInLines, topLeft.y + (height - line) * 0.5F),
        selected ? ImGui::GetColorU32(ImGuiCol_Text) : ImGui::GetColorU32(MutedText), label);

    // The marks are listed from the most pressing on; a page without one says nothing.
    PageMark mark = PageMark::None;
    std::string help;
    for (PageMark const candidate : {PageMark::Problem, PageMark::Live, PageMark::Unsaved, PageMark::None})
    {
        for (Section const page : PagesOfEntry(entry))
        {
            if (MarkOf(page) != candidate) continue;
            help += (help.empty() ? "" : "\n") + HelpOf(page);
            mark = candidate;
        }
        if (!help.empty()) break;
    }
    for (PageInfo const& page : Entries[entry])
    {
        navigationCenters_[static_cast<std::size_t>(page.section)] = ImVec2(topLeft.x + width * 0.5F, topLeft.y + height * 0.5F);
    }
    DrawPageMark(mark, ImVec2(bottomRight.x - line * NavigationPaddingInLines, topLeft.y + height * 0.5F));
    // A problem must be readable at once: no hover delay.
    ItemTooltip(help.c_str(), mark == PageMark::Problem ? ImGuiHoveredFlags_None : ImGuiHoveredFlags_DelayShort);
}

ProjectWindow::LeaveQuestion ProjectWindow::UnsavedQuestion() const
{
    LeaveQuestion question;
    bool const network = network_ && network_->Dirty();
    if (network)
    {
        std::size_t const count = std::max<std::size_t>(1, network_->UnsavedChanges().size());
        std::string line = std::to_string(count) + (count == 1 ? " change to " : " changes to ")
            + project_.Network().filename().string() + (count == 1 ? " is not saved" : " are not saved");
        std::string const changes = network_->UnsavedChangesText();
        question.lines.push_back(line + (changes.empty() ? "." : ": " + changes + "."));
        if (!network_->LastValidation().valid)
        {
            question.lines.push_back("This network has a problem: Save keeps it as a draft that cannot train yet.");
        }
    }
    std::size_t const networkLines = question.lines.size();
    if (scenario_.EnvironmentDirty())
    {
        question.lines.push_back("The scenario settings have unsaved changes.");
    }
    if (scenario_.CurriculumDirty())
    {
        question.lines.push_back("The curriculum has unsaved changes.");
    }
    if (training_ && training_->Dirty())
    {
        question.lines.push_back("training.json has unsaved changes.");
    }
    if (evaluation_ && evaluation_->Dirty())
    {
        question.lines.push_back("The evaluation suites (eval/) have unsaved changes.");
    }
    bool const onlyNetwork = network && question.lines.size() == networkLines;
    question.title = onlyNetwork ? "Save the network before leaving?" : "Save the project before leaving?";
    return question;
}

bool ProjectWindow::SectionUnsaved(Section section) const
{
    if (section == Section::Environment)
        return scenario_.EnvironmentDirty();
    if (section == Section::Curriculum)
        return scenario_.CurriculumDirty();
    if (section == Section::Network)
    {
        return network_ && network_->Dirty();
    }
    if (section == Section::Training)
    {
        return training_ && training_->Dirty();
    }
    if (section == Section::Evaluation)
    {
        return evaluation_ && evaluation_->Dirty();
    }
    return false;
}

void ProjectWindow::DrawSectionIssues()
{
    bool any = false;
    for (SectionIssue const& issue : frameIssues_)
    {
        if (issue.section == section_ && !issue.shownByView)
        {
            if (!issue.readiness)
            {
                StatusLine(editor::Health::Watch, issue.problem.summary.c_str(), issue.problem.detail.c_str());
                any = true;
                continue;
            }
            // A problem of the algorithm is one line: the reason is behind "?", the repair beside it.
            ImGui::PushID(issue.problem.summary.c_str());
            StatusLine(editor::Health::Watch, issue.problem.summary.c_str());
            HelpMark(issue.problem.detail.c_str());
            if (issue.fix != editor::ReadinessFix::None)
            {
                ImGui::SameLine();
                bool const records = issue.fix == editor::ReadinessFix::RecordTeacher;
                ImGui::BeginDisabled(ConfigurationLocked() || (records && evaluationNotBuilt_));
                if (ImGui::SmallButton(records ? "Record the teacher"
                            : issue.fix == editor::ReadinessFix::StartFresh ? "From scratch" : "Fix")) Repair(issue.fix);
                ImGui::EndDisabled();
                if (records && evaluationNotBuilt_) ItemTooltip(NotBuiltTooltip);
            }
            if (!issue.command.empty())
            {
                ImGui::SameLine();
                if (ImGui::SmallButton("Copy the command"))
                {
                    ImGui::SetClipboardText(issue.command.c_str());
                    Report("Copied: " + issue.command, false);
                }
            }
            ImGui::PopID();
            any = true;
        }
    }
    if (any)
    {
        ImGui::Spacing();
    }
    if (section_ == Section::Training) DrawActionMapUndo();
}

void ProjectWindow::DrawSection()
{
    ApplyEditingPolicy();
    // Without a settings file or a curriculum the environment has only its task to show.
    if (!HasPage(section_)) section_ = Section::Task;
    std::size_t const entry = EntryOf(section_);
    lastPages_[entry] = section_;
    std::vector<Section> const pages = PagesOfEntry(entry);
    if (pages.size() > 1)
    {
        std::vector<PageTab> tabs;
        for (Section const page : pages) tabs.push_back({InfoOf(page).tab, HelpOf(page), MarkOf(page)});
        SetPageTabs(std::move(tabs),
            static_cast<std::size_t>(std::find(pages.begin(), pages.end(), section_) - pages.begin()));
    }
    DrawPage();
    if (pages.size() <= 1) return;
    std::optional<std::size_t> const clicked = TakePageTab();
    for (std::size_t tab = 0; tab < pages.size(); ++tab)
    {
        navigationCenters_[static_cast<std::size_t>(pages[tab])] = PageTabCenter(tab);
    }
    if (clicked) Open(pages[*clicked]);
}

void ProjectWindow::DrawPage()
{
    DrawActionMapConfirmation();
    DrawSectionIssues();
    switch (section_)
    {
    case Section::Overview:
        DrawOverview();
        break;
    case Section::Environment:
        scenario_.DrawEnvironment();
        break;
    case Section::Network:
        DrawNetwork();
        break;
    case Section::Training:
        DrawTraining();
        break;
    case Section::Curriculum:
        DrawCurriculum();
        break;
    case Section::Evaluation:
        DrawEvaluation();
        break;
    case Section::Task:
        DrawTask();
        break;
    case Section::Run:
        DrawRun();
        break;
    case Section::TimeMachine:
        DrawTimeMachine();
        break;
    case Section::Console:
        DrawConsole();
        break;
    }
}

void ProjectWindow::DrawOverview()
{
    // The figures come from files a run may be writing: they are read again every second.
    auto const now = std::chrono::steady_clock::now();
    if (!overviewReadAt_ || now - *overviewReadAt_ >= OverviewPeriod)
    {
        overviewReadAt_ = now;
        dashboard_->PollSupervisor();
        dashboard_->Refresh();
        scenario_.ReloadCurriculumStatus();
        overview_ = Overview();
    }
    OverviewClick const click = studio::DrawOverview(overview_, overviewState_);
    if (click.run)
    {
        section_ = Section::Run;
    }
    else if (click.network)
    {
        Open(Section::Network);
    }
    else if (click.readme)
    {
        std::filesystem::path const readme = project_.root / ReadmeFile;
        if (!OpenWithDefaultProgram(readme)) Report("No program opens " + readme.u8string() + ".", true);
    }
    else if (click.part)
    {
        // The parts carry the names of their pages (PartsOfProject).
        std::string const& name = overview_.parts[*click.part].name;
        if (name == "Environment") Open(Section::Environment);
        else if (name == "Task") Open(Section::Task);
        else if (name == "Network") Open(Section::Network);
        else if (name == "Curriculum") Open(Section::Curriculum);
        else Open(Section::Evaluation);
    }
}

void ProjectWindow::OpenCurriculum()
{
    Open(Section::Curriculum);
}

void ProjectWindow::DrawNetwork()
{
    ViewHeader("Network", "The blocks that turn what the agent sees into actions.\n"
                          "Drag from pin to pin to connect. Double-click a block for its settings. Del removes.");
    if (network_)
    {
        network_->Draw();
        if (network_->TakeFileRequest()) TakeNetworkFile();
        return;
    }
    // Without a network the first line of the view already says why (DrawSectionIssues).
    if (!task_)
    {
        MutedWrapped("The network needs a valid task.json first.");
    }
}

void ProjectWindow::WatchEpisode(std::size_t index)
{
    bool const recorded = std::exchange(episodeToWatch_, std::nullopt).has_value();
    auto const* saved = evaluation_->SavedResult();
    if (!saved || index >= saved->episodeCount) return;
    auto report = eval::EvaluationReportPath(project_.Checkpoints(), saved->report.suite);
    auto const problem = editor::EvaluationReplayProblem(report, evaluation_->SavedDigest(), saved->report.policySha256);
    if (!problem.empty())
    {
        // Just recorded, and still not a replay of this evaluation: recording once more would not help.
        if (recorded) Report(problem, true);
        else if (RecordEvaluationReplay())
        {
            episodeToWatch_ = index;
            suiteToWatch_ = evaluation_->SelectedSuite();
        }
        return;
    }
    ReplayRequest request;
    request.replays = {{report.replace_extension(".ppkr"), "episode " + std::to_string(index + 1)}};
    request.episode = index;
    OpenReplayViewer(request);
}

bool ProjectWindow::RecordEvaluationReplay()
{
    auto const* saved = evaluation_->SavedResult();
    if (!saved) return false;
    if (Unsaved())
    {
        Report("Save your changes, then evaluate again before recording.", true);
        return false;
    }
    try
    {
        auto const suite = saved->report.suite;
        auto const arguments = editor::EvaluationRecordingArguments(project_, suite, evaluation_->SavedDigest());
        recordingReplay_ = Start(schema::ProjectCommand::Evaluate, suite, arguments);
        if (recordingReplay_) Report("Recording the replay: it opens when it is ready.", false);
    }
    catch (std::exception const& error) { Report(error.what(), true); }
    return recordingReplay_;
}

void ProjectWindow::DrawEvaluation()
{
    if (evaluation_)
    {
        std::string const nothing = NothingToRun(schema::ProjectCommand::Evaluate, evaluation_->SelectedSuite());
        evaluation_->SetOpponent(launchSettings_.EvaluationOpponent());
        if (evaluation_->Draw(dashboard_->Log(), CanLaunch(schema::ProjectCommand::Evaluate) && nothing.empty(), nothing))
        {
            Launch(schema::ProjectCommand::Evaluate, evaluation_->SelectedSuite());
        }
        if (evaluation_ && evaluation_->TakeMetricsRequest())
        {
            section_ = Section::Task;
        }
        if (evaluation_)
        {
            if (auto const episode = evaluation_->TakeWatchRequest()) WatchEpisode(*episode);
            else if (episodeToWatch_ && !running_)
            {
                // Another suite was chosen meanwhile: its episode was not asked for.
                if (evaluation_->SelectedSuite() == suiteToWatch_) WatchEpisode(*episodeToWatch_);
                else episodeToWatch_.reset();
            }
        }
        return;
    }
    if (BeginViewColumn("evaluation"))
    {
        ViewHeader("Evaluation",
            "Plays the trained agent on games it never trained on, and checks what it reaches.");
        // With a task, the first line of the view says which suite does not read (DrawSectionIssues).
        if (!task_) MutedWrapped("The suites need a valid task.json first: their metrics come from it.");
        else if (auto const action = EvaluationView::DrawExportButtons())
            exportPanel_ = std::make_unique<ExportPanel>(project_, programs_, *action);
    }
    EndViewColumn();
}

bool ProjectWindow::NetworkFileReads()
{
    std::string reason = "network.json is no longer there";
    try
    {
        if (std::filesystem::exists(project_.Network()))
        {
            (void)OpenGraphDocument(project_.Network(), project_.NetworkLayout());
            return true;
        }
    }
    catch (std::exception const& error)
    {
        reason = "network.json cannot be read (" + editor::PlainReason(error.what()) + ")";
    }
    network_->ShowMessage(reason + ": the drawing is kept.");
    return false;
}

void ProjectWindow::TakeNetworkFile()
{
    if (!NetworkFileReads()) return;
    auto drawing = std::move(network_);
    ReadAgain();
    // Written again, or removed, since the check above.
    if (!network_ || !std::filesystem::exists(project_.Network())) network_ = std::move(drawing);
    else network_->ShowMessage("network.json opened.");
}

bool ProjectWindow::ReadsNetworkFile() const
{
    return TrainsWithRunner() && project_.networkEditable
        && std::filesystem::path(project_.networkLibrary).stem() == "ppokit_graph_network";
}

bool ProjectWindow::TrainsWithRunner() const
{
    return std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Train)).stem() == "ppokit-run";
}

bool ProjectWindow::TrainingTakesOrders() const
{
    return TrainsWithRunner() || project_.controlProtocol == "udp/1";
}

void ProjectWindow::DrawCurriculum()
{
    if (BeginViewColumn("curriculum"))
    {
        RefreshCurriculum();
        scenario_.DrawCurriculumHeader();
        if (DrawCurriculumSwitch()) scenario_.DrawCurriculum();
    }
    EndViewColumn();
}

void ProjectWindow::SwitchCurriculum(bool enabled)
{
    try
    {
        bool const upToDate = editor::TextsOnDisk({project_.Manifest()}) == projectOnDisk_;
        schema::SetCurriculumEnabled(project_, enabled);
        if (!enabled) scenario_.StopStageCheck();
        if (upToDate) projectOnDisk_ = editor::TextsOnDisk({project_.Manifest()});
        // Switched on, Train finds the progress kept meanwhile: where it continues is said at once.
        Report(enabled ? editor::CurriculumSwitchedOnText(TrainContinuesCurriculum() ? editor::ResumeOfCurriculum(project_)
                                                                                     : editor::CurriculumResume{})
                       : "Curriculum switched off: Train runs standard training. The stages are kept.",
            false);
        // Said of the curriculum as it is now: the line goes with the next change of its file.
        if (enabled) curriculumSaid_ = CurriculumSaid::SwitchedOn;
        trainStartReadAt_.reset();
    }
    catch (std::exception const& error)
    {
        Report(std::string("The curriculum switch was not saved: ") + error.what(), true);
    }
}

bool ProjectWindow::DrawCurriculumSwitch()
{
    bool enabled = project_.curriculumEnabled;
    bool const running = Running();
    ImGui::BeginDisabled(running);
    if (ImGui::Checkbox("Use a curriculum", &enabled)) SwitchCurriculum(enabled);
    ImGui::EndDisabled();
    if (running) ItemTooltip("Stop the running program to change this.");
    else ItemTooltip("On: Train follows the stages below, from easy to hard.\n"
                "Off: Train runs standard training on the environment as configured. The stages and the "
                "progress already made stay saved: switching the curriculum on again continues at the same "
                "stage.\n"
                "Evaluation, BEST, checkpoints, resume and inference work the same either way.");
    ImGui::Spacing();
    return project_.curriculumEnabled;
}

void ProjectWindow::DrawTraining()
{
    if (training_)
    {
        training_->SetReady(UnreadyText().empty());
        TuneContext context = TuneState();
        std::vector<std::string> const console = tuneRunning_
            ? ConsoleSince(trialRunning_ ? TrialCommandWord : TuneCommandWord) : std::vector<std::string>();
        context.console = tuneRunning_ ? &console : nullptr;
        training_->SetDemonstrations({DemonstrationsNow(), recordingTeacher_,
            ConfigurationLocked() ? "A program is running: the teacher can be recorded when it has ended."
                : evaluationNotBuilt_ ? std::string(NotBuiltTooltip) : std::string(),
            HasCopy()});
        std::optional<TuneAction> const asked = training_->Draw(context);
        if (std::optional<std::size_t> const episodes = training_->Demonstrations().TakeRequest()) RecordTeacher(*episodes);
        if (training_->Demonstrations().TakeImprove()) ImproveCopy();
        if (asked == std::optional<TuneAction>(TuneAction::Search))
        {
            LaunchTune();
        }
        else if (asked == std::optional<TuneAction>(TuneAction::Apply))
        {
            ApplyTune();
        }
        else if (asked == std::optional<TuneAction>(TuneAction::TryChange))
        {
            LaunchTrial(training_->Trial()->Trial());
        }
        return;
    }
    // A program that keeps its own training configuration: the page shows it, read only.
    if (BeginViewColumn("training"))
    {
        bool const learner = !project_.learnerSettings.empty();
        bool const own = learner || !project_.settings.empty();
        // Without its own configuration, the project has a training.json that does not read: it is read again by itself.
        std::optional<std::size_t> const action = !own ? ViewHeader("Training", "How the agent learns.")
            : ViewHeader("Training",
                "How the program learns. This project keeps its training configuration itself: it is shown read only.",
                {{"Read again", "Read the configuration files again.", true}});
        if (action)
        {
            scenario_.Reload();
            ReadAgain();
        }
        if (!learner && !project_.settings.empty())
        {
            MutedWrapped("This program owns its training configuration. The scenario source is shown below.");
            if (ImGui::TextLink("Open environment settings")) section_ = Section::Environment;
            if (project_.HasDeclaredCurriculum())
            {
                ImGui::SameLine();
                if (ImGui::TextLink("Open curriculum")) section_ = Section::Curriculum;
            }
        }
        if (learner || !project_.settings.empty())
        {
            scenario_.DrawLearnerSettings();
        }
        // Else training.json does not read: the first line of the view says why (DrawSectionIssues).
    }
    EndViewColumn();
}

std::string const& ProjectWindow::TaskText() const
{
    static std::string const none;
    return taskOnDisk_.empty() ? none : taskOnDisk_.begin()->second;
}

std::vector<editor::ReadinessProblem> ProjectWindow::ProblemsOfAlgorithm() const
{
    if (!task_ || !training_) return {};
    // A network compiled into its program is neither judged nor repaired here.
    editor::GraphDocument const* const network = network_ && project_.networkEditable ? &network_->Document() : nullptr;
    editor::AlgorithmEntry const* const algorithm = training_->Document().Algorithm();
    std::vector<editor::ReadinessProblem> problems =
        editor::ReadinessProblems(algorithm, *task_, TaskText(), network, DemonstrationsNow());
    if (!TrainsWithRunner()) return problems;
    for (editor::ReadinessProblem& problem : editor::LaunchProblems(algorithm,
             {curriculumRuns_, continuedAlgorithm_}))
        problems.push_back(std::move(problem));
    return problems;
}

editor::DemonstrationSummary const* ProjectWindow::DemonstrationsNow() const
{
    if (!task_ || !training_) return nullptr;
    editor::AlgorithmEntry const* const algorithm = training_->Document().Algorithm();
    if (!editor::CopiesATeacher(algorithm)) return nullptr;
    // The setting changes the count kept aside at once; the folder is looked at from time to time.
    auto const every = static_cast<std::size_t>(
        training_->Document().OwnValue(static_cast<std::size_t>(core::ImitationParameter::ValidationEvery)));
    auto const now = std::chrono::steady_clock::now();
    std::string const wanted = std::to_string(every) + "\n" + TaskText() + "\n";
    bool const sameQuestion = demonstrationsReadFrom_.compare(0, wanted.size(), wanted) == 0;
    if (demonstrationsReadAt_ && sameQuestion && (recordingTeacher_ || now - *demonstrationsReadAt_ < DemonstrationsPeriod))
        return &demonstrations_;
    demonstrationsReadAt_ = now;
    std::string from = wanted + editor::DemonstrationStamp(project_.root);
    if (from == demonstrationsReadFrom_) return &demonstrations_;
    demonstrationsReadFrom_ = std::move(from);
    demonstrations_ = editor::ReadDemonstrations(project_.root, *task_, every);
    return &demonstrations_;
}

bool ProjectWindow::RefuseUnreadyAlgorithm()
{
    RefreshTrainStart(); // Judged on the start asked now, not on the one last shown.
    std::vector<editor::ReadinessProblem> const problems = ProblemsOfAlgorithm();
    if (problems.empty() && !EnvironmentOutdated()) return false;
    Show(Section::Training);
    Report("Nothing was started: " + (problems.empty() ? std::string(OutdatedSummary) : problems.front().summary), true);
    return true;
}

void ProjectWindow::Repair(editor::ReadinessFix fix)
{
    if (ConfigurationLocked() || !task_)
    {
        return;
    }
    if (fix == editor::ReadinessFix::RecordTeacher)
    {
        RecordTeacher(training_ ? training_->Demonstrations().Episodes() : std::size_t{DemonstrationPanel::DefaultEpisodes});
        return;
    }
    if (fix == editor::ReadinessFix::CurriculumOff)
    {
        SwitchCurriculum(false);
        RefreshTrainStart();
        return;
    }
    if (fix == editor::ReadinessFix::StartFresh)
    {
        launchSettings_.start = LaunchSettings::Start::Fresh;
        // Asked by a training that failed, it is not for another algorithm: choosing the former one again changes nothing.
        freshForAlgorithm_ = !statusOffersFresh_;
        RefreshTrainStart();
        Report("The next Train starts from scratch. The former agent will be archived.", false);
        return;
    }
    if (fix == editor::ReadinessFix::TanhActions)
    {
        std::vector<std::string> groups;
        for (schema::ActionGroup const& group : task_->actions)
        {
            if (group.head == schema::ActionHead::Gaussian && editor::ActionMapOf(TaskText(), group.name) != "tanh")
                groups.push_back(group.name);
        }
        AskActionMap(std::move(groups), "tanh");
        return;
    }
    if (!network_ || network_->ReadOnly()) return;
    try
    {
        if (fix == editor::ReadinessFix::StateLogStd)
            network_->Change("log-std computed from the state", editor::UseStateLogStd);
        else if (fix == editor::ReadinessFix::CriticAction)
            network_->Change("the critic reads the action", editor::AddCriticAction);
        else if (fix == editor::ReadinessFix::NoCriticAction)
            network_->Change("the critic no longer reads the action", editor::RemoveCriticAction);
        else
            return;
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return;
    }
    Report("Network changed: Save or Train writes it, Ctrl+Z on the Network page undoes it.", false);
}

void ProjectWindow::ReadTaskSnapshot()
{
    auto texts = editor::TextsOnDisk({project_.Task()});
    if (texts.empty()) throw std::runtime_error("The task file could not be read.");
    task_ = schema::ParseTaskSchema(texts.begin()->second, project_.Task().filename().u8string());
    taskOnDisk_ = std::move(texts);
}

void ProjectWindow::CheckTaskWrite() const
{
    if (!projectError_.empty()) throw std::runtime_error("Fix the project file before editing the task.");
    editor::CheckTaskProject(project_, projectOnDisk_);
}

void ProjectWindow::TakeTask()
{
    InvalidateRewardProbe();
    environmentCheck_.Stop();
    ReadTaskSnapshot();
    if (network_) network_->SetTask(*task_);
    if (training_) training_->SetTask(*task_);
    overviewReadAt_.reset();
}

bool ProjectWindow::TakeTaskChangedOutside()
{
    schema::TaskSchema changed;
    try
    {
        changed = schema::LoadTaskSchema(project_.Task());
    }
    catch (std::exception const&)
    {
        return false; // Being edited: read again once it is written.
    }
    if (evaluation_ && evaluation_->Dirty()) return false;
    // Only the way the actions are written may differ: with other observations or actions the network is another one.
    if (changed.observation.size != task_->observation.size || changed.actionSize != task_->actionSize
        || changed.maximumAgents != task_->maximumAgents)
    {
        return false;
    }
    TakeTask();
    // The tests are judged on the metrics of the task: their page, with nothing to save, is read again.
    if (evaluation_) suiteShown_ = evaluation_->SelectedSuite();
    evaluation_.reset();
    return true;
}

std::filesystem::path ProjectWindow::CompiledEnvironment() const
{
    if (project_.environmentLibrary.empty()) return {};
    std::filesystem::path library = schema::FindLibrary(project_, project_.environmentLibrary, programs_);
    // A Python file reads task.json when it starts: there is nothing to build.
    return library.extension() == ".py" ? std::filesystem::path() : library;
}

void ProjectWindow::NoteCompiledContract()
{
    std::filesystem::path const library = CompiledEnvironment();
    if (library.empty() || !task_) return;
    std::error_code error;
    std::filesystem::file_time_type const builtAt = std::filesystem::last_write_time(library, error);
    // Changed twice without a build between: the library still has the first contract.
    if (error || compiledAt_ == builtAt) return;
    compiledAt_ = builtAt;
    compiledContract_ = schema::SemanticHash(*task_);
}

bool ProjectWindow::EnvironmentOutdated() const
{
    if (!compiledAt_ || !task_ || schema::SemanticHash(*task_) == compiledContract_) return false;
    std::filesystem::path const library = CompiledEnvironment();
    std::error_code error;
    return !library.empty() && std::filesystem::last_write_time(library, error) == *compiledAt_ && !error;
}

std::string ProjectWindow::RebuildCommand() const
{
    std::filesystem::path folder = CompiledEnvironment().parent_path();
    while (!folder.empty() && folder != folder.parent_path())
    {
        std::error_code error;
        if (std::filesystem::exists(folder / "CMakeCache.txt", error))
        {
            std::filesystem::path const relative = folder.lexically_relative(project_.root);
            bool const inside = !relative.empty() && *relative.begin() != "..";
            return "cmake --build \"" + (inside ? relative : folder).generic_u8string() + "\" --config Release";
        }
        folder = folder.parent_path();
    }
    return "cmake --build build --config Release";
}

bool ProjectWindow::ChangeActionMap(std::vector<std::string> const& groups, std::string const& map)
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before changing the task contract.", true);
        return false;
    }
    try
    {
        CheckTaskWrite();
        NoteCompiledContract();
        std::string before = editor::SaveActionMap(project_, groups, map,
            actionMapSource_.empty() ? &TaskText() : &actionMapSource_);
        TakeTask();
        if (before == TaskText()) return true;
        actionMapBefore_ = std::move(before);
        actionMapAfter_ = TaskText();
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    Report("task.json saved: actions mapped with " + map + "."
        + (EnvironmentOutdated() ? " The Training page says how to build the environment again." : ""), false);
    return true;
}

bool ProjectWindow::CanUndoActionMap() const
{
    return !actionMapAfter_.empty() && TaskText() == actionMapAfter_;
}

bool ProjectWindow::UndoActionMap()
{
    if (ConfigurationLocked() || !CanUndoActionMap()) return false;
    try
    {
        CheckTaskWrite();
        NoteCompiledContract();
        if (!editor::UndoTaskChange(project_, actionMapBefore_, actionMapAfter_))
        {
            Report("task.json changed since: nothing was undone.", true);
            return false;
        }
        TakeTask();
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    actionMapAfter_.clear();
    Report("task.json is back as it was.", false);
    return true;
}

void ProjectWindow::DrawActionMapUndo()
{
    if (!CanUndoActionMap()) return;
    ImGui::BeginDisabled(ConfigurationLocked());
    if (ImGui::TextLink("Undo the change of task.json###undo-action-map")) (void)UndoActionMap();
    ImGui::EndDisabled();
}

void ProjectWindow::AskActionMap(std::vector<std::string> groups, std::string map)
{
    actionMapSource_ = TaskText();
    actionMapGroups_ = std::move(groups);
    actionMap_ = std::move(map);
    actionMapAsked_ = !actionMapGroups_.empty();
}

void ProjectWindow::DrawActionMapConfirmation()
{
    if (std::exchange(actionMapAsked_, false)) ImGui::OpenPopup(ActionMapPopup);
    ImVec2 const area = ImGui::GetMainViewport()->WorkSize;
    ImGui::SetNextWindowSize({std::min(32.F * ImGui::GetFontSize(), area.x * 0.94F), 0.F});
    if (!ImGui::BeginPopupModal(ActionMapPopup, nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        return;
    }
    std::string names;
    for (std::string const& group : actionMapGroups_) names += (names.empty() ? "'" : ", '") + group + "'";
    ImGui::TextWrapped("Apply %s to %s?", actionMap_.c_str(), names.c_str());
    ImGui::SeparatorText("What this changes");
    ImGui::TextWrapped("The task file will be updated. You can undo this change.");
    if (!CompiledEnvironment().empty()) ImGui::TextWrapped("Rebuild the environment before running the project.");
    DrawTaskModelImpact(project_);
    ImGui::Separator();
    bool const change = ImGui::Button("Change");
    ImGui::SetItemDefaultFocus();
    if (change || AnswerPressed())
    {
        ChangeActionMap(actionMapGroups_, actionMap_);
        actionMapSource_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || CancelPressed())
    {
        actionMapSource_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void ProjectWindow::DrawTask()
{
    if (BeginViewColumn("task"))
    {
        TaskAction const action = DrawTaskHeader(TrainsWithRunner(), environmentCheck_.Running(), environmentCheck_.Report(),
            notBuilt_ ? NotBuiltTooltip : nullptr);
        if (action == TaskAction::Check)
        {
            environmentCheck_.Start(schema::FindProgram(project_, schema::ProjectCommand::Train, programs_),
                project_.manifestName.empty() ? project_.root : project_.Manifest());
        }
        else if (action == TaskAction::Stop) environmentCheck_.Stop();
        else if (action == TaskAction::OpenFile && !OpenWithDefaultProgram(project_.Task()))
        {
            Report("No program opens " + project_.Task().u8string() + ".", true);
        }
        // Without a task the first line of the view says why (DrawSectionIssues).
        bool const compact = ImGui::GetContentRegionAvail().x < 19.F * ImGui::GetFontSize();
        if (compact) ImGui::PushStyleVarX(ImGuiStyleVar_FramePadding, 2.F);
        // ImGui remembers the selected tab. Never inherit it from another open project.
        std::string const tabs = "task-tabs##" + project_.Task().generic_u8string();
        if (task_ && ImGui::BeginTabBar(tabs.c_str(), ImGuiTabBarFlags_FittingPolicyScroll))
        {
            if (ImGui::BeginTabItem("Observations"))
            {
                DrawTaskObservation();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Actions"))
            {
                DrawActionKinds();
                ImGui::EndTabItem();
            }
            if (ImGui::BeginTabItem("Rewards"))
            {
                DrawTaskRewards();
                ImGui::EndTabItem();
            }
            ImGui::EndTabBar();
        }
        if (compact) ImGui::PopStyleVar();
        if (task_)
        {
            DrawTaskMetrics();
            ImGui::Spacing();
            if (ImGui::TextLink(taskDetailsShown_ ? "Hide details###task-details" : "Show details###task-details"))
            {
                taskDetailsShown_ = !taskDetailsShown_;
            }
            ItemTooltip("The file, the modules and the scenario parameters of the task.");
            if (taskDetailsShown_)
            {
                DrawTaskDetails();
            }
            if (!task_->scenario.empty() && TrainsWithRunner() && !project_.HasDeclaredCurriculum())
            {
                constexpr char addCurriculum[] = "+ Add curriculum";
                if (taskDetailsShown_) ImGui::Spacing();
                else ContinueLine(ImGui::CalcTextSize(addCurriculum).x + 2.F * ImGui::GetFontSize(), ImGui::GetFontSize());
                ImGui::BeginDisabled(ConfigurationLocked());
                if (ImGui::TextLink(addCurriculum))
                {
                    try
                    {
                        editor::CreateCurriculum(project_, *task_, projectOnDisk_);
                        projectOnDisk_ = editor::TextsOnDisk({project_.Manifest()});
                        OpenCurriculum();
                        Report("Curriculum created and enabled.", false);
                    }
                    catch (std::exception const& error)
                    {
                        Report(std::string("Cannot create curriculum: ") + error.what(), true);
                    }
                }
                ImGui::EndDisabled();
                HelpMark("Create and enable a plan with one stage. Check its settings before training.");
            }
        }
    }
    EndViewColumn();
    if (taskScrollTo_)
    {
        ImGui::SetScrollFromPosY(*taskScrollTo_ - ImGui::GetWindowPos().y, 0.5F);
        taskScrollTo_.reset();
    }
    // A successful submission can invalidate every reference held by a row. Do it last.
    DrawTaskDialog();
}

namespace {

constexpr char TaskLocked[] = "Stop the running program to edit this task.";

void TaskRowName(std::string const& name)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextWrapped("%s", name.c_str());
}

} // namespace

char const* ProjectWindow::TaskEditBlocked() const noexcept
{
    if (ConfigurationLocked()) return TaskLocked;
    if (!projectError_.empty()) return "Fix the project file before editing the task.";
    if (Unsaved()) return "Save or revert the other changes in this project before editing the task.";
    return nullptr;
}

void ProjectWindow::DrawTaskAdd(editor::TaskSection section, char const* label)
{
    char const* blocked = TaskEditBlocked();
    ImGui::BeginDisabled(blocked != nullptr);
    if (AccentButton(label)) taskDialog_.emplace(editor::EditTaskEntry(*task_, section), TaskText());
    ImGui::EndDisabled();
    if (blocked) MutedWrapped(blocked);
}

void ProjectWindow::DrawTaskControls(editor::TaskSection section, std::string const& name, bool last)
{
    if (taskSavedRow_ == name)
    {
        taskScrollTo_ = ImGui::GetCursorScreenPos().y;
        taskSavedRow_.clear();
    }
    char const* blocked = TaskEditBlocked();
    ImGui::PushID(name.c_str());
    ImGui::BeginDisabled(blocked != nullptr);
    if (ImGui::Button("Edit")) taskDialog_.emplace(editor::EditTaskEntry(*task_, section, name), TaskText());
    if (blocked) ItemTooltip(blocked, ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::SameLine();
    ImGui::BeginDisabled(last);
    if (ImGui::Button("Delete"))
    {
        auto edit = editor::EditTaskEntry(*task_, section, name);
        edit.remove = true;
        taskDialog_.emplace(std::move(edit), TaskText());
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    if (last || blocked)
        ItemTooltip(blocked ? blocked : "Keep at least one entry. Add another first.", ImGuiHoveredFlags_AllowWhenDisabled);
    ImGui::PopID();
}

void ProjectWindow::DrawTaskDialog()
{
    if (!taskDialog_ || !task_) return;
    auto const result = taskDialog_->Draw(project_, *task_, projectOnDisk_, TaskEditBlocked());
    if (result == TaskDialog::Result::Editing) return;
    if (result == TaskDialog::Result::Saved)
    {
        auto const& entry = taskDialog_->Entry();
        if (!entry.remove) taskSavedRow_ = entry.name;
        if (editor::ChangesTaskContract(entry)) NoteCompiledContract();
        Reload();
        trainStartReadAt_.reset();
        overviewReadAt_.reset();
        Report(std::string(entry.remove ? "Deleted '" : "Saved '") + entry.name + "'.", false);
    }
    taskDialog_.reset();
    readAgainAt_.reset();
}

void ProjectWindow::DrawTaskObservation()
{
    auto const& groups = task_->observation.groups;
    std::string const count = CountText(task_->observation.size, "value") + " in " + CountText(groups.size(), "group");
    DrawTaskAdd(editor::TaskSection::Observation, "+ Add observation");
    SectionHeader("The agent sees", count.c_str());
    bool const narrow = ImGui::GetContentRegionAvail().x < 30.F * ImGui::GetFontSize();
    if (!ImGui::BeginTable("observation", narrow ? 1 : 2, ImGuiTableFlags_BordersInnerH)) return;
    ImGui::TableSetupColumn("Observation", ImGuiTableColumnFlags_WidthStretch);
    if (!narrow) ImGui::TableSetupColumn("Controls", ImGuiTableColumnFlags_WidthFixed);
    for (auto const& group : groups)
    {
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        TaskRowName(group.name);
        std::string const size = group.isSet ? "up to " + std::to_string(group.capacity) + " x " + std::to_string(group.features)
                                             : CountText(group.features, "value");
        ContinueLine(ImGui::CalcTextSize(size.c_str()).x);
        ImGui::TextColored(FaintText, "%s", size.c_str());
        if (group.isSet) ItemTooltip("Maximum number of items and values per item.");
        std::string names;
        for (auto const& field : group.featureNames) names += (names.empty() ? "" : ", ") + field;
        if (!names.empty()) MutedWrapped(names.c_str());
        if (!narrow) ImGui::TableNextColumn();
        DrawTaskControls(editor::TaskSection::Observation, group.name, groups.size() == 1);
    }
    ImGui::EndTable();
}

void ProjectWindow::DrawTaskMetrics()
{
    if (task_->metrics.empty())
    {
        return;
    }
    SectionHeader("It is judged on");
    bool const narrow = ImGui::GetContentRegionAvail().x < 38.F * ImGui::GetFontSize();
    if (ImGui::BeginTable("metrics", narrow ? 1 : 3, ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch);
        if (!narrow)
        {
            ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthStretch);
            ImGui::TableSetupColumn("Unit", ImGuiTableColumnFlags_WidthFixed);
        }
        for (auto const& metric : task_->metrics)
        {
            bool const flag = metric.kind == schema::MetricKind::Flag;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextWrapped("%s", metric.label.empty() ? metric.name.c_str() : metric.label.c_str());
            if (!narrow) ImGui::TableNextColumn();
            // The name the conditions of an evaluation use.
            ImGui::PushTextWrapPos(0.F);
            MonoText((metric.name + (flag ? ".rate" : ".mean")).c_str(), FaintText);
            ImGui::PopTextWrapPos();
            ItemTooltip(flag ? "Yes or no in each episode: the evaluation uses the share of episodes."
                             : "A number in each episode: the evaluation uses the mean.");
            char const* unit = flag ? "yes/no" : metric.unit.c_str();
            if (narrow) ContinueLine(ImGui::CalcTextSize(unit).x);
            else ImGui::TableNextColumn();
            ImGui::TextColored(FaintText, "%s", unit);
        }
        ImGui::EndTable();
    }
    if (ImGui::TextLink("Evaluation"))
    {
        section_ = Section::Evaluation;
    }
    HelpMark("Set the values to reach for these metrics in Evaluation.");
}

std::string ProjectWindow::PendingWeightsText() const
{
    if (!task_) return {};
    std::string taken;
    std::string kept;
    for (editor::RewardWeightChange const& change :
        editor::RewardWeightChanges(project_, *task_, trainStartMode_ == editor::TrainStart::Fresh))
    {
        char weights[64];
        if (change.taken && change.trained) std::snprintf(weights, sizeof weights, " %g (now %g)", change.wanted, *change.trained);
        else std::snprintf(weights, sizeof weights, " %g", change.taken ? change.wanted : *change.trained);
        std::string& text = change.taken ? taken : kept;
        text += (text.empty() ? "" : ", ") + change.label + weights;
    }
    if (!taken.empty()) taken = "At the next Train: " + taken + ".";
    if (!kept.empty()) kept = "The training keeps " + kept + ".";
    return taken + (taken.empty() || kept.empty() ? "" : "\n") + kept;
}

void ProjectWindow::KeepLongestEpisode()
{
    std::size_t const steps = static_cast<std::size_t>(longestEpisode_);
    try
    {
        // The measured one is not kept: it follows the game when its time limit changes.
        editor::SaveLongestEpisode(project_,
            rewardProbe_ && steps == rewardProbe_->longestEpisode ? std::nullopt : std::optional<std::size_t>(steps));
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
    }
}

double ProjectWindow::TrainingGamma() const
{
    if (training_)
    {
        editor::TrainSettingsDocument const& settings = training_->Document();
        if (editor::AlgorithmEntry const* const algorithm = settings.Algorithm())
        {
            for (std::size_t index = 0; index < algorithm->count; ++index)
            {
                if (std::string_view(algorithm->specs[index].name) == "gamma") return settings.OwnValue(index);
            }
        }
        return settings.Values()[core::PpoParameter::Gamma];
    }
    try
    {
        return schema::LoadTrainingPlan(project_.Training()).Settings().gamma;
    }
    catch (std::exception const&)
    {
        return core::PpoParameterValues{}[core::PpoParameter::Gamma];
    }
}

void ProjectWindow::InvalidateRewardProbe()
{
    if (rewardProbeRuns_) rewardProbeProcess_.Kill();
    rewardProbeRuns_ = false;
    rewardProbeLines_.clear();
    rewardProbe_.reset();
    rewardProbeOf_.clear();
    rewardProbeCheckedAt_.reset();
}

void ProjectWindow::PollRewardProbe()
{
    if (!rewardProbeRuns_) return;
    bool const running = rewardProbeProcess_.Running();
    for (std::string& line : rewardProbeProcess_.TakeLines()) rewardProbeLines_.push_back(std::move(line));
    if (running)
    {
        // A game that prints at every step: only the last line is ours.
        if (rewardProbeLines_.size() > editor::Process::MaximumLines)
            rewardProbeLines_.erase(rewardProbeLines_.begin(), rewardProbeLines_.end() - RewardProbeLinesKept);
        if (std::chrono::steady_clock::now() - rewardProbeStarted_ > RewardProbeTimeout) rewardProbeProcess_.Kill();
        return;
    }
    rewardProbeRuns_ = false;
    // A game that cannot be played leaves the weights alone on the page: Train says why.
    rewardProbe_ = editor::FindRewardProbe(rewardProbeLines_);
    rewardProbeLines_.clear();
    if (rewardProbe_)
    {
        longestEpisode_ = static_cast<double>(editor::SavedLongestEpisode(project_).value_or(rewardProbe_->longestEpisode));
    }
}

void ProjectWindow::ProbeRewards()
{
    auto const now = std::chrono::steady_clock::now();
    if (rewardProbeRuns_ || rewardProbeProcess_.Running() || (rewardProbeCheckedAt_ && now - *rewardProbeCheckedAt_ < ReadAgainPeriod)) return;
    rewardProbeCheckedAt_ = now;
    if (!TrainsWithRunner() || Running()) return;
    if (notBuilt_)
    {
        rewardProbe_.reset();
        rewardProbeOf_.clear();
        return;
    }
    std::filesystem::path const program = schema::FindProgram(project_, schema::ProjectCommand::Train, programs_);
    if (program.empty()) return;
    // What random play depends on: these files, and task.json without the weights, which the page multiplies itself.
    std::string game;
    for (auto const& [file, text] : editor::TextsOnDisk({project_.Task()})) game += WithoutRewardWeights(text).dump();
    for (std::filesystem::path const& file : {schema::FindLibrary(project_, project_.environmentLibrary, programs_),
             project_.root / project_.externalCurriculum, project_.root / project_.settings, project_.Manifest()})
    {
        std::error_code unknown;
        auto const written = std::filesystem::last_write_time(file, unknown);
        if (unknown || !std::filesystem::is_regular_file(file, unknown)) continue;
        game += "\n" + file.u8string() + " " + std::to_string(written.time_since_epoch().count());
    }
    if (game == rewardProbeOf_) return;
    rewardProbeOf_ = std::move(game);
    try
    {
        std::filesystem::path const project = project_.manifestName.empty() ? project_.root : project_.Manifest();
        rewardProbeProcess_.Start(program, {"rewards", "--project", project.u8string(), "--probe"}, project_.root);
        rewardProbeStarted_ = now;
        rewardProbeRuns_ = true;
    }
    catch (std::exception const&)
    {
        // As above: an estimate that cannot be made is not shown.
        rewardProbe_.reset();
    }
}

namespace {

/** @brief When a reward was given, for its tooltip. */
char const* TimingText(editor::RewardTiming timing) noexcept
{
    switch (timing)
    {
    case editor::RewardTiming::EveryStep: return "at every step";
    case editor::RewardTiming::Sometimes: return "now and then, as often as in random play";
    case editor::RewardTiming::Once: return "once, here at the last step";
    case editor::RewardTiming::AtTheEnd: return "when the episode ends, here at its last step";
    case editor::RewardTiming::NeverSeen: break;
    }
    return "never";
}

/** @brief A bar from the middle, to the right for points won and to the left for points lost, then the number. */
void DrawEstimate(double value, double largest, ImVec4 const& color)
{
    float const em = ImGui::GetFontSize();
    float const height = ImGui::GetFrameHeight();
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    float const width = em * RewardBarWidthInEms;
    float const middle = origin.x + width / 2.F;
    float const top = origin.y + height * 0.32F;
    float const bottom = origin.y + height * 0.68F;
    ImDrawList* const draw = ImGui::GetWindowDrawList();
    float const share = largest > 0.0 ? static_cast<float>(value / largest) : 0.F;
    // Never thinner than a line: a reward that nearly vanished is still one.
    float const length = std::copysign(std::max(std::abs(share) * (width / 2.F), 1.5F), share);
    if (value != 0.0)
    {
        draw->AddRectFilled({std::min(middle, middle + length), top}, {std::max(middle, middle + length), bottom},
            ImGui::GetColorU32(color), 2.F);
    }
    draw->AddLine({middle, origin.y + height * 0.18F}, {middle, origin.y + height * 0.82F}, ImGui::GetColorU32(FrameOutline));
    char text[32];
    std::snprintf(text, sizeof text, "%+.*f", std::abs(value) < 0.095 ? 3 : 2, value);
    if (std::abs(value) < 0.0005) std::snprintf(text, sizeof text, value == 0.0 ? "0" : "~0");
    PushMonoFont();
    float const textWidth = ImGui::CalcTextSize(text).x;
    float const right = origin.x + width + em * RewardEstimateWidthInEms;
    draw->AddText({right - textWidth, origin.y + ImGui::GetStyle().FramePadding.y}, ImGui::GetColorU32(color), text);
    PopMonoFont();
    ImGui::Dummy({width + em * RewardEstimateWidthInEms, height});
}

} // namespace

void ProjectWindow::DrawTaskRewards()
{
    DrawTaskAdd(editor::TaskSection::Reward, "+ Add reward");
    ProbeRewards();
    double const gamma = TrainingGamma();
    std::size_t const longest = static_cast<std::size_t>(std::max(1.0, longestEpisode_));
    // Without a measure of every reward of this task, the page is the one it was.
    bool const estimated = rewardProbe_
        && std::equal(rewardProbe_->channels.begin(), rewardProbe_->channels.end(), task_->rewards.begin(), task_->rewards.end(),
            [](editor::RewardSample const& sample, schema::RewardChannel const& channel) { return sample.name == channel.name; });
    std::size_t const channels = task_->rewards.size();
    std::string const count = std::to_string(channels) + (channels == 1 ? " channel" : " channels");
    SectionHeader("It is rewarded for", count.c_str());
    // A program of its own reads its weights where it wants.
    bool const editable = TrainsWithRunner();
    std::string changed;
    bool activated = false;
    bool deactivated = false;
    std::vector<editor::RewardEstimate> estimates;
    double largest = 0.0;
    for (std::size_t index = 0; estimated && index < task_->rewards.size(); ++index)
    {
        schema::RewardChannel const& channel = task_->rewards[index];
        double const weight = rewardBeingEdited_ == channel.name ? rewardWeight_ : channel.weight;
        estimates.push_back(editor::EstimateReward(rewardProbe_->channels[index], weight, gamma, longest));
        if (!channel.potential) largest = std::max(largest, std::abs(estimates.back().fromStart));
    }
    bool const narrow = ImGui::GetContentRegionAvail().x < (estimated ? 48.F : 34.F) * ImGui::GetFontSize();
    if (ImGui::BeginTable("rewards", narrow ? 1 : estimated ? 4 : 3, ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Reward", ImGuiTableColumnFlags_WidthStretch);
        if (!narrow)
        {
            ImGui::TableSetupColumn("Weight", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("Controls", ImGuiTableColumnFlags_WidthFixed);
            if (estimated) ImGui::TableSetupColumn(RewardEstimateTitle, ImGuiTableColumnFlags_WidthFixed);
            ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
            ImGui::TableHeadersRow();
            ImGui::PopStyleColor();
            if (estimated) ItemTooltip("Estimate over the longest episode, seen from the first step.");
        }
        for (schema::RewardChannel const& channel : task_->rewards)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            TaskRowName(channel.label);
            if (channel.label != channel.name) MutedWrapped(("ID: " + channel.name).c_str());
            if (!narrow) ImGui::TableNextColumn();
            else
            {
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("Weight");
                ImGui::SameLine();
            }
            if (editable)
            {
                ImGui::PushID(channel.name.c_str());
                double weight = rewardBeingEdited_ == channel.name ? rewardWeight_ : channel.weight;
                ImGui::BeginDisabled(ConfigurationLocked());
                ImGui::SetNextItemWidth(ImGui::GetFontSize() * RewardWeightWidthInEms);
                if (NumberField("##weight", weight, "%g"))
                {
                    rewardBeingEdited_ = channel.name;
                    rewardWeight_ = weight;
                }
                if (ImGui::IsItemActivated()) activated = true;
                if (ImGui::IsItemDeactivated()) deactivated = true;
                // Enter on the value already there asks for it too, when the training keeps another one.
                bool const entered = ImGui::IsItemDeactivated()
                    && (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter));
                if (ImGui::IsItemDeactivatedAfterEdit() || entered)
                {
                    changed = channel.name;
                    rewardWeight_ = weight;
                }
                ImGui::EndDisabled();
                ImGui::PopID();
            }
            else
            {
                char weight[32];
                std::snprintf(weight, sizeof weight, "%g", channel.weight);
                MonoText(weight, ImGui::GetStyleColorVec4(ImGuiCol_Text));
            }
            ItemTooltip(ConfigurationLocked() ? TaskLocked : "The weight multiplies the points for this reward.");
            if (!narrow) ImGui::TableNextColumn();
            DrawTaskControls(editor::TaskSection::Reward, channel.name, channels == 1);
            if (!estimated) continue;
            if (narrow) MutedWrapped(RewardEstimateTitle);
            else ImGui::TableNextColumn();
            std::size_t const index = static_cast<std::size_t>(&channel - task_->rewards.data());
            editor::RewardEstimate const& estimate = estimates[index];
            editor::RewardSample const& sample = rewardProbe_->channels[index];
            if (sample.notFinite != 0)
            {
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(HealthColor(editor::Health::Watch), "not a number");
                ItemTooltip("The game gave a value that is not a finite number (a division by zero?): fix it before training.");
                continue;
            }
            if (channel.potential || estimate.timing == editor::RewardTiming::NeverSeen)
            {
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(FaintText, "%s", channel.potential ? "guides only" : "not seen");
                ItemTooltip(channel.potential
                        ? "A potential: it guides the agent and adds almost nothing over an episode."
                        : "Random play never got this reward: its points are not known yet.");
                continue;
            }
            bool const once = estimate.timing == editor::RewardTiming::AtTheEnd || estimate.timing == editor::RewardTiming::Once;
            bool const faded = once && estimate.sum != 0.0
                && estimate.fromStart / estimate.sum < FadedShare;
            DrawEstimate(estimate.fromStart, largest,
                faded ? HealthColor(editor::Health::Watch) : estimate.fromStart < 0.0 ? FaintText : PrimaryAccent);
            char range[96] = "";
            // A mean hides what it is made of: gains and losses, or a small cost and a crash.
            if (estimate.most - estimate.least > 0.01 * std::max(std::abs(estimate.least), std::abs(estimate.most)))
                std::snprintf(range, sizeof range, " on average, from %+.3g to %+.3g", estimate.least, estimate.most);
            char help[640];
            std::snprintf(help, sizeof help,
                "%s%+.3g%s %s.\nOver %zu steps: %+.3g in all, %+.3g seen from the first step (gamma %g).\n"
                "Given in %.3g %% of %zu episodes played at random.",
                faded ? "Hardly visible from the start of the episode.\n" : "", estimate.each, range, TimingText(estimate.timing),
                longest, estimate.sum, estimate.fromStart, gamma, 100.0 * static_cast<double>(sample.episodes) / static_cast<double>(std::max<std::size_t>(1, rewardProbe_->episodes)),
                rewardProbe_->episodes);
            ItemTooltip(help);
        }
        ImGui::EndTable();
    }
    if (estimated)
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(MutedText, "Longest episode");
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * RewardWeightWidthInEms);
        double steps = longestEpisode_;
        if (NumberField("##longest-episode", steps, "%.0f")) longestEpisode_ = std::clamp(std::round(steps), 1.0, 1e7);
        bool const typed = ImGui::IsItemDeactivatedAfterEdit();
        std::size_t const played = rewardProbe_->longestEpisode;
        bool const measured = longest == played;
        ItemTooltip(!measured ? "The length you typed. It changes the estimates, not the game."
                : rewardProbe_->reachedTimeLimit
                ? "The time limit of the game, seen in random play. Another value changes the estimates, not the game."
                : "The longest episode of random play, which never reached the time limit of the game: type that limit. "
                  "It changes the estimates, not the game.");
        ContinueLine(10.F * ImGui::GetFontSize());
        ImGui::TextColored(MutedText, "steps, gamma %g", gamma);
        if (!measured && !typed)
        {
            ContinueLine(ImGui::CalcTextSize("Reset").x);
            if (ImGui::TextLink("Reset###reset-longest-episode"))
            {
                longestEpisode_ = static_cast<double>(played);
                KeepLongestEpisode();
            }
            ItemTooltip(("Back to " + std::to_string(played) + ", the longest episode of random play.").c_str());
        }
        if (typed) KeepLongestEpisode();
    }
    // A click can deactivate one weight and activate the next in either row order.
    // Commit against the outgoing snapshot before recording the new field's starting point.
    if (!changed.empty()) ChangeRewardWeight(changed, rewardWeight_);
    if (deactivated)
    {
        rewardBeingEdited_.clear();
        weightBefore_.clear();
    }
    if (activated) weightBefore_ = TaskText();
    if (!changed.empty()) return;
    if (editable && !Running())
    {
        if (!waitingWeights_.empty()) MutedWrapped(waitingWeights_.c_str());
        return;
    }
    if (ImGui::TextLink("Progress"))
    {
        section_ = Section::Run;
        dashboard_->SelectTab(TrainingDashboardView::Tab::Rewards);
    }
    HelpMark("Change reward weights during training under Progress.");
}

void ProjectWindow::DrawTaskDetails()
{
    SectionHeader("Contract", task_->name.c_str());
    MutedWrapped(project_.Task().u8string().c_str());
    CopyLink("Copy the path", project_.Task().u8string());
    ImGui::TextWrapped("Validated schema  %s  |  %zu observations  |  %zu actions", task_->name.c_str(),
        task_->observation.size, task_->actionSize);
    ImGui::TextWrapped("Environment module  %s   Network module  %s", project_.environmentLibrary.c_str(),
        project_.networkLibrary.c_str());
    if (!task_->contract.empty())
    {
        ImGui::TextWrapped("Contract  %s", task_->contract.c_str());
    }
    // What a stage may set speaks of a curriculum: only for a project that declares one, which has the page the link opens.
    if (!task_->scenario.empty() && HasPage(Section::Curriculum))
    {
        SectionHeader("Scenario parameters");
        for (schema::ScenarioParameter const& parameter : task_->scenario)
        {
            MonoText(parameter.name.c_str(), MutedText);
        }
        if (ImGui::TextLink("Open the curriculum"))
        {
            OpenCurriculum();
        }
        HelpMark("Each stage can set these scenario parameters.");
    }
}

void ProjectWindow::DrawActionKinds()
{
    bool const locked = ConfigurationLocked();
    char const* blocked = TaskEditBlocked();
    DrawTaskAdd(editor::TaskSection::Action, "+ Add action");
    SectionHeader("The agent controls", CountText(task_->actionSize, "output").c_str());
    float const em = ImGui::GetFontSize();
    bool const narrow = ImGui::GetContentRegionAvail().x < 38.F * em;
    if (ImGui::BeginTable("actions", narrow ? 1 : 3, ImGuiTableFlags_BordersInnerH))
    {
        ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthStretch);
        if (!narrow)
        {
            ImGui::TableSetupColumn("Type", ImGuiTableColumnFlags_WidthFixed);
            ImGui::TableSetupColumn("Controls", ImGuiTableColumnFlags_WidthFixed);
        }
        for (auto const& group : task_->actions)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            TaskRowName(group.name);
            MutedWrapped(ActionComponentsText(group).c_str());
            if (!narrow) ImGui::TableNextColumn();
            ImGui::PushID(group.name.c_str());
            ImGui::BeginDisabled(blocked != nullptr);
            ImGui::SetNextItemWidth(em * ActionKindSelectorWidthInEms);
            auto head = group.head;
            if (TaskActionSelector(head))
            {
                auto edit = editor::EditTaskEntry(*task_, editor::TaskSection::Action, group.name);
                edit.kind.head = head;
                taskDialog_.emplace(std::move(edit), TaskText());
            }
            ImGui::EndDisabled();
            if (blocked) ItemTooltip(blocked, ImGuiHoveredFlags_AllowWhenDisabled);
            if (group.head == schema::ActionHead::Gaussian)
            {
                ImGui::BeginDisabled(locked);
                std::string const current = editor::ActionMapOf(TaskText(), group.name);
                if (narrow) ContinueLine(em * ActionMapSelectorWidthInEms);
                else ImGui::SameLine();
                ImGui::SetNextItemWidth(em * ActionMapSelectorWidthInEms);
                if (ImGui::BeginCombo("##map", current.c_str()))
                {
                    for (char const* map : ActionMaps)
                        if (ImGui::Selectable(map, current == map) && current != map) AskActionMap({group.name}, map);
                    ImGui::EndCombo();
                }
                ItemTooltip(locked ? TaskLocked : "Clip cuts off at the limits, tanh eases into them, none sends the value unchanged.");
                ImGui::EndDisabled();
            }
            ImGui::PopID();
            if (!narrow) ImGui::TableNextColumn();
            DrawTaskControls(editor::TaskSection::Action, group.name, task_->actions.size() == 1);
        }
        ImGui::EndTable();
    }
    DrawActionMapUndo();
}

bool ProjectWindow::ChangeActionKind(std::string const& group, editor::ActionKind const& kind)
{
    if (ConfigurationLocked())
    {
        Report("Stop the running process before changing the task contract.", true);
        return false;
    }
    if (Unsaved())
    {
        Report("Save the project's changes before changing the kind of an action: the project is reloaded.", true);
        return false;
    }
    try
    {
        CheckTaskWrite();
        NoteCompiledContract();
        editor::SaveActionKind(project_, group, kind, &TaskText());
    }
    catch (std::exception const& error)
    {
        Report(std::string("task.json was not changed: ") + error.what(), true);
        return false;
    }
    Reload();
    Report("task.json saved: '" + group + "' is now " + editor::ActionKindLabel(kind.head)
            + ". Rebuild the environment library and give the actor its " + schema::ActionHeadName(kind.head)
            + "_head node before training.",
        false);
    return true;
}

std::string ProjectWindow::StageLine() const
{
    // A curriculum that is switched off is not part of where the run stands.
    if (!project_.RunsCommonCurriculum())
    {
        return {};
    }
    // The status is the one of the curriculum as it was: what is true now is what Train does.
    if (std::string const restart = scenario_.CurriculumRestartLine(); !restart.empty())
    {
        return "Curriculum changed: " + restart;
    }
    runtime::RunLog const* const log = dashboard_->Log();
    bool const journal = log != nullptr && !log->updates.empty();
    return editor::CurriculumStageLine(editor::ReadCurriculumProgress(scenario_.CurriculumStatus()),
        journal ? log->updates.back().stage : std::string(), journal ? log->updates.back().update : 0,
        scenario_.CurriculumStageNames());
}

void ProjectWindow::RefreshCurriculum()
{
    if (!project_.HasDeclaredCurriculum())
    {
        return;
    }
    // A run writes its status and a text editor the file: both are read again every second.
    auto const now = std::chrono::steady_clock::now();
    if (curriculumReadAt_ && now - *curriculumReadAt_ < OverviewPeriod)
    {
        return;
    }
    curriculumReadAt_ = now;
    if (section_ == Section::Curriculum)
    {
        scenario_.ReloadCurriculumIfChanged();
    }
    scenario_.ReloadCurriculumStatus();
}

void ProjectWindow::DrawRun()
{
    if (BeginViewColumn("run"))
    {
        bool const viewerOpen = viewer_.Running();
        std::optional<std::size_t> const action = ViewHeader("Run",
            nullptr,
            {{viewerOpen ? "Close viewer" : "Open viewer",
                viewerOpen ? "Close the viewer process." : "Open ppokit-viewer on the run's world.",
                !viewerStopAt_.has_value()}});
        if (action)
        {
            if (viewerOpen) RequestViewerStop();
            else OpenViewer();
        }
        DrawWatchedEnvironment();
        if (control_) DrawCommandLineRun();
        dashboard_->OfferConnection(!control_ && !running_ && TrainingTakesOrders());
        RefreshCurriculum();
        dashboard_->SetCurriculumCompleted(project_.RunsCommonCurriculum()
            && scenario_.SavedCurriculum().kind == editor::CurriculumResume::Kind::Completed);
        dashboard_->Draw({}, StageLine());
        if (std::optional<std::string> const suite = dashboard_->TakeXrayRequest()) RecordXray(*suite);
        if (std::optional<std::string> const setting = dashboard_->TakeSettingRequest())
        {
            OpenTrainingSetting(*setting);
        }
        DrawLastConsoleLine();
        // Rarely needed: in the "..." menu, and under everything else before the first curves.
        if (dashboard_->TakeConnectionRequest()) ConnectTerminalRun();
        if (!control_ && dashboard_->Log() == nullptr) DrawCommandLineRun();
    }
    EndViewColumn();
}

std::vector<std::string> ProjectWindow::TimelineConsole() const
{
    // From the last command line of a timeline on: what the build in progress wrote.
    return ConsoleSince(TimelineCommandWord);
}

std::vector<std::string> ProjectWindow::ConsoleSince(char const* commandWord) const
{
    std::vector<std::string> const& lines = console_.Lines();
    for (std::size_t line = lines.size(); line-- > 0;)
    {
        if (lines[line].rfind(ConsoleCommandPrefix, 0) == 0 && lines[line].find(commandWord) != std::string::npos)
        {
            return std::vector<std::string>(lines.begin() + static_cast<std::ptrdiff_t>(line + 1), lines.end());
        }
    }
    // The first lines of a long run have left the console, its command with them: what is left is all its own.
    bool const longRun = consoleCommand_.find(commandWord) != std::string::npos
        && std::none_of(lines.begin(), lines.end(),
            [](std::string const& line) { return line.rfind(ConsoleCommandPrefix, 0) == 0; });
    std::size_t const start = longRun ? 0 : lines.size();
    return std::vector<std::string>(lines.begin() + static_cast<std::ptrdiff_t>(start), lines.end());
}

std::vector<core::PpoParameter> ProjectWindow::IdleSettings() const
{
    using core::PpoParameter;
    // The actor and the critic of a graph have their own optimizers: the weight of the value loss changes nothing.
    std::vector<PpoParameter> idle{PpoParameter::ValueCoefficient};
    bool const gaussian = !task_ || std::any_of(task_->actions.begin(), task_->actions.end(),
        [](auto const& group) { return group.head == schema::ActionHead::Gaussian; });
    if (!gaussian)
        idle.insert(idle.end(), {PpoParameter::InitialLogStd, PpoParameter::MinimumLogStd, PpoParameter::MaximumLogStd});
    // Sequences only matter to a memory, or to a component that may hold one.
    auto const remembers = [](auto const& node) {
        return node.type == "gru" || node.type == "lstm" || node.type.rfind("component:", 0) == 0;
    };
    auto const holdsMemory = [&](editor::Network network) {
        auto const& nodes = network_->Document().At(network).nodes;
        return std::any_of(nodes.begin(), nodes.end(), remembers);
    };
    if (network_ && !holdsMemory(editor::Network::Actor) && !holdsMemory(editor::Network::Critic))
        idle.push_back(PpoParameter::SequenceLength);
    return idle;
}

TuneContext ProjectWindow::TuneState() const
{
    TuneContext context;
    context.runner = TrainsWithRunner();
    context.hasSuite = evaluation_ && !evaluation_->Document().Suites().empty();
    context.idle = !ConfigurationLocked();
    context.unsaved = Unsaved();
    context.searching = tuneRunning_ && !trialRunning_;
    context.tryingChange = trialRunning_;
    context.idleSettings = IdleSettings();
    if (evaluation_)
    {
        for (bool const validation : {true, false})
            for (editor::EditableSuite const& suite : evaluation_->Document().Suites())
            {
                if (suite.duringTraining != validation) continue;
                context.suites.push_back(suite.name);
                if (suite.duringTraining && !suite.gates.empty() && !project_.RunsCommonCurriculum()) context.speedSuites.emplace(suite.name, suite.everyUpdates);
            }
    }
    return context;
}

std::filesystem::path ProjectWindow::VisualiseurLibrary(std::string& problem) const
{
    if (!task_)
    {
        problem = "The visualiser cannot be found: task.json has an error.";
        return {};
    }
    try
    {
        schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project_.Network(), *task_);
        for (schema::ObserverSpec const& observer : graphs.observers)
        {
            if (ObserverPort(observer) && observer.component.library)
            {
                return observer.component.library->Path();
            }
        }
        problem = NoVisualiserText;
    }
    catch (std::exception const& error)
    {
        problem = std::string("The network does not load: ") + error.what();
    }
    return {};
}

TimeMachineContext ProjectWindow::TimeMachineState() const
{
    TimeMachineContext context;
    if (evaluation_)
    {
        // Build timeline saves the suites first: the suites as edited are what a build plays.
        editor::EvaluationDocument const& suites = evaluation_->Document();
        // The suite that follows trainings first: the confirmation suite is for the final check.
        for (bool const validation : {true, false})
        {
            for (std::size_t index = 0; index < suites.Suites().size(); ++index)
            {
                editor::EditableSuite const& suite = suites.Suites()[index];
                if (suite.duringTraining != validation) continue;
                context.suites.push_back(suite.name);
                context.sources.suiteSha256[suite.name] = suites.Sha256(index);
            }
        }
    }
    if (task_)
    {
        context.sources.taskContract = task_->contract;
    }
    context.runner = TrainsWithRunner();
    context.canBuild = !ConfigurationLocked();
    context.building = timelineRunning_;
    context.viewerProblem = replayViewerProblem_;
    context.project = &project_;
    return context;
}

void ProjectWindow::RefreshReplayViewerProblem()
{
    // Finding the Visualiseur loads network.json: not at every frame.
    auto const now = std::chrono::steady_clock::now();
    if (replayViewerCheckedAt_ && now - *replayViewerCheckedAt_ < ReplayViewerPeriod)
    {
        return;
    }
    replayViewerCheckedAt_ = now;
    replayViewerProblem_.clear();
    if (FindViewer(programs_).empty())
    {
        replayViewerProblem_ = MissingProgramText("ppokit-viewer");
        return;
    }
    (void)VisualiseurLibrary(replayViewerProblem_);
}

bool ProjectWindow::OpenReplayViewer(ReplayRequest const& request)
{
    if (request.replays.empty())
    {
        Report("This snapshot has no replay to play.", true);
        return false;
    }
    if (FindViewer(programs_).empty())
    {
        Report(MissingProgramText("ppokit-viewer"), true);
        return false;
    }
    std::string problem;
    if (VisualiseurLibrary(problem).empty())
    {
        Report(problem, true);
        return false;
    }
    if (!viewer_.Running())
    {
        pendingReplay_.reset();
        return StartReplayViewer(request);
    }
    // A viewer holds nothing to save: the one open, on a run or on other replays, is replaced.
    // Kill does not wait for the exit: the new viewer starts at a later poll, once it is over.
    if (viewerForRun_ && running_ == schema::ProjectCommand::Inference && process_.Running())
    {
        // The game that plays gives its window to the replay: nothing is left to watch, so it ends too.
        playWatched_ = false;
        viewerForRun_ = false;
        gameClosed_ = "Play stopped: the replay takes its window.";
        gameClosedIsError_ = false;
        RequestStop();
    }
    replayViewerWatched_ = false;
    liveViewerWatched_ = false;
    viewer_.Kill();
    viewerControl_.reset();
    viewerStopAt_.reset();
    viewerForRun_ = false;
    pendingReplay_ = request;
    Report("Closing the previous viewer: the replays open in a moment.", false);
    return true;
}

void ProjectWindow::StartPendingReplayViewer()
{
    if (!pendingReplay_ || viewer_.Running())
    {
        return;
    }
    ReplayRequest const request = std::move(*pendingReplay_);
    pendingReplay_.reset();
    StartReplayViewer(request);
}

bool ProjectWindow::StartReplayViewer(ReplayRequest const& request)
{
    std::filesystem::path const viewer = FindViewer(programs_);
    std::string problem;
    std::filesystem::path const library = VisualiseurLibrary(problem);
    if (viewer.empty() || library.empty())
    {
        Report(problem.empty() ? MissingProgramText("ppokit-viewer") : problem, true);
        return false;
    }
    try
    {
        std::vector<std::string> arguments = {"--view", library.u8string()};
        std::vector<std::string> const replays = ViewerReplayArguments(request);
        arguments.insert(arguments.end(), replays.begin(), replays.end());
        std::unique_ptr<ipc::Supervisor> session = NewSession();
        arguments.insert(arguments.end(), {"--control", session->Endpoint()});
        viewer_.Start(viewer, arguments, project_.root);
        replayViewerWatched_ = true;
        liveViewerWatched_ = false;
        playerWindow_.reset();
        viewerMessage_.clear();
        viewerControl_ = std::move(session);
        viewerStopAt_.reset();
        viewerForRun_ = false;
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
        return false;
    }
    std::string const opened = "Replay of " + request.replays[request.first].label + " opened.";
    if (request.shift)
    {
        Report(opened + " F8 raises and F7 lowers " + request.shift->name + ", R puts it back.", false);
        return true;
    }
    Report(opened, false);
    return true;
}

void ProjectWindow::DrawTimeMachine()
{
    RefreshReplayViewerProblem();
    TimeMachineContext context = TimeMachineState();
    std::vector<std::string> const console = timelineRunning_ ? TimelineConsole() : std::vector<std::string>();
    context.buildConsole = timelineRunning_ ? &console : nullptr;
    std::optional<TimeMachineAction> const action = timeMachine_.Draw(launchSettings_, context);
    if (!action)
    {
        return;
    }
    if (action->kind == TimeMachineAction::Kind::BuildTimeline)
    {
        LaunchTimeline(action->suite);
    }
    else
    {
        OpenReplayViewer(action->replay);
    }
}

void ProjectWindow::ConnectTerminalRun()
{
    try
    {
        control_ = NewSession();
        dashboard_->SetSupervisor(control_.get());
    }
    catch (std::exception const& error)
    {
        Report(error.what(), true);
    }
}

void ProjectWindow::DrawCommandLineRun()
{
    if (running_ || !TrainingTakesOrders())
    {
        return;
    }
    if (!control_)
    {
        if (ImGui::TextLink(ConnectRunLabel)) ConnectTerminalRun();
        ItemTooltip(ConnectRunHelp);
        return;
    }
    if (ImGui::Button("Copy --control argument"))
        ImGui::SetClipboardText(("--control " + control_->Endpoint()).c_str());
    ItemTooltip("Append this private argument when starting the training from a terminal.");
    ImGui::SameLine();
    if (ImGui::Button("Disconnect")) { dashboard_->SetSupervisor(nullptr); control_.reset(); }
    if (control_ && control_->Connected())
    {
        ImGui::SameLine();
        if (ImGui::Button("Stop attached run")) control_->Request(ipc::Command::Stop);
    }
}

void ProjectWindow::OpenTrainingSetting(std::string const& setting)
{
    section_ = Section::Training;
    if (!training_)
    {
        return; // Settings the Studio does not edit: the Training page says where they are.
    }
    training_->Focus(setting);
}

void ProjectWindow::DrawLastConsoleLine()
{
    std::vector<std::string> const& lines = console_.Lines();
    if (lines.empty())
    {
        return;
    }
    ImGui::Spacing();
    ImGui::Separator();
    float const link = ImGui::CalcTextSize("Open console").x + ImGui::GetStyle().ItemSpacing.x;
    float const available = ImGui::GetContentRegionAvail().x - link;
    // A long line is cut, with room for the count of what is left out: the console has it whole.
    PushMonoFont();
    std::size_t const capacity = static_cast<std::size_t>(std::max(available / ImGui::CalcTextSize("0").x, 32.F));
    PopMonoFont();
    // The mark of the end ("< exit code 0") tells nothing the status does not say.
    bool const ended = lines.size() > 1 && lines.back().rfind("< ", 0) == 0;
    std::string const shown = editor::ShortenText(ended ? lines[lines.size() - 2] : lines.back(), capacity - 3, false);
    MonoText(shown.c_str(), FaintText);
    ImGui::SameLine(ImGui::GetCursorPosX() + available + ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::TextLink("Open console"))
    {
        section_ = Section::Console;
    }
}

void ProjectWindow::FilterConsole(ConsoleFilter filter, std::string const& search)
{
    consoleFilter_ = filter;
    std::snprintf(consoleSearch_.data(), consoleSearch_.size(), "%s", search.c_str());
}

void ProjectWindow::DrawConsole()
{
    // The lines take what is left of the height of the page, under the header of the column.
    float const bottom = ImGui::GetCursorScreenPos().y + ImGui::GetContentRegionAvail().y;
    if (BeginViewColumn("console"))
    {
        std::string const search = consoleSearch_.data();
        std::vector<std::size_t> const& shown = console_.Shown(consoleFilter_, search);
        std::optional<std::size_t> const action = ViewHeader("Console",
            "Everything the program writes while it trains, evaluates or plays.",
            {{"Copy", "Copy the lines shown to the clipboard.", !shown.empty()},
                {"Clear", "Empty the console.", !console_.Lines().empty()}});
        if (action == std::optional<std::size_t>(0))
        {
            std::string text;
            for (std::size_t const line : shown)
            {
                text += console_.Lines()[line] + "\n";
            }
            ImGui::SetClipboardText(text.c_str());
        }
        else if (action == std::optional<std::size_t>(1))
        {
            console_.Clear();
        }
        DrawConsoleFilters();
        float const height = std::max(bottom - ImGui::GetCursorScreenPos().y - ImGui::GetStyle().WindowPadding.y,
            ImGui::GetTextLineHeightWithSpacing() * MinimumConsoleLines);
        DrawConsoleLines(height);
    }
    EndViewColumn();
}

void ProjectWindow::DrawConsoleFilters()
{
    struct Choice final
    {
        ConsoleFilter filter;
        char const* label;
        char const* help;
    };
    static constexpr Choice Choices[] = {
        {ConsoleFilter::All, "All", "Every line."},
        {ConsoleFilter::Evaluations, "Evaluations", "The lines about evaluation campaigns and the BEST policy."},
        {ConsoleFilter::Warnings, "Warnings", "Warnings, errors, refusals, and a program that ended on a failure."},
    };
    std::string const search = consoleSearch_.data();
    bool first = true;
    for (Choice const& choice : Choices)
    {
        // The count follows the search, so that a tab says what it will show.
        std::string const label = std::string(choice.label) + " \xC2\xB7 "
            + std::to_string(console_.Shown(choice.filter, search).size()) + "###console-" + choice.label;
        if (!first)
        {
            ImGui::SameLine(0.F, 0.F);
        }
        first = false;
        if (ToggleChip(label.c_str(), consoleFilter_ == choice.filter, choice.help))
        {
            consoleFilter_ = choice.filter;
        }
    }
    ContinueLine(ImGui::GetFontSize() * ConsoleSearchWidthInEms);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * ConsoleSearchWidthInEms);
    ImGui::InputTextWithHint("##console-search", "Find in the console\xE2\x80\xA6", consoleSearch_.data(), consoleSearch_.size());
    ContinueLine(ImGui::GetFrameHeight() + ImGui::GetStyle().ItemInnerSpacing.x + ImGui::CalcTextSize("Follow the end").x);
    ImGui::Checkbox("Follow the end", &followConsole_);
    ItemTooltip("Keep the last line in view while the program writes.");
    ImGui::Spacing();
}

void ProjectWindow::DrawConsoleLines(float height)
{
    // The filters above may have changed what is shown.
    std::vector<std::size_t> const& shown = console_.Shown(consoleFilter_, consoleSearch_.data());
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild("console-lines", ImVec2(0.F, height),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_HorizontalScrollbar);
    ImGui::PopStyleColor();
    if (shown.empty())
    {
        MutedWrapped(console_.Lines().empty() ? "Nothing yet: the program writes here once it is started."
                                      : "No line matches this filter and this search.");
    }
    PushMonoFont();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(shown.size()));
    while (clipper.Step())
    {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row)
        {
            std::string const& text = console_.Lines()[shown[static_cast<std::size_t>(row)]];
            editor::ConsoleLine const sorted = editor::ClassifyConsoleLine(text);
            // Green for good news, amber for what to look at, muted for the studio's own lines.
            ImVec4 color = ImGui::GetStyleColorVec4(ImGuiCol_Text);
            if (sorted.good) color = HealthColor(editor::Health::Good);
            else if (sorted.warning) color = HealthColor(editor::Health::Watch);
            else if (sorted.command) color = MutedText;
            ImGui::PushStyleColor(ImGuiCol_Text, color);
            ImGui::TextUnformatted(text.c_str());
            ImGui::PopStyleColor();
        }
    }
    PopMonoFont();
    if (followConsole_ && ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 1.F)
    {
        ImGui::SetScrollHereY(1.F);
    }
    ImGui::EndChild();
}

} // namespace ppokit::studio
