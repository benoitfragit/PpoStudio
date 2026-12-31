// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Time machine page, run headless: the launch arguments with and without "Keep
 *        learning history", what the page shows for a project without history, with a
 *        history, with a timeline (where it clicked, the points, an outdated timeline, a task
 *        without replay), and what its controls ask for (Build timeline, Play on every
 *        snapshot, Flip A/B on two), and "Try another input" on a recording of Pong.
 */
#include "time_machine_view.hpp"
#include "competition_panel.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/view/xray.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "xray_probe.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using studio::LaunchSettings;
using studio::TimeMachineAction;
using studio::TimeMachineContext;
using studio::TimeMachineModel;
using studio::TimeMachineView;
using Arguments = std::vector<std::string>;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

void WriteText(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

/** @brief Gives files the date they had: Windows counts in steps of 16 ms, so two writes may bear the same one. */
class KeepDates final
{
public:
    explicit KeepDates(std::vector<fs::path> const& files)
    {
        for (fs::path const& file : files) dates_.emplace_back(file, fs::last_write_time(file));
    }
    void Restore() const
    {
        for (auto const& [file, date] : dates_) fs::last_write_time(file, date);
    }

private:
    std::vector<std::pair<fs::path, fs::file_time_type>> dates_;
};

/** @brief What every snapshot of these tests holds as its policy file. */
constexpr char KeptPolicy[] = "policy";

/** @brief Keeps a snapshot of each of these updates, one every 5 updates, as the trainer does. */
void KeepHistory(fs::path const& checkpoints, std::vector<std::uint64_t> const& updates)
{
    for (std::uint64_t const update : updates)
    {
        fs::path const stage = runtime::BeginSnapshot(checkpoints, update);
        WriteText(stage / runtime::HistoryPolicyFile, KeptPolicy);
        runtime::WriteSnapshotContext(stage, "state", {1.0});
        runtime::CommitSnapshot(checkpoints, update, runtime::HistorySettings{5, 32});
    }
}

/** @brief One snapshot of a timeline.json; `replay` true names its replay, false writes null. */
std::string Entry(std::uint64_t update, double meanReturn, bool passed, bool replay)
{
    std::string const name = replay ? "\"" + runtime::HistorySnapshotName(update) + ".ppkr\"" : std::string("null");
    return "{\"update\": " + std::to_string(update) + ", \"policy_sha256\": \"" + artifacts::Sha256Hex(KeptPolicy)
        + "\", \"replay\": " + name + ", \"mean_return\": " + std::to_string(meanReturn) + ", \"mean_length\": 62.0, \"passed\": "
        + (passed ? "true" : "false") + ", \"report\": {}}";
}

std::string TimelineText(std::string const& suite, std::vector<std::string> const& entries)
{
    std::string text = "{\"schema\": \"ppokit.timeline/1\", \"suite\": \"" + suite
        + "\", \"suite_sha256\": \"cd\", \"task_contract\": \"\", \"recorded_episodes\": 1, \"snapshots\": [";
    for (std::size_t index = 0; index < entries.size(); ++index)
    {
        text += (index == 0 ? "" : ", ") + entries[index];
    }
    return text + "]}\n";
}

/** @brief The suite and the task the timelines of these tests record (TimelineText): those of the project. */
editor::TimelineSources Recorded()
{
    return editor::TimelineSources{{{"validation", "cd"}, {"confirmation", "cd"}}, std::string()};
}

/** @brief The timeline the tests draw: updates 0, 5, 10 and 15; the suite is passed from update 10 on. */
void WriteValidationTimeline(fs::path const& checkpoints, bool replays)
{
    WriteText(runtime::TimelineFolder(checkpoints, "validation") / runtime::TimelineFile,
        TimelineText("validation", {Entry(0, -0.5, false, replays), Entry(5, -0.25, false, replays),
                                       Entry(10, 1.0625, true, replays), Entry(15, 1.75, true, replays)}));
}

/** @brief What Frame draws with, and what it was asked. */
struct Page final
{
    TimeMachineView view;
    LaunchSettings launch;
    TimeMachineContext context;
    /** @brief The last action the page asked for. */
    std::optional<TimeMachineAction> asked;

    explicit Page(fs::path const& checkpoints) : view(checkpoints)
    {
        context.suites = {"validation"};
        context.sources = Recorded();
    }
};

/** @brief Draws one frame of the page; returns its text, as ImGui logs it. */
std::string Frame(Page& page)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("time machine", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(2);
    if (std::optional<TimeMachineAction> action = page.view.Draw(page.launch, page.context))
    {
        page.asked = std::move(action);
    }
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
void Click(Page& page, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(page);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(page);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(page);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(page);
}

std::string Joined(Arguments const& arguments)
{
    std::string text;
    for (std::string const& argument : arguments)
    {
        text += (text.empty() ? "" : " ") + argument;
    }
    return text;
}

/** Render the actual panel, with the settings of the opponents folded or not. */
std::string CompetitionFrame(schema::Project const& project, studio::CompetitionPanel& panel, bool advanced = false)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("launch", nullptr, ImGuiWindowFlags_NoDecoration);
    panel.SetShown(advanced);
    ImGui::LogToBuffer(0);
    panel.Draw(project);
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

void SelfPlayOptions(fs::path const& root)
{
    schema::Project project;
    project.root = root / "competition";
    project.program.train = schema::ProjectCommandLine{"", {"train"}};
    project.environmentLibrary = "unbuilt_game";
    studio::CompetitionPanel missing;
    Check(!Has(CompetitionFrame(project, missing), "Self-play"), "a missing game cannot advertise self-play");
#ifdef PPOKIT_DUEL_ENVIRONMENT
    project.environmentLibrary = PPOKIT_PONG_ENVIRONMENT;
    studio::CompetitionPanel pong;
    Check(!Has(CompetitionFrame(project, pong), "Self-play"), "Pong has no opponent interface");
    project.environmentLibrary = PPOKIT_DUEL_ENVIRONMENT;
    studio::CompetitionPanel withoutPlan;
    Check(Has(CompetitionFrame(project, withoutPlan), "Train against frozen opponents"),
        "a capable game offers self-play before a competition plan exists");
    Arguments added{"train", "--competition", "matches.json"};
    withoutPlan.Apply(schema::ProjectCommand::Train, added);
    Check(added == Arguments{"train", "--competition", "matches.json"},
        "opening the panel does not remove a plan added externally to project.json");
#endif
    project.environmentLibrary = "unbuilt_game";
    project.program.train->arguments = {"train", "--competition", "matches.json"};
    studio::CompetitionPanel newPlan;
    std::string const pending = CompetitionFrame(project, newPlan);
    Check(Has(pending, "Train against frozen opponents") && Has(pending, "Evaluation opponent")
            && Has(pending, "Self-play settings") && Has(pending, "not saved") && !Has(pending, "Snapshot every")
            && !Has(pending, "Save self-play settings") && !Has(pending, "Duel"),
        "a declared plan stays accessible without the library, its folded settings say that they are not saved: " + pending);
    std::string const unsaved = CompetitionFrame(project, newPlan, true);
    Check(Has(unsaved, "Save self-play settings") && Has(unsaved, "Reload settings"), "unfolded, they can be saved: " + unsaved);
    WriteText(project.root / "matches.json", runtime::CompetitionText({}));
    nlohmann::json const record{{"wins", 5}, {"draws", 2}, {"losses", 1}};
    nlohmann::json const state{{"schema", "ppokit.run-training-state/1"}, {"environment", ""},
        {"competition", {{"total", record}, {"script", record}, {"history", nlohmann::json::array()}}}};
    WriteText(project.Checkpoints() / "generation.json", nlohmann::json{{"state", state.dump()}}.dump());
    studio::CompetitionPanel existingPlan;
    std::string const saved = CompetitionFrame(project, existingPlan);
    Check(Has(saved, "5 / 2 / 1") && !Has(saved, "not saved") && !Has(saved, "Script share"),
        "the scores appear without unfolding the settings or pressing Refresh: " + saved);
    std::string const open = CompetitionFrame(project, existingPlan, true);
    Check(Has(open, "Snapshot every") && Has(open, "Policies kept") && Has(open, "Script share")
            && Has(open, "Script name") && !Has(open, "Save self-play settings") && !Has(open, "Duel"),
        "unfolded, the settings are there for all games, with nothing to save: " + open);
    ImGuiID const window = ImHashStr("launch");
    // Numbers are typed here as on the pages.
    auto const typePolicies = [&](char const* number) {
        ImGuiID const table = ImHashStr("self-play-settings", 0, window);
        ImGui::ActivateItemByID(ImHashStr("##number", 0, ImHashStr("Policies kept", 0, table)));
        CompetitionFrame(project, existingPlan, true);
        ImGui::GetIO().AddInputCharactersUTF8(number);
        CompetitionFrame(project, existingPlan, true);
        for (bool const down : {true, false})
        {
            ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, down);
            CompetitionFrame(project, existingPlan, true);
        }
        return CompetitionFrame(project, existingPlan, true);
    };
    std::string const typed = typePolicies("480");
    Check(Has(typed, "64") && Has(typed, "not saved") && Has(typed, "Save self-play settings"),
        "the number of policies is typed, within its bounds, then it can be saved: " + typed);
    ImGui::ActivateItemByID(ImHashStr("Reload settings", 0, window));
    CompetitionFrame(project, existingPlan, true);
    Check(!Has(CompetitionFrame(project, existingPlan, true), "not saved"), "Reload takes it back");
    Arguments removed{"train", "--resume"};
    existingPlan.Apply(schema::ProjectCommand::Train, removed);
    Check(removed == Arguments{"train", "--resume"},
        "opening the panel does not reinstate a plan removed externally from project.json");

    ImGuiID const rows = ImHashStr("self-play", 0, window);
    auto const activate = [&](char const* label, ImGuiID scope) {
        ImGui::ActivateItemByID(ImHashStr(label, 0, scope));
        return CompetitionFrame(project, existingPlan, true);
    };
    activate("Train against frozen opponents", rows);
    auto arguments = project.program.train->arguments;
    existingPlan.Apply(schema::ProjectCommand::Train, arguments);
    Check(arguments == Arguments{"train"}, "unchecking self-play explicitly removes the plan");
    activate("Train against frozen opponents", rows);
    existingPlan.Apply(schema::ProjectCommand::Train, arguments);
    Check(arguments == project.program.train->arguments, "checking self-play explicitly adds the selected plan");
    WriteText(project.root / "matches.json", runtime::CompetitionText({}) + "\n");
    typePolicies("12");
    Check(Has(activate("Save self-play settings", window), "Settings changed on disk"),
        "a file edited externally cannot be overwritten without reloading");
    if (fs::path const home = editor::DefaultProjectsFolder().parent_path(); !home.empty())
    {
        activate("##opponent", rows);
        ImGui::GetIO().AddInputCharactersUTF8("~/rival.ppokit");
        CompetitionFrame(project, existingPlan, true);
        Arguments evaluate{"eval"};
        existingPlan.Apply(schema::ProjectCommand::Evaluate, evaluate);
        Check(evaluate == Arguments{"eval", "--opponent", (home / "rival.ppokit").u8string()},
            "an opponent typed with ~ is in the home folder: " + Joined(evaluate));
    }
}

void LaunchArguments()
{
    Arguments const manifest = {"train", "--project", "p"};
    LaunchSettings settings;
    Check(!settings.keepHistory && settings.historyEvery == LaunchSettings::DefaultHistoryEvery,
        "the learning history is not kept by default; its period is ready (10 updates)");
    Check(settings.Arguments(schema::ProjectCommand::Train, manifest) == manifest,
        "unchecked, Train runs the command of the project as it is");
    Arguments const own = {"train", "--project", "p", "--history-every", "3"};
    Check(settings.Arguments(schema::ProjectCommand::Train, own) == own,
        "unchecked, a --history-every of the project itself is left alone");

    settings.keepHistory = true;
    Check(Joined(settings.Arguments(schema::ProjectCommand::Train, manifest)) == "train --project p --history-every 10",
        "checked, Train gets --history-every with the default period: "
            + Joined(settings.Arguments(schema::ProjectCommand::Train, manifest)));
    settings.historyEvery = 25;
    Check(Joined(settings.Arguments(schema::ProjectCommand::Train, own)) == "train --project p --history-every 25",
        "checked, the period chosen replaces the one of the project");
    settings.historyEvery = 0;
    Check(Joined(settings.Arguments(schema::ProjectCommand::Train, manifest)) == "train --project p --history-every 1",
        "a period below one update is raised to one");
    Arguments const eval = {"eval", "--project", "p"};
    Check(settings.Arguments(schema::ProjectCommand::Evaluate, eval) == eval
            && settings.Arguments(schema::ProjectCommand::Inference, {"play"}) == Arguments({"play"}),
        "the history is a choice of Train only");

    // A project whose command keeps a history (Pong) shows it: the box says what Train does.
    schema::Project project;
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--history-every", "4"}};
    LaunchSettings declared;
    declared.ConfigureHistory(project);
    Check(declared.keepHistory && declared.historyEvery == 4, "the history of the project's command checks the box");
    Check(Joined(declared.Arguments(schema::ProjectCommand::Train, {"train", "--history-every", "4"})) == "train --history-every 4",
        "left checked, the command of the project is unchanged");
    declared.keepHistory = false;
    declared.ConfigureHistory(project);
    Check(!declared.keepHistory && Joined(declared.Arguments(schema::ProjectCommand::Train, {"train", "--history-every", "4"})) == "train",
        "unchecked by the user, it stays so and Train keeps no history");
    project.program.train->arguments = {"train", "--history-every", "often"};
    LaunchSettings unreadable;
    unreadable.ConfigureHistory(project);
    Check(!unreadable.keepHistory, "a period that does not read is left to ppokit-run to refuse");

    Check(Joined(studio::TimelineArguments("proj", "validation"))
            == "timeline --project proj --suite validation --episodes 3 --xray",
        "Build timeline runs ppokit-run timeline on the suite chosen, with clips of three episodes and their X-ray");
    Check(Joined(studio::TimelineArguments("proj", "")) == "timeline --project proj --episodes 3 --xray",
        "without a suite, every suite of the project is played");
}

/** @brief The optional probe interval belongs only to a compatible Train launch in this window. */
void ProbeArguments()
{
    using Command = schema::ProjectCommand;
    Arguments const train{"train", "--project", "p"};
    Arguments const manifest{"train", "--project", "p", "--history-every", "3", "--probe-every", "7"};
    schema::Project project;
    project.program.executable = "ppokit-run";
    project.program.train = schema::ProjectCommandLine{"", train};
    project.networkLibrary = "ppokit_graph_network";
    LaunchSettings settings;
    settings.ConfigureProbes(project, 1);
    Check(!settings.recordProbes && settings.probeEvery == 10 && settings.Arguments(Command::Train, train) == train
            && settings.Arguments(Command::Train, manifest) == manifest,
        "probes default to the project command, including an explicit project interval");
    settings.recordProbes = true;
    Check(Joined(settings.Arguments(Command::Train, train)) == "train --project p --probe-every 10",
        "recording adds the launch interval to Train");
    settings.probeEvery = 15;
    Check(Joined(settings.Arguments(Command::Train, manifest)) == "train --project p --history-every 3 --probe-every 15",
        "a launch replaces the project probe interval once and preserves its history settings");
    for (auto const& malformed : {Arguments{"train", "--probe-every", "--resume"}, Arguments{"train", "--probe-every"},
             Arguments{"train", "--curriculum-stage", "--probe-every", "--fresh"}, Arguments{"train", "--probe-every", "0"}})
    {
        bool refused = false;
        try { (void)settings.Arguments(Command::Train, malformed); }
        catch (std::runtime_error const& error)
        {
            refused = std::string(error.what()).find("--probe-every") != std::string::npos;
        }
        Check(refused, "an override cannot swallow --resume or mask a missing probe interval");
    }
    Arguments const eval{"eval", "--project", "p", "--suite", "validation"};
    Arguments const play{"play", "--project", "p", "--best"};
    Check(settings.Arguments(Command::Evaluate, eval) == eval && settings.Arguments(Command::Inference, play) == play,
        "recording never changes evaluation or inference");
    settings.probeEvery = 0;
    Check(Joined(settings.Arguments(Command::Train, train)) == "train --project p --probe-every 1",
        "a probe interval below one is raised to one");
    settings.probeEvery = 1000001;
    Check(Joined(settings.Arguments(Command::Train, train)) == "train --project p --probe-every 1000000",
        "the launch panel caps the probe interval");
    settings.recordProbes = false;
    Check(settings.Arguments(Command::Train, manifest) == manifest && settings.Arguments(Command::Train, train) == train,
        "disabling the override restores the exact project command");

    auto reload = [&](schema::Project const& changed, std::size_t agents, char const* reason) {
        settings.ConfigureProbes(project, 1);
        settings.recordProbes = true;
        settings.ConfigureProbes(changed, agents);
        Check(!settings.recordProbes && settings.Arguments(Command::Train, train) == train,
            std::string("reload clears the probe override for ") + reason);
    };
    reload(project, 3, "a MAPPO task");
    settings.recordTeam = true;
    settings.teamEvery = 3;
    std::copy_n("lead,wing,wing", 15, settings.teamRoles.data());
    std::copy_n("A,B,C", 6, settings.teamIdentities.data());
    Check(Joined(settings.Arguments(Command::Train, train)) ==
            "train --project p --team-diagnostics-every 3 --team-roles lead,wing,wing --team-identities A,B,C"
            && settings.Arguments(Command::Evaluate, eval) == eval, "team diagnostics are for training only");
    settings.ConfigureProbes(project, 2);
    settings.recordTeam = true;
    auto invalidLabels = [&](char const* roles, char const* identities, char const* field) {
        std::copy_n(roles, std::string(roles).size() + 1, settings.teamRoles.data());
        std::copy_n(identities, std::string(identities).size() + 1, settings.teamIdentities.data());
        try { (void)settings.Arguments(Command::Train, train); }
        catch (std::exception const& error) { return Has(error.what(), field); }
        return false;
    };
    Check(invalidLabels("lead,wing,wing", "A,B", "Roles"), "three roles do not fit a two-agent team");
    Check(invalidLabels("lead,wing", "A,A", "Identities"), "point to the duplicate identities before launch");
    Check(invalidLabels("lead, wing", "", "Roles"), "explain invalid spaces in the Roles field");
    Check(!invalidLabels("wing,wing", "A,B", "") &&
            Joined(settings.Arguments(Command::Train, train)) ==
                "train --project p --team-diagnostics-every 3 --team-roles wing,wing --team-identities A,B",
        "two agents may share one role");
    settings.ConfigureProbes(project, 256);
    settings.recordTeam = true;
    Check(settings.teamRoles.size() >= 256 * 65 && settings.teamIdentities.size() >= 256 * 65,
        "the largest supported team can enter 64 characters per slot without truncation");
    Check(Joined(settings.Arguments(Command::Train, train)) == "train --project p --team-diagnostics-every 3",
        "changing the team size clears the labels and recording needs no labels");
    settings.ConfigureProbes(project, 1);
    Check(!settings.recordTeam && settings.Arguments(Command::Train, train) == train,
        "a new single-agent task clears team diagnostics");
    reload(project, 0, "an unavailable task");
    auto custom = project;
    custom.networkLibrary = "external_network";
    reload(custom, 1, "a custom network");
    custom = project;
    custom.program.train->executable = "custom-trainer";
    reload(custom, 1, "a custom Train command overriding ppokit-run");
    custom = project;
    custom.program.train->arguments = {"bench", "--project", "p"};
    reload(custom, 1, "a Train command that launches a benchmark");
    custom.program.train->arguments.clear();
    reload(custom, 1, "an empty Train command");
    custom.program.train.reset();
    reload(custom, 1, "a project without Train");
    settings.ConfigureProbes(project, 1);
    Check(!settings.recordProbes && settings.Arguments(Command::Train, train) == train,
        "a later compatible reload does not silently re-enable recording");
}

void Requests(fs::path const& root)
{
    fs::path const folder = root / "requests";
    editor::Timeline const timeline = editor::ParseTimeline(
        TimelineText("validation", {Entry(0, -0.5, false, true), Entry(5, 0.0, false, false), Entry(10, 1.0, true, true),
                                       Entry(15, 2.0, true, true)}),
        folder, "timeline.json");
    studio::ReplayRequest const play = studio::PlayRequest(timeline, 2);
    Check(play.replays.size() == 3 && play.first == 1 && play.replays[0].label == "update 0"
            && play.replays[1].label == "update 10" && play.replays[1].file == folder / "00000010.ppkr"
            && play.replays[2].label == "update 15",
        "Play opens every snapshot that has a replay, in order, on the chosen one");
    Check(studio::PlayRequest(timeline, 1).replays.empty() && studio::PlayRequest(timeline, 9).replays.empty(),
        "a snapshot without replay, or that does not exist, has nothing to play");
    studio::ReplayRequest const flip = studio::FlipRequest(timeline, 3, 0);
    Check(flip.replays.size() == 2 && flip.first == 0 && flip.replays[0].label == "update 15"
            && flip.replays[1].label == "update 0",
        "Flip A/B opens the two snapshots only, A first");
    Check(studio::FlipRequest(timeline, 2, 2).replays.empty() && studio::FlipRequest(timeline, 2, 1).replays.empty(),
        "nothing to flip with itself, or with a snapshot without replay");
    Arguments const viewer = studio::ViewerReplayArguments(flip);
    Check(viewer == Arguments({"--replay", (folder / "00000015.ppkr").u8string(), "--replay-label", "update 15",
                         "--replay", (folder / "00000000.ppkr").u8string(), "--replay-label", "update 0",
                         "--replay-start", "0"}),
        "the viewer gets each replay with its label, then the one shown first: " + Joined(viewer));
    Check(studio::ViewerReplayArguments(play).back() == "1", "Play starts the viewer on the chosen snapshot");
    studio::ReplayRequest episode;
    episode.replays = {{folder / "evaluation.ppkr", "Episode 7"}};
    episode.episode = 6;
    Check(studio::ViewerReplayArguments(episode) == Arguments({"--replay", (folder / "evaluation.ppkr").u8string(),
        "--replay-label", "Episode 7", "--replay-start", "0", "--replay-episode", "6"}),
        "Watch passes the original episode index, independently of the selected file");
    Check(studio::DescribeSnapshot(timeline, 2)
            == "Update 10: return per episode 1, passed. Episodes last 62 steps on average.",
        "a snapshot is told in one sentence: " + studio::DescribeSnapshot(timeline, 2));
    Check(Has(studio::DescribeSnapshot(timeline, 0), "Update 0 (before any learning): return per episode -0.5")
            && Has(studio::DescribeSnapshot(timeline, 0), "not passed"),
        "update 0 is the policy before any learning");
    Check(studio::DescribeSnapshot(timeline, 9).empty(), "a snapshot that does not exist has no sentence");
}

void Models(fs::path const& root)
{
    fs::path const checkpoints = root / "models" / "checkpoints";
    TimeMachineModel const none =
        studio::BuildTimeMachineModel(editor::ReadTimelineDocument(checkpoints), {"validation"}, Recorded(), "");
    Check(none.state == TimeMachineModel::State::NoHistory && none.headline == "No learning history yet."
            && Has(none.detail, "Keep learning history") && none.points.empty() && none.SuiteName() == "validation",
        "without history the page says how to get one");

    KeepHistory(checkpoints, {0, 5, 10, 15});
    editor::TimelineDocument const history = editor::ReadTimelineDocument(checkpoints);
    TimeMachineModel const kept =
        studio::BuildTimeMachineModel(history, {"validation", "confirmation"}, Recorded(), "confirmation");
    Check(kept.state == TimeMachineModel::State::NoTimeline
            && kept.headline == "No timeline of 'confirmation' yet."
            && Has(kept.detail, "Build timeline plays the suite with each snapshot"),
        "with a history and no timeline the page offers to build one: " + kept.headline);
    TimeMachineModel const noSuite = studio::BuildTimeMachineModel(history, {}, Recorded(), "");
    Check(noSuite.state == TimeMachineModel::State::NoTimeline && Has(noSuite.headline, "no evaluation suite")
            && Has(noSuite.detail, "Create a suite in Evaluation") && noSuite.SuiteName().empty(),
        "a project without suite is told to create one");

    WriteValidationTimeline(checkpoints, true);
    editor::TimelineDocument const built = editor::ReadTimelineDocument(checkpoints);
    TimeMachineModel const ready = studio::BuildTimeMachineModel(built, {"confirmation", "validation"}, Recorded(), "");
    Check(ready.state == TimeMachineModel::State::Ready && ready.SuiteName() == "validation",
        "without a choice, the first suite that has a timeline is shown");
    Check(ready.points.size() == 4 && ready.points[2].update == 10 && ready.points[2].score == 1.0625
            && ready.points[2].passed && !ready.points[1].passed && ready.points[0].hasReplay,
        "one point per snapshot: its update, its score, whether it passed");
    Check(ready.clickPoint == std::optional<std::size_t>(2) && Has(ready.click, "It clicked at update 10")
            && ready.headline == ready.click,
        "the headline is where it clicked: " + ready.headline);
    Check(ready.detail == "4 snapshots, 1 episode recorded for each",
        "the detail says what was played: " + ready.detail);
    Check(!ready.Outdated() && ready.outdatedReason.empty() && ready.replayNote.empty() && ready.problems.empty(),
        "a timeline with the snapshots of the history, played from the suite and task of now, has nothing to remark");
    editor::TimelineSources edited = Recorded();
    edited.suiteSha256["validation"] = "ef";
    TimeMachineModel const changed = studio::BuildTimeMachineModel(built, {"validation"}, edited, "");
    Check(changed.staleness == editor::TimelineStaleness::SuiteChanged
            && Has(changed.outdatedReason, "The suite 'validation' changed since this timeline was built"),
        "a timeline of a suite edited since is outdated, and says why: " + changed.outdatedReason);
    Check(studio::BuildTimeMachineModel(built, {"confirmation", "validation"}, Recorded(), "confirmation").state
            == TimeMachineModel::State::NoTimeline,
        "the suite the user chose is shown even without a timeline");
    Check(studio::BuildTimeMachineModel(built, {}, Recorded(), "").suites == std::vector<std::string>({"validation"}),
        "a timeline whose suite the project no longer has is still offered");

    KeepHistory(checkpoints, {20});
    WriteValidationTimeline(checkpoints, false);
    WriteText(runtime::TimelineFolder(checkpoints, "broken") / runtime::TimelineFile, "{");
    TimeMachineModel const later =
        studio::BuildTimeMachineModel(
            editor::ReadTimelineDocument(checkpoints), {"validation"}, Recorded(), "validation");
    Check(later.staleness == editor::TimelineStaleness::HistoryChanged
            && later.outdatedReason == "The training kept snapshots this timeline does not show.",
        "a training that went on since makes the timeline outdated");
    Check(Has(later.replayNote, "no \"world\" section") && !later.points[0].hasReplay,
        "a timeline without replay says that the task has no world");
    Check(later.problems.size() == 1 && Has(later.problems[0], "The timeline of 'broken' does not read"),
        "a file that does not read is a problem of the page");
}

void EmptyProject(fs::path const& root)
{
    Page page(root / "empty" / "checkpoints");
    std::string text = Frame(page);
    text = Frame(page);
    Check(Has(text, "Time machine") && !Has(text, "Replays the same episodes"),
        "the page has its title and no sentence under it: " + text);
    Check(Has(text, "No learning history yet.") && Has(text, "Keep learning history") && Has(text, "Build timeline"),
        "without history: how to get one, the box, and Build timeline (dimmed)");
    Check(page.view.Model().state == TimeMachineModel::State::NoHistory && page.view.LastHotspots().points.empty(),
        "no strip without a timeline");
    Click(page, studio::ViewActionCenter(0));
    Check(!page.asked.has_value(), "Build timeline does nothing without a history");

    Check(!page.launch.keepHistory, "the box starts unchecked");
    Click(page, page.view.LastHotspots().keepHistory);
    Check(page.launch.keepHistory, "a click on the box keeps the learning history");
    Check(Joined(page.launch.Arguments(schema::ProjectCommand::Train, {"train"})) == "train --history-every 10",
        "the next Train then asks for the history");
    text = Frame(page);
    Check(Has(text, "[x] Keep learning history"), "the box says it is kept: " + text);

    page.context.runner = false;
    text = Frame(page);
    Check(Has(text, "This project trains with its own program") && !Has(text, "Keep learning history"),
        "a project with its own program is told that only ppokit-run keeps a history");
}

void HistoryThenTimeline(fs::path const& root)
{
    fs::path const checkpoints = root / "full" / "checkpoints";
    KeepHistory(checkpoints, {0, 5, 10, 15});
    Page page(checkpoints);
    std::string text = Frame(page);
    Check(Has(text, "4 snapshots kept, from update 0 to update 15 (one every 5 updates)") && Has(text, "No timeline of 'validation' yet."),
        "with a history the page says what was kept: " + text);
    page.context.canBuild = false;
    Frame(page);
    Click(page, studio::ViewActionCenter(0));
    Check(!page.asked.has_value(), "Build timeline waits while another program runs");
    page.context.canBuild = true;
    Frame(page);
    Click(page, studio::ViewActionCenter(0));
    Check(page.asked && page.asked->kind == TimeMachineAction::Kind::BuildTimeline && page.asked->suite == "validation",
        "Build timeline asks for the timeline of the suite shown");
    page.asked.reset();

    // The build runs: its progress, read from its console.
    std::vector<std::string> const console = {"Timeline of 'validation': 4 snapshots, 32 episodes each.",
        "update 0: mean return -0.5, not passed", "update 5: mean return -0.25, not passed"};
    page.context.building = true;
    page.context.buildConsole = &console;
    text = Frame(page);
    Check(Has(text, "Building the timeline of 'validation': snapshot 3 of 4.")
            && Has(text, "update 5: mean return -0.25, not passed"),
        "a build in progress says how far it is and shows its last line: " + text);
    Click(page, studio::ViewActionCenter(0));
    Check(!page.asked.has_value(), "Build timeline is not offered twice");
    page.context.building = false;
    page.context.buildConsole = nullptr;

    // The build ended: the page reads the timeline.
    WriteValidationTimeline(checkpoints, true);
    page.view.Refresh();
    text = Frame(page);
    text = Frame(page);
    Check(page.view.Model().state == TimeMachineModel::State::Ready && Has(text, "It clicked at update 10"),
        "with a timeline the page says where it clicked: " + text);
    Check(page.view.LastHotspots().points.size() == 4, "the strip has one point per snapshot");
    Check(page.view.Selected() == 2 && Has(text, "Timeline of 'validation'") && Has(text, "Update 10: return per episode 1.06, passed."),
        "the page starts on the snapshot where it clicked: " + text);
    Check(Has(text, "Play") && Has(text, "Compare with") && Has(text, "Flip A/B"), "Play, Compare with and Flip A/B are offered");
    Check(!Has(text, "this timeline does not show"), "an up-to-date timeline has no remark");

    // The task changed since: the page says so, and why; back to the task it played, no remark.
    page.context.sources.taskContract = "another task";
    text = Frame(page);
    Check(Has(text, "It clicked at update 10") && Has(text, "The task changed since this timeline was built") && Has(text, "Build timeline again"),
        "a timeline of another task is outdated, and the page says why beside what it shows: " + text);
    page.context.building = true;
    text = Frame(page);
    Check(Has(text, "It clicked at update 10") && Has(text, "Building the timeline"), "built again, it still says where it clicked: " + text);
    page.context.building = false;
    page.context.sources = Recorded();
    text = Frame(page);
    Check(!Has(text, "changed since"), "the task it played: no remark");

    Click(page, page.view.LastHotspots().points[0]);
    text = Frame(page);
    Check(page.view.Selected() == 0 && Has(text, "Update 0 (before any learning): return per episode -0.5"),
        "a click on a point chooses its snapshot: " + text);
    Click(page, page.view.LastHotspots().play);
    Check(page.asked && page.asked->kind == TimeMachineAction::Kind::Play && page.asked->replay.replays.size() == 4
            && page.asked->replay.first == 0
            && page.asked->replay.replays[3].file == runtime::TimelineFolder(checkpoints, "validation") / "00000015.ppkr",
        "Play asks for the viewer on the chosen snapshot, with every snapshot");
    page.asked.reset();

    Click(page, page.view.LastHotspots().flip);
    Check(!page.asked.has_value(), "Flip A/B waits for a second snapshot");
    page.view.Compare(3);
    text = Frame(page);
    Check(Has(text, "B: Update 15: return per episode 1.75"), "the snapshot compared with is told too: " + text);
    Click(page, page.view.LastHotspots().flip);
    Check(page.asked && page.asked->kind == TimeMachineAction::Kind::Play && page.asked->replay.replays.size() == 2
            && page.asked->replay.replays[0].label == "update 0" && page.asked->replay.replays[1].label == "update 15",
        "Flip A/B asks for the viewer on A and B only");
    page.asked.reset();

    // Without a viewer, Play says why and does nothing.
    page.context.viewerProblem = "ppokit-viewer not found: build it.";
    text = Frame(page);
    Check(Has(text, "ppokit-viewer not found: build it."), "a missing viewer is said on the page");
    Click(page, page.view.LastHotspots().play);
    Check(!page.asked.has_value(), "Play does nothing without a viewer");
    page.context.viewerProblem.clear();

    // The training went on: the timeline is outdated, and the selection survives the reread.
    page.view.Select(3);
    KeepHistory(checkpoints, {20});
    page.view.Refresh();
    text = Frame(page);
    Check(Has(text, "The training kept snapshots this timeline does not show.") && page.view.Selected() == 3,
        "an outdated timeline is said so, and the chosen snapshot stays chosen: " + text);

    // A task without world: scores, no Play.
    WriteValidationTimeline(checkpoints, false);
    page.view.Refresh();
    text = Frame(page);
    Check(Has(text, "no \"world\" section") && page.view.LastHotspots().points.size() == 4
            && page.view.LastHotspots().play.x == 0.F,
        "without replay the strip stays and Play is not drawn: " + text);
    Check(!page.view.Compared().has_value() || *page.view.Compared() < 4, "the comparison stays within the snapshots");

    // Another program removes the timeline: the page looks at its files once a second, unasked.
    fs::remove_all(runtime::TimelineFolder(checkpoints, "validation"));
    for (int frame = 0; frame <= 61; ++frame) text = Frame(page);
    Check(Has(text, "No timeline of 'validation' yet."), "what changes on the disk is seen within a second: " + text);
}

/** @brief A training started from a terminal keeps a snapshot at once after another: nothing but the files says so. */
void TwoSnapshotsOfOneDate(fs::path const& root)
{
    fs::path const checkpoints = root / "one_date" / "checkpoints";
    KeepHistory(checkpoints, {0, 5});
    Page page(checkpoints);
    std::string text = Frame(page);
    Check(Has(text, "2 snapshots kept, from update 0 to update 5"), "the page shows the first snapshots: " + text);
    KeepDates const dates({runtime::HistoryFolder(checkpoints), runtime::HistoryFolder(checkpoints) / runtime::HistoryIndexFile});
    KeepHistory(checkpoints, {10});
    dates.Restore();
    // The page looks at its files once a second.
    for (int frame = 0; frame <= 61; ++frame) text = Frame(page);
    Check(Has(text, "3 snapshots kept, from update 0 to update 10"), "a snapshot kept within one step of the clock is seen: " + text);
}

/** @brief A policy of Pong, and the X-ray of its decisions: paddle_x takes `paddle`, ball_vy is 1 or -1, the rest is 0. */
void WritePongRecording(schema::Project const& project, fs::path const& policy, fs::path const& file,
    std::vector<float> const& paddle)
{
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    nlohmann::json network;
    std::ifstream(project.Network()) >> network;
    network.erase("components");
    network.erase("observers");
    schema::BlockGraphSchema const graphs = schema::ParseBlockGraph(network.dump(), "network.json", task);
    auto const ppo = schema::LoadTrainingPlan(project.Training()).ppo;
    graph::GraphLearnerCore learner(schema::BuildGraph(graphs.actor), schema::BuildGraph(graphs.critic),
        schema::MakePolicyLayout(graphs, task), ppo.Settings(), task.observation.size, task.actionSize);
    fs::create_directories(policy.parent_path());
    learner.SavePolicy(policy, schema::ArtifactIdentityOf(task, graphs));

    tools::XrayProbeSetup setup;
    setup.task = &task;
    setup.graphs = &graphs;
    setup.settings = ppo.Settings();
    setup.sequenceLength = ppo.SequenceLength();
    setup.policyFile = policy;
    tools::XrayProbe probe(setup);
    view::XrayWriter writer(file, probe.Header());
    probe.RecordTo(&writer);
    probe.StartEpisode(0);
    std::vector<double> const channels(task.rewards.size(), 0.0);
    double const reward = 0.0;
    for (std::size_t step = 0; step < paddle.size(); ++step)
    {
        std::vector<float> observation(task.observation.size, 0.F);
        observation[3] = step % 2 == 0 ? 1.F : -1.F;
        observation[4] = paddle[step];
        // The action the policy takes: that of a first look at the same observation.
        tools::XrayProbe look(setup);
        look.StartEpisode(0);
        float action = 0.F;
        look.Decide(observation.data(), nullptr, &action);
        action = static_cast<float>(look.ShadowActions()[0]);
        probe.Decide(observation.data(), nullptr, &action);
        probe.Close(&reward, channels.data(),
            step + 1 == paddle.size() ? runtime::StepEnd::Terminated : runtime::StepEnd::Running, observation.data());
    }
    Check(probe.Finish(), "the recording of Pong is verified");
}

void TryAnotherInput(fs::path const& root)
{
    fs::path const folder = root / "pong";
    fs::copy(PPOKIT_PONG_DIR, folder, fs::copy_options::recursive);
    schema::Project const project = schema::LoadProject(folder);
    fs::path const checkpoints = folder / "checkpoints";
    KeepHistory(checkpoints, {0, 5, 10, 15});
    WriteValidationTimeline(checkpoints, true);
    Page page(checkpoints);
    page.view.Select(0);
    Check(!Has(Frame(page), "Try another input"), "without a project, no input to try");
    page.context.project = &project;
    Frame(page);
    Click(page, page.view.LastHotspots().tryInput);
    page.view.Select(0);
    std::string text = Frame(page);
    Check(Has(text, "made without its X-ray") && Has(text, "Build timeline again") && page.view.LastHotspots().openShift.x == 0.F,
        "a replay without X-ray says what to do: " + text);

    WritePongRecording(project, runtime::HistorySnapshotFolder(checkpoints, 0) / runtime::HistoryPolicyFile,
        runtime::TimelineFolder(checkpoints, "validation") / "00000000.xray", {-0.5F, 0.F, 0.5F});
    text = Frame(page);
    Check(Has(text, "ball_vy") && Has(text, "from -1 to 1") && page.view.LastHotspots().openShift.x > 0.F,
        "the inputs that moved are offered, with the values seen: " + text);
    page.asked.reset();
    Click(page, page.view.LastHotspots().openShift);
    bool const asked = page.asked && page.asked->replay.shift && page.asked->replay.replays.size() == 1;
    Check(asked && page.asked->replay.shift->coordinate == 3 && page.asked->replay.shift->step == 1.F
            && page.asked->replay.shift->lowest == -1.F && page.asked->replay.shift->highest == 1.F
            && page.asked->replay.shift->policy.filename() == runtime::HistoryPolicyFile,
        "Open in the viewer asks for this snapshot alone, with the input to change");
    if (asked)
    {
        Arguments const arguments = studio::ViewerReplayArguments(page.asked->replay);
        Check(Has(Joined(arguments), "--coordinate 3 --delta 1 --lower -1 --upper 1"),
            "the viewer gets the six options: " + Joined(arguments));
    }
    // The history kept another policy for this update since: the recording is not its own any more.
    fs::path const kept = runtime::HistorySnapshotFolder(checkpoints, 0) / runtime::HistoryPolicyFile;
    KeepDates const dates({kept});
    WriteText(kept, "another policy");
    dates.Restore();
    text = Frame(page);
    Check(Has(text, "holds another policy"), "a policy that is not the one recorded is refused: " + text);

    Check(studio::SuggestedStep({"x", 0, -1.F, 0.946F, false}) == 0.1F && studio::SuggestedStep({"x", 0, 0.F, 1.F, true}) == 1.F
            && studio::SuggestedStep({"x", 0, 0.F, 3000.5F, false}) == 200.F,
        "the first step is a round number near a twentieth of the range");
    Check(studio::ViewerShiftArguments({"x", "p", "q", 4, 0.1F, -1.F, 1.F})[7] == "0.100000001",
        "the numbers read back as the same floats");
}

/** @brief Whether the last frame drew something in the green of what is good. */
bool DrewGreen()
{
    ImU32 const green = ImGui::GetColorU32(studio::HealthColor(editor::Health::Good));
    for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
    {
        for (ImDrawVert const& vertex : list->VtxBuffer)
        {
            if (vertex.col == green) return true;
        }
    }
    return false;
}

/** @brief Green says that the suite is passed: until a snapshot passes it, neither a point nor the headline is green. */
void GreenIsForAPass(fs::path const& root)
{
    fs::path const checkpoints = root / "green";
    KeepHistory(checkpoints, {0, 5, 10, 15});
    WriteText(runtime::TimelineFolder(checkpoints, "validation") / runtime::TimelineFile,
        TimelineText("validation", {Entry(0, -0.5, false, true), Entry(5, -0.25, false, true),
                                       Entry(10, 0.5, false, true), Entry(15, 0.75, false, true)}));
    Page rising(checkpoints);
    Frame(rising);
    std::string const text = Frame(rising);
    Check(Has(text, "No snapshot passes 'validation' yet.") && !DrewGreen(),
        "a suite that is not passed yet is not green: " + text);
    WriteValidationTimeline(checkpoints, true);
    Page passed(checkpoints);
    Frame(passed);
    Check(Has(Frame(passed), "It clicked at update 10") && DrewGreen(), "a suite that is passed is");
}

int Run()
{
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    fs::path const root = fs::temp_directory_path() / "ppokit_time_machine_view";
    fs::remove_all(root);
    LaunchArguments();
    SelfPlayOptions(root);
    ProbeArguments();
    Requests(root);
    Models(root);
    EmptyProject(root);
    HistoryThenTimeline(root);
    TwoSnapshotsOfOneDate(root);
    GreenIsForAPass(root);
    TryAnotherInput(root);
    fs::remove_all(root);
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "time machine view tests passed\n";
    return EXIT_SUCCESS;
}

} // namespace

int main()
{
    try
    {
        return Run();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
