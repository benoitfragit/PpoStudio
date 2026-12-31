// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The projects, the program and the files that the tests of `ppokit-run` share.
 */
#include "integration/ppokit_run/support.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/runtime/run_log.hpp"

namespace run_tests {

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

Json ReadJson(fs::path const& path)
{
    std::ifstream stream(path);
    return Json::parse(stream);
}

void WriteJson(fs::path const& path, Json const& json)
{
    std::ofstream(path) << json.dump(2) << '\n';
}

std::string CheckpointBody(fs::path const& path)
{
    std::ifstream input(path, std::ios::binary);
    std::string header;
    if (!std::getline(input, header)) throw std::runtime_error("missing checkpoint header: " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::string Runner()
{
    char const* const overridePath = std::getenv("PPOKIT_RUN_TEST_EXECUTABLE");
    return overridePath != nullptr && *overridePath != '\0' ? overridePath : PPOKIT_RUN;
}

Outcome RunProgram(std::string const& program, std::string const& arguments)
{
    std::string const command = "\"" + program + "\" " + arguments + " 2>&1";
#if defined(_WIN32)
    FILE* const pipe = _popen(("\"" + command + "\"").c_str(), "r");
#else
    FILE* const pipe = popen(command.c_str(), "r");
#endif
    Outcome outcome;
    if (pipe == nullptr)
    {
        return outcome;
    }
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr)
    {
        outcome.output += buffer;
    }
#if defined(_WIN32)
    outcome.code = _pclose(pipe);
#else
    int const status = pclose(pipe);
    outcome.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    return outcome;
}

Outcome Run(std::string const& arguments)
{
    return RunProgram(Runner(), arguments);
}

fs::path MakeProject(fs::path const& folder, double observerLimit)
{
    fs::path const reach(PPOKIT_REACH_DIR);
    fs::create_directories(folder);
    Json task = ReadJson(reach / "task.json");
    task["world"] = Json{{"agent", {{"fields", {"agent_x", "agent_y"}}}}, {"target", {{"fields", {"target_x", "target_y"}}}}};
    task["metrics"] = Json{{"reached", {{"kind", "flag"}}}, {"distance", {{"kind", "number"}}}};
    WriteJson(folder / "task.json", task);
    fs::copy_file(reach / "training.json", folder / "training.json", fs::copy_options::overwrite_existing);
    Json network = ReadJson(reach / "network.json");
    network["components"] = Json::array({PPOKIT_TEST_COMPONENTS});
    network["observers"] = Json{{"nodes",
                                    {{"target", {{"type", "input"}, {"from", "world.target"}}},
                                        {"watch",
                                            {{"type", "component:bounded@1"},
                                                {"config", {{"limit", observerLimit}}}}}}},
        {"edges", Json::array({Json::array({"target", "watch"})})}};
    WriteJson(folder / "network.json", network);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "reach_run";
    project["libraries"] = {{"environment", PPOKIT_REACH_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    return folder;
}

void WriteSuite(fs::path const& project, std::string const& name, std::string const& gate, std::size_t every,
    std::string const& goal, bool ranksBest)
{
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = name;
    suite["seeds"] = {{"first", 101}, {"count", 3}};
    suite["episodes"] = 2;
    suite["gates"] = {{"reached.rate", gate}};
    suite["during_training"] = {{"every_updates", every}};
    if (!goal.empty())
    {
        suite["goal"] = {{"reached.rate", goal}};
    }
    if (ranksBest)
    {
        suite["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}},
            {{"metric", "distance.mean"}, {"prefer", "lower"}}});
    }
    fs::create_directories(project / "eval");
    WriteJson(project / "eval" / (name + ".json"), suite);
}

void WriteCurriculum(fs::path const& project, Json const& stages)
{
    WriteJson(project / "curriculum.json",
        Json{{"schema", "ppokit.curriculum/1"}, {"id", "reach-integration"}, {"stages", stages}});
    Json manifest = ReadJson(project / "project.json");
    manifest["externalCurriculum"] = "curriculum.json";
    manifest["externalCurriculumProgress"] = "checkpoints/curriculum-status.json";
    WriteJson(project / "project.json", manifest);
}

void SwitchCurriculum(fs::path const& project, bool enabled)
{
    Json manifest = ReadJson(project / "project.json");
    if (enabled) manifest.erase("curriculumEnabled");
    else manifest["curriculumEnabled"] = false;
    WriteJson(project / "project.json", manifest);
}

Json PublishedState(fs::path const& project)
{
    return Json::parse(ReadJson(project / "checkpoints" / "generation.json").at("state").get<std::string>());
}

Json PublishedCurriculum(fs::path const& project)
{
    return Json::parse(PublishedState(project).at("curriculum").get<std::string>());
}

void WriteText(fs::path const& path, std::string const& text)
{
    fs::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << text;
}

std::map<std::string, std::string> Fingerprint(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            files[entry.path().lexically_relative(folder).generic_string()] = ppokit::artifacts::Sha256OfFile(entry.path());
        }
    }
    return files;
}

std::vector<fs::path> Archives(fs::path const& project)
{
    std::vector<fs::path> archives;
    fs::path const folder = project / "checkpoints" / "archive";
    if (fs::exists(folder))
    {
        for (fs::directory_entry const& entry : fs::directory_iterator(folder))
        {
            archives.push_back(entry.path());
        }
    }
    return archives;
}

fs::path MakeTeamProject(fs::path const& folder, std::size_t maximumAgents)
{
    fs::create_directories(folder);
    Json task = ReadJson(PPOKIT_TEAM_LINE_TASK);
    task["agents"]["max"] = maximumAgents;
    WriteJson(folder / "task.json", task);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "team_line";
    project["libraries"] = {{"environment", PPOKIT_TEAM_LINE_ENVIRONMENT}, {"network", PPOKIT_TEAM_LINE_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    Json suite;
    suite["schema"] = "ppokit.eval/1";
    suite["suite"] = "line";
    suite["seeds"] = {{"first", 11}, {"count", 2}};
    suite["episodes"] = 2;
    // begin_step comes before every step but an episode's first: "begun" is 0 in every episode.
    suite["gates"] = {{"reached.rate", ">= 0"}, {"begun.mean", "<= 0"}};
    suite["during_training"] = {{"every_updates", 2}};
    suite["best"] = Json::array({{{"metric", "reached.rate"}, {"prefer", "higher"}}});
    fs::create_directories(folder / "eval");
    WriteJson(folder / "eval" / "line.json", suite);
    return folder;
}

Json TeamStage(std::string const& name, std::size_t present, Json const& promotion)
{
    return Json{{"name", name}, {"payload", {{"present", present}}}, {"promotion", promotion}};
}

fs::path MakeEnvironmentsProject(fs::path const& folder, std::size_t environments,
    std::string const& library)
{
    fs::path const project = MakeProject(folder, 100.0);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["environments"] = environments;
    WriteJson(project / "training.json", training);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = library;
    WriteJson(project / "project.json", manifest);
    return project;
}

std::string CheckpointWithoutDate(fs::path const& path)
{
    auto header = ppokit::artifacts::ReadArtifactHeader(path);
    header.created.clear();
    return ppokit::artifacts::HeaderLine(header) + CheckpointBody(path);
}

std::vector<std::string> JournalEvents(fs::path const& project)
{
    std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
    std::vector<std::string> events;
    for (std::string line; std::getline(journal, line);)
    {
        Json event = Json::parse(line);
        event.erase("elapsed_s");
        event.erase("timing");
        events.push_back(event.dump());
    }
    return events;
}

bool SameRun(fs::path const& first, fs::path const& second)
{
    for (char const* file : {"latest.ppokit", "policy.ppokit"})
    {
        if (CheckpointWithoutDate(first / "checkpoints" / file) != CheckpointWithoutDate(second / "checkpoints" / file))
            return false;
    }
    Json const published = ReadJson(first / "checkpoints" / "generation.json");
    Json const other = ReadJson(second / "checkpoints" / "generation.json");
    return published.at("state") == other.at("state") && published.at("reward_weights") == other.at("reward_weights")
        && published.at("update") == other.at("update") && JournalEvents(first) == JournalEvents(second);
}

std::vector<std::string> JournaledCampaigns(fs::path const& project)
{
    std::vector<std::string> campaigns;
    for (auto const& record : ppokit::runtime::LoadRunLog(project / "checkpoints" / "metrics.jsonl").evaluations)
        campaigns.push_back(record.suite + "@" + std::to_string(record.update));
    return campaigns;
}

std::size_t JournaledUpdates(fs::path const& project)
{
    std::ifstream journal(project / "checkpoints" / "metrics.jsonl");
    std::size_t updates = 0;
    for (std::string line; std::getline(journal, line);)
    {
        if (Contains(line, "\"event\":\"update\"")) ++updates;
    }
    return updates;
}

std::string ReadText(fs::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

std::vector<std::string> Lines(std::string const& output)
{
    std::vector<std::string> lines;
    std::istringstream stream(output);
    for (std::string line; std::getline(stream, line);) lines.push_back(line);
    return lines;
}

fs::path MakeTeamGraphProject(fs::path const& folder, std::size_t environments)
{
    fs::create_directories(folder);
    fs::path const fixture(PPOKIT_TEAM_LINE_GRAPH_PROJECT);
    for (char const* file : {"task.json", "network.json"})
        fs::copy_file(fixture / file, folder / file, fs::copy_options::overwrite_existing);
    Json training = ReadJson(fixture / "training.json");
    training["ppo"]["environments"] = environments;
    WriteJson(folder / "training.json", training);
    Json project;
    project["schema"] = "ppokit.project/1";
    project["name"] = "team_line_graph";
    project["libraries"] = {{"environment", PPOKIT_TEAM_LINE_GRAPH_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}};
    project["program"] = {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
        {"evaluate", {"eval", "--project", "{project}"}}, {"inference", {"play", "--project", "{project}"}}};
    WriteJson(folder / "project.json", project);
    return folder;
}

std::vector<std::uint64_t> HistoryUpdates(fs::path const& project)
{
    std::vector<std::uint64_t> updates;
    Json const index = ReadJson(project / "checkpoints" / "history" / "index.json");
    for (Json const& snapshot : index.at("snapshots"))
        updates.push_back(snapshot.at("update").get<std::uint64_t>());
    return updates;
}

fs::path MakeMemoryProject(fs::path const& folder, std::size_t environments)
{
    fs::path const project = MakeEnvironmentsProject(folder, environments);
    Json network = ReadJson(project / "network.json");
    for (auto const& [section, head] : {std::pair<char const*, char const*>{"actor", "policy"}, {"critic", "value"}})
    {
        network[section]["nodes"]["memory"] = Json{{"type", "gru"}, {"width", 8}};
        network[section]["edges"] = Json::array({Json::array({"target", "features.in1"}),
            Json::array({"clock", "features.in2"}), Json::array({"features", "trunk"}),
            Json::array({"trunk", "memory"}), Json::array({"memory", head})});
    }
    WriteJson(project / "network.json", network);
    Json training = ReadJson(project / "training.json");
    training["ppo"]["sequence_length"] = 8;
    WriteJson(project / "training.json", training);
    return project;
}

std::map<std::string, std::string> Snapshot(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            std::ifstream in(entry.path(), std::ios::binary);
            files[fs::relative(entry.path(), folder).generic_string()] =
                std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
    }
    return files;
}

} // namespace run_tests
