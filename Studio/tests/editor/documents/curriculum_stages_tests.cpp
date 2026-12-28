// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/tests/editor/documents/curriculum_stages_tests.cpp
 * @brief A curriculum built from nothing, one gesture at a time: after each one ppokit-run reads the file.
 */
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/curriculum_stages.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using namespace ppokit::editor;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

fs::path Work()
{
    return fs::temp_directory_path() / "ppokit_curriculum_stages_tests";
}

schema::TaskSchema Task()
{
    using schema::ParameterType;
    schema::TaskSchema task;
    task.name = "ferry";
    task.scenario.push_back({"boats", ParameterType::Int, 1.0, 5.0, {}, 2.0});
    task.scenario.push_back({"wind", ParameterType::Float, 0.0, 25.0, {}, std::nullopt});
    task.scenario.push_back({"fog", ParameterType::Bool, 0.0, 0.0, {}, 1.0});
    task.scenario.push_back({"start", ParameterType::Enum, 0.0, 0.0, {"dock", "sea"}, 1.0});
    task.metrics.push_back({"distance", "distance", "", schema::MetricKind::Number});
    task.metrics.push_back({"arrived", "arrived", "", schema::MetricKind::Flag});
    return task;
}

/** @brief The document, once ppokit-run and the task take it. */
SettingsJson Good(SettingsJson document, std::string const& what)
{
    fs::path const file = Work() / "candidate.json";
    std::ofstream(file) << document.dump(2);
    std::string const problem = CurriculumFileProblem(file, Task());
    Check(problem.empty(), what + ": " + problem);
    return document;
}

std::string Names(SettingsJson const& document)
{
    std::string names;
    for (SettingsJson const& stage : document.at("stages")) names += (names.empty() ? "" : " ") + stage.at("name").get<std::string>();
    return names;
}

void Refused(std::function<void()> const& change, std::string const& word, std::string const& what)
{
    try
    {
        change();
    }
    catch (std::invalid_argument const& error)
    {
        Check(std::string(error.what()).find(word) != std::string::npos, what + ": " + error.what());
        return;
    }
    Check(false, what + " is accepted");
}

void FromNothing()
{
    SettingsJson const made = Good(NewCurriculum(Task()), "a new curriculum");
    SettingsJson const& stage = made.at("stages").at(0);
    Check(stage.at("payload") == SettingsJson::parse(R"({"boats": [2, 2], "wind": [0.0, 25.0], "fog": true, "start": "sea"})"),
        "its stage sets what the task has: " + stage.dump());
    Check(stage.at("promotion").at("metric") == "arrived", "it is passed on the first yes or no of the task");
    schema::TaskSchema silent = Task();
    silent.metrics.clear();
    Check(NewCurriculum(silent).at("stages").at(0).at("promotion").at("source") == "updates", "or on updates when the task measures none");
}

void StagesInOrder()
{
    SettingsJson document = NewCurriculum(Task());
    document = Good(AddStage(document, 0, Task()), "a stage added");
    document = Good(RenameStage(document, 0, "calm"), "a stage renamed");
    document = Good(CopyStage(document, 0), "a stage copied");
    Check(Names(document) == "calm calm_2 stage_2", "the copy is right after its stage: " + Names(document));
    document = Good(CopyStage(document, 1), "a copy copied");
    Check(Names(document) == "calm calm_2 calm_3 stage_2", "names stay apart: " + Names(document));
    document = Good(RemoveStage(document, 1), "a stage removed");
    document = Good(SetShares(document, 2, {1, 2, 4}), "shares of the last stage");
    Check(SharesOf(document, 2) == std::vector<std::uint32_t>{1, 2, 4} && SharesOf(document, 1).empty(), "shares are read by stage");
    document = Good(RenameStage(document, 0, "still"), "a replayed stage renamed");
    Check(SharesOf(document, 2) == std::vector<std::uint32_t>{1, 2, 4}, "its share follows its name");
    SettingsJson const copied = Good(CopyStage(document, 2), "a stage with shares copied");
    Check(SharesOf(copied, 3) == std::vector<std::uint32_t>{1, 2, 0, 4}, "the copy keeps its own share");
    SettingsJson const moved = Good(MoveStage(document, 2, 1), "a stage moved earlier");
    Check(Names(moved) == "still stage_2 calm_3" && SharesOf(moved, 1) == std::vector<std::uint32_t>{1, 4}, "the share of a stage that now comes later is gone");
    SettingsJson const first = Good(MoveStage(document, 2, 0), "a stage moved first");
    Check(!first.at("stages").at(0).contains("rehearsal_weights"), "the first stage has nothing to replay");
    SettingsJson const removed = Good(RemoveStage(document, 0), "a replayed stage removed");
    Check(SharesOf(removed, 1) == std::vector<std::uint32_t>{2, 4}, "its share goes with it");

    Refused([&] { RenameStage(document, 0, "stage_2"); }, "Another stage", "a name taken");
    Refused([&] { RenameStage(document, 0, " "); }, "needs a name", "an empty name");
    Refused([&] { RemoveStage(NewCurriculum(Task()), 0); }, "at least one stage", "no stage left");
    Refused([&] { SetShares(document, 2, {1, 1, 0}); }, "at least 1 block", "a stage that never trains itself");
    Refused([&] { SetRehearsal(document, {1, 20, false}); }, "out of 2", "every block replayed");
    Refused([&] { SetRehearsal(document, {4, 0, false}); }, "at least 1 update", "empty blocks");
}

void WhatAStageSetsAndAsks()
{
    SettingsJson document = NewCurriculum(Task());
    document = Good(SetStageValue(document, 0, "wind", nullptr), "a value removed");
    Check(!document.at("stages").at(0).at("payload").contains("wind"), "the game keeps its own");
    document = Good(SetStageValue(document, 0, "wind", 4.5), "a value alone");
    document = Good(SetStageValue(document, 0, "start", "dock"), "a name of the task");
    fs::path const file = Work() / "wrong.json";
    std::ofstream(file) << SetStageValue(document, 0, "start", "moon").dump();
    Check(CurriculumFileProblem(file, Task()).find("no such name") != std::string::npos, "a name the task does not have is refused");

    document["stages"][0]["promotion"]["window"] = 30;
    document = Good(PassOnEpisodes(document, 0, "arrived"), "episodes");
    Check(document["stages"][0]["promotion"]["window"] == 30, "the numbers of the rule stay");
    document = Good(PassOnEvaluation(document, 0, "check", ""), "an evaluation that passes");
    Check(!document["stages"][0]["promotion"].contains("threshold"), "nothing to reach but to pass");
    document = Good(PassOnEvaluation(document, 0, "check", "arrived.rate"), "a metric of an evaluation");
    Check(document["stages"][0]["promotion"]["threshold"] == 0.8, "a value to reach");
    document = Good(PassOnUpdates(document, 0), "updates");
    Check(StageMetrics(Task()) == std::vector<std::string>{"arrived"}, "a number passes no episode");
    document = Good(SetAutoAdvance(document, 0, false), "a stage that waits");
    Check(!SetAutoAdvance(document, 0, true).at("stages").at(0).contains("auto_advance"), "the usual is not written");

    document = Good(SetRehearsal(AddStage(document, 0, Task()), {4, 10, true}), "former stages replayed");
    Rehearsal const read = RehearsalOf(document);
    Check(read.everyBlocks == 4 && read.blockUpdates == 10 && read.fromRun, "as set");
    Check(!SetRehearsal(NewCurriculum(Task()), {}).contains("block_updates"), "nothing is written for nothing");
}

/** @brief What a saved value was says what is checked again, wherever its stage went. */
void AMovedStageIsNotAChange()
{
    SettingsJson saved = AddStage(NewCurriculum(Task()), 0, Task());
    saved["stages"][0]["payload"]["wind"] = 99.0;
    fs::path const file = Work() / "moved.json";
    std::ofstream(file) << MoveStage(saved, 0, 1).dump();
    Check(CurriculumFileProblem(file, Task(), &saved).empty(), "a value written by hand does not block a move");
    std::ofstream(file) << SetStageValue(saved, 1, "wind", 98.0).dump();
    Check(CurriculumFileProblem(file, Task(), &saved).find("allows 0 to 25") != std::string::npos, "a new one is checked");
}

std::string ReadText(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), {}};
}

void InAProject()
{
    fs::path const root = Work() / "ferry";
    fs::create_directories(root);
    std::string const before = "{\n  \"schema\": \"ppokit.project/1\",\n  \"name\": \"ferry\"\n}\n";
    std::ofstream(root / "project.json", std::ios::binary) << before;
    schema::Project project = schema::LoadProject(root);
    DeclareCurriculum(project, Task());
    Check(project.RunsCommonCurriculum() && project.externalCurriculum == "curriculum.json" && !project.externalCurriculumProgress.empty(), "the project follows it");
    Check(ReadText(root / "project.json").rfind(before.substr(0, before.size() - 3), 0) == 0, "project.json keeps its text: " + ReadText(root / "project.json"));
    Check(CurriculumFileProblem(root / "curriculum.json", Task()).empty(), "and ppokit-run reads it");

    // A file that is there is taken as it is.
    std::ofstream(root / "project.json", std::ios::binary) << before;
    std::string const mine = CopyStage(NewCurriculum(Task()), 0).dump();
    std::ofstream(root / "curriculum.json", std::ios::binary) << mine;
    project = schema::LoadProject(root);
    DeclareCurriculum(project, Task());
    Check(ReadText(root / "curriculum.json") == mine && project.RunsCommonCurriculum(), "a file already there is kept");
}

} // namespace

int main()
{
    fs::remove_all(Work());
    fs::create_directories(Work());
    try
    {
        FromNothing();
        StagesInOrder();
        WhatAStageSetsAndAsks();
        AMovedStageIsNotAChange();
        InAProject();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(Work());
    std::cout << (failures == 0 ? "curriculum stages: ok" : "curriculum stages: failed") << '\n';
    return failures == 0 ? 0 : 1;
}
