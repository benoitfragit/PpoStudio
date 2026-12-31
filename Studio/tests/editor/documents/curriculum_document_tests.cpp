// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file editor/tests/curriculum_document_tests.cpp
 * @brief The curriculum file edited in the Studio: which values may change, which new values
 *        are taken, what is refused before the file is written, what the progress saved with
 *        a training means for the next Train, and the stage line of the run page.
 */
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/curriculum_builder.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

using ppokit::editor::CurriculumEditProblem;
using ppokit::editor::CurriculumFileProblem;
using ppokit::editor::CurriculumResume;
using ppokit::editor::CurriculumValueEditable;
using ppokit::editor::SettingsJson;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The curriculum of the team template: two stages promoted on training episodes. */
SettingsJson TeamCurriculum()
{
    return SettingsJson::parse(R"({
        "schema": "ppokit.curriculum/1", "id": "team-size",
        "stages": [
            {"name": "pair", "payload": {"team_size": [2, 2], "wind": 0.5, "gusts": false, "start": "rolling"},
             "promotion": {"source": "episode", "metric": "success", "window": 50, "threshold": 0.8}},
            {"name": "trio", "payload": {"team_size": [3, 3]},
             "promotion": {"source": "episode", "metric": "success", "window": 50, "threshold": 0.8}},
            {"name": "long", "payload": {}, "promotion": {"source": "updates", "updates": 200}},
            {"name": "checked", "payload": {},
             "promotion": {"source": "evaluation", "suite": "validation", "metric": "success.rate", "threshold": 0.9}},
            {"name": "passed", "payload": {}, "promotion": {"source": "evaluation", "suite": "validation"}}
        ]})");
}

/** @brief A task that lets a stage set the team size, the wind, the gusts and the start. */
ppokit::schema::TaskSchema Task()
{
    using ppokit::schema::ParameterType;
    ppokit::schema::TaskSchema task;
    task.name = "team";
    task.scenario.push_back({"team_size", ParameterType::Int, 2.0, 3.0, {}, 3.0});
    task.scenario.push_back({"wind", ParameterType::Float, 0.0, 25.0, {}, 0.0});
    task.scenario.push_back({"gusts", ParameterType::Bool, 0.0, 0.0, {}, 0.0});
    task.scenario.push_back({"start", ParameterType::Enum, 0.0, 0.0, {"rolling", "airborne"}, 0.0});
    task.metrics.push_back({"success", "success", "", ppokit::schema::MetricKind::Flag});
    task.metrics.push_back({"covered", "covered", "", ppokit::schema::MetricKind::Number});
    return task;
}

/** @brief Writes a curriculum where CurriculumFileProblem reads it. */
std::filesystem::path Written(std::filesystem::path const& folder, SettingsJson const& curriculum)
{
    std::filesystem::create_directories(folder);
    std::filesystem::path const file = folder / "candidate.json";
    std::ofstream(file) << curriculum.dump(2) << '\n';
    return file;
}

void BuildingStages(std::filesystem::path const& folder)
{
    using namespace ppokit::editor;
    auto task = Task();
    auto plan = NewCurriculum(task);
    auto& first = plan.at("stages").at(0);
    Check(first["payload"] == SettingsJson::parse(R"({"team_size":[3,3],"wind":[0.0,0.0],"gusts":false,"start":"rolling"})")
            && first["promotion"]["metric"] == "success", "new stages start with declared task defaults");
    first["_note"] = "untouched";
    first["payload"]["opaque"] = {{"raw", SettingsJson::array({4, 2, "kept"})}};
    first["rehearsal_weights"] = {{"stage1", 3}};
    auto const initial = plan;
    auto refuse = [&](StageEdit edit, std::size_t selected, std::string const& name = "") {
        auto const before = plan;
        bool refused = false;
        try { ChangeStage(plan, selected, edit, task, name); }
        catch (std::exception const&) { refused = true; }
        Check(refused && plan == before, "invalid structural edit leaves no partial change");
    };
    refuse(StageEdit::Remove, 0);
    refuse(StageEdit::Rename, 0, "   ");
    refuse(StageEdit::Later, 0);
    Check(ChangeStage(plan, 0, StageEdit::Duplicate, task) == 1, "the duplicate is selected");
    auto const second = plan.at("stages").at(1);
    Check(second.at("payload") == initial.at("stages").at(0).at("payload") && second.at("_note") == "untouched"
            && second.at("name") == "stage1-2" && second.at("rehearsal_weights").at("stage1-2") == 3,
        "duplicate copies opaque data and rewires its self weight to the derived name");
    {
        auto longPlan = initial;
        std::string const prefix(252, 'x');
        ChangeStage(longPlan, 0, StageEdit::Rename, task, prefix + "\xE2\x82\xAC");
        ChangeStage(longPlan, 0, StageEdit::Duplicate, task);
        Check(longPlan["stages"][1]["name"] == prefix + "-2"
                && CurriculumFileProblem(Written(folder, longPlan), task).empty(),
            "a long duplicate name fits the rename field without splitting a UTF-8 character");
    }
    plan["stages"][1]["rehearsal_weights"]["stage1"] = 1;
    refuse(StageEdit::Rename, 0, "stage1-2");
    refuse(StageEdit::Earlier, 1);
    refuse(StageEdit::Later, 0);
    // Typing zero removes this dependency, without discarding the other weights.
    for (auto edit : {StageEdit::Earlier, StageEdit::Later})
    {
        auto moved = plan;
        moved["stages"][1]["rehearsal_weights"]["stage1"] = 0;
        auto expected = moved;
        expected["stages"][1]["rehearsal_weights"].erase("stage1");
        expected["stages"][0].swap(expected["stages"][1]);
        try
        {
            auto const selected = ChangeStage(moved, edit == StageEdit::Earlier ? 1 : 0, edit, task);
            Check(selected == (edit == StageEdit::Earlier ? 0U : 1U) && moved == expected
                    && CurriculumFileProblem(Written(folder, moved), task).empty(),
                "reordering removes only the unused reference that would point to a later stage");
        }
        catch (std::exception const& error)
        {
            Check(false, std::string("a zero rehearsal weight must allow reordering: ") + error.what());
        }
    }
    ChangeStage(plan, 0, StageEdit::Rename, task, "entry");
    Check(plan.at("stages")[1].at("rehearsal_weights").at("entry") == 1
            && plan.at("stages")[0].at("rehearsal_weights").at("entry") == 3, "rename rewires every weight");
    ChangeStage(plan, 1, StageEdit::Add, task);
    Check(ChangeStage(plan, 2, StageEdit::Earlier, task) == 1
            && ChangeStage(plan, 1, StageEdit::Later, task) == 2, "reorder and keep selection");
    ChangeStage(plan, 0, StageEdit::Remove, task);
    Check(!plan.at("stages")[0].at("rehearsal_weights").contains("entry")
            && CurriculumFileProblem(Written(folder, plan), task).empty(), "delete removes obsolete weights");
    plan["stages"][0]["payload"]["wind"] = 2.;
    ChangeStage(plan, 0, StageEdit::Add, task);
    Check(plan["stages"][1]["payload"]["wind"].is_number() && plan["stages"][1]["payload"]["team_size"].is_array(),
        "a new stage follows the current stage's scalar and range shapes");
    task.metrics.clear();
    Check(NewCurriculum(task).at("stages")[0].at("promotion").at("source") == "updates", "no flag: use updates");

    auto const root = folder / "create";
    std::filesystem::create_directories(root);
    ppokit::schema::Project project;
    project.name = "unit";
    project.root = root;
    project.program.executable = "ppokit-run";
    ppokit::schema::SaveProject(project);
    auto const manifest = TextsOnDisk({project.Manifest()});
    std::ofstream(root / "curriculum.json") << "unrelated";
    bool refused = false;
    try { CreateCurriculum(project, task, manifest); }
    catch (std::exception const&) { refused = true; }
    Check(refused && !project.HasDeclaredCurriculum() && manifest == TextsOnDisk({project.Manifest()})
            && TextsOnDisk({root / "curriculum.json"}).begin()->second == "unrelated", "creation never replaces a file");
    std::filesystem::remove(root / "curriculum.json");
    refused = false;
    try { CreateCurriculum(project, task, {}); }
    catch (std::exception const&) { refused = true; }
    Check(refused && !std::filesystem::exists(root / "curriculum.json"), "stale manifest refuses creation");
    for (std::string const file : {"", "different.json", "curriculum.json"})
    {
        std::string const flag = file.empty() ? "--no-curriculum" : "--curriculum";
        auto other = project;
        other.root = folder / (flag + file);
        std::filesystem::create_directories(other.root);
        other.program.train = ppokit::schema::ProjectCommandLine{"", {"train", "--project", "{project}", flag}};
        if (!file.empty()) other.program.train->arguments.push_back(file);
        ppokit::schema::SaveProject(other);
        auto const before = TextsOnDisk({other.Manifest()});
        refused = false;
        try { CreateCurriculum(other, task, before); }
        catch (std::exception const& error) { refused = std::string(error.what()).find(flag) != std::string::npos; }
        Check(refused && !other.HasDeclaredCurriculum() && before == TextsOnDisk({other.Manifest()})
                && !std::filesystem::exists(other.root / "curriculum.json"),
            "the project switch must control a new plan despite " + flag + " " + file);
    }
    CreateCurriculum(project, task, manifest);
    Check(ppokit::schema::LoadProject(root).RunsCommonCurriculum()
            && CurriculumFileProblem(root / project.externalCurriculum, task).empty(), "project reloads and trains the new plan");
}

void OnlyValuesOfStagesMayChange()
{
    SettingsJson const curriculum = TeamCurriculum();
    Check(ppokit::editor::IsCommonCurriculum(curriculum) && !ppokit::editor::IsCommonCurriculum(SettingsJson::parse(R"({"gates": []})"))
            && !ppokit::editor::IsCommonCurriculum(nullptr), "the common format is known by its schema");
    Check(CurriculumValueEditable(curriculum, "/stages/0/payload/team_size/0")
            && CurriculumValueEditable(curriculum, "/stages/0/payload/team_size/1")
            && CurriculumValueEditable(curriculum, "/stages/0/payload/wind")
            && CurriculumValueEditable(curriculum, "/stages/0/payload/gusts"),
        "the numbers and the switches a stage sets may change, also inside a list");
    Check(!CurriculumValueEditable(curriculum, "/stages/0/payload/start")
            && !CurriculumValueEditable(curriculum, "/stages/0/payload/team_size")
            && !CurriculumValueEditable(curriculum, "/stages/0/payload/absent")
            && !CurriculumValueEditable(curriculum, "/stages/0/name")
            && !CurriculumValueEditable(curriculum, "/stages/0/promotion/metric")
            && !CurriculumValueEditable(curriculum, "/stages/9/promotion/threshold")
            && !CurriculumValueEditable(curriculum, "/schema") && !CurriculumValueEditable(curriculum, "/id")
            && !CurriculumValueEditable(curriculum, "/stages/x/payload/wind") && !CurriculumValueEditable(curriculum, "stages"),
        "names, whole lists, absent values and the rest of the file do not");
    Check(CurriculumValueEditable(curriculum, "/stages/0/promotion/threshold")
            && CurriculumValueEditable(curriculum, "/stages/0/promotion/window")
            && !CurriculumValueEditable(curriculum, "/stages/0/promotion/updates"),
        "a stage promoted on episodes: the share that must succeed and the episodes counted");
    Check(CurriculumValueEditable(curriculum, "/stages/2/promotion/updates")
            && !CurriculumValueEditable(curriculum, "/stages/2/promotion/threshold")
            && !CurriculumValueEditable(curriculum, "/stages/2/promotion/window"),
        "a stage with an update budget: its updates");
    Check(CurriculumValueEditable(curriculum, "/stages/3/promotion/threshold")
            && !CurriculumValueEditable(curriculum, "/stages/3/promotion/window")
            && !CurriculumValueEditable(curriculum, "/stages/4/promotion/threshold"),
        "a stage promoted by an evaluation: the value its metric must reach, when it has a metric");
    SettingsJson gates = SettingsJson::parse(R"({"formatVersion": 2, "gates": [{"id": "a", "thresholdPercent": 80}],
        "stages": [{"payload": {"wind": 1}, "promotion": {"source": "episode", "threshold": 0.8}}]})");
    Check(!CurriculumValueEditable(gates, "/stages/0/payload/wind") && !CurriculumValueEditable(gates, "/stages/0/promotion/threshold"),
        "a file of another format is not edited by these rules");
}

void NewValuesAreChecked()
{
    SettingsJson const curriculum = TeamCurriculum();
    Check(CurriculumEditProblem(curriculum, "/stages/0/payload/team_size/0", 3U).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/payload/wind", 12.5).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/payload/wind", 12U).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/payload/gusts", true).empty(),
        "a number for a number, a switch for a switch");
    Check(CurriculumEditProblem(curriculum, "/stages/0/payload/team_size/0", 2.5) == "A whole number is expected."
            && CurriculumEditProblem(curriculum, "/stages/0/payload/gusts", 1U) == "On or off is expected."
            && CurriculumEditProblem(curriculum, "/stages/0/payload/wind", "strong") == "A number is expected."
            && CurriculumEditProblem(curriculum, "/stages/0/payload/wind", std::nan("")) == "A number is expected.",
        "a whole number stays whole, a switch a switch, a number finite");
    ppokit::schema::TaskSchema const task = Task();
    SettingsJson byHand = curriculum;
    byHand["stages"][0]["payload"]["wind"] = SettingsJson::parse("[1, 2]");
    byHand["stages"][0]["payload"]["windmills"] = 1U;
    Check(CurriculumEditProblem(byHand, "/stages/0/payload/wind/0", 1.5, &task).empty()
            && CurriculumEditProblem(byHand, "/stages/0/payload/team_size/0", 2.5, &task) == "A whole number is expected."
            && CurriculumEditProblem(byHand, "/stages/0/payload/windmills", 1.5, &task) == "A whole number is expected.",
        "a number that the task declares with decimals takes them, also written 1 by hand, and no other does");
    Check(CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 0.7).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 1.0).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 0.01).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 1.2)
                == "The share of episodes that must succeed is between 1 and 100 %."
            && !CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", -0.1).empty(),
        "the share of episodes that must succeed is between 1 and 100 %");
    Check(CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 0.0)
                == "The share of episodes that must succeed is between 1 and 100 %."
            && !CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 0U).empty()
            && !CurriculumEditProblem(curriculum, "/stages/0/promotion/threshold", 0.001).empty(),
        "a share of 0 would pass a stage on its first episode, whatever the agent does: it is never saved");
    Check(CurriculumEditProblem(curriculum, "/stages/0/promotion/window", 20U).empty()
            && CurriculumEditProblem(curriculum, "/stages/0/promotion/window", 0U) == "At least 1 episode is counted."
            && !CurriculumEditProblem(curriculum, "/stages/0/promotion/window", 2.5).empty()
            && CurriculumEditProblem(curriculum, "/stages/2/promotion/updates", 0U) == "At least 1 update is needed."
            && CurriculumEditProblem(curriculum, "/stages/2/promotion/updates", 10U).empty(),
        "at least one episode is counted, at least one update is needed");
    Check(CurriculumEditProblem(curriculum, "/stages/3/promotion/threshold", 3.5).empty()
            && CurriculumEditProblem(curriculum, "/stages/3/promotion/threshold", -1.0) == "The value to reach cannot be negative.",
        "the value an evaluation must reach is not a share: it only cannot be negative");
    Check(CurriculumEditProblem(curriculum, "/stages/0/name", 1U) == "This value is changed in the file.",
        "a value the Studio does not edit says where it is changed");
}

void FilesTrainingWouldRefuseAreNamed(std::filesystem::path const& folder)
{
    ppokit::schema::TaskSchema const task = Task();
    SettingsJson curriculum = TeamCurriculum();
    Check(CurriculumFileProblem(Written(folder, curriculum), task).empty(),
        "a curriculum ppokit-run reads, within what the task allows: " + CurriculumFileProblem(Written(folder, curriculum), task));

    // The reader and the engine of ppokit-run.
    SettingsJson refused = curriculum;
    refused["stages"][0]["promotion"]["window"] = 0;
    Check(CurriculumFileProblem(Written(folder, refused), task)
            == "ppokit-run would refuse this curriculum: invalid episode criterion of stage 'pair'.",
        "what the engine of ppokit-run refuses is said with its reason: " + CurriculumFileProblem(Written(folder, refused), task));
    refused = curriculum;
    refused["stages"][1]["name"] = "pair";
    Check(CurriculumFileProblem(Written(folder, refused), task).find("duplicate stage 'pair'") != std::string::npos,
        "two stages of the same name are refused as ppokit-run refuses them");
    refused = curriculum;
    refused["stages"][0].erase("promotion");
    Check(CurriculumFileProblem(Written(folder, refused), task).find("ppokit-run would refuse this curriculum: ") == 0,
        "a stage the reader of ppokit-run cannot read is refused");
    Check(CurriculumFileProblem(folder / "absent.json", task).find("ppokit-run would refuse this curriculum: ") == 0,
        "a file that is not there is refused");

    // What the task lets a stage set (task.json "scenario").
    refused = curriculum;
    refused["stages"][0]["payload"]["team_size"] = SettingsJson::parse("[2, 5]");
    Check(CurriculumFileProblem(Written(folder, refused), task) == "Stage 'pair' sets Team size from 2 to 5: the task allows 2 to 3.",
        "a value outside the range of the task is named with the range: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][0]["payload"]["team_size"] = SettingsJson::parse("[3, 2]");
    Check(CurriculumFileProblem(Written(folder, refused), task)
            == "Stage 'pair' sets Team size from 3 to 2: the first number cannot be above the second.",
        "a range written backwards is refused: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][0]["payload"]["team_size"] = 2.5;
    Check(CurriculumFileProblem(Written(folder, refused), task) == "Stage 'pair' sets Team size to 2.5: the task takes a whole number.",
        "a whole number is asked where the task has one: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][0]["payload"]["team_size"] = 3;
    refused["stages"][0]["payload"]["wind"] = 30.5;
    Check(CurriculumFileProblem(Written(folder, refused), task) == "Stage 'pair' sets Wind to 30.5: the task allows 0 to 25.",
        "one number is checked as a pair is: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][0]["payload"]["wind"] = "strong";
    Check(CurriculumFileProblem(Written(folder, refused), task) == "Stage 'pair' sets Wind to strong: the task takes a number.",
        "a text where the task has a number: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][0]["payload"]["wind"] = 3.0;
    refused["stages"][0]["payload"]["gusts"] = 1;
    Check(CurriculumFileProblem(Written(folder, refused), task) == "Stage 'pair' sets Gusts to 1: the task takes yes or no.",
        "a number where the task has a switch: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][0]["payload"]["gusts"] = true;
    refused["stages"][0]["payload"]["of_the_environment"] = 99;
    Check(CurriculumFileProblem(Written(folder, refused), task).empty(),
        "a value the task does not declare is left to the environment");

    // What ppokit-run counts the episodes of a stage with.
    refused = curriculum;
    refused["stages"][1]["promotion"]["metric"] = "succes";
    Check(CurriculumFileProblem(Written(folder, refused), task)
            == "Stage 'trio' counts the episodes where 'succes' holds, which the task does not measure (task.json \"metrics\").",
        "a metric the task does not have: " + CurriculumFileProblem(Written(folder, refused), task));
    refused["stages"][1]["promotion"]["metric"] = "covered";
    Check(CurriculumFileProblem(Written(folder, refused), task).find("the task measures it as a number") != std::string::npos,
        "a metric that is not a yes or no");
    refused["stages"][1]["promotion"]["metric"] = "success.rate";
    Check(CurriculumFileProblem(Written(folder, refused), task).empty(), "\"success.rate\" counts the flag \"success\", as ppokit-run reads it");
}

/** @brief The state ppokit-run publishes with a generation, around the state of a curriculum engine. */
std::string Published(std::string const& curriculumState, bool paused = false)
{
    SettingsJson state{{"schema", "ppokit.run-training-state/1"}, {"environment", ""}, {"curriculum", curriculumState}};
    if (paused) state["curriculum_paused_since"] = 3U;
    return state.dump();
}

void SavedProgressAndTheNextTrain(std::filesystem::path const& folder)
{
    using Kind = CurriculumResume::Kind;
    SettingsJson curriculum = TeamCurriculum();
    curriculum["stages"].erase(2);
    curriculum["stages"].erase(2);
    curriculum["stages"].erase(2);
    ppokit::runtime::OrchestrationPlan const plan = ppokit::runtime::LoadOrchestrationPlan(Written(folder, curriculum));
    ppokit::runtime::CurriculumEngine engine(plan);
    for (int episode = 0; episode < 50; ++episode) engine.RecordEpisode(true, true);
    engine.RecordEpisode(true, false);
    std::string const second = Published(engine.StateJson());

    CurriculumResume resume = ppokit::editor::ResumeOfCurriculum(plan, second);
    Check(resume.kind == Kind::Continues && resume.stage == "trio" && resume.index == 1,
        "progress saved for the plan as it is: the curriculum goes on at its stage");

    // The threshold of the second stage is lowered, as the Curriculum page does.
    SettingsJson edited = curriculum;
    edited["stages"][1]["promotion"]["threshold"] = 0.7;
    ppokit::runtime::OrchestrationPlan const changed = ppokit::runtime::LoadOrchestrationPlan(Written(folder, edited));
    resume = ppokit::editor::ResumeOfCurriculum(changed, second);
    Check(resume.kind == Kind::Changed && resume.stage == "trio" && resume.index == 1,
        "a changed plan: ppokit-run would refuse the progress; the stage it was at is still in the plan");
    edited["stages"][1]["name"] = "three";
    resume = ppokit::editor::ResumeOfCurriculum(ppokit::runtime::LoadOrchestrationPlan(Written(folder, edited)), second);
    Check(resume.kind == Kind::Changed && resume.stage == "pair" && resume.index == 0 && resume.count == 2,
        "a changed plan that no longer has the stage of the progress starts again at its first stage: " + resume.stage);

    for (int episode = 0; episode < 50; ++episode) engine.RecordEpisode(true, true);
    Check(engine.Completed(), "the engine of the test completed its plan");
    resume = ppokit::editor::ResumeOfCurriculum(plan, Published(engine.StateJson()));
    Check(resume.kind == Kind::Completed && resume.stage == "trio", "every stage passed: nothing is left to train");
    resume = ppokit::editor::ResumeOfCurriculum(changed, Published(engine.StateJson()));
    Check(resume.kind == Kind::Changed && resume.stage == "trio" && resume.index == 1 && !resume.pausedSince,
        "a plan changed after its completion starts its last stage again: " + resume.stage);

    // A stage appended to a completed curriculum is the one left to train.
    SettingsJson longer = curriculum;
    longer["stages"].push_back(SettingsJson::parse(R"({"name": "quartet", "payload": {"team_size": [4, 4]},
        "promotion": {"source": "episode", "metric": "success", "window": 50, "threshold": 0.8}})"));
    ppokit::runtime::OrchestrationPlan const appended = ppokit::runtime::LoadOrchestrationPlan(Written(folder, longer));
    resume = ppokit::editor::ResumeOfCurriculum(appended, Published(engine.StateJson()));
    Check(resume.kind == Kind::Changed && resume.stage == "quartet" && resume.index == 2 && resume.count == 3
            && resume.appended,
        "a stage appended to a completed curriculum: the training starts at the new one: " + resume.stage);
    Check(ppokit::editor::ResumeOfCurriculum(appended, second).stage == "trio"
            && !ppokit::editor::ResumeOfCurriculum(appended, second).appended,
        "appended while the last stage was not passed: that stage starts again");
    Check(ppokit::editor::ResumeOfCurriculumState(appended, engine.StateJson()).stage == "quartet"
            && ppokit::editor::ResumeOfCurriculumState(plan, engine.StateJson()).kind == Kind::Completed,
        "the same rule on the state of the engine alone, as ppokit-run applies it");

    // Progress kept while the curriculum was switched off is found again when it is switched on:
    // the same answers, so that a changed plan is said and a completed one starts nothing.
    resume = ppokit::editor::ResumeOfCurriculum(changed, Published(SettingsJson::parse(second).at("curriculum").get<std::string>(), true));
    Check(resume.kind == Kind::Changed && resume.stage == "trio" && resume.index == 1 && resume.pausedSince == 3U,
        "switched off, changed, switched on: the stage the training had reached starts again, and it is known");
    resume = ppokit::editor::ResumeOfCurriculum(plan, Published(engine.StateJson(), true));
    Check(resume.kind == Kind::Completed && resume.pausedSince == 3U,
        "completed, switched off, trained, switched on: still completed, nothing is left to train");
    resume = ppokit::editor::ResumeOfCurriculum(plan, Published(SettingsJson::parse(second).at("curriculum").get<std::string>(), true));
    Check(resume.kind == Kind::Continues && resume.stage == "trio" && resume.pausedSince == 3U,
        "switched off and on without a change: the curriculum goes on at its stage");
    Check(ppokit::editor::ResumeOfCurriculum(plan, R"({"schema": "ppokit.run-training-state/1", "environment": ""})").kind == Kind::None
            && ppokit::editor::ResumeOfCurriculum(plan, "a state of the environment alone").kind == Kind::None
            && ppokit::editor::ResumeOfCurriculum(plan, Published("not a state")).kind == Kind::None,
        "a training without curriculum progress, or a state this reader does not know, asks nothing");
}

/** @brief What is typed in the rule of a stage, and what the file keeps of it. */
void TypedRuleValues()
{
    using ppokit::editor::CurriculumRuleValue;
    SettingsJson const curriculum = TeamCurriculum();
    std::string const threshold = "/stages/0/promotion/threshold";
    Check(CurriculumRuleValue(curriculum, threshold, 99.9).dump() == "0.999" && CurriculumRuleValue(curriculum, threshold, 33.3).dump() == "0.333"
            && CurriculumRuleValue(curriculum, threshold, 80.0).dump() == "0.8" && CurriculumRuleValue(curriculum, threshold, 100.0).dump() == "1.0",
        "a percentage is saved as the share it reads, without the digits of a division: "
            + CurriculumRuleValue(curriculum, threshold, 99.9).dump());
    Check(CurriculumRuleValue(curriculum, threshold, 0.0).dump() == "0.01" && CurriculumRuleValue(curriculum, threshold, -5.0).dump() == "0.01"
            && CurriculumRuleValue(curriculum, threshold, 150.0).dump() == "1.0",
        "a share is kept between 1 and 100 %: 0 is never saved: " + CurriculumRuleValue(curriculum, threshold, 0.0).dump());
    Check(CurriculumRuleValue(curriculum, "/stages/0/promotion/window", 0.0).dump() == "1"
            && CurriculumRuleValue(curriculum, "/stages/0/promotion/window", 30.0).dump() == "30"
            && CurriculumRuleValue(curriculum, "/stages/2/promotion/updates", 0.0).dump() == "1",
        "at least 1 episode is counted and 1 update needed, as whole numbers");
    Check(CurriculumRuleValue(curriculum, "/stages/3/promotion/threshold", 3.5).dump() == "3.5"
            && CurriculumRuleValue(curriculum, "/stages/3/promotion/threshold", -1.0).dump() == "0.0",
        "the value an evaluation must reach is kept as typed, never negative");
    for (double typed : {0.0, 1.0, 33.3, 99.9, 100.0, 250.0})
    {
        Check(CurriculumEditProblem(curriculum, threshold, CurriculumRuleValue(curriculum, threshold, typed)).empty(),
            "what the page saves for " + std::to_string(typed) + " % is a value the file takes");
    }
}

/** @brief How the page shows the values a stage sets, from what task.json declares. */
void ShapeOfTheValuesOfAStage()
{
    using ppokit::editor::ShapeOfStageValue;
    ppokit::schema::TaskSchema const task = Task();
    ppokit::editor::StageValueShape shape = ShapeOfStageValue(task, "team_size", SettingsJson::parse("[2, 2]"));
    Check(shape.range && shape.allowed == "The task allows 2 to 3.",
        "two numbers of a parameter the task declares with a range: from, to, and what the task allows: " + shape.allowed);
    shape = ShapeOfStageValue(task, "wind", 0.5);
    Check(!shape.range && shape.allowed == "The task allows 0 to 25.", "one number of such a parameter is one field");
    Check(!ShapeOfStageValue(task, "gusts", true).range && ShapeOfStageValue(task, "gusts", true).allowed.empty()
            && !ShapeOfStageValue(task, "of_the_environment", SettingsJson::parse("[1, 2]")).range
            && ShapeOfStageValue(task, "of_the_environment", SettingsJson::parse("[1, 2]")).allowed.empty(),
        "a switch, or a list the task does not declare, is shown as written");
}

/** @brief A value written by hand, which the environment alone reads, never blocks the save of another. */
void OnlyWhatThePageChangedIsCompared(std::filesystem::path const& folder)
{
    ppokit::schema::TaskSchema const task = Task();
    // By hand: a list the environment reads its own way, written largest first.
    SettingsJson saved = TeamCurriculum();
    saved["stages"][0]["payload"]["team_size"] = SettingsJson::parse("[3, 2]");
    Check(!CurriculumFileProblem(Written(folder, saved), task).empty(), "checked whole, the file written by hand is refused");
    SettingsJson edited = saved;
    edited["stages"][1]["promotion"]["threshold"] = 0.7;
    Check(CurriculumFileProblem(Written(folder, edited), task, &saved).empty(),
        "the rule of another stage is saved beside it: " + CurriculumFileProblem(Written(folder, edited), task, &saved));
    edited["stages"][0]["payload"]["wind"] = 3.0;
    Check(CurriculumFileProblem(Written(folder, edited), task, &saved).empty(), "and another value of the same stage");
    edited["stages"][0]["payload"]["wind"] = 30.5;
    Check(CurriculumFileProblem(Written(folder, edited), task, &saved) == "Stage 'pair' sets Wind to 30.5: the task allows 0 to 25.",
        "a value the page changed is compared with the task: " + CurriculumFileProblem(Written(folder, edited), task, &saved));
    edited["stages"][0]["payload"]["wind"] = 3.0;
    edited["stages"][0]["payload"]["team_size"] = SettingsJson::parse("[3, 1]");
    Check(CurriculumFileProblem(Written(folder, edited), task, &saved) == "Stage 'pair' sets Team size from 3 to 1: the task allows 2 to 3.",
        "the value written by hand too, once the page changes it: " + CurriculumFileProblem(Written(folder, edited), task, &saved));
}

/** @brief The options of a train command that decide the curriculum themselves: the Studio then announces nothing. */
void OptionsThatChooseTheCurriculum()
{
    using ppokit::editor::TrainChoosesCurriculum;
    Check(!TrainChoosesCurriculum({"train", "--project", "p", "--updates", "3"})
            && !TrainChoosesCurriculum({"train", "--curriculum-stage", "trio"}),
        "a plain train command, or one that names a stage of the file, continues the curriculum of the file");
    for (char const* const option : {"--fresh", "--no-curriculum", "--curriculum", "--restart-curriculum", "--curriculum-last-stage",
             "--curriculum-threshold", "--curriculum-hostile-zones", "--curriculum-no-hostile-zones", "--curriculum-objective-layout"})
    {
        Check(TrainChoosesCurriculum({"train", "--project", "p", option, "x"}),
            std::string(option) + " runs another plan than the file, or continues nothing: nothing is announced for it");
    }
}

/** @brief What a Save answers, and what Train answers once every stage is passed. */
void WhatASaveAnswers()
{
    using ppokit::editor::CurriculumSavedText;
    CurriculumResume next;
    Check(CurriculumSavedText(next, {0}) == "Curriculum saved.", "no progress to start again: two words");
    next.kind = CurriculumResume::Kind::Continues;
    Check(CurriculumSavedText(next, {}) == "Curriculum saved.", "progress that still applies: two words");
    next.kind = CurriculumResume::Kind::Changed;
    next.stage = "trio";
    next.index = 1;
    next.count = 2;
    Check(CurriculumSavedText(next, {1}) == "Saved. Train restarts at stage 2 (trio).",
        "the stage the next Train trains, in one short line: " + CurriculumSavedText(next, {1}));
    Check(CurriculumSavedText(next, {0, 1})
            == "Saved. Train restarts at stage 2 (trio). To train stage 1 again: Launch settings > Start > From scratch.",
        "a change to a stage already passed says how to train it again: " + CurriculumSavedText(next, {0, 1}));
    Check(ppokit::editor::CurriculumRestartText(next) == "Train restarts at stage 2 (trio).", "the same without the save");
    Check(ppokit::editor::CurriculumRestartedText(next) == "The curriculum changed: stage 2 (trio) starts again with the trained agent.",
        "the same once Train started: " + ppokit::editor::CurriculumRestartedText(next));
    // A stage added after a completed curriculum was never trained: nothing restarts.
    CurriculumResume added = next;
    added.appended = true;
    Check(ppokit::editor::CurriculumRestartText(added) == "Train goes on at stage 2 (trio)."
            && ppokit::editor::CurriculumRestartedText(added)
                == "The curriculum has a new stage: training goes on at stage 2 (trio) with the trained agent.",
        "a new last stage goes on, it does not restart: " + ppokit::editor::CurriculumRestartedText(added));

    // Switching the curriculum on says what Train finds of the progress kept while it was off.
    using ppokit::editor::CurriculumSwitchedOnText;
    Check(CurriculumSwitchedOnText(next) == "Curriculum switched on. Train restarts at stage 2 (trio).",
        "changed while it was off: " + CurriculumSwitchedOnText(next));
    next.kind = CurriculumResume::Kind::Continues;
    Check(CurriculumSwitchedOnText(next) == "Curriculum switched on: Train continues at stage 2 (trio).",
        "as it was: " + CurriculumSwitchedOnText(next));
    next.kind = CurriculumResume::Kind::Completed;
    Check(CurriculumSwitchedOnText(next) == "Curriculum switched on: its stages are all passed. Change a stage to train further.",
        "every stage passed: " + CurriculumSwitchedOnText(next));
    Check(CurriculumSwitchedOnText({}) == "Curriculum switched on: Train follows its stages.", "no progress yet");
    next.kind = CurriculumResume::Kind::Changed;
    Check(std::string(ppokit::editor::CurriculumCompletedStatus)
            == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" to train further.",
        "what Train answers on a completed curriculum, on one line");
}

void StageLineOfARun()
{
    using ppokit::editor::CurriculumStageLine;
    std::vector<std::string> const stages{"pair", "trio"};
    Check(CurriculumStageLine(std::nullopt, "", 0, stages).empty() && CurriculumStageLine(std::nullopt, "other", 4, stages).empty(),
        "nothing is said before anything is known");
    Check(CurriculumStageLine(std::nullopt, "pair", 4, stages) == "Stage 1 of 2: pair",
        "before the first checkpoint the journal names the stage");

    SettingsJson status = SettingsJson::parse(R"({
        "schema": "ppokit.curriculum-status/1", "stage": "pair", "active_stage": "pair", "index": 0, "count": 2,
        "completed": false, "window": {"episodes": 31, "successes": 22}, "updates": {"stage_start": 0, "last": 10},
        "criterion": {"source": "episode", "threshold": 0.8, "window": 50, "metric": "success", "auto_advance": true}})");
    auto published = ppokit::editor::ReadCurriculumProgress(status);
    std::string const figures = "Stage 1 of 2: pair \xC2\xB7 71 % success, moves on at 80 %";
    Check(CurriculumStageLine(published, "pair", 10, stages) == figures && CurriculumStageLine(published, "pair", 14, stages) == figures
            && CurriculumStageLine(published, "", 0, stages) == figures,
        "the status gives the figures of the stage: " + CurriculumStageLine(published, "pair", 14, stages));
    Check(CurriculumStageLine(published, "trio", 14, stages) == "Stage 2 of 2: trio",
        "a stage reached since the last checkpoint is named at once");
    Check(CurriculumStageLine(published, "trio", 9, stages) == figures, "updates older than the status say nothing newer");

    status["stage"] = "trio";
    status["index"] = 1;
    published = ppokit::editor::ReadCurriculumProgress(status);
    Check(CurriculumStageLine(published, "pair", 14, stages).find("Stage 2 of 2: trio") == 0,
        "an earlier stage trained since is a rehearsal: the curriculum is still at its stage");
    status["completed"] = true;
    published = ppokit::editor::ReadCurriculumProgress(status);
    Check(CurriculumStageLine(published, "trio", 10, stages) == "Curriculum completed: all 2 stages passed",
        "a completed curriculum says so");
    Check(CurriculumStageLine(published, "trio", 12, stages) == "Stage 2 of 2: trio",
        "a completed curriculum that trains again was started again");
}

} // namespace

int main()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_curriculum_document_tests";
    std::error_code removed;
    std::filesystem::remove_all(folder, removed);
    BuildingStages(folder);
    OnlyValuesOfStagesMayChange();
    NewValuesAreChecked();
    FilesTrainingWouldRefuseAreNamed(folder);
    SavedProgressAndTheNextTrain(folder);
    TypedRuleValues();
    ShapeOfTheValuesOfAStage();
    OnlyWhatThePageChangedIsCompared(folder);
    OptionsThatChooseTheCurriculum();
    WhatASaveAnswers();
    StageLineOfARun();
    std::filesystem::remove_all(folder, removed);
    if (failures != 0)
    {
        std::cerr << failures << " PPOKit curriculum document test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit curriculum document tests passed\n";
    return EXIT_SUCCESS;
}
