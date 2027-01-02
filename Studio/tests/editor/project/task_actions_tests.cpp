// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Changing the kind of an action of task.json (ppokit/editor/task_actions.hpp): the
 *        group is rewritten for its new head, the rest of the file is kept, the result is a
 *        task ppokit-run accepts, and the task shapes change (former checkpoints no longer fit).
 */
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/task_edit.hpp"
#include "ppokit/editor/task_rewards.hpp"

#include "ppokit/runtime/publication.hpp"
#include "ppokit/graph/policy_layout.hpp"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppokit::editor::ActionKind;
using ppokit::editor::WithActionKind;
using ppokit::schema::ActionHead;
using Json = nlohmann::ordered_json;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief True when `call` throws a std::exception whose message contains `expected`. */
template<typename Call>
bool Throws(Call&& call, std::string const& expected)
{
    try
    {
        call();
    }
    catch (std::exception const& error)
    {
        bool const matches = std::string(error.what()).find(expected) != std::string::npos;
        if (!matches)
        {
            std::cerr << "  message was: " << error.what() << '\n';
        }
        return matches;
    }
    return false;
}

/** @brief A task with a continuous group of two components and an on/off group. */
std::string const Task = R"({
  "schema": "ppokit.task/1",
  "name": "landing",
  "observation": { "state": { "fields": ["x", "v"] } },
  "actions": {
    "controls": { "head": "gaussian", "names": ["elevator", "throttle"], "bounds": [-1, 1], "map": "clip" },
    "gear": { "head": "bernoulli", "on_zero": true, "names": ["gear"] }
  },
  "rewards": { "Path": { "weight": 4.0 }, "Crash": {} }
})";

Json Action(std::string const& text, std::string const& group)
{
    return Json::parse(text).at("actions").at(group);
}

std::string Read(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void Write(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

/** @brief Each kind keeps only the keys its head accepts, and the result is a valid task. */
void ChangesTheGroup()
{
    // On/off becomes continuous: "on_zero" goes, the bounds of every project come.
    std::string const continuous = WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Gaussian});
    Json const gear = Action(continuous, "gear");
    Check(gear.at("head") == "gaussian" && !gear.contains("on_zero") && gear.at("bounds") == Json::array({-1.0, 1.0})
            && gear.at("map") == "clip" && gear.at("names") == Json::array({"gear"}),
        "an on/off action becomes continuous, clipped to [-1, 1], with its component names");

    // Continuous becomes on/off: bounds and mapping go.
    std::string const onOff = WithActionKind(Task, "task.json", "controls", ActionKind{ActionHead::Bernoulli});
    Json const controls = Action(onOff, "controls");
    Check(controls.at("head") == "bernoulli" && !controls.contains("bounds") && !controls.contains("map")
            && controls.at("names").size() == 2,
        "a continuous action becomes on/off without bounds or mapping");

    // On/off becomes a choice among three, then a choice among four, then continuous again.
    std::string const choice = WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Categorical, 3});
    Check(Action(choice, "gear").at("head") == "categorical" && Action(choice, "gear").at("categories") == 3
            && !Action(choice, "gear").contains("on_zero"),
        "an on/off action becomes a choice among the categories asked for");
    std::string const wider = WithActionKind(choice, "task.json", "gear", ActionKind{ActionHead::Categorical, 4});
    Check(Action(wider, "gear").at("categories") == 4, "the number of categories of a choice can be changed");
    std::string const back = WithActionKind(wider, "task.json", "gear", ActionKind{ActionHead::Gaussian});
    Check(!Action(back, "gear").contains("categories"), "a choice that becomes continuous loses its categories");

    // The rest of the file is untouched, in the order of the file.
    Json const before = Json::parse(Task);
    Json after = Json::parse(continuous);
    Check(after.at("actions").at("controls") == before.at("actions").at("controls")
            && after.at("rewards") == before.at("rewards") && after.at("observation") == before.at("observation")
            && after.begin().key() == "schema" && std::next(after.at("actions").begin()).key() == "gear",
        "the other groups and sections of task.json are kept, in the order of the file");

    // The task shapes change: a checkpoint saved for the former kind no longer fits.
    auto const formerShapes = ppokit::schema::ShapeHash(ppokit::schema::ParseTaskSchema(Task, "task.json"));
    auto const newShapes = ppokit::schema::ShapeHash(ppokit::schema::ParseTaskSchema(continuous, "task.json"));
    Check(formerShapes != newShapes, "changing the kind of an action changes the shape hash of the task");
}

/** @brief Nothing is rewritten for the kind a group already has; what the parser refuses is not returned. */
void RefusesAndNoOps()
{
    Check(WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Bernoulli}) == Task
            && WithActionKind(Task, "task.json", "controls", ActionKind{ActionHead::Gaussian}) == Task,
        "the kind a group already has leaves the text as it is, byte for byte");
    Check(Throws([] { WithActionKind(Task, "task.json", "flaps", ActionKind{ActionHead::Bernoulli}); },
              "no action group 'flaps'"),
        "an unknown group is refused");
    Check(Throws([] { WithActionKind(Task, "task.json", "gear", ActionKind{ActionHead::Categorical, 1}); }, "categories"),
        "a choice with fewer than 2 categories is refused by the task parser");
    Check(Throws([] { WithActionKind("not json", "task.json", "gear", ActionKind{}); }, "no action group"),
        "a text that is not a task is refused");
}

/** @brief The project's file is rewritten once, whole; its saved models are listed for the confirmation. */
void SavesInTheProject(fs::path const& root)
{
    ppokit::schema::Project project;
    project.root = root;
    Write(project.Task(), Task);
    Check(ppokit::editor::ModelsBoundToTask(project).empty(), "a project without saved models has none to warn about");
    Write(project.LatestCheckpoint(), "training");
    Write(project.Policy(), "policy");
    Write(project.Checkpoints() / "best" / "policy.ppokit", "best policy");
    Write(project.Checkpoints() / "best" / "training.ppokit", "best training");
    Write(project.Checkpoints() / "best" / "validation.json", "{}");
    Write(project.Checkpoints() / "metrics.jsonl", "journal");
    auto const models = ppokit::editor::ModelsBoundToTask(project);
    Check(models.size() == 4, "the latest checkpoint and policy and the two files of the BEST are bound to the task");

    ppokit::editor::SaveActionKind(project, "gear", ActionKind{ActionHead::Gaussian});
    ppokit::schema::TaskSchema const saved = ppokit::schema::LoadTaskSchema(project.Task());
    bool continuous = false;
    for (ppokit::schema::ActionGroup const& group : saved.actions)
    {
        continuous = continuous || (group.name == "gear" && group.head == ActionHead::Gaussian
            && ppokit::editor::ActionKindOf(group).head == ActionHead::Gaussian);
    }
    Check(continuous, "the saved task.json is read back with the new kind");
    std::size_t files = 0;
    for (auto const& entry : fs::directory_iterator(root))
    {
        files += entry.is_regular_file() ? 1U : 0U;
    }
    Check(files == 1, "task.json is replaced whole, leaving no temporary file");

    std::string const text = Read(project.Task());
    Check(Throws([&] { ppokit::editor::SaveActionKind(project, "flaps", ActionKind{}); }, "no action group")
            && Read(project.Task()) == text,
        "a refused change leaves task.json as it was");
    ppokit::editor::SaveActionKind(project, "gear", ActionKind{ActionHead::Gaussian});
    Check(Read(project.Task()) == text, "saving the kind a group already has does not rewrite the file");
    Check(std::string(ppokit::editor::ActionKindLabel(ActionHead::Gaussian)) == "continuous"
            && std::string(ppokit::editor::ActionKindLabel(ActionHead::Bernoulli)) == "on/off"
            && std::string(ppokit::editor::ActionKindLabel(ActionHead::Categorical)) == "choice",
        "each kind has its label");
}

/** @brief Exercise each tab through a real save and reopen, including a rename between two other entries. */
void EditTaskAndReopen(fs::path const& folder)
{
    using namespace ppokit::editor;
    ppokit::schema::Project project;
    project.root = folder;
    auto const file = project.Task();
    auto const load = [&] { return ppokit::schema::LoadTaskSchema(file); };
    auto const save = [&](TaskEdit const& edit) { SaveTaskEdit(project, Read(file), edit); };
    for (auto section : {TaskSection::Observation, TaskSection::Action, TaskSection::Reward})
    {
        Write(file, Task);
        auto const key = section == TaskSection::Observation ? "observation" : section == TaskSection::Action ? "actions" : "rewards";
        auto const entries = [&] { return Json::parse(Read(file)).at(key); };
        auto const original = entries();
        auto const add = EditTaskEntry(load(), section);
        Check(ChangesTaskContract(add), "adding an entry changes the task contract");
        save(add);
        auto const more = EditTaskEntry(load(), section);
        save(more);
        auto edit = EditTaskEntry(load(), section, add.name);
        edit.name = "renamed";
        if (section == TaskSection::Reward)
        {
            edit.label = "Height held";
            edit.weight = 2.5;
        }
        else
        {
            edit.names.push_back(UnusedTaskField(load(), edit));
            Check(edit.names.size() == 2 && edit.names[0] != edit.names[1], "the added field or component starts with an unused name");
            save(edit);
            edit = EditTaskEntry(load(), section, edit.name);
            edit.names = {"heading", "pitch"};
        }
        save(edit);
        auto const changed = entries();
        Check(changed.size() == original.size() + 2 && std::next(changed.begin(), original.size()).key() == edit.name
                && std::prev(changed.end()).key() == more.name && !changed.contains(add.name),
            "add at the end and rename in place");
        auto const& value = changed.at(edit.name);
        Check(section == TaskSection::Reward ? value.at("label") == edit.label && value.at("weight") == edit.weight
                : value.at(section == TaskSection::Observation ? "fields" : "names") == Json(edit.names),
            "saved values survive reopening");
        auto remove = EditTaskEntry(load(), section, edit.name);
        remove.remove = true;
        save(remove);
        remove = EditTaskEntry(load(), section, more.name);
        remove.remove = true;
        save(remove);
        Check(entries() == original, "deleting both additions preserves every original entry in order");
    }
}

/** @brief A set with a named mask, a masked choice and a control enabled by a named observation. */
std::string const Linked = R"({
    "schema":"ppokit.task/1", "name":"approach",
    "observation":{
        "state":{"fields":["airspeed","height"],"convention":"relative"},
        "available":{"size":3},
        "tracks":{"set":{"capacity":2,"fields":["bearing","visible"],"mask":"visible"},"normalize":"running"}
    },
    "actions":{
        "controls":{"head":"gaussian","names":["throttle","rudder"],"map":"tanh",
                    "active":{"rudder":{"when":"airspeed","above":0.1}}},
        "target":{"head":"categorical","size":1,"categories":3,"mask":"available"},
        "gear":{"head":"bernoulli","names":["gear"],"on_zero":true}
    },
    "rewards":{"Distance":{"potential":true},"Landing":{}}
})";

/** @brief The team observation checkbox changes only the normalizer, including after reopening. */
void TeamNormalizationAndReopen(fs::path const& folder)
{
    using namespace ppokit::editor;
    using namespace ppokit::schema;
    Project project;
    project.root = folder;
    auto team = Json::parse(Linked);
    team["agents"] = {{"min", 1}, {"max", 2}};
    auto const file = project.Task();
    Write(file, team.dump());
    auto const original = LoadTaskSchema(file);
    auto const checkbox = [&](std::string const& name) { return TeamRunningNormalization(LoadTaskSchema(file), Read(file), name); };
    Check(!TeamRunningNormalization(ParseTaskSchema(Linked, "task.json"), Linked, "state")
            && !checkbox("available") && checkbox("state") == false && checkbox("tracks") == true,
        "only team observations that are not action masks can use automatic normalization");
    auto edit = EditTaskEntry(original, TaskSection::Observation, "state");
    edit.runningNormalization = checkbox("state");
    Check(WithTaskEdit(Read(file), edit) == team.dump(), "untouched checkbox preserves an absent key byte for byte");
    edit.runningNormalization = true;
    SaveTaskEdit(project, Read(file), edit);
    auto const changed = LoadTaskSchema(file);
    Check(checkbox("state") == true && SemanticHash(changed) == SemanticHash(original)
            && NormalizationHash(changed) != NormalizationHash(original),
        "reopening reads running statistics, changes model identity and keeps the environment contract");
    edit = EditTaskEntry(changed, TaskSection::Observation, "state");
    edit.runningNormalization = false;
    SaveTaskEdit(project, Read(file), edit);
    Check(Json::parse(Read(file)) == team, "switching off restores the original task and keeps set masks");
    for (auto const& settings : {Json{{"mode", "fixed"}, {"center", 0}, {"scale", 2}},
             Json{{"mode", "running"}, {"exclude", {"airspeed"}}, {"clip", 3}}})
    {
        team["observation"]["state"]["normalize"] = settings;
        Write(file, team.dump());
        auto other = EditTaskEntry(LoadTaskSchema(file), TaskSection::Observation, "state");
        Check(!checkbox("state") && WithTaskEdit(Read(file), other) == team.dump(),
            "a simple switch never replaces custom settings");
        other.runningNormalization = false;
        Check(Throws([&] { SaveTaskEdit(project, Read(file), other); }, "normalization") && Read(file) == team.dump(),
            "an ineligible draft cannot erase custom settings");
    }
}

void PreservesTaskDetails()
{
    using namespace ppokit::editor;
    auto const task = ppokit::schema::ParseTaskSchema(Linked, "task.json");
    auto const before = Json::parse(Linked);
    auto const apply = [](TaskEdit const& change) { return Json::parse(WithTaskEdit(Linked, change)); };
    for (auto const& group : task.observation.groups)
        Check(WithTaskEdit(Linked, EditTaskEntry(task, TaskSection::Observation, group.name)) == Linked,
            "an unchanged observation preserves every byte");
    for (auto const& group : task.actions)
        Check(WithTaskEdit(Linked, EditTaskEntry(task, TaskSection::Action, group.name)) == Linked,
            "an unchanged action preserves counts and omitted keys byte for byte");
    for (auto const& channel : task.rewards)
        Check(WithTaskEdit(Linked, EditTaskEntry(task, TaskSection::Reward, channel.name)) == Linked,
            "an unchanged reward does not materialize implicit labels or weights");

    // Already valid large layouts must round-trip even when new input is limited by the editor.
    std::string const large = R"({"schema":"ppokit.task/1","name":"video","observation":{"image":{"size":6220800}},
        "actions":{"select":{"head":"categorical","names":["pixel"],"categories":1048577}},"rewards":{"Score":{}}})";
    auto const video = ppokit::schema::ParseTaskSchema(large, "task.json");
    Check(WithTaskEdit(large, EditTaskEntry(video, TaskSection::Observation, "image")) == large
            && WithTaskEdit(large, EditTaskEntry(video, TaskSection::Action, "select")) == large,
        "an unchanged large image or choice keeps its original bytes");

    auto set = EditTaskEntry(task, TaskSection::Observation, "tracks");
    set.capacity = 4;
    set.names[0] = "range";
    auto expected = before;
    expected["observation"]["tracks"]["set"]["capacity"] = 4;
    expected["observation"]["tracks"]["set"]["fields"][0] = "range";
    Check(apply(set) == expected, "edit one field and capacity without touching normalization, mask or other groups");
    auto count = EditTaskEntry(task, TaskSection::Observation);
    count.names.clear();
    count.features = 7;
    Check(apply(count).at("observation").at(count.name) == Json{{"size", 7}}, "a flat anonymous group uses size");
    count.isSet = true;
    count.capacity = 2;
    Check(apply(count).at("observation").at(count.name).at("set") == Json{{"capacity", 2}, {"features", 7}, {"mask", "last"}},
        "a new counted set keeps its capacity and width and uses its last value for presence");

    auto control = EditTaskEntry(task, TaskSection::Action, "controls");
    control.names[0] = "power";
    expected = before;
    expected["actions"]["controls"]["names"][0] = "power";
    Check(apply(control) == expected, "one component changes without adding bounds or dropping map and active");
    control.lower = -2.0;
    control.upper = 3.0;
    auto const continuous = apply(control).at("actions").at("controls");
    Check(continuous.at("bounds") == Json::array({-2, 3}) && continuous.at("map") == "tanh",
        "continuous bounds can be changed independently of mapping");
    control.kind = {ActionHead::Bernoulli};
    auto const toggle = apply(control).at("actions").at("controls");
    Check(toggle.at("head") == "bernoulli" && !toggle.contains("bounds") && !toggle.contains("map")
            && toggle.at("active") == continuous.at("active"), "a switch keeps its activity and loses continuous settings");
    control.kind = {ActionHead::Categorical, 4};
    auto const choice = apply(control).at("actions").at("controls");
    Check(choice.at("categories") == 4 && !choice.contains("bounds") && !choice.contains("map"),
        "a choice only keeps settings valid for a categorical group");
    auto gear = EditTaskEntry(task, TaskSection::Action, "gear");
    gear.name = "landingGear";
    Check(apply(gear).at("actions").at(gear.name) == before.at("actions").at("gear"), "a switch keeps on_zero");
    auto target = EditTaskEntry(task, TaskSection::Action, "target");
    target.name = "aim";
    Check(apply(target).at("actions").at(target.name) == before.at("actions").at("target"),
        "renaming a counted choice keeps size and mask");

    auto reward = EditTaskEntry(task, TaskSection::Reward, "Distance");
    reward.label = "Distance to go";
    auto const labeled = apply(reward).at("rewards").at("Distance");
    Check(labeled.at("potential") == true && !labeled.contains("weight") && !ChangesTaskContract(reward),
        "a display name preserves implicit weight and potential shaping");
    auto rename = EditTaskEntry(task, TaskSection::Reward, "Landing");
    rename.name = "Touchdown";
    Check(apply(rename).at("rewards").at("Touchdown").value("label", "") == "Landing",
        "changing only the project ID keeps the display name shown in the editor");
    reward.weight = -0.5;
    auto const saved = ppokit::schema::ParseTaskSchema(WithTaskEdit(Linked, reward), "task.json");
    Check(!ChangesTaskContract(reward) && saved.shapeHash == task.shapeHash && saved.rewards[0].weight == -0.5
            && saved.rewards[0].potential, "a new weight preserves the model contract");
}

void SetPresenceAndFieldReferences()
{
    using namespace ppokit;
    using namespace ppokit::editor;
    auto const parse = [](std::string const& text) { return schema::ParseTaskSchema(text, "task.json"); };
    auto const checkPresence = [](schema::TaskSchema const& task, std::size_t present) {
        auto const& group = task.observation.groups.back();
        graph::InputSlice slice;
        slice.offset = group.offset;
        slice.shape = graph::Shape::Set(group.capacity, group.features);
        slice.maskFeature = group.maskFeature;
        graph::InputBinder binder({slice}, task.observation.size);
        std::vector<float> values(task.observation.size, 0.F);
        values[group.offset + present] = 1.F;
        values[group.offset + 2 * group.features - 1] = present + 1 == group.features ? 0.F : 1.F;
        auto const flags = binder.Bind(values.data())[0].mask;
        Check(flags[0] == 1 && flags[1] == 0, "presence must follow the same field on both tracks");
    };

    auto create = EditTaskEntry(parse(Task), TaskSection::Observation);
    create.isSet = true;
    create.capacity = 2;
    create.names = {"present", "speed"};
    create.presenceField = 0;
    checkPresence(parse(WithTaskEdit(Task, create)), 0);
    create.presenceField.reset();
    create.names.clear();
    create.features = 3;
    checkPresence(parse(WithTaskEdit(Task, create)), 2);

    Json source = Json::parse(Linked);
    auto& set = source["observation"]["tracks"]["set"];
    set["fields"] = {"bearing", "speed", "present"};
    set["mask"] = "last";
    auto const before = source.dump();
    auto tracks = EditTaskEntry(parse(before), TaskSection::Observation, "tracks");
    auto selected = tracks;
    selected.presenceField = 2;
    Check(WithTaskEdit(before, selected) == before, "showing the current presence field preserves the original mask");
    selected.presenceField = 0;
    checkPresence(parse(WithTaskEdit(before, selected)), 0);
    selected.presenceField = selected.names.size();
    Check(Throws([&] { WithTaskEdit(before, selected); }, "presence"), "an invalid selection is refused");
    tracks.names.push_back("distance");
    checkPresence(parse(WithTaskEdit(before, tracks)), 2);
    tracks.names = {"bearing", "speed"};
    Check(Throws([&] { WithTaskEdit(before, tracks); }, "present"), "removing the presence field is refused");

    set["fields"] = {"bearing", "present", "speed", "range"};
    set["mask"] = 1;
    source["observation"]["tracks"]["normalize"] = {{"mode", "running"}, {"exclude", {2}}};
    auto const indexed = source.dump();
    tracks = EditTaskEntry(parse(indexed), TaskSection::Observation, "tracks");
    tracks.RemoveName(0);
    auto const changed = parse(WithTaskEdit(indexed, tracks));
    checkPresence(changed, 0);
    auto const& skipped = changed.observation.groups.back().normalization.excluded;
    Check(skipped.at(1) && !skipped.at(2), "the speed exclusion moves with speed, not range");
    tracks = EditTaskEntry(parse(indexed), TaskSection::Observation, "tracks");
    tracks.RemoveName(2);
    Check(Throws([&] { WithTaskEdit(indexed, tracks); }, "speed"), "removing an excluded field is refused");

    set.erase("mask");
    auto const unmasked = source.dump();
    auto const untouched = EditTaskEntry(parse(unmasked), TaskSection::Observation, "tracks");
    Check(WithTaskEdit(unmasked, untouched) == unmasked, "existing maskless sets are not migrated");
}

void PerFieldNormalization()
{
    using namespace ppokit::editor;
    Json source = Json::parse(Task);
    auto& settings = source["observation"]["state"]["normalize"];
    settings = {{"mode", "fixed"}, {"center", {1000, 20}}, {"scale", {100, 2}}};
    auto const before = source.dump();
    auto state = EditTaskEntry(ppokit::schema::ParseTaskSchema(before, "task.json"), TaskSection::Observation, "state");
    state.names = {"v", "range"};
    Check(Throws([&] { WithTaskEdit(before, state); }, "normalization"),
        "deleting x and appending range cannot silently give v the settings for x");
    state.names = {"distance", "v"};
    Check(Json::parse(WithTaskEdit(before, state)).at("observation").at("state").at("normalize") == settings,
        "an in-place rename keeps the per-field settings");
    settings["center"] = 0;
    state.names.push_back("range");
    Check(Throws([&] { WithTaskEdit(source.dump(), state); }, "normalization"), "a scale array alone fixes the width");
    settings["scale"] = 1;
    Check(Json::parse(WithTaskEdit(source.dump(), state)).at("observation").at("state").at("fields") == Json(state.names),
        "shared normalization still allows adding a field");
}

void RenameLinkedRows()
{
    using namespace ppokit::editor;
    Json source = Json::parse(Linked);
    source["observation"]["state"]["normalize"] = {{"mode", "running"}, {"exclude", {"airspeed", 1}}};
    source["actions"]["gear"]["active"]["gear"] = {{"when", "airspeed"}, {"at_most", 0.4}};
    auto const before = source.dump();
    auto const task = ppokit::schema::ParseTaskSchema(before, "task.json");
    auto state = EditTaskEntry(task, TaskSection::Observation, "state");
    state.names = {"speed", "altitude"};
    auto expected = source;
    expected["observation"]["state"]["fields"] = state.names;
    expected["observation"]["state"]["normalize"]["exclude"] = {"speed", 1};
    expected["actions"]["controls"]["active"]["rudder"]["when"] = "speed";
    expected["actions"]["gear"]["active"]["gear"]["when"] = "speed";
    Check(Json::parse(WithTaskEdit(before, state)) == expected,
        "an observation rename preserves both activation conditions and named and indexed exclusions");

    auto action = EditTaskEntry(task, TaskSection::Action, "controls");
    action.names[1] = "yaw";
    expected = source;
    expected["actions"]["controls"]["names"] = action.names;
    auto& active = expected["actions"]["controls"]["active"];
    active = {{"yaw", {{"when", "airspeed"}, {"above", 0.1}}}};
    Check(Json::parse(WithTaskEdit(before, action)) == expected, "the activation rule follows the renamed component");
    action.RemoveName(1);
    action.names.push_back("yaw");
    Check(Throws([&] { WithTaskEdit(before, action); }, "rudder"),
        "deleting and adding a component cannot transfer an activation rule");

    auto tracks = EditTaskEntry(task, TaskSection::Observation, "tracks");
    tracks.names[0] = "speed";
    source["observation"]["tracks"]["normalize"] = {{"mode", "running"}, {"exclude", {"bearing"}}};
    auto const changed = Json::parse(WithTaskEdit(source.dump(), tracks));
    Check(changed.at("observation").at("tracks").at("normalize").at("exclude") == Json::array({"speed"})
            && changed.at("actions") == source.at("actions"), "a set rename changes only its own exclusions");
}

void RejectsInvalidTaskEdits()
{
    using namespace ppokit::editor;
    auto const task = ppokit::schema::ParseTaskSchema(Linked, "task.json");
    auto const refuses = [&](TaskEdit const& edit) { return Throws([&] { WithTaskEdit(Linked, edit); }, ""); };
    auto state = EditTaskEntry(task, TaskSection::Observation, "state");
    state.RemoveName(0);
    Check(Throws([&] { WithTaskEdit(Linked, state); }, "controls"), "an active condition cannot lose its named observation");
    state = EditTaskEntry(task, TaskSection::Observation, "state");
    state.names = {"airspeed", "airspeed"};
    Check(refuses(state), "duplicate fields are refused");
    auto set = EditTaskEntry(task, TaskSection::Observation, "tracks");
    set.capacity = 0;
    Check(refuses(set), "capacity must be positive");
    set.capacity = std::numeric_limits<std::size_t>::max();
    Check(refuses(set), "capacity times field count must be representable");
    set.capacity = 2;
    set.names.pop_back();
    Check(refuses(set), "a named presence mask cannot be removed");
    auto flags = EditTaskEntry(task, TaskSection::Observation, "available");
    flags.name = "renamed";
    Check(refuses(flags), "a mask must still name a group");
    flags.name = flags.original;
    flags.features = 2;
    Check(refuses(flags), "the mask length must still match all choices");

    auto action = EditTaskEntry(task, TaskSection::Action, "controls");
    action.lower = action.upper;
    Check(refuses(action), "bounds must be ordered");
    action.lower = -std::numeric_limits<double>::infinity();
    Check(refuses(action), "bounds must be finite");
    action.lower = -1;
    action.kind = {ActionHead::Categorical, 1};
    Check(refuses(action), "one choice is not enough");
    action.kind.categories = std::numeric_limits<std::size_t>::max();
    Check(refuses(action), "the choice layout must fit before computing the number of logits");
    action.kind = {ActionHead::Bernoulli};
    action.names = {"throttle"};
    Check(refuses(action), "an active condition cannot lose its component");
    action.names = {"rudder", "gear"};
    Check(refuses(action), "component names are unique across groups");
    auto reward = EditTaskEntry(task, TaskSection::Reward, "Distance");
    reward.weight = std::numeric_limits<double>::quiet_NaN();
    Check(refuses(reward), "reward weight must be finite");
    reward.weight = 1;
    reward.name = "count";
    Check(refuses(reward) && !WithTaskEdit(Linked, reward, false).empty(),
        "C++ rejects a generated reserved name, a Python environment has no such restriction");

    std::string const one = R"({"schema":"ppokit.task/1","name":"game","observation":{"input":{"size":1}},
        "actions":{"jump":{"head":"bernoulli","names":["jump"]}},"rewards":{"Score":{}}})";
    auto const minimal = ppokit::schema::ParseTaskSchema(one, "task.json");
    for (auto section : {TaskSection::Observation, TaskSection::Action, TaskSection::Reward})
    {
        auto const name = section == TaskSection::Observation ? "input" : section == TaskSection::Action ? "jump" : "Score";
        auto duplicate = EditTaskEntry(minimal, section);
        duplicate.name = name;
        Check(Throws([&] { WithTaskEdit(one, duplicate); }, "already used"), "cannot add over an existing entry");
        auto last = EditTaskEntry(minimal, section, name);
        last.remove = true;
        Check(Throws([&] { WithTaskEdit(one, last); }, ""), "cannot delete the last required entry");
    }
}

void ProtectsTaskOnDisk(fs::path const& folder)
{
    using namespace ppokit::editor;
    ppokit::schema::Project project;
    project.root = folder;
    project.program.executable = "ppokit-run";
    project.program.train.emplace();
    auto const file = project.Task();
    Write(file, Linked);
    auto const task = ppokit::schema::LoadTaskSchema(file);
    auto const stamp = fs::last_write_time(file);
    Write(project.Manifest(), R"({"task":"task.json"})");
    auto const manifest = TextsOnDisk({project.Manifest()});
    CheckTaskProject(project, manifest);
    Write(project.Manifest(), R"({"task":"other.json"})");
    Check(Throws([&] { CheckTaskProject(project, manifest); }, "project changed") && Read(file) == Linked,
        "an open editor cannot apply a draft to the previous project");
    fs::remove(project.Manifest());
    auto edit = EditTaskEntry(task, TaskSection::Reward, "Landing");
    SaveTaskEdit(project, Linked, edit);
    Check(Read(file) == Linked && fs::last_write_time(file) == stamp, "accept without changes does not rewrite task.json");
    edit.weight = 3;
    auto external = Linked;
    external.replace(external.find("approach"), 8, "external");
    Write(file, external);
    fs::last_write_time(file, stamp);
    Check(Throws([&] { SaveTaskEdit(project, Linked, edit); }, "changed on disk") && Read(file) == external,
        "an external edit wins even at identical timestamp and length");

    Check(Throws([&] { SaveActionMap(project, {"controls"}, "clip", &Linked); }, "changed on disk")
            && Throws([&] { SaveActionKind(project, "gear", ActionKind{ActionHead::Gaussian}, &Linked); }, "changed on disk")
            && Throws([&] { SaveRewardWeight(project, "Landing", 3, &Linked); }, "changed on disk")
            && Read(file) == external, "inline edits cannot overwrite an external change either");

    Write(file, Linked);
    Write(project.LatestCheckpoint(), "saved model");
    auto const waiting = project.Checkpoints() / "reward_weights.json";
    Write(waiting / "occupied", "protected");
    Check(Throws([&] { SaveTaskEdit(project, Linked, edit); }, "") && Read(file) == Linked
            && Read(waiting / "occupied") == "protected", "failure writing a pending weight leaves the original intact");
    fs::remove_all(waiting);
#if !defined(_WIN32)
    // The marker can be written but the task itself cannot. Administrators may still have write access.
    auto const permissions = fs::status(folder).permissions();
    fs::permissions(folder, fs::perms::owner_read | fs::perms::owner_exec);
    if (!std::ofstream(folder / "probe"))
        Check(Throws([&] { SaveTaskEdit(project, Linked, edit); }, "") && Read(file) == Linked && !fs::exists(waiting),
            "a failed replacement also rolls back the pending weight");
    fs::permissions(folder, permissions);
#endif
    Write(folder / "task.json.bak", "user file");
    SaveTaskEdit(project, Linked, edit);
    auto const saved = ppokit::schema::LoadTaskSchema(file);
    Check(saved.rewards.at(1).weight == 3 && Json::parse(Read(waiting)) == Json::array({"Landing"})
            && Read(project.LatestCheckpoint()) == "saved model" && Read(folder / "task.json.bak") == "user file",
        "only the requested weight waits for resume and existing user files survive");
}

void CustomGameAndTrainer(fs::path const& folder)
{
    using namespace ppokit;
    schema::Project project;
    project.root = folder;
    project.program.executable = "ppokit-run";
    project.program.train.emplace().executable = "own_trainer";
    auto doc = Json::parse(Task);
    doc["observation"]["size"] = {{"fields", {"altitude"}}};
    Write(project.Task(), doc.dump());
    Write(project.LatestCheckpoint(), "saved model");
    editor::SaveActionMap(project, {"controls"}, "tanh");
    editor::SaveActionKind(project, "gear", {ActionHead::Gaussian});
    auto const before = Read(project.Task());
    auto const task = schema::LoadTaskSchema(project.Task());
    Check(editor::ActionMapOf(before, "controls") == "tanh" && task.actions.at(1).head == ActionHead::Gaussian,
        "an external game without a native library accepts a group named size");
    auto reward = editor::EditTaskEntry(task, editor::TaskSection::Reward, "Path");
    reward.weight = 2.5;
    editor::SaveTaskEdit(project, before, reward);
    auto const waiting = project.Checkpoints() / "reward_weights.json";
    Check(schema::LoadTaskSchema(project.Task()).rewards.at(0).weight == 2.5 && !fs::exists(waiting)
            && Read(project.LatestCheckpoint()) == "saved model", "an external trainer does not queue a runner weight");
    Write(waiting, R"(["Crash"])");
    editor::SaveRewardWeight(project, "Path", 3);
    Check(Read(waiting) == R"(["Crash"])", "an existing runner queue is also left untouched");

    project.environmentLibrary = "game.py";
    Check(!editor::TaskUsesCppLayout(project), "a Python game needs no C++ layout");
    project.environmentLibrary = "runtime/game";
    Check(Throws([&] { editor::SaveActionMap(project, {"controls"}, "clip"); }, "reserved"),
        "a native game still checks reserved names");
}

#if !defined(_WIN32)
void UnlistedParent(fs::path const& parent)
{
    ppokit::schema::Project project;
    project.root = parent / "game";
    Write(project.Task(), Task);
    auto const original = fs::status(parent).permissions();
    fs::permissions(parent, fs::perms::owner_exec);
    try
    {
        ppokit::editor::SaveRewardWeight(project, "Path", 2);
    }
    catch (...)
    {
        fs::permissions(parent, original);
        throw;
    }
    fs::permissions(parent, original);
    Check(ppokit::schema::LoadTaskSchema(project.Task()).rewards.at(0).weight == 2,
        "writing a game does not require listing its parent directory");
}
#endif

/** @brief A weight changed in task.json waits for the next training, which takes it once. */
void RewardWeightsWaitForATraining(fs::path const& folder)
{
    using namespace ppokit;
    fs::create_directories(folder);
    schema::Project project;
    project.root = folder;
    project.program.executable = "ppokit-run";
    project.program.train.emplace();
    std::ofstream(project.Task(), std::ios::binary) << R"({"schema": "ppokit.task/1", "name": "game", "namespace": "game",
        "observation": {"ball": {"fields": ["x"]}}, "actions": {"move": {"head": "bernoulli", "names": ["go"]}},
        "rewards": {"Hit": {"label": "Ball returned", "weight": 1.0}, "Miss": {"weight": 0.5}, "Time": {"label": "Time"}}})";
    auto const task = [&] { return schema::LoadTaskSchema(project.Task()); };
    auto const given = [&](bool fresh) {
        auto const file = editor::WriteRewardWeightsForTraining(project, task(), fresh);
        if (!file) return Json();
        std::ifstream stream(*file);
        return Json::parse(stream);
    };
    // A checkpoint with these weights, as ppokit-run publishes it.
    auto const train = [&](std::vector<double> const& weights) {
        runtime::PublishGeneration(project, 1, "{}", weights, [](fs::path const& learner, fs::path const& policy) {
            std::ofstream(learner) << "learner";
            std::ofstream(policy) << "policy";
        });
        editor::RewardWeightsTaken(project);
    };
    auto const changes = [&](bool fresh = false) { return editor::RewardWeightChanges(project, task(), fresh); };
    Check(changes().empty() && given(false).is_null() && given(true) == Json({{"Hit", 1.0}, {"Miss", 0.5}}),
        "without a checkpoint nothing differs, and a training from zero takes the weights the file declares: " + given(true).dump());
    train({1.0, 0.5, 1.0});
    auto const before = Read(project.Task());
    editor::SaveRewardWeight(project, "Hit", 1.0);
    Check(Read(project.Task()) == before && !fs::exists(project.Checkpoints() / "reward_weights.json"),
        "entering an unchanged weight already in use leaves no pending file");
    Check(changes().empty() && given(false).is_null(), "a resumed training with the weights of the file is given nothing");
    editor::SaveRewardWeight(project, "Hit", 2.0);
    Check(changes().size() == 1 && changes()[0].label == "Ball returned" && changes()[0].trained == 1.0
            && changes()[0].wanted == 2.0 && changes()[0].taken,
        "the changed weight waits, with its label and the one in force");
    Check(given(false) == Json{{"Hit", 2.0}}, "a resumed training takes the changed weight only: " + given(false).dump());
    editor::SaveRewardWeight(project, "Hit", 1.0);
    Check(changes().empty(), "a change undone before Train leaves nothing to take");
    editor::SaveRewardWeight(project, "Hit", 2.0);
    train({2.0, 3.0, 1.0});
    Check(changes().size() == 1 && changes()[0].channel == "Miss" && !changes()[0].taken && given(false).is_null(),
        "a weight changed live is kept by the next training, and shown");
    Check(changes(true).at(0).taken && given(true).at("Miss") == 0.5, "a training from zero takes the one of the file");
    editor::SaveRewardWeight(project, "Miss", 0.5);
    Check(given(false) == Json{{"Miss", 0.5}}, "typing the weight of the file again gives it to the training");
    auto const implicit = Read(project.Task());
    train({2.0, 0.5F, 4.0});
    editor::SaveRewardWeight(project, "Time", 1.0);
    Check(given(true).at("Time") == 1.0 && given(false) == Json{{"Time", 1.0}},
        "entering 1 in the row overrides the library on a fresh training and the live weight on resume");

    Write(project.Task(), implicit);
    train({2.0, 0.5F, 4.0});
    auto draft = editor::EditTaskEntry(task(), editor::TaskSection::Reward, "Time");
    draft.label = "Elapsed time";
    editor::SaveTaskEdit(project, implicit, draft);
    Check(!given(true).contains("Time") && given(false).is_null(), "a label edit leaves the library weight implicit");
    draft.weightEdited = true;
    editor::SaveTaskEdit(project, Read(project.Task()), draft);
    Check(given(true).at("Time") == 1.0 && given(false) == Json{{"Time", 1.0}},
        "explicitly entering 1 in the dialog overrides both the library and the checkpoint");
    train({2.0, 0.5F, 1.0});
    for (std::string const& wrong : {std::string("Nope"), std::string("Hit")})
    {
        std::string error;
        try
        {
            editor::SaveRewardWeight(project, wrong, wrong == "Hit" ? std::numeric_limits<double>::infinity() : 1.0);
        }
        catch (std::exception const& refused)
        {
            error = refused.what();
        }
        Check(error.find("'" + wrong + "'") != std::string::npos && task().rewards[0].weight == 2.0,
            "an unknown reward or an infinite weight is refused, and the file kept: " + error);
    }
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path()
        / ("ppokit_task_actions_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try
    {
        ChangesTheGroup();
        RefusesAndNoOps();
        SavesInTheProject(root);
        EditTaskAndReopen(root / "edit");
        TeamNormalizationAndReopen(root / "team");
        PreservesTaskDetails();
        SetPresenceAndFieldReferences();
        PerFieldNormalization();
        RenameLinkedRows();
        RejectsInvalidTaskEdits();
        CustomGameAndTrainer(root / "custom");
#if !defined(_WIN32)
        UnlistedParent(root / "shared");
#endif
        ProtectsTaskOnDisk(root / "conflicts");
        RewardWeightsWaitForATraining(root / "rewards");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures != 0)
    {
        std::cerr << failures << " task action check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit task action tests passed\n";
    return EXIT_SUCCESS;
}
