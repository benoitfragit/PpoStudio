// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief A task typed from nothing: the task.json it becomes, and what each entry is refused for before it is written.
 */
#include "ppokit/editor/task_draft.hpp"

#include "ppokit/schema/task_codegen.hpp"

#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ppokit;
using editor::TaskSection;
using schema::ActionHead;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The message `action` throws; empty when it throws nothing. */
std::string Refusal(std::function<void()> const& action)
{
    try
    {
        action();
        return {};
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
}

/** @brief A ship that flies to a target. */
editor::TaskDraft Ship()
{
    return {{{"ship", {"x", "y", "angle"}}, {"target", {"x", "y"}}}, {{"goal", 1.0}, {"fuel_used", -0.1}},
        {{"move", ActionHead::Gaussian, {"thrust", "turn"}, 3}, {"fire", ActionHead::Bernoulli, {"fire"}, 3},
            {"gear", ActionHead::Categorical, {}, 4}}};
}

/** @brief Names typed one after the other, with commas or spaces. */
void NamesAreSplit()
{
    using Names = std::vector<std::string>;
    Check(editor::NamesIn("x, y, angle") == Names{"x", "y", "angle"}, "commas separate the names");
    Check(editor::NamesIn("  x y;angle ,, ") == Names{"x", "y", "angle"}, "so do spaces and semicolons, and none is empty");
    Check(editor::NamesIn("").empty() && editor::NamesIn(" , ").empty(), "nothing typed is no name");
}

/** @brief Every entry is in task.json with its name, in the order it was typed. */
void ADraftBecomesATask()
{
    std::string const expected = R"({
  "schema": "ppokit.task/1",
  "name": "lander",
  "namespace": "lander_game",
  "observation": {
    "ship": { "fields": ["ship_x", "ship_y", "angle"] },
    "target": { "fields": ["target_x", "target_y"] }
  },
  "actions": {
    "move": { "head": "gaussian", "names": ["thrust", "turn"], "bounds": [-1, 1], "map": "clip" },
    "fire": { "head": "bernoulli", "names": ["fire"] },
    "gear": { "head": "categorical", "names": ["gear"], "categories": 4 }
  },
  "rewards": {
    "goal": { "label": "Goal", "weight": 1.0 },
    "fuel_used": { "label": "Fuel used", "weight": -0.1 }
  },
  "metrics": {
    "success": { "kind": "flag" }
  }
}
)";
    std::string const text = editor::DraftTaskText(Ship(), "lander");
    Check(text == expected, "the draft is written as it was typed:\n" + text);
    schema::TaskSchema const task = schema::ParseTaskSchema(text, "task.json");
    Check(task.observation.size == 5 && task.actions.size() == 3 && task.rewards.size() == 2, "and the schema reads it back");
}

/** @brief A value has the name of its entry in front only where another entry has the same. */
void SharedValuesTakeTheNameOfTheirEntry()
{
    editor::TaskDraft draft = Ship();
    draft.actions = {{"left", ActionHead::Gaussian, {"power", "pitch"}, 3}, {"right", ActionHead::Bernoulli, {"power"}, 3}};
    std::string text = editor::DraftTaskText(draft, "lander");
    Check(text.find(R"("names": ["left_power", "pitch"])") != std::string::npos && text.find(R"("names": ["right_power"])") != std::string::npos,
        "two actions share a value: " + text);
    // The generated C++ writes both of them Speed.
    draft.observations = {{"car", {"speed"}}, {"wind", {"Speed"}}};
    text = editor::DraftTaskText(draft, "lander");
    Check(text.find("car_speed") != std::string::npos && text.find("wind_Speed") != std::string::npos,
        "a capital letter does not make another name: " + text);
}

/** @brief What one entry of the ship is refused for, once `change` was made to the draft. */
void RefusedEntry(TaskSection section, std::size_t row, std::function<void(editor::TaskDraft&)> const& change, std::string const& expected)
{
    editor::TaskDraft draft = Ship();
    change(draft);
    std::string const problem = editor::EntryProblem(draft, section, row);
    Check(problem == expected, "expected [" + expected + "], got [" + problem + "]");
    Check(Refusal([&] { (void)editor::DraftTaskText(draft, "lander"); }) == expected, "the task is refused for the same reason: " + expected);
}

void EntriesAreChecked()
{
    editor::TaskDraft const ship = Ship();
    for (std::size_t row = 0; row < 2; ++row)
        Check(editor::EntryProblem(ship, TaskSection::Observation, row).empty() && editor::EntryProblem(ship, TaskSection::Reward, row).empty(),
            "nothing is wrong with the ship");
    for (std::size_t row = 0; row < 3; ++row) Check(editor::EntryProblem(ship, TaskSection::Action, row).empty(), "nor with what it can do");

    constexpr TaskSection Observation = TaskSection::Observation;
    RefusedEntry(Observation, 1, [](auto& draft) { draft.observations[1].name.clear(); }, "Give it a name.");
    RefusedEntry(Observation, 1, [](auto& draft) { draft.observations[1].name = "2nd"; }, "Start the name with a letter.");
    RefusedEntry(Observation, 0, [](auto& draft) { draft.observations[1].name = "Ship"; }, "This name is already used.");
    RefusedEntry(Observation, 1, [](auto& draft) { draft.observations[1].values.clear(); }, "Name its values, such as x, y.");
    RefusedEntry(Observation, 1, [](auto& draft) { draft.observations[1].values = {"_x"}; }, "Start each value with a letter.");
    RefusedEntry(Observation, 0, [](auto& draft) { draft.observations[0].values = {"x", "y", "X"}; }, "'X' is there twice.");
    RefusedEntry(Observation, 0, [](auto& draft) {
        draft.observations[0].values.clear();
        for (int value = 0; value <= 1000; ++value) draft.observations[0].values.push_back("v" + std::to_string(value));
    }, "Keep at most 1000 values.");
    RefusedEntry(Observation, 1, [](auto& draft) { draft.observations[1].name = "size"; }, "Choose another name: 'size' is reserved.");
    // The headers of the project define them: its C++ would not compile.
    RefusedEntry(Observation, 1, [](auto& draft) { draft.observations[1].values = {"x", "NAN"}; }, "Choose another name: 'NAN' is reserved.");
    RefusedEntry(TaskSection::Reward, 1, [](auto& draft) { draft.rewards[1].name = "EOF"; }, "Choose another name: 'EOF' is reserved.");

    RefusedEntry(TaskSection::Reward, 0, [](auto& draft) { draft.rewards[0].name.clear(); }, "Give it a name.");
    RefusedEntry(TaskSection::Reward, 0, [](auto& draft) { draft.rewards[1].name = "goal"; }, "This name is already used.");
    RefusedEntry(TaskSection::Reward, 1, [](auto& draft) { draft.rewards[1].weight = std::numeric_limits<double>::infinity(); }, "Type a number.");

    constexpr TaskSection Action = TaskSection::Action;
    RefusedEntry(Action, 0, [](auto& draft) { draft.actions[0].values.clear(); }, "Name what it sets, such as x, y.");
    RefusedEntry(Action, 1, [](auto& draft) { draft.actions[1].values.clear(); }, "Name what it sets, such as x, y.");
    RefusedEntry(Action, 2, [](auto& draft) { draft.actions[2].choices = 1; }, "Between 2 and 1000 choices.");
    RefusedEntry(Action, 2, [](auto& draft) { draft.actions[2].choices = 1001; }, "Between 2 and 1000 choices.");
}

/** @brief The words the generated C++ keeps for itself: the one to change is named, and a value is looked at as it is written. */
void ReservedWordsAreNamed()
{
    auto const enemies = [](editor::TaskDraft& draft) { draft.observations[1] = {"enemies", {"near", "count"}}; };
    RefusedEntry(TaskSection::Observation, 1, enemies, "Choose another name: 'count' is reserved.");
    RefusedEntry(TaskSection::Action, 0, [](auto& draft) { draft.actions[0].values = {"thrust", "count"}; }, "Choose another name: 'count' is reserved.");
    RefusedEntry(TaskSection::Action, 2, [](auto& draft) { draft.actions[2].name = "size"; }, "Choose another name: 'size' is reserved.");
    editor::TaskDraft draft = Ship();
    enemies(draft);
    draft.observations.push_back({"allies", {"count"}});
    Check(editor::EntryProblem(draft, TaskSection::Observation, 1).empty() && editor::EntryProblem(draft, TaskSection::Observation, 2).empty(),
        "beside another count it is written enemies_count: " + editor::EntryProblem(draft, TaskSection::Observation, 1));
    std::string const text = editor::DraftTaskText(draft, "lander");
    Check(text.find(R"(["near", "enemies_count"])") != std::string::npos && text.find(R"(["allies_count"])") != std::string::npos, "both are in the task: " + text);
}

/** @brief The x of ship is written ship_x beside another x: a third value may already have this name. */
void NamesThatMeetOnceWritten()
{
    auto const observations = [](editor::TaskDraft& draft) { draft.observations.push_back({"radar", {"ship_x"}}); };
    RefusedEntry(TaskSection::Observation, 0, observations, "'ship_x' is already used.");
    editor::TaskDraft draft = Ship();
    observations(draft);
    Check(editor::EntryProblem(draft, TaskSection::Observation, 1).empty(), "the target has nothing to do with it");
    Check(editor::EntryProblem(draft, TaskSection::Observation, 2) == "'ship_x' is already used.", "either of the two can be renamed");
    RefusedEntry(TaskSection::Action, 0, [](auto& changed) {
        changed.actions = {{"move", ActionHead::Gaussian, {"x"}, 3}, {"look", ActionHead::Gaussian, {"x"}, 3}, {"move_x", ActionHead::Categorical, {}, 3}};
    }, "'move_x' is already used.");
}

void ATaskHasEachOfTheThree()
{
    editor::TaskDraft draft;
    auto const refusal = [&draft] { return Refusal([&draft] { (void)editor::DraftTaskText(draft, "lander"); }); };
    Check(refusal() == "Add an observation first.", "a task without observations is refused");
    draft.observations = Ship().observations;
    Check(refusal() == "Add a reward first.", "then one without rewards");
    draft.rewards = Ship().rewards;
    Check(refusal() == "Add an action first.", "then one without actions");
    draft.actions = Ship().actions;
    Check(refusal().empty(), "the three of them make a task");
}

} // namespace

int main()
{
    try
    {
        NamesAreSplit();
        ADraftBecomesATask();
        SharedValuesTakeTheNameOfTheirEntry();
        EntriesAreChecked();
        ReservedWordsAreNamed();
        NamesThatMeetOnceWritten();
        ATaskHasEachOfTheThree();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0)
    {
        std::cerr << failures << " task draft check(s) failed\n";
        return 1;
    }
    std::cout << "task draft checks passed\n";
    return 0;
}
