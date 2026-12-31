// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The unsaved changes of the evaluation suites: each edit is seen at once and its undo too,
 *        however often the page asks, and a save or a revert leaves nothing unsaved.
 */
#include "ppokit/editor/evaluation_document.hpp"

#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit::editor;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief Dirty, asked three times as a page does at each frame: one answer. */
bool Unsaved(EvaluationDocument const& document)
{
    bool const first = document.Dirty();
    Check(document.Dirty() == first && document.Dirty() == first, "the answer does not change from one frame to the next");
    return first;
}

void EachEditIsSeen(fs::path const& root)
{
    EvaluationDocument document(root / "eval", {});
    Check(!Unsaved(document), "a project without a suite has nothing unsaved");
    EditableSuite& added = document.Suite(document.Add());
    added.name = "landing";
    added.seedList = {3, 5, 9};
    added.duringTraining = true;
    added.goal = {{"mean_return", true, 2.0}};
    added.ranking = {{"mean_return", true}};
    Check(Unsaved(document), "a new suite is unsaved");
    std::string error;
    Check(document.Save(error) && !Unsaved(document), "a save leaves nothing unsaved: " + error);

    std::vector<std::pair<std::string, std::function<void(EditableSuite&)>>> const edits{
        {"the name", [](EditableSuite& suite) { suite.name = "other"; }},
        {"a seed of the list", [](EditableSuite& suite) { suite.seedList[1] = 6; }},
        {"the range of seeds", [](EditableSuite& suite) { suite.seedList.clear(); }},
        {"the episodes", [](EditableSuite& suite) { suite.episodesPerSeed = 4; }},
        {"the environment", [](EditableSuite& suite) { suite.campaignEnvironment = !suite.campaignEnvironment; }},
        {"the rhythm", [](EditableSuite& suite) { suite.everyUpdates = 25; }},
        {"the tests while it trains", [](EditableSuite& suite) { suite.duringTraining = false; }},
        {"the metric of a condition", [](EditableSuite& suite) { suite.gates[0].metric = "truncation_rate"; }},
        {"the side of a condition", [](EditableSuite& suite) { suite.gates[0].atLeast = false; }},
        {"the number of a condition", [](EditableSuite& suite) { suite.gates[0].threshold = 0.95; }},
        {"a condition more", [](EditableSuite& suite) { suite.gates.push_back({"mean_return", true, 1.0}); }},
        {"the goal", [](EditableSuite& suite) { suite.goal[0].threshold = 2.5; }},
        {"the metric that ranks", [](EditableSuite& suite) { suite.ranking[0].metric = "success_rate"; }},
        {"the order that ranks", [](EditableSuite& suite) { suite.ranking[0].higher = false; }},
    };
    EditableSuite const saved = document.Suites()[0];
    for (auto const& [what, edit] : edits)
    {
        edit(document.Suite(0));
        Check(Unsaved(document), "an edit of " + what + " is unsaved");
        document.Suite(0) = saved;
        Check(!Unsaved(document), "its undo leaves nothing unsaved: " + what);
    }
    // A seed of the range is not written while the suite has a list: nothing to save.
    document.Suite(0).firstSeed = 77;
    Check(!Unsaved(document), "what the file does not hold is not unsaved");

    document.Suite(0).gates[0].threshold = 0.0;
    Check(document.Save(error) && !Unsaved(document), "a second save: " + error);
    document.Suite(0).gates[0].threshold = -0.0;
    Check(Unsaved(document) == (document.Text(0) != EvaluationDocument(root / "eval", {}).Text(0)),
        "a number is compared as the file writes it");
    document.Revert();
    Check(!Unsaved(document) && document.Suites()[0].name == "landing", "a revert leaves nothing unsaved");

    document.Duplicate(0);
    Check(Unsaved(document), "a copy is unsaved");
    document.Remove(1);
    Check(!Unsaved(document), "without the copy, nothing is unsaved");
    document.Remove(0);
    Check(Unsaved(document), "a suite removed is unsaved");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_evaluation_changes";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        EachEditIsSeen(root);
    }
    catch (std::exception const& failure)
    {
        Check(false, std::string("unexpected exception: ") + failure.what());
    }
    fs::remove_all(root, ignored);
    if (failures == 0) std::cout << "evaluation changes checks passed\n";
    return failures == 0 ? 0 : 1;
}
