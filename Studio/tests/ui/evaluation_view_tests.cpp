// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Evaluation page, run headless: suites read with the task's metrics, added from
 *        the page, edited, refused when ppokit-run would refuse them, saved (and renamed);
 *        results and settings, the rules as sentences, the campaigns of a journal (latest
 *        first, the missed condition in plain words, the BEST marked) and "Evaluate now".
 */
#include "evaluation_view.hpp"
#include "competition_panel.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppokit::studio::EvaluationView;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief Set by Frame when "Evaluate now" was clicked in the frame. */
bool evaluateAsked = false;

/** @brief Draws one frame of the page; returns its text, as ImGui logs it. */
std::string Frame(EvaluationView& view, ppokit::runtime::RunLog const* journal, std::string const& whyNot = {})
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("evaluation", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(2);
    evaluateAsked = view.Draw(journal, whyNot.empty(), whyNot) || evaluateAsked;
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
void Click(EvaluationView& view, ppokit::runtime::RunLog const* journal, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view, journal);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view, journal);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view, journal);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(view, journal);
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

std::vector<ppokit::schema::EpisodeMetric> LandingMetrics()
{
    std::string const task = R"({ "schema": "ppokit.task/1", "name": "landing",
      "observation": { "state": { "fields": ["x"] } },
      "actions": { "move": { "head": "gaussian", "names": ["dx"] } },
      "rewards": { "R": {} },
      "metrics": { "stopped": { "kind": "flag" }, "stop_m": { "kind": "number", "unit": "m" } } })";
    return ppokit::schema::ParseTaskSchema(task, "task.json").metrics;
}

/** @brief A save that stops half way says why, and the next one goes on: the files already written are of this page. */
void ASaveStoppedHalfWay(fs::path const& folder)
{
    fs::remove_all(folder);
    EvaluationView view(folder, folder / "checkpoints", LandingMetrics());
    std::size_t const first = view.Document().Add();
    view.Document().Suite(first).name = "a_first";
    std::size_t const second = view.Document().Add();
    view.Document().Suite(second).name = "b_second";
    // A folder has the name of the second file: it cannot be written.
    fs::create_directories(folder / "b_second.json");
    std::ofstream(folder / "b_second.json" / "kept.txt") << "mine";
    Check(!view.Save() && fs::exists(folder / "a_first.json") && view.Dirty() && view.Status().find("changed on disk") == std::string::npos,
        "a file that cannot be written is the reason given: " + view.Status());
    fs::remove_all(folder / "b_second.json");
    Check(view.Save() && fs::exists(folder / "b_second.json") && !view.Dirty(), "the next save writes the rest: " + view.Status());
}

/** @brief The names of the suite files of a folder, sorted. */
std::vector<std::string> SuiteFiles(fs::path const& folder)
{
    std::vector<std::string> names;
    for (fs::directory_entry const& entry : fs::directory_iterator(folder)) names.push_back(entry.path().filename().u8string());
    std::sort(names.begin(), names.end());
    return names;
}

/** @brief A suite renamed by the case of its letters keeps its file, on a disk that ignores the case as on one that does not. */
void RenamedByItsCaseOnly(fs::path const& folder)
{
    fs::remove_all(folder);
    ppokit::editor::EvaluationDocument document(folder, LandingMetrics());
    std::string error;
    document.Suite(document.Add()).name = "validation";
    document.Suite(document.Add()).name = "other";
    Check(document.Save(error), "two suites are saved: " + error);
    document.Suite(0).name = "Validation";
    std::size_t const added = document.Add();
    std::string proposed = document.Suites()[added].name;
    proposed.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(proposed.front())));
    document.Suite(added).name = proposed;
    std::string const next = document.Suites()[document.Add()].name;
    Check(next.substr(1) != proposed.substr(1), "a new suite does not propose the name of another in other letters: " + next);
    document.Remove(document.Suites().size() - 1);
    document.Remove(document.Suites().size() - 1);
    Check(document.Save(error) && !document.Dirty() && !document.ChangedOnDisk(), "the renamed suite is saved: " + error);
    Check(SuiteFiles(folder) == std::vector<std::string>{"Validation.json", "other.json"},
        "the file of the suite follows its name and is not removed");
    document.Revert();
    Check(document.Suites().size() == 2 && document.Suites()[0].name == "Validation", "the renamed suite reads back");
    document.Suite(0).episodesPerSeed = 3;
    Check(document.Save(error) && SuiteFiles(folder).size() == 2, "and saves again: " + error);

    // Both names are one file on some disks: neither suite may take the place of the other.
    document.Suite(1).name = "validation";
    std::vector<std::string> const before = SuiteFiles(folder);
    Check(!document.Save(error) && error.find("'validation'") != std::string::npos && error.find("'Validation'") != std::string::npos
            && SuiteFiles(folder) == before,
        "two names that differ by their case are refused before anything is written: " + error);

    // Files a disk already tells apart stay editable.
    document.Revert();
    std::string text;
    std::getline(std::ifstream(folder / "Validation.json", std::ios::binary), text, '\0');
    std::size_t const name = text.find("\"Validation\"");
    Check(name != std::string::npos, "the file names its suite");
    std::ofstream(folder / "validation.json", std::ios::binary) << text.replace(name, 12, "\"validation\"");
    document.Revert();
    if (document.Suites().size() == 3)
    {
        document.Suite(0).episodesPerSeed = 4;
        Check(document.Save(error) && SuiteFiles(folder).size() == 3, "two such files of the disk are saved in place: " + error);
        std::size_t const third = document.Add();
        document.Suite(third).name = document.Suites()[1].name;
        Check(!document.Save(error) && error.find("two suites are named") != std::string::npos && SuiteFiles(folder).size() == 3,
            "a third suite does not take the name of the second: " + error);
    }
}

/** @brief A file holds one condition per metric: a second one is refused, never dropped. */
void OneConditionPerMetric(fs::path const& folder)
{
    fs::remove_all(folder);
    EvaluationView view(folder, folder / "checkpoints", LandingMetrics());
    ppokit::editor::EditableSuite& suite = view.Document().Suite(view.Document().Add());
    suite.gates = {{"mean_length", true, 10.0}, {"mean_length", false, 100.0}};
    std::string const problem = view.Document().Problem(0);
    Check(problem.find("mean_length") != std::string::npos, "two conditions on one metric are a problem: " + problem);
    std::string error;
    Check(!view.Document().Save(error) && !fs::exists(folder / (suite.name + ".json")), "and nothing is written: " + error);
    suite.gates.pop_back();
    suite.goal = {{"mean_length", true, 20.0}, {"stopped.rate", true, 0.9}, {"mean_length", false, 90.0}};
    Check(!view.Document().Problem(0).empty(), "the goal is held to the same rule");
    suite.goal = {{"mean_length", true, 20.0}};
    Check(view.Document().Problem(0).empty() && view.Document().Save(error), "a metric may be in the gates and in the goal: " + error);
}

/** @brief A journal with one campaign of `suite`. */
ppokit::runtime::RunLog Journal(std::string const& suite)
{
    ppokit::runtime::RunLog log;
    ppokit::runtime::EvaluationRecord record;
    record.update = 10;
    record.suite = suite;
    record.episodes = 20;
    record.passed = true;
    record.promoted = true;
    record.metrics = {{"stopped.rate", 0.95}};
    record.gates = {{"stopped.rate", ">=", 0.92, 0.95, true}};
    log.evaluations.push_back(record);
    return log;
}

/**
 * @brief A journal of eight campaigns of `suite`, at updates 10 to 80: the first ones fail
 *        on stopped.rate, the campaign of update 10 is the one that was promoted.
 */
ppokit::runtime::RunLog LongJournal(std::string const& suite)
{
    ppokit::runtime::RunLog log;
    for (std::uint64_t index = 1; index <= 8; ++index)
    {
        ppokit::runtime::EvaluationRecord record;
        record.update = index * 10;
        record.suite = suite;
        record.episodes = 20;
        record.passed = index == 1 || index >= 7;
        record.promoted = index == 1;
        double const rate = record.passed ? 0.95 : 0.80;
        record.gates = {{"stopped.rate", ">=", 0.92, rate, record.passed}, {"stop_m.mean", "<=", 450.0, 500.0, record.passed}};
        record.goal = {{"stop_m.mean", "<=", 400.0, 410.0, false}};
        log.evaluations.push_back(record);
    }
    return log;
}

/** @brief Ctrl+S saves the suites, also while a field has the cursor: what is typed counts. */
void SavedFromTheKeyboard(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved: " + view.Status());
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().settings);
    ImGuiIO& io = ImGui::GetIO();
    // The name of the suite: the last field of its settings.
    ImVec2 field(-1.F, -1.F);
    for (float y = io.DisplaySize.y - 4.F; y > 0.F && field.x < 0.F; y -= 8.F)
    {
        for (float x = 8.F; x < io.DisplaySize.x && field.x < 0.F; x += 24.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view, nullptr);
            if (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput) field = ImVec2(x, y);
        }
    }
    Click(view, nullptr, field);
    io.AddKeyEvent(ImGuiKey_End, true);
    Frame(view, nullptr);
    io.AddKeyEvent(ImGuiKey_End, false);
    io.AddInputCharactersUTF8("_night");
    Frame(view, nullptr);
    Frame(view, nullptr);
    Check(io.WantTextInput && view.Dirty(), "the cursor is in the name");
    for (bool const down : {true, false})
    {
        io.AddKeyEvent(ImGuiMod_Ctrl, down);
        io.AddKeyEvent(ImGuiKey_S, down);
        Frame(view, nullptr);
    }
    auto const saved = Frame(view, nullptr);
    Check(!view.Dirty() && fs::exists(root / "eval" / "landing_night.json") && !fs::exists(root / "eval" / "landing.json"),
        "Ctrl+S saves the name being typed: " + view.Status());
    Check(Has(saved, "Pass if"), "and stays on the settings: " + saved);

    // Revert puts the values back where one looks at them.
    view.Document().Suite(0).name = "other";
    Frame(view, nullptr);
    Click(view, nullptr, ppokit::studio::ViewActionCenter(1));
    auto const reverted = Frame(view, nullptr);
    Check(!view.Dirty() && view.Document().Suites()[0].name == "landing_night" && Has(reverted, "Pass if"),
        "Revert stays on the settings: " + reverted);
}

/** @brief Without a result the page says what to do, which is what the dimmed button says when it cannot be pressed. */
void NotPlayedYet(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved: " + view.Status());
    auto const trained = Frame(view, nullptr);
    Check(Has(trained, "Not played yet.") && Has(trained, "Choose Evaluate now to run this suite."), "it can be played: " + trained);
    auto const never = Frame(view, nullptr, "Train first.");
    Check(Has(never, "Not played yet.") && Has(never, "Train first.") && !Has(never, "Choose Evaluate now"),
        "before any training, it cannot: " + never);
}

/** @brief A run that starts or ends says that the page is read only without moving what is under its title. */
void StaysInPlaceWhenLocked(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved: " + view.Status());
    Frame(view, nullptr);
    float const before = view.LastHotspots().results.y;
    view.SetEditingAllowed(false);
    auto const locked = Frame(view, nullptr);
    Check(Has(locked, "Read only while a program runs.") && view.LastHotspots().results.y == before,
        "the page stays in place: " + std::to_string(before) + " then " + std::to_string(view.LastHotspots().results.y));
}

/** @brief Exercise a real ImPlot context as well as the ImGui-only frames in Run. */
void TrainingResults(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    auto& suite = view.Document().Suite(view.Document().Add());
    suite.gates = {{"stop_m.mean", false, 300.}};
    suite.name = "landing";
    Check(view.Save(), "the test suite is valid");
    auto journal = LongJournal(suite.name);
    auto* context = ImPlot::CreateContext();
    auto const initial = Frame(view, &journal);
    Check(Has(initial, "Training history") && Has(initial, "95 %") && Has(initial, ">= 92 %")
            && !Has(initial, "Pass if") && !Has(initial, "<= 300 m"),
        "results open first and use the recorded conditions even after the suite changed: " + initial);
    // Whole percents, as on the other pages: decimals are for a score that would read as its target.
    double& score = journal.evaluations.back().gates.front().value;
    double const recorded = score;
    std::pair<double, char const*> const scores[] = {
        {0.15625, "16 %"}, {0.03125, "3 %"}, {0.92, "92 %"}, {0.917, "91.7 %"}, {0.923, "92.3 %"}, {0.9196, "91.96 %"}};
    for (auto const& [share, shown] : scores)
    {
        score = share;
        auto const page = Frame(view, &journal);
        Check(Has(page, ("stopped.rate  " + std::string(shown) + "  (>= 92 %)").c_str()),
            "a rate of " + std::to_string(share) + " reads " + shown + ": " + page);
    }
    score = recorded;
    for (auto& campaign : journal.evaluations)
        campaign.metrics = {{"stopped.rate", campaign.gates.front().value}, {"mean_length", 32.}};
    Frame(view, &journal);
    Click(view, &journal, view.LastHotspots().metricSelector);
    Click(view, &journal, view.LastHotspots().firstMeasurement);
    auto const other = Frame(view, &journal);
    Check(Has(other, "32 steps") && Has(other, "Training history") && !Has(other, "Target")
            && Has(other, "During training: passed") && Has(other, ">= 92 %") && !view.Dirty(),
        "a measured metric outside the pass conditions has a curve without inheriting a threshold: " + other);
    for (auto& campaign : journal.evaluations) campaign.metrics.clear();
    auto& latest = journal.evaluations.back();
    latest.gates = {{"stop_m.mean", "<=", 420., 445., false}};
    latest.passed = false;
    auto const changed = Frame(view, &journal);
    Check(Has(changed, "445 m") && Has(changed, "<= 420 m") && Has(changed, "<= 450 m")
            && !Has(changed, "Training history"),
        "a new upper bound cannot relabel the old campaigns: " + changed);
    latest.gates.front().value = std::numeric_limits<double>::quiet_NaN();
    auto const missing = Frame(view, &journal);
    Check(Has(missing, "n/a") && !Has(missing, "stop_m.mean above 420"),
        "an unavailable metric has no direction: " + missing);
    for (auto& campaign : journal.evaluations)
    {
        campaign.gates.clear();
        campaign.goal.clear();
        campaign.passed = true;
    }
    auto const empty = Frame(view, &journal);
    Check(Has(empty, "No pass conditions") && !Has(empty, "Training history"),
        "a suite without conditions or measurements has no invented curve: " + empty);
    for (auto& campaign : journal.evaluations)
        campaign.metrics = {{"mean_return", -static_cast<double>(campaign.update)}};
    auto& io = ImGui::GetIO();
    auto const original = io.DisplaySize;
    io.DisplaySize = ImVec2(420.F, 650.F);
    auto const measured = Frame(view, &journal);
    Check(Has(measured, "mean_return") && Has(measured, "-80") && Has(measured, "Training history")
            && !Has(measured, "Target"),
        "measure-only history uses recorded metrics and has no threshold: " + measured);
    io.DisplaySize = original;
    ImPlot::DestroyContext(context);
    view.SetEditingAllowed(false);
    Frame(view, &journal);
    Click(view, &journal, view.LastHotspots().settings);
    Click(view, &journal, view.LastHotspots().addSuite);
    Check(!view.Dirty() && view.Document().Suites().size() == 1 && Has(Frame(view, &journal), "Pass if"),
        "settings stay readable and locked during a run");
    Click(view, &journal, view.LastHotspots().results);
    Check(!view.Dirty() && Has(Frame(view, &journal), "mean_return"), "return to results during a run");
}

int Run()
{
    // Even before opening the panel, do not treat a start option as the plan file.
    ppokit::studio::CompetitionPanel panel;
    for (std::string const flag : {"--resume", "--fresh"})
    {
        std::vector<std::string> arguments{"train", "--competition", flag};
        auto const before = arguments;
        bool refused = false;
        try { panel.Apply(ppokit::schema::ProjectCommand::Train, arguments); }
        catch (std::exception const& error) { refused = Has(error.what(), "--competition"); }
        Check(refused && arguments == before, "a missing competition file cannot consume " + flag);
    }
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    fs::path const root = fs::temp_directory_path() / "ppokit_evaluation_view";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::path const folder = root / "eval";
    fs::path const checkpoints = root / "checkpoints";
    auto const metrics = LandingMetrics();
    {
        fs::create_directories(root);
        ppokit::schema::PolicyReference reference;
        reference.role = "HISTORICAL_BEST";
        reference.suite = "validation";
        reference.sourceUpdate = 610;
        reference.file = root / "historical.ppokit";
        std::ofstream(reference.file) << "packaged actor";
        reference.sha256 = ppokit::artifacts::Sha256OfFile(reference.file);
        EvaluationView view(folder, checkpoints, metrics, {reference});
        auto const empty = Frame(view, nullptr);
        Check(view.Document().Suites().empty() && !view.Dirty(), "a project without eval/ has no suite");
        Check(Has(empty, "[ Evaluate now ]")
                && Has(empty, "No test yet") && Has(empty, "+ Add suite") && !Has(empty, "Results"),
            "the empty evaluation view says how to create a suite: " + empty);

        Check(Has(empty, "[ Export ]") && !Has(empty, "[ Export C99 ]") && !Has(empty, "[ Export ONNX ]")
                && view.LastHotspots().exportMenu.y < view.LastHotspots().addSuite.y
                && Has(empty, "[ Import ONNX ]") && view.LastHotspots().importOnnx.y < view.LastHotspots().addSuite.y,
            "one Export button and an independent import above the suite tabs");
        Click(view, nullptr, view.LastHotspots().exportMenu);
        Check(!view.TakeExportRequest(), "opening the format menu alone does not export");
        Click(view, nullptr, view.LastHotspots().exportC99);
        using Action = ppokit::editor::ExportAction;
        Check(view.TakeExportRequest() == Action::ExportC99 && !view.TakeExportRequest() && !view.Dirty(),
            "a click requests an export once without editing the project");
        Click(view, nullptr, view.LastHotspots().exportMenu);
        Click(view, nullptr, view.LastHotspots().exportOnnx);
        Check(view.TakeExportRequest() == Action::ExportOnnx && !view.TakeExportRequest() && !view.Dirty(),
            "ONNX export is a one-shot request");
        Click(view, nullptr, view.LastHotspots().importOnnx);
        Check(view.TakeExportRequest() == Action::ImportOnnx && !view.TakeExportRequest() && !view.Dirty(),
            "ONNX import leaves the project untouched");
        Click(view, nullptr, view.LastHotspots().addSuite);
        Check(view.Document().Suites().size() == 1, "\"+ Add suite\" adds a suite");
        Check(view.Document().Suites().front().gates.front().metric == "success_rate",
            "a task without a success of its own is checked on success_rate");
        ppokit::schema::EpisodeMetric success = metrics.front();
        success.name = "success";
        ppokit::editor::EvaluationDocument winning(folder, {success});
        std::string const proposed = winning.Suite(winning.Add()).gates.front().metric;
        Check(proposed == "success.rate" && winning.Problem(0).empty(),
            "a task with a success metric is checked on it: " + proposed + " " + winning.Problem(0));
        // A flag may be a failure: only a condition of the project says which one is to be reached.
        {
            ppokit::schema::EpisodeMetric crashed = metrics.front();
            crashed.name = "crashed";
            ppokit::editor::EvaluationDocument chosen(folder, {metrics.front(), crashed});
            auto const next = [&chosen] { return chosen.Suite(chosen.Add()).gates.front().metric; };
            Check(next() == "success_rate", "a flag alone does not say that it is a success");
            chosen.Suite(0).gates = {{"crashed.rate", false, 0.05}, {"mean_length", true, 3.0}};
            Check(next() == "success_rate", "a flag to avoid is not proposed as a success");
            chosen.Suite(0).gates = {{"stopped.rate", true, 0.95}, {"crashed.rate", false, 0.05}};
            Check(next() == "stopped.rate", "the flag another suite asks to reach is proposed");
            chosen.Suite(1).gates = {{"crashed.rate", true, 0.5}};
            Check(next() == "success_rate", "two flags to reach: nothing is guessed");
        }
        std::size_t const added = 0;
        auto const fresh = Frame(view, nullptr);
        Check(Has(fresh, "Unsaved changes") && !Has(fresh, "cannot run")
                && Has(fresh, "Suite settings") && Has(fresh, "Pass if") && Has(fresh, "Results"),
            "a new suite opens its settings with a link to the results: " + fresh);
        Check(Has(fresh, "Play") && Has(fresh, "seeds from") && Has(fresh, "game(s) each: 10 in all.")
                && Has(fresh, "Pass if") && Has(fresh, "+ condition") && Has(fresh, "Metrics")
                && Has(fresh, "[ ] Run it every") && !Has(fresh, "Goal reached when"),
            "the rules are a row each; a suite that does not run during training has no end condition: " + fresh);
        Check(Has(fresh, "success_rate also counts a lost game as a success."), "a condition that a losing agent passes says so: " + fresh);
        Click(view, nullptr, view.LastHotspots().results);
        auto const unplayed = Frame(view, nullptr);
        Check(Has(unplayed, "Not played yet.") && !Has(unplayed, "Pass if"), "an empty result links back to settings");
        Click(view, nullptr, view.LastHotspots().settings);
        Check(view.Dirty() && view.Document().Problem(added).empty(), "a new suite is valid as it is");
        auto const originalSize = io.DisplaySize;
        auto& padding = ImGui::GetStyle().FramePadding;
        auto const originalPadding = padding;
        io.DisplaySize.x = 406.F;
        padding.x = 20.F;
        auto const narrow = Frame(view, nullptr);
        auto const note = narrow.find("Unsaved changes");
        Check(note != std::string::npos && narrow.rfind("Unsaved changes") == note
                && ppokit::studio::ViewActionCenter(2).x + 2.F * padding.x <= io.DisplaySize.x,
            "on a narrow page Save stays inside the window and the unsaved note appears once: " + narrow);
        io.DisplaySize = originalSize;
        padding = originalPadding;
        auto const& names = view.Document().MetricNames();
        Check(names.back() == "stop_m.mean" && names[names.size() - 2] == "stopped.rate",
            "the gates may use the task's episode metrics");

        ppokit::editor::EditableSuite& suite = view.Document().Suite(added);
        suite.name = "validation";
        suite.firstSeed = 4342;
        suite.seedCount = 20;
        suite.gates = {{"stopped.rate", true, 0.92}};
        suite.duringTraining = true;
        suite.everyUpdates = 10;
        suite.goal = {{"stop_m.mean", false, 450.0}};
        suite.ranking = {{"stopped.rate", true}, {"stop_m.mean", false}};
        auto const edited = Frame(view, nullptr);
        Check(view.Document().Problem(added).empty(), "the T-6 validation is a valid suite");
        Check(Has(edited, "[x] Run it every") && Has(edited, "Goal reached when it passes")
                && Has(edited, "When it passes and is better on:")
                && Has(edited, "stopped.rate \xE2\x86\x91 \xC2\xB7 stop_m.mean \xE2\x86\x93") && Has(edited, "Change")
                && !Has(edited, "Add a criterion"),
            "frequency, end condition and BEST criteria are sentences; the criteria editor is behind Change: " + edited);
        Check(Has(edited, "92 %") && suite.gates.front().threshold == 0.92,
            "the rate has a percent preview without changing the saved fraction");
        view.SetRankingShown(true);
        Check(Has(Frame(view, nullptr), "Add a criterion"), "Change opens the editor of the BEST criteria");
        view.SetRankingShown(false);

        // A suite that only measures: ppokit-run plays it, so the Studio accepts and saves it.
        suite.gates.clear();
        auto const measuring = Frame(view, nullptr);
        Check(view.Document().Problem(added).empty() && Has(measuring, "it only measures") && !Has(measuring, "cannot run"),
            "a suite without condition is valid and says that it only measures: " + measuring);
        Check(view.Save() && ppokit::eval::LoadEvaluationSuite(folder / "validation.json", metrics).gates.empty(),
            "it is saved, and ppokit-run reads it without a condition");
        suite.gates = {{"stopped.rate", true, 0.92}};
        suite.name = "not a name";
        Check(!view.Save(), "a suite ppokit-run would refuse is not saved");
        auto const refused = Frame(view, nullptr);
        Check(Has(refused, "This suite cannot run.") && Has(refused, "The suites were not saved."),
            "the refusal is a status line of the rules, and the failed Save one of the header: " + refused);
        suite.name = "validation";
        suite.gates = {{"stopped.rate", true, 0.92}};
        suite.name = "not a name";
        Check(!view.Document().Problem(added).empty() && !view.Save(), "a name that is not an identifier is refused");
        suite.name = "validation";
        Check(view.Save() && !view.Dirty() && fs::exists(folder / "validation.json"), "the suite is saved");

        auto const parsed = ppokit::eval::LoadEvaluationSuite(folder / "validation.json", metrics);
        Check(parsed.seeds.size() == 20 && parsed.seeds.front() == 4342 && parsed.everyUpdates == 10
                && parsed.best.size() == 2 && !parsed.best[1].higher && parsed.gates[0].threshold == 0.92
                && parsed.goal.size() == 1 && parsed.goal[0].comparison == ppokit::eval::Comparison::LessOrEqual,
            "ppokit-run reads the saved suite as edited");

        Frame(view, nullptr); // Saving a renamed suite can move the controls.
        Click(view, nullptr, view.LastHotspots().results);
        auto const packaged = Frame(view, nullptr);
        Check(packaged.find("Packaged BEST") != std::string::npos && packaged.find("update 610") != std::string::npos,
            "a suite with a packaged historical BEST shows its update before any promotion");
        auto const written = fs::last_write_time(reference.file);
        std::ofstream(reference.file) << "changed";
        fs::last_write_time(reference.file, written + std::chrono::seconds(3));
        Check(Frame(view, nullptr).find("SHA-256 differs") != std::string::npos,
            "a packaged BEST whose bytes changed is reported");
        std::ofstream(reference.file) << "packaged actor";
        fs::last_write_time(reference.file, written + std::chrono::seconds(6));

        // Results of a standalone evaluation and a separate training campaign with its own BEST.
        fs::create_directories(checkpoints);
        std::ofstream(checkpoints / "policy.ppokit") << "policy";
        ppokit::eval::EvaluationReport report;
        report.suite = "validation";
        report.policySha256 = ppokit::artifacts::Sha256OfFile(checkpoints / "policy.ppokit");
        report.successRate = 1.0;
        report.meanReturn = 3.5;
        report.aggregates = {{"stopped.rate", 1.0}, {"stop_m.mean", 410.0}};
        report.gates = {{parsed.gates[0], 1.0, true}};
        report.episodes = {{4342, 4.0, 12, true, {1, 410}}, {4343, 3.0, 9, true, {1, 396}}};
        auto standalone = nlohmann::json::parse(report.ToJson());
        standalone["update"] = 610;
        standalone["policy_role"] = "HISTORICAL_BEST";
        auto const resultFile = checkpoints / "evaluation_validation.json";
        std::ofstream(resultFile) << standalone.dump();
        auto const rendered = Frame(view, nullptr);
        Check(rendered.find("Last evaluation on demand: passed") != std::string::npos
                && rendered.find("HISTORICAL_BEST") != std::string::npos && rendered.find("update 610") != std::string::npos
                && rendered.find("2 episodes") != std::string::npos && rendered.find("stopped.rate") != std::string::npos,
            "a standalone evaluation displays its actor, update, episodes and metrics without a training journal");
        Check(!Has(rendered, "failed out of") && !Has(rendered, "Lowest scores"), "all episodes passed, no list");
        auto show = [&](nlohmann::json const& contents) {
            std::ofstream(resultFile) << contents.dump();
            view.RefreshResults();
            return Frame(view, nullptr);
        };
        auto missedReport = standalone;
        missedReport["episodes"][1]["metrics"][0] = 0;
        missedReport["aggregates"]["stopped.rate"] = 0.5;
        missedReport["gates"][0]["value"] = 0.5;
        missedReport["gates"][0]["passed"] = false;
        missedReport["passed"] = false;
        auto const missed = show(missedReport);
        Check(Has(missed, "1 failed out of 2") && Has(missed, "Episode 2") && Has(missed, "stopped")
                && Has(missed, "50 %") && Has(missed, ">= 92 %")
                && !Has(missed, "[ Watch ]"), "a task without a viewer lists the missed condition");
        auto almostAll = standalone;
        almostAll["episodes"] = nlohmann::json(256, standalone["episodes"][0]);
        almostAll["episodes"][0]["metrics"][0] = 0;
        almostAll["aggregates"]["stopped.rate"] = almostAll["gates"][0]["value"] = 255. / 256.;
        auto const almost = show(almostAll);
        Check(Has(almost, "99.6 %") && !Has(almost, "100 %"), "one failure in 256 is not every episode: " + almost);
        auto scores = standalone;
        scores["gates"][0]["metric"] = "mean_return";
        scores["gates"][0]["passed"] = false;
        auto const lowest = show(scores);
        Check(Has(lowest, "Lowest scores") && lowest.find("Episode 2") < lowest.find("Episode 1")
                && !Has(lowest, "failed"), "without a flag, lowest returns first");
        view.SetWatchAvailable(true);
        Check(Has(Frame(view, nullptr), "[ Watch ]"), "a game with a viewer offers Watch");
        Click(view, nullptr, view.LastHotspots().firstWatch);
        Check(view.TakeWatchRequest() == std::optional<std::size_t>{1} && !view.TakeWatchRequest(),
            "Watch returns the original episode of the lowest score exactly once");
        view.SetWatchAvailable(false);
        auto oldReport = standalone;
        oldReport["episodes"][0].erase("metrics");
        Check(Has(show(oldReport), "Evaluate again"), "an older report says how to get episode details");
        auto brokenReport = standalone;
        brokenReport["episodes"][1]["return"] = "broken";
        Check(Has(show(brokenReport), "Evaluate again"), "a damaged episode cannot produce a verdict");

        show(standalone);
        // A fixed opponent has a separate score. The last ordinary evaluation remains visible.
        auto const matchFile = checkpoints / "match_validation.json";
        auto match = standalone;
        match["opponent"] = {{"sha256", std::string(64, 'b')}, {"wins", 0}, {"draws", 2}, {"losses", 0}};
        std::ofstream(matchFile) << match.dump();
        auto const both = Frame(view, nullptr);
        Check(Has(both, "Last evaluation on demand") && Has(both, "Fixed opponent") && Has(both, "bbbbbbbbbb")
                && Has(both, "0 wins") && Has(both, "2 draws") && Has(both, "0 losses"),
            "the match is separate from the ordinary evaluation and names the opponent: " + both);
        // The result of the last "Evaluate now" comes first, with its verdict: the one before it does not hide it.
        auto const dated = [&](fs::path const& file, int seconds) {
            fs::last_write_time(file, fs::file_time_type::clock::now() + std::chrono::seconds(seconds));
            view.RefreshResults();
            return Frame(view, nullptr);
        };
        auto const matchLast = dated(matchFile, 5);
        Check(matchLast.find("Fixed opponent: passed") < matchLast.find("Last evaluation on demand"),
            "a match played after the evaluation comes first and says that it passed: " + matchLast);
        auto const matchBefore = dated(resultFile, 10);
        Check(matchBefore.find("Last evaluation on demand") < matchBefore.find("Fixed opponent: passed"),
            "an evaluation played after the match comes first: " + matchBefore);
        match["passed"] = false;
        match["gates"][0]["passed"] = false;
        std::ofstream(matchFile) << match.dump();
        auto const missedMatch = dated(matchFile, 15);
        Check(missedMatch.find("Fixed opponent: conditions not met") < missedMatch.find("Last evaluation on demand"),
            "a match that misses a condition says so: " + missedMatch);
        // Training went on since the match: what it says of the agent now stays first.
        ppokit::runtime::RunLog trained;
        trained.evaluations.resize(1);
        trained.evaluations[0].suite = "validation";
        trained.evaluations[0].update = 700;
        auto const since = Frame(view, &trained);
        Check(since.find("During training") < since.find("Fixed opponent"), "the match of an earlier update follows: " + since);
        fs::remove(resultFile);
        Check(Has(Frame(view, nullptr), "2 draws"), "the match alone still shows the score");
        match["opponent"]["wins"] = 1;
        std::ofstream(matchFile) << match.dump();
        view.RefreshResults();
        auto const invalid = Frame(view, nullptr);
        Check(Has(invalid, "cannot be read") && !Has(invalid, "2 draws"),
            "more outcomes than episodes clears the previous score and reports a problem");
        fs::remove(matchFile);
        Check(Frame(view, nullptr).find("Last evaluation on demand") == std::string::npos,
            "removing the report clears its old result");
        // An evaluation of the latest agent goes once a later campaign says how that agent does now.
        standalone["policy_role"] = "LATEST";
        std::ofstream(resultFile) << standalone.dump();
        ppokit::runtime::RunLog later;
        later.evaluations.resize(1);
        later.evaluations[0].suite = "validation";
        later.evaluations[0].update = 600;
        Check(Frame(view, &later).find("Last evaluation on demand") != std::string::npos, "the evaluation of update 610 is the newest result");
        later.evaluations[0].update = 700;
        Check(Frame(view, &later).find("Last evaluation on demand") == std::string::npos, "the campaign of update 700 replaces it");
        // The same update number does not make the same agent: another training may have reached it.
        {
            fs::path const policy = checkpoints / "policy.ppokit";
            fs::path const checkpoint = checkpoints / "latest.ppokit";
            auto changed = [step = 1](fs::path const& file, char const* text) mutable {
                std::ofstream(file) << text;
                fs::last_write_time(file, fs::file_time_type::clock::now() + std::chrono::seconds(3 * step++));
            };
            char const* const former = "Former agent, evaluate again: passed";
            later.evaluations[0].update = 610;
            view.SetProject({policy, checkpoint});
            auto const same = Frame(view, &later);
            Check(Has(same, "Last evaluation on demand: passed") && !Has(same, former),
                "the agent evaluated is the one of the project: " + same);
            changed(policy, "another policy");
            auto const replaced = Frame(view, &later);
            Check(Has(replaced, former) && !Has(replaced, "Last evaluation on demand"),
                "another agent at the same update: the result is the former one's: " + replaced);
            Check(Has(Frame(view, nullptr), former), "without a campaign too");
            changed(checkpoint, "policy");
            Check(Has(Frame(view, &later), "Last evaluation on demand: passed"), "the checkpoint may be what was evaluated");
            fs::remove(checkpoint);
            fs::remove(policy);
            Check(Has(Frame(view, &later), former), "a training started from scratch has archived that agent");
            changed(policy, "policy");
            Check(Has(Frame(view, &later), "Last evaluation on demand: passed"), "the same policy put back is recognised");
            standalone["policy_sha256"] = "";
            standalone["curriculum"] = {{"stage", 1}, {"name", "medium"}};
            changed(resultFile, standalone.dump().c_str());
            auto const old = Frame(view, &later);
            Check(Has(old, "Last evaluation on demand: passed") && Has(old, "which agent is not recorded") && Has(old, "stage medium"),
                "a report without digest does not claim to be of this agent: " + old);
            standalone["policy_sha256"] = std::string(64, 'a');
            standalone["policy_role"] = "CUSTOM";
            changed(resultFile, standalone.dump().c_str());
            Check(Has(Frame(view, &later), "Last evaluation on demand: passed"), "a policy picked by hand is compared with nothing");
            standalone.erase("curriculum");
            standalone["policy_sha256"] = report.policySha256;
            view.SetProject({});
        }
        fs::remove(resultFile);
        Frame(view, nullptr);
        standalone["policy_role"] = "HISTORICAL_BEST";
        standalone["suite"] = "another_suite";
        std::ofstream(resultFile) << standalone.dump();
        Check(Frame(view, nullptr).find("another_suite") != std::string::npos, "a report filed under the wrong suite is identified");
        standalone["suite"] = "validation";
        standalone["seeds"] = {4342, 4343};
        standalone["episodes_per_seed"] = 2;
        std::ofstream(resultFile) << standalone.dump();
        view.RefreshResults();
        Check(Frame(view, nullptr).find("incomplete campaign") != std::string::npos,
            "a partial seed schedule cannot show a successful campaign");
        standalone.erase("seeds");
        standalone.erase("episodes_per_seed");
        standalone.erase("policy_role");
        standalone["update"] = nullptr;
        std::ofstream(resultFile) << standalone.dump();
        view.RefreshResults();
        Check(Frame(view, nullptr).find("Last evaluation on demand: passed") != std::string::npos,
            "older standalone reports without actor attribution still display their results");
        fs::remove(resultFile);
        std::ofstream(checkpoints / "latest.ppokit") << "training";
        ppokit::eval::BestCandidate const candidate{checkpoints / "policy.ppokit", checkpoints / "latest.ppokit",
            ppokit::artifacts::Sha256OfFile(checkpoints / "latest.ppokit")};
        Check(ppokit::eval::OfferBest(checkpoints, parsed, 10, candidate, report),
            "a passing campaign becomes the BEST");
        ppokit::runtime::RunLog const journal = Journal("validation");
        auto const promoted = Frame(view, &journal);
        Check(promoted.find("update 10") != std::string::npos && promoted.find("Packaged BEST") == std::string::npos,
            "a newly promoted local BEST takes precedence for its suite");
        // What ranks the BEST is beside it, the return too.
        auto const line = [](std::string const& page) {
            std::size_t const start = page.find("BEST update");
            return start == std::string::npos ? page : page.substr(start, page.find('\n', start) - start);
        };
        Check(!Has(line(promoted), "return per episode"), "a suite that does not judge on the return does not show it: " + line(promoted));
        auto& ranked = view.Document().Suite(0).ranking;
        ranked.push_back({"mean_return", true});
        auto const byReturn = Frame(view, &journal);
        Check(Has(line(byReturn), "return per episode 3.5"), "a suite ranked by the return shows it: " + line(byReturn) + " / " + byReturn);
        ranked.pop_back();
        view.SetProject({checkpoints / "policy.ppokit"});
        for (bool const same : {true, false})
        {
            auto played = nlohmann::json::parse(report.ToJson());
            played["policy_role"] = "BEST";
            played["update"] = 10;
            if (!same) played["policy_sha256"] = std::string(64, 'b');
            std::ofstream(resultFile) << played.dump();
            view.RefreshResults();
            Check(Has(Frame(view, &journal), "Former agent, evaluate again: passed") != same, "the BEST evaluated is compared with the BEST kept");
            if (!same) continue;
            fs::rename(checkpoints / "best", checkpoints / "archived");
            Check(Has(Frame(view, &journal), "Former agent, evaluate again: passed"), "a training from scratch archived the BEST: nothing is current");
            fs::rename(checkpoints / "archived", checkpoints / "best");
            Check(Has(Frame(view, &journal), "Last evaluation on demand: passed"), "the BEST put back is recognised");
        }
        view.SetProject({});
        fs::remove(resultFile);
        view.RefreshResults();
        // The campaigns of the journal: latest first, the condition that failed in plain words, the BEST marked.
        {
            ppokit::runtime::RunLog const campaigns = LongJournal("validation");
            view.RefreshResults();
            auto const latest = Frame(view, &campaigns);
            Check(Has(latest, "update 80") && Has(latest, "update 40") && !Has(latest, "update 30")
                    && latest.find("update 80") < latest.find("update 40") && Has(latest, "Show all 8 campaigns"),
                "the five latest campaigns are listed, latest first, the others behind a link: " + latest);
            Check(Has(latest, "failed: stopped.rate below 92 % (+1 more)") && Has(latest, "passed") && Has(latest, "not yet")
                    && Has(latest, ">= 92 %") && Has(latest, "stop_m.mean") && Has(latest, "<= 450 m"),
                "the history separates verdict and goal and shows all recorded targets with their units: " + latest);
            view.SetAllCampaignsShown(true);
            auto const all = Frame(view, &campaigns);
            Check(Has(all, "update 10") && Has(all, "Show the latest campaigns only"), "\"Show all\" lists every campaign");
            if (auto const best = ppokit::eval::ReadBest(checkpoints, "validation"))
            {
                std::string const row = all.substr(all.rfind("update 10"));
                Check(best->update == 10 && row.find("BEST") < row.find('\n'),
                    "the campaign whose policy is the BEST is marked: " + row.substr(0, row.find('\n')));
            }
            view.SetAllCampaignsShown(false);
        }

        if (auto const best = ppokit::eval::ReadBest(checkpoints, parsed.name))
        {
            auto const promotionTime = fs::last_write_time(best->policy);
            std::ofstream(best->policy) << "wrong weights";
            fs::last_write_time(best->policy, promotionTime + std::chrono::seconds(3));
            auto const damaged = Frame(view, &journal);
            Check(damaged.find("SHA-256 differs") != std::string::npos && damaged.find("Packaged BEST") == std::string::npos,
                "a damaged promoted actor is identified without silently selecting the archive");
        }

        // With an opponent, "Evaluate now" plays a match: its tooltip says against whom.
        view.SetOpponent("checkpoints/rival.ppokit");
        ImVec2 const evaluate = ppokit::studio::ViewActionCenter(0);
        ImGui::GetIO().AddMousePosEvent(evaluate.x, evaluate.y);
        bool told = false;
        for (int frame = 0; frame < 60 && !told; ++frame) told = Has(Frame(view, nullptr), "against checkpoints/rival.ppokit");
        Check(told, "the tooltip of Evaluate now names the opponent");
        view.SetOpponent({});
        ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
        Frame(view, nullptr);

        // "Evaluate now" asks the caller to start the evaluation; the view starts nothing itself.
        evaluateAsked = false;
        Frame(view, nullptr);
        Click(view, nullptr, ppokit::studio::ViewActionCenter(0));
        Check(evaluateAsked, "a click on Evaluate now is reported to the caller");

        std::size_t const copy = view.Document().Duplicate(0);
        Check(view.Document().Suites()[copy].name == "validation_copy", "a duplicate gets a free name");
        view.Document().Suite(copy).name = "landing";
        view.Document().Remove(0);
        Check(view.Save() && fs::exists(folder / "landing.json") && !fs::exists(folder / "validation.json"),
            "saving removes the files of the suites renamed or removed");
    }
    {
        EvaluationView reopened(folder, checkpoints, metrics);
        Check(reopened.Document().Suites().size() == 1 && reopened.Document().Suites()[0].name == "landing"
                && !reopened.Dirty(),
            "the folder reads back");
        std::ofstream(folder / "broken.json") << R"({ "schema": "ppokit.eval/1", "suite": "broken",
          "seeds": [1], "episodes": 1, "gates": { "landed.rate": ">= 1" } })";
        bool refused = false;
        try
        {
            EvaluationView broken(folder, checkpoints, metrics);
        }
        catch (std::exception const&)
        {
            refused = true;
        }
        Check(refused, "a suite on an unknown metric is reported when the project opens");
    }
    ASaveStoppedHalfWay(root / "half_way");
    RenamedByItsCaseOnly(root / "case");
    OneConditionPerMetric(root / "one_condition");
    TrainingResults(root / "training_results");
    SavedFromTheKeyboard(root / "keyboard");
    StaysInPlaceWhenLocked(root / "locked");
    NotPlayedYet(root / "not_played");
    fs::remove_all(root, ignored);
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " evaluation view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio evaluation view tests passed\n";
    return 0;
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
