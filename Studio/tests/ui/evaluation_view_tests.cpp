// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Evaluation page, run headless: suites read with the task's metrics, added from
 *        the page, edited, refused when ppokit-run would refuse them, saved (and renamed);
 *        results and settings, the rules as sentences, the campaigns of a journal (latest
 *        first, the missed condition in plain words, the BEST marked) and "Evaluate now".
 */
#include "page_text.hpp"
#include "evaluation_view.hpp"
#include "competition_panel.hpp"
#include "segments.hpp"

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
    std::string const text = EndLog();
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

/** @brief Whether the card `title` says `verdict` at the end of its title. */
bool Says(std::string const& page, char const* title, char const* verdict)
{
    std::size_t const card = page.find(title);
    if (card == std::string::npos) return false;
    std::size_t const start = page.find_first_not_of(" ?|-\r\n", card + std::string(title).size());
    return start != std::string::npos && page.compare(start, std::string(verdict).size(), verdict) == 0;
}

/** @brief Whether the last evaluation shown is one asked with "Evaluate now", not one of a training. */
bool OnDemand(std::string const& page)
{
    return Has(page, "Last evaluation") && !Has(page, "during the training");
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
        Check(!document.SharesItsFile(0) && !document.SharesItsFile(1) && !document.SharesItsFile(2), "two such files of the disk keep their names");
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
    Click(view, nullptr, view.LastHotspots().suite.name);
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
    Click(view, nullptr, view.LastHotspots().revert);
    auto const reverted = Frame(view, nullptr);
    Check(!view.Dirty() && view.Document().Suites()[0].name == "landing_night" && Has(reverted, "Pass if"),
        "Revert stays on the settings: " + reverted);
}

/** @brief Without a result the page offers to evaluate, or says why it cannot, which the dimmed button of the header says too. */
void NotEvaluatedYet(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved: " + view.Status());
    auto const buttons = [](std::string const& page) {
        int count = 0;
        for (std::size_t at = page.find("[ Evaluate now ]"); at != std::string::npos; at = page.find("[ Evaluate now ]", at + 1)) ++count;
        return count;
    };
    auto const trained = Frame(view, nullptr);
    Check(Has(trained, "Not evaluated yet") && buttons(trained) == 2, "the empty page offers to evaluate: " + trained);
    auto const never = Frame(view, nullptr, "Train first.");
    Check(Has(never, "Not evaluated yet") && Has(never, "Train first.") && buttons(never) == 1,
        "before any training it says why it cannot, without a second button: " + never);

    // The button of the empty page does what the one of the header does.
    evaluateAsked = false;
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 button(-1.F, -1.F);
    for (float y = view.LastHotspots().addSuite.y + ImGui::GetFrameHeight(); y < io.DisplaySize.y && button.x < 0.F; y += 8.F)
    {
        for (float x = view.LastHotspots().results.x; x < io.DisplaySize.x && button.x < 0.F; x += 40.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view, nullptr);
            if (ImGui::GetCurrentContext()->HoveredId != 0) button = ImVec2(x, y);
        }
    }
    Click(view, nullptr, button);
    Check(evaluateAsked, "its button starts the evaluation");
    evaluateAsked = false;
}

/** @brief The arrow of "Export" chooses the agent, which the button then names; the button itself asks for the format. */
void ChooseAgentToExport(EvaluationView& view)
{
    using Source = ppokit::editor::ExportSource;
    view.SetExportOffer({Source::Best, true, true});
    auto const best = Frame(view, nullptr);
    auto const spots = view.LastHotspots();
    Check(Has(best, "[ Export BEST ]") && !Has(best, "LATEST"), "the button names the agent it exports: " + best);
    Check(spots.exportArrow.x > spots.exportMenu.x && spots.exportArrow.x < spots.more.x && spots.exportArrow.y == spots.exportMenu.y,
        "its arrow is at its right end");
    Click(view, nullptr, spots.exportArrow);
    auto const open = Frame(view, nullptr);
    Check(Has(open, "LATEST") && !Has(open, "C99") && !view.TakeExportChoice() && !view.TakeExportRequest(),
        "the arrow opens the agents, not the formats, and exports nothing: " + open);
    Click(view, nullptr, view.LastHotspots().exportLatest);
    Check(view.TakeExportChoice() == Source::Latest && !view.TakeExportChoice() && !view.TakeExportRequest() && !view.Dirty(),
        "an agent is chosen once, without exporting it");
    view.SetExportOffer({Source::Latest, true, true});
    Check(Has(Frame(view, nullptr), "[ Export LATEST ]"), "and the button follows");

    view.SetExportOffer({Source::Latest, false, true});
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().exportArrow);
    Click(view, nullptr, view.LastHotspots().exportBest);
    Check(!view.TakeExportChoice(), "a BEST the project does not have cannot be chosen");
    // A click beside the menu closes it.
    Click(view, nullptr, ImVec2(ImGui::GetIO().DisplaySize.x - 2.F, ImGui::GetIO().DisplaySize.y - 2.F));
    view.SetExportOffer({});
    Frame(view, nullptr);
}

/** @brief A run that starts or ends says that the page is read only without moving what is under its title. */
void StaysInPlaceWhenLocked(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved: " + view.Status());
    Frame(view, nullptr);
    auto const spots = [&view] {
        auto const& now = view.LastHotspots();
        return std::vector<float>{now.results.y, now.settings.x, now.addSuite.x, now.addSuite.y, now.evaluate.x, now.exportMenu.x};
    };
    std::vector<float> const before = spots();
    view.SetEditingAllowed(false);
    auto const locked = Frame(view, nullptr);
    Check(Has(locked, "Read only while a program runs.") && spots() == before,
        "the page stays in place: " + std::to_string(before.front()) + " then " + std::to_string(view.LastHotspots().results.y));
    // Beside the player the page is narrow: the same words are on the line of the suites.
    float const wide = ImGui::GetIO().DisplaySize.x;
    ImGui::GetIO().DisplaySize.x = 560.F;
    view.SetEditingAllowed(true);
    Frame(view, nullptr);
    std::vector<float> const narrow = spots();
    view.SetEditingAllowed(false);
    auto const beside = Frame(view, nullptr);
    Check(Has(beside, "Read only while a program runs.") && spots() == narrow, "a narrow page says it too, and stays in place: " + beside);
    ImGui::GetIO().DisplaySize.x = wide;
}

/** @brief Save and Revert come with a change and go with it; nothing else of the page moves. */
void SaveWhenThereIsSomethingToSave(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved: " + view.Status());
    auto const saved = Frame(view, nullptr);
    auto const spots = view.LastHotspots();
    Check(!Has(saved, "[ Save ]") && !Has(saved, "[ Revert ]") && spots.save.x == 0.F && spots.revert.x == 0.F,
        "nothing to save, no button for it: " + saved);
    view.Document().Suite(0).firstSeed = 77;
    auto const changed = Frame(view, nullptr);
    auto const now = view.LastHotspots();
    Check(Has(changed, "[ Save ]") && Has(changed, "[ Revert ]") && now.save.x > 0.F && now.revert.x > 0.F, "a change brings them: " + changed);
    Check(now.evaluate.x == spots.evaluate.x && now.exportMenu.x == spots.exportMenu.x && now.results.x == spots.results.x
            && now.addSuite.y == spots.addSuite.y,
        "and moves nothing");
    Click(view, nullptr, now.save);
    Check(!view.Dirty() && !Has(Frame(view, nullptr), "[ Save ]"), "a click on Save writes the file and the button goes: " + view.Status());

    // A suite that training would refuse keeps Save dimmed; Ctrl+S goes to what is wrong.
    std::size_t const other = view.Document().Add();
    view.Document().Suite(other).name = "not a name";
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().save);
    Check(view.Dirty() && !fs::exists(root / "eval" / "not a name.json"), "a dimmed Save writes nothing");
    view.SelectSuite("landing");
    Check(!Has(Frame(view, nullptr), "Letters, digits and _ only"), "the results do not show the other suite");
    Check(!view.Save(), "asked from the keyboard, it is refused");
    auto const sent = Frame(view, nullptr);
    Check(view.SelectedSuite() == "not a name" && Has(sent, "Letters, digits and _ only") && Has(sent, "Pass if"),
        "and the settings of the refused suite are shown: " + sent);
}

/** @brief A Save or a Revert the files refuse: the page says why, also once no suite is left, and does not call one the other. */
void SaysWhyTheFilesWereRefused(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved");
    view.Document().Suite(0).episodesPerSeed = 3;
    std::ofstream(root / "eval" / "other.json") << "{ broken";
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().revert);
    std::string const reverted = Frame(view, nullptr);
    Check(Has(reverted, "Cannot reload: ") && !Has(reverted, "Not saved."), "a refused Revert is not called a refused Save: " + reverted);
    fs::remove(root / "eval" / "other.json");

    view.Document().Remove(0);
    std::ofstream(root / "eval" / "landing.json", std::ios::app) << "\n";
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().save);
    std::string const empty = Frame(view, nullptr);
    Check(view.Dirty() && Has(empty, "No suite yet") && Has(empty, ("Not saved. " + view.Status()).c_str()),
        "without any suite left, a refused Save says why: " + empty);
}

/** @brief What refused a Save is not said any more once the suites are again those of the files. */
void ARefusalGoesWithItsChange(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    Check(view.Save(), "the suite is saved");
    view.Document().Suite(0).name = "not a name";
    Check(!view.Save(), "a name that is not one is refused");
    view.Document().Suite(0).name = "landing";
    std::string const back = Frame(view, nullptr);
    Check(!view.Dirty() && !Has(back, "not a name"), "the page says nothing of a name it no longer has: " + back);

    // Stopped by a run, then nothing is left to save.
    view.Document().Suite(0).episodesPerSeed = 3;
    view.SetEditingAllowed(false);
    Check(!view.Save(), "a run refuses it");
    view.SetEditingAllowed(true);
    view.Document().Suite(0).episodesPerSeed = 1;
    std::string const free = Frame(view, nullptr);
    Check(!view.Dirty(), "nothing is left to save");
    Check(!Has(free, "Stop the active run"), "without a run nor a change, nothing asks to stop a run: " + free);
}

/** @brief The page marks a name when, and only when, Save refuses it for the one of another suite. */
void ANameIsMarkedWhenSaveRefusesIt(fs::path const& root)
{
    char const* const names[] = {"reach", "Reach", "REACH", "land", "Land"};
    unsigned state = 12345;
    auto const pick = [&state](unsigned count) { state = state * 1103515245U + 12345U; return (state >> 16) % count; };
    int marked = 0;
    int accepted = 0;
    for (int round = 0; round < 400; ++round)
    {
        fs::path const folder = root / std::to_string(round);
        fs::create_directories(folder);
        unsigned const onDisk = pick(4);
        for (unsigned file = 0; file < onDisk; ++file)
        {
            std::ofstream(folder / ("f" + std::to_string(file) + ".json")) << "{ \"schema\": \"ppokit.eval/1\", \"suite\": \"" << names[pick(5)]
                << "\", \"seeds\": [1], \"episodes\": 1, \"gates\": { \"success_rate\": \">= 0.5\" } }";
        }
        EvaluationView view(folder, root / "checkpoints", LandingMetrics());
        for (unsigned change = pick(4); change-- > 0;)
        {
            if (view.Document().Suites().empty() || pick(2) == 0) view.Document().Add();
            view.Document().Suite(pick(static_cast<unsigned>(view.Document().Suites().size()))).name = names[pick(5)];
        }
        bool shares = false;
        for (std::size_t suite = 0; suite < view.Document().Suites().size(); ++suite) shares = shares || view.Document().SharesItsFile(suite);
        std::string error;
        bool const saved = view.Document().Save(error);
        (shares ? marked : accepted)++;
        Check(saved != shares, "round " + std::to_string(round) + ": " + (shares ? "marked but saved" : "not marked but refused: " + error));
    }
    Check(marked > 50 && accepted > 50, "both cases were met: " + std::to_string(marked) + " marked, " + std::to_string(accepted) + " accepted");
}

/** @brief A name that is refused says why beside the field, once, and moves nothing. */
void ANameErrorMovesNothing(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    view.Document().Suite(view.Document().Add()).name = "other";
    Check(view.Save(), "the suites are saved: " + view.Status());
    view.SelectSuite("landing");
    view.ShowSettings(true);
    view.Document().Suite(0).firstSeed = 5; // Something to save already: the header does not change either.
    Frame(view, nullptr);
    Frame(view, nullptr);
    auto const before = view.LastHotspots();
    std::pair<char const*, char const*> const refused[] = {{"not a name", "Letters, digits and _ only"}, {"", "Give it a name"},
        {"Other", "Another suite has this name"}, {"-", "Letters, digits and _ only"}};
    for (auto const& [name, why] : refused)
    {
        view.Document().Suite(0).name = name;
        Frame(view, nullptr);
        auto const page = Frame(view, nullptr);
        auto const now = view.LastHotspots();
        std::size_t const said = page.find(why);
        Check(said != std::string::npos && page.find(why, said + 1) == std::string::npos && !Has(page, "cannot run"),
            std::string("'") + name + "' is refused once: " + page);
        Check(now.suite.name.x == before.suite.name.x && now.suite.name.y == before.suite.name.y
                && now.suite.addCondition.y == before.suite.addCondition.y && now.suite.keepBest.y == before.suite.keepBest.y
                && now.addSuite.y == before.addSuite.y && now.save.x == before.save.x,
            std::string("'") + name + "' moves nothing");
    }
}

/** @brief The settings as one reads them: conditions added and removed, the BEST kept by a box. */
void SettingsByHand(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    std::size_t const added = view.Document().Add();
    view.Document().Suite(added).name = "landing";
    view.ShowSettings(true);
    auto const suite = [&]() -> ppokit::editor::EditableSuite const& { return view.Document().Suites()[added]; };
    Frame(view, nullptr);
    Frame(view, nullptr);
    std::size_t const conditions = suite().gates.size();
    Click(view, nullptr, view.LastHotspots().suite.addCondition);
    Check(suite().gates.size() == conditions + 1 && suite().gates[0].metric != suite().gates[1].metric && view.Document().Problem(added).empty(),
        "\"+ Add a condition\" adds one on another metric: " + view.Document().Problem(added));
    Click(view, nullptr, view.LastHotspots().suite.removeCondition);
    Check(suite().gates.size() == conditions, "the bin removes its condition");
    // Every metric has its condition: there is none left to add.
    for (std::size_t click = 0; click < view.Document().MetricNames().size() + 2; ++click)
    {
        Frame(view, nullptr);
        if (view.LastHotspots().suite.addCondition.x > 0.F) Click(view, nullptr, view.LastHotspots().suite.addCondition);
    }
    Check(suite().gates.size() == view.Document().MetricNames().size() && !Has(Frame(view, nullptr), "+ Add a condition"),
        "the link goes with the last metric: " + std::to_string(suite().gates.size()));
    view.Document().Suite(added).gates.resize(1);

    view.Document().Suite(added).ranking.clear();
    Frame(view, nullptr);
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().suite.keepBest);
    auto const kept = Frame(view, nullptr);
    Check(suite().ranking.size() == 1 && suite().ranking.front().metric == suite().gates.front().metric && Has(kept, "compared on")
            && Has(kept, "highest first") && Has(kept, "+ Add a criterion"),
        "the box keeps a BEST, compared on what the suite asks: " + kept);
    Click(view, nullptr, view.LastHotspots().suite.keepBest);
    Check(suite().ranking.empty() && !Has(Frame(view, nullptr), "compared on"), "unchecked, no BEST is kept");
    // Unchecked by mistake: the criteria are not to choose again.
    view.Document().Suite(added).ranking = {{"stop_m", false}, {"mean_return", true}};
    Frame(view, nullptr);
    Frame(view, nullptr);
    Click(view, nullptr, view.LastHotspots().suite.keepBest);
    Check(suite().ranking.empty(), "the box unchecks two criteria too");
    Click(view, nullptr, view.LastHotspots().suite.keepBest);
    Check(suite().ranking.size() == 2 && suite().ranking[0].metric == "stop_m" && !suite().ranking[0].higher
            && suite().ranking[1].metric == "mean_return",
        "checked again, they come back: " + std::to_string(suite().ranking.size()));
    Click(view, nullptr, view.LastHotspots().suite.keepBest);
    // Beside the player, the bin of a condition is still inside the page.
    ImGuiIO& io = ImGui::GetIO();
    float const wide = io.DisplaySize.x;
    for (float const width : {406.F, 560.F, 640.F})
    {
        io.DisplaySize.x = width;
        Frame(view, nullptr);
        Frame(view, nullptr);
        ImVec2 const bin = view.LastHotspots().suite.removeCondition;
        Check(bin.x > 0.F && bin.x + ImGui::GetFrameHeight() * 0.5F < width - ImGui::GetStyle().WindowPadding.x,
            "the bin is in sight on a page of " + std::to_string(width) + " pixels: " + std::to_string(bin.x));
    }
    io.DisplaySize.x = wide;
    Frame(view, nullptr);
    Frame(view, nullptr);
    bool const before = suite().duringTraining;
    Click(view, nullptr, view.LastHotspots().suite.duringTraining);
    Check(suite().duringTraining != before && Has(Frame(view, nullptr), "Training goal") != before, "the box of the training is answered too");
}

/** @brief The suites side by side: short names, "+" and the menu of the rare actions. */
void SuitesSideBySide(fs::path const& root)
{
    using ppokit::studio::ShortSuiteNames;
    using Names = std::vector<std::string>;
    Check(ShortSuiteNames({"pong_validation", "pong_confirmation"}, "Pong") == Names{"validation", "confirmation"}, "the name of the project is not repeated");
    Check(ShortSuiteNames({"pong_validation", "smoke"}, "pong") == Names{"pong_validation", "smoke"}, "a suite with another beginning keeps them all whole");
    Check(ShortSuiteNames({"reach_a", "reach_b"}, "pong") == Names{"reach_a", "reach_b"}, "another common beginning says something");
    Check(ShortSuiteNames({"pong", "pong_"}, "pong") == Names{"pong", "pong_"}, "no name becomes empty");
    Check(ShortSuiteNames({"pong_validation"}, "") == Names{"pong_validation"}, "a project without a name");

    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.SetProject({}, "Moon lander");
    view.Document().Suite(view.Document().Add()).name = "moon_lander_validation";
    view.Document().Suite(view.Document().Add()).name = "moon_lander_smoke";
    Check(view.Save(), "the suites are saved: " + view.Status());
    auto const page = Frame(view, nullptr);
    Check(Has(page, "validation") && Has(page, "smoke") && !Has(page, "moon_lander"), "the page shows the short names: " + page);

    auto const menu = [&view](char const* label) {
        Click(view, nullptr, view.LastHotspots().more);
        std::string const open = Frame(view, nullptr);
        Check(Has(open, label), std::string("the menu has \"") + label + "\": " + open);
        if (ImGui::GetCurrentContext()->OpenPopupStack.empty()) return;
        ImGuiWindow* const popup = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
        std::size_t line = 0;
        for (char const* const item : {"Import ONNX", "Duplicate the suite", "Remove the suite", "Read the results again"})
        {
            if (std::string(item) == label) break;
            ++line;
        }
        Click(view, nullptr, ImVec2(popup->Rect().GetCenter().x,
            popup->Pos.y + popup->WindowPadding.y + (static_cast<float>(line) + 0.5F) * ImGui::GetTextLineHeightWithSpacing()));
    };
    view.SelectSuite("moon_lander_smoke");
    menu("Duplicate the suite");
    Check(view.Document().Suites().size() == 3 && view.SelectedSuite() == "moon_lander_smoke_copy", "the copy is shown: " + view.SelectedSuite());
    menu("Remove the suite");
    Check(view.Document().Suites().size() == 2 && view.SelectedSuite() != "moon_lander_smoke_copy", "and removed");
    menu("Import ONNX");
    Check(view.TakeExportRequest() == ppokit::editor::ExportAction::ImportOnnx && !view.TakeExportRequest(), "the import is asked once");
    view.Document().Suite(0).firstSeed = 9;
    menu("Read the results again");
    Check(view.Dirty(), "reading the results again keeps what is not saved");
    view.SetEditingAllowed(false);
    std::size_t const count = view.Document().Suites().size();
    menu("Remove the suite");
    Check(view.Document().Suites().size() == count, "nothing is removed while a program runs");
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
    auto const curve = [&view] { return view.Results().LastHotspots().curve.y > 0.F; };
    auto const initial = Frame(view, &journal);
    Check(curve() && Has(initial, "During training") && Has(initial, "95 %") && Has(initial, "target: at least 92 %")
            && !Has(initial, "Pass if") && !Has(initial, "300 m"),
        "results open first and use the recorded conditions even after the suite changed: " + initial);
    view.Results().SetCampaignsShown(true, false);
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
    Check(Has(other, "Mean episode length") && curve() && !Has(other.substr(other.find("During training")), "target")
            && Has(other, "Passed") && Has(other, ">= 92 %") && !view.Dirty(),
        "a measured metric outside the pass conditions has a curve without inheriting a threshold: " + other);
    for (auto& campaign : journal.evaluations) campaign.metrics.clear();
    auto& latest = journal.evaluations.back();
    latest.gates = {{"stop_m.mean", "<=", 420., 445., false}};
    latest.passed = false;
    auto const changed = Frame(view, &journal);
    Check(Has(changed, "445 m") && Has(changed, "<= 420 m") && Has(changed, "<= 450 m")
            && !curve(),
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
    Check(Has(empty, "No pass conditions") && !curve(),
        "a suite without conditions or measurements has no invented curve: " + empty);
    for (auto& campaign : journal.evaluations)
        campaign.metrics = {{"mean_return", -static_cast<double>(campaign.update)}};
    auto& io = ImGui::GetIO();
    auto const original = io.DisplaySize;
    io.DisplaySize = ImVec2(420.F, 650.F);
    auto const measured = Frame(view, &journal);
    Check(Has(measured, "Return per episode") && Has(measured, "-80") && curve()
            && !Has(measured, "target"),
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
    Check(!view.Dirty() && Has(Frame(view, &journal), "Return per episode"), "return to results during a run");
}

/** @brief Two suites under one name while it is typed: each is still chosen by a click. */
void TwoSuitesOfTheSameName(fs::path const& root)
{
    EvaluationView view(root / "eval", root / "checkpoints", LandingMetrics());
    view.Document().Suite(view.Document().Add()).name = "landing";
    view.Document().Suite(view.Document().Add()).name = "landing";
    view.Document().Suite(1).episodesPerSeed = 7;
    view.ShowSettings(true);
    Frame(view, nullptr);
    Frame(view, nullptr);
    Click(view, nullptr, ppokit::studio::SegmentCenter(1));
    std::string const page = Frame(view, nullptr);
    Check(page.find("70 in all") != std::string::npos, "the second suite of the same name is shown when it is clicked: " + page);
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
        Check(Has(empty, "[ Evaluate now ]") && Has(empty, "No suite yet") && Has(empty, "[ Add a suite ]")
                && !Has(empty, "Duplicate the suite") && !Has(empty, "[ Save ]"),
            "the empty evaluation view says how to create a suite: " + empty);

        Check(Has(empty, "[ Export LATEST ]") && !Has(empty, "C99") && !Has(empty, "ONNX")
                && view.LastHotspots().more.x > view.LastHotspots().exportMenu.x && view.LastHotspots().more.y == view.LastHotspots().exportMenu.y,
            "one Export button in the header, the import behind the menu beside it: " + empty);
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
        ChooseAgentToExport(view);
        Click(view, nullptr, view.LastHotspots().more);
        Check(Has(Frame(view, nullptr), "Import ONNX") && !ImGui::GetCurrentContext()->OpenPopupStack.empty(), "the menu offers the import");
        if (!ImGui::GetCurrentContext()->OpenPopupStack.empty())
        {
            // The only action of the menu while there is no suite.
            ImVec2 const import = ImGui::GetCurrentContext()->OpenPopupStack.back().Window->Rect().GetCenter();
            Click(view, nullptr, import);
        }
        Check(view.TakeExportRequest() == Action::ImportOnnx && !view.TakeExportRequest() && !view.Dirty(),
            "ONNX import leaves the project untouched");
        Click(view, nullptr, view.LastHotspots().addSuite);
        Check(view.Document().Suites().size() == 1, "\"Add a suite\" adds a suite");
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
        Check(Has(fresh, "[ Save ]") && !Has(fresh, "cannot run")
                && Has(fresh, "Suite settings") && Has(fresh, "Pass if") && Has(fresh, "Results"),
            "a new suite opens its settings, with something to save and the results in the other tab: " + fresh);
        Check(Has(fresh, "Play") && Has(fresh, "seeds from") && Has(fresh, "episode each: 10 in all.")
                && Has(fresh, "Pass if") && Has(fresh, "+ Add a condition") && Has(fresh, "Metrics")
                && Has(fresh, "[ ] Run it every") && !Has(fresh, "Training goal"),
            "the rules are a row each; a suite that does not run during training has no end condition: " + fresh);
        Check(Has(fresh, "success_rate also counts a lost game as a success."), "a condition that a losing agent passes says so: " + fresh);
        Click(view, nullptr, view.LastHotspots().results);
        auto const unplayed = Frame(view, nullptr);
        Check(Has(unplayed, "Not evaluated yet") && !Has(unplayed, "Pass if"), "the results of a suite never evaluated say so");
        Click(view, nullptr, view.LastHotspots().settings);
        Check(view.Dirty() && view.Document().Problem(added).empty(), "a new suite is valid as it is");
        auto const originalSize = io.DisplaySize;
        auto& padding = ImGui::GetStyle().FramePadding;
        auto const originalPadding = padding;
        io.DisplaySize.x = 406.F;
        padding.x = 20.F;
        auto const narrow = Frame(view, nullptr);
        ImVec2 const save = view.LastHotspots().save;
        Check(Has(narrow, "[ Save ]") && save.x > 0.F && save.x + ppokit::studio::IconLabelButtonWidth("Save") * 0.5F <= io.DisplaySize.x
                && view.LastHotspots().more.x < io.DisplaySize.x && view.LastHotspots().evaluate.x > 0.F,
            "on a narrow page Save stays inside the window: " + narrow);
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
        Check(Has(edited, "[x] Run it every") && Has(edited, "Reached when this suite passes.")
                && Has(edited, "[x] the best agent that passes during the training")
                && edited.find("compared on") < edited.find("highest first") && edited.find("highest first") < edited.find("then on")
                && edited.find("then on") < edited.find("lowest first") && Has(edited, "+ Add a criterion"),
            "frequency, end condition and BEST criteria read as sentences, in the order they are compared: " + edited);
        Check(Has(edited, "92 %") && suite.gates.front().threshold == 0.92,
            "the rate has a percent preview without changing the saved fraction");

        // A suite that only measures: ppokit-run plays it, so the Studio accepts and saves it.
        suite.gates.clear();
        auto const measuring = Frame(view, nullptr);
        Check(view.Document().Problem(added).empty() && Has(measuring, "Always: it only measures.") && !Has(measuring, "cannot run"),
            "a suite without condition is valid and says that it only measures: " + measuring);
        Check(view.Save() && ppokit::eval::LoadEvaluationSuite(folder / "validation.json", metrics).gates.empty(),
            "it is saved, and ppokit-run reads it without a condition");
        suite.gates = {{"stopped.rate", true, 0.92}};
        suite.gates.front().metric = "landed.rate";
        Check(!view.Save(), "a suite ppokit-run would refuse is not saved");
        auto const refused = Frame(view, nullptr);
        std::size_t const reason = refused.find("landed.rate", refused.find("This suite cannot run."));
        Check(Has(refused, "This suite cannot run.") && reason != std::string::npos && !Has(refused, "Not saved."),
            "the refusal is said once, in the settings of the suite: " + refused);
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
        Check(packaged.find("Packaged BEST") != std::string::npos && packaged.find("HISTORICAL_BEST") != std::string::npos
                && packaged.find("update 610") != std::string::npos,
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
        Check(rendered.find("Last evaluation") != std::string::npos && rendered.find("Passed") != std::string::npos
                && rendered.find("HISTORICAL_BEST") != std::string::npos && rendered.find("update 610") != std::string::npos
                && rendered.find("2 of 2") != std::string::npos && rendered.find("Stopped") != std::string::npos
                && Has(rendered, "from 3 to 4"),
            "a standalone evaluation displays its actor, update, episodes and metrics without a training journal");
        Check(!Has(rendered, "failed out of") && Has(rendered, "all passed") && !Has(rendered, "lowest returns"), "all episodes passed: " + rendered);
        view.Results().SetMetricsShown(true);
        auto const measured = Frame(view, nullptr);
        Check(Has(measured, "Stop_m") && Has(measured, "410") && Has(measured, "Termination rate"), "the other metrics are behind a fold: " + measured);
        view.Results().SetMetricsShown(false);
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
        Check(Has(missed, "1 failed out of 2") && Has(missed, "stopped = no") && missed.find("Episode 2") < missed.find("Episode 1")
                && Has(missed, "50 %") && Has(missed, "at least 92 %") && Has(missed, "Failed") && Has(missed, "1 of 2")
                && view.LastHotspots().firstWatch.x == 0.F, "the failed episodes come first; a task without a viewer has nothing to watch: " + missed);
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
        Check(Has(lowest, "lowest returns first") && lowest.find("Episode 2") < lowest.find("Episode 1")
                && !Has(lowest, "failed"), "without a flag, lowest returns first: " + lowest);
        view.SetWatchAvailable(true);
        Frame(view, nullptr);
        Check(view.LastHotspots().firstWatch.x > 0.F, "a game with a viewer offers to watch an episode");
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
        Check(OnDemand(both) && Has(both, "Fixed opponent") && Has(both, "bbbbbbbbbb")
                && Has(both, "Wins / draws / losses") && Has(both, "0 / 2 / 0"),
            "the match is separate from the ordinary evaluation and names the opponent: " + both);
        // The result of the last "Evaluate now" comes first, with its verdict: the one before it does not hide it.
        auto const dated = [&](fs::path const& file, int seconds) {
            fs::last_write_time(file, fs::file_time_type::clock::now() + std::chrono::seconds(seconds));
            view.RefreshResults();
            return Frame(view, nullptr);
        };
        auto const matchLast = dated(matchFile, 5);
        Check(Says(matchLast, "Fixed opponent", "Passed") && matchLast.find("Fixed opponent") < matchLast.find("Last evaluation"),
            "a match played after the evaluation comes first and says that it passed: " + matchLast);
        auto const matchBefore = dated(resultFile, 10);
        Check(Says(matchBefore, "Fixed opponent", "Passed") && matchBefore.find("Last evaluation") < matchBefore.find("Fixed opponent"),
            "an evaluation played after the match comes first: " + matchBefore);
        match["passed"] = false;
        match["gates"][0]["passed"] = false;
        std::ofstream(matchFile) << match.dump();
        auto const missedMatch = dated(matchFile, 15);
        Check(Says(missedMatch, "Fixed opponent", "Failed") && missedMatch.find("Fixed opponent") < missedMatch.find("Last evaluation"),
            "a match that misses a condition says so: " + missedMatch);
        // Training went on since the match: what it says of the agent now stays first.
        ppokit::runtime::RunLog trained;
        trained.evaluations.resize(1);
        trained.evaluations[0].suite = "validation";
        trained.evaluations[0].update = 700;
        auto const since = Frame(view, &trained);
        Check(since.find("During training") < since.find("Fixed opponent"), "the match of an earlier update follows: " + since);
        fs::remove(resultFile);
        Check(Has(Frame(view, nullptr), "0 / 2 / 0"), "the match alone still shows the score");
        match["opponent"]["wins"] = 1;
        std::ofstream(matchFile) << match.dump();
        view.RefreshResults();
        auto const invalid = Frame(view, nullptr);
        Check(Has(invalid, "cannot be read") && !Has(invalid, "/ 2 /"),
            "more outcomes than episodes clears the previous score and reports a problem");
        fs::remove(matchFile);
        Check(!Has(Frame(view, nullptr), "Last evaluation"),
            "removing the report clears its old result");
        // An evaluation of the latest agent goes once a later campaign says how that agent does now.
        standalone["policy_role"] = "LATEST";
        std::ofstream(resultFile) << standalone.dump();
        ppokit::runtime::RunLog later;
        later.evaluations.resize(1);
        later.evaluations[0].suite = "validation";
        later.evaluations[0].update = 600;
        Check(OnDemand(Frame(view, &later)), "the evaluation of update 610 is the newest result");
        later.evaluations[0].update = 700;
        auto const newer = Frame(view, &later);
        Check(!OnDemand(newer) && Has(newer, "Last evaluation") && Has(newer, "Update 700"), "the campaign of update 700 replaces it: " + newer);
        // The same update number does not make the same agent: another training may have reached it.
        {
            fs::path const policy = checkpoints / "policy.ppokit";
            fs::path const checkpoint = checkpoints / "latest.ppokit";
            auto changed = [step = 1](fs::path const& file, char const* text) mutable {
                std::ofstream(file) << text;
                fs::last_write_time(file, fs::file_time_type::clock::now() + std::chrono::seconds(3 * step++));
            };
            char const* const former = "Former agent: Passed";
            later.evaluations[0].update = 610;
            view.SetProject({policy, checkpoint});
            auto const same = Frame(view, &later);
            Check(OnDemand(same) && Says(same, "Last evaluation", "Passed") && !Has(same, former),
                "the agent evaluated is the one of the project: " + same);
            changed(policy, "another policy");
            auto const replaced = Frame(view, &later);
            Check(Says(replaced, "Last evaluation", former),
                "another agent at the same update: the result is the former one's: " + replaced);
            Check(Has(Frame(view, nullptr), former), "without a campaign too");
            changed(checkpoint, "policy");
            Check(Says(Frame(view, &later), "Last evaluation", "Passed"), "the checkpoint may be what was evaluated");
            fs::remove(checkpoint);
            fs::remove(policy);
            Check(Has(Frame(view, &later), former), "a training started from scratch has archived that agent");
            changed(policy, "policy");
            Check(Says(Frame(view, &later), "Last evaluation", "Passed"), "the same policy put back is recognised");
            standalone["policy_sha256"] = "";
            standalone["curriculum"] = {{"stage", 1}, {"name", "medium"}};
            changed(resultFile, standalone.dump().c_str());
            auto const old = Frame(view, &later);
            Check(Says(old, "Last evaluation", "Passed") && Has(old, "which agent is not recorded") && Has(old, "stage medium"),
                "a report without digest does not claim to be of this agent: " + old);
            standalone["policy_sha256"] = std::string(64, 'a');
            standalone["policy_role"] = "CUSTOM";
            changed(resultFile, standalone.dump().c_str());
            Check(Says(Frame(view, &later), "Last evaluation", "Passed"), "a policy picked by hand is compared with nothing");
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
        Check(Says(Frame(view, nullptr), "Last evaluation", "Passed"),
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
            Check(Has(Frame(view, &journal), "Former agent: Passed") != same, "the BEST evaluated is compared with the BEST kept");
            if (!same) continue;
            fs::rename(checkpoints / "best", checkpoints / "archived");
            Check(Has(Frame(view, &journal), "Former agent: Passed"), "a training from scratch archived the BEST: nothing is current");
            fs::rename(checkpoints / "archived", checkpoints / "best");
            Check(Says(Frame(view, &journal), "Last evaluation", "Passed"), "the BEST put back is recognised");
        }
        view.SetProject({});
        fs::remove(resultFile);
        view.RefreshResults();
        // The campaigns of the journal: latest first, the condition that failed in plain words, the BEST marked.
        {
            ppokit::runtime::RunLog const campaigns = LongJournal("validation");
            view.RefreshResults();
            view.Results().SetCampaignsShown(false, false);
            Check(Has(Frame(view, &campaigns), "Every evaluation") && !Has(Frame(view, &campaigns), "update 40"), "the campaigns wait behind a fold");
            view.Results().SetCampaignsShown(true, false);
            auto const latest = Frame(view, &campaigns);
            Check(Has(latest, "update 80") && Has(latest, "update 40") && !Has(latest, "update 30")
                    && latest.find("update 80") < latest.find("update 40") && Has(latest, "Show all 8 evaluations"),
                "the five latest campaigns are listed, latest first, the others behind a link: " + latest);
            Check(Has(latest, "failed: stopped.rate below 92 % (+1 more)") && Has(latest, "passed") && Has(latest, "not yet")
                    && Has(latest, ">= 92 %") && Has(latest, "stop_m.mean") && Has(latest, "<= 450 m"),
                "the history separates verdict and goal and shows all recorded targets with their units: " + latest);
            view.Results().SetCampaignsShown(true, true);
            auto const all = Frame(view, &campaigns);
            Check(Has(all, "update 10") && Has(all, "Show the latest ones only"), "\"Show all\" lists every campaign");
            if (auto const best = ppokit::eval::ReadBest(checkpoints, "validation"))
            {
                // The line of the BEST above the table names its update too.
                std::string const table = all.substr(all.find('\n', all.find("BEST update")));
                std::string const row = table.substr(table.rfind("update 10"));
                Check(best->update == 10 && row.find("BEST") < row.find('\n'),
                    "the campaign whose policy is the BEST is marked: " + row.substr(0, row.find('\n')));
            }
            view.Results().SetCampaignsShown(false, false);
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
        ImVec2 const evaluate = view.LastHotspots().evaluate;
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
        Click(view, nullptr, view.LastHotspots().evaluate);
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
    NotEvaluatedYet(root / "not_evaluated");
    SaveWhenThereIsSomethingToSave(root / "save");
    SaysWhyTheFilesWereRefused(root / "refused");
    ANameIsMarkedWhenSaveRefusesIt(root / "random_names");
    ARefusalGoesWithItsChange(root / "refusal_goes");
    ANameErrorMovesNothing(root / "name");
    SettingsByHand(root / "settings");
    TwoSuitesOfTheSameName(root / "same_name");
    SuitesSideBySide(root / "suites");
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
