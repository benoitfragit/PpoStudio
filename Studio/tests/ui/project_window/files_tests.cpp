// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the window says of a program that fails, and of files changed or broken outside it.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

/** @brief task.json changed in another editor while a choice waits to be saved: the choice stays, the advice is new. */
void TaskChangedWhileUnsaved(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    for (editor::AlgorithmEntry const& entry : editor::AlgorithmCatalog())
        if (std::string_view(entry.name) == "sac") window.Training()->Document().UseAlgorithm(&entry);
    auto const asksTanh = [&] {
        auto const issues = window.Issues();
        return std::any_of(issues.begin(), issues.end(),
            [](auto const& issue) { return issue.fix == editor::ReadinessFix::TanhActions; });
    };
    nlohmann::ordered_json task = ReadOrderedJson(folder / "task.json");
    bool const already = !asksTanh();
    Check(!window.ChangeActionKind("move", editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Unsaved() && ReadOrderedJson(folder / "task.json") == task,
        "an action change cannot discard unsaved training settings");
    Check(TaskTab(window, "Observations").find("The agent sees") != std::string::npos, "the observations are shown");
    ImVec2 const add = FindItem(window, "Add");
    ImGui::GetIO().AddMousePosEvent(add.x, add.y);
    std::string hovered;
    for (int frame = 0; frame < 30; ++frame) Frame(window, &hovered);
    Check(add.x > 0.F && hovered.find("Save or revert") != std::string::npos,
        "the task explains the unsaved changes before the user starts a draft: " + hovered);
    Click(window, add);
    Check(ImGui::GetCurrentContext()->OpenPopupStack.empty(), "and a click on the dimmed button starts none");
    for (auto& action : task.at("actions")) action["map"] = already ? "clip" : "tanh";
    WriteOrderedJson(folder / "task.json", task);
    Check(PollUntil(window, [&] { return asksTanh() == already; }, std::chrono::seconds(5)) && window.Unsaved(),
        "the page judges the task as it is now, and keeps the choice not saved yet");
}

/**
 * @brief A program that fails says why in the status line, in plain words and with what to do:
 *        the last sentence ppokit-run signed, without the folder of the project nor the name of an exception.
 */
void FailuresInPlainWords(std::filesystem::path const& root, std::vector<std::filesystem::path> const& programs)
{
    using Command = schema::ProjectCommand;
    std::filesystem::path const folder = CopyReach(root / "project");
    // Without its curriculum, which this small task completes in a fraction of a second: a training
    // asked to be long must still hold the project when the next one starts.
    schema::Project project = schema::LoadProject(folder);
    project.externalCurriculum.clear();
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, programs);
    Check(window.Launch(Command::Train), "the project of the failures trains: " + window.Status());
    WaitForProgram(window);
    auto const said = [&](Command command, std::string const& what) {
        Check(window.Launch(command), what + " starts: " + window.Status());
        WaitForProgram(window);
        Check(window.StatusIsError() && window.Status().find("exit code") == std::string::npos
                && window.Status().find(folder.string()) == std::string::npos,
            what + ": the status is the cause, not an exit code nor a folder: " + window.Status());
        return window.Status();
    };

    // The same project trains elsewhere (another window, a terminal).
    {
        studio::ProjectWindow elsewhere(folder, programs);
        elsewhere.Launching().budget = studio::LaunchSettings::Budget::Absolute;
        elsewhere.Launching().updates = 1000000;
        Check(elsewhere.Launch(Command::Train), "a long training starts in another window: " + elsewhere.Status());
        // An update done, not the "Resuming ... at update 1." said before the training holds the project.
        for (int frame = 0; frame < 6000 && !ConsoleHas(elsewhere, "  episodes "); ++frame)
        {
            Frame(elsewhere);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        Frame(elsewhere);
        Check(elsewhere.Running(), "the other window still trains: " + elsewhere.Status());
        Check(said(Command::Train, "Train while the project trains elsewhere")
                == "This project is busy in another window or a terminal: wait for it to end, or stop it there.",
            "a second training on the project says who holds it: " + window.Status());
        Frame(elsewhere);
        std::string last;
        for (std::string const& line : elsewhere.ConsoleLines()) last = line;
        Check(elsewhere.Running(), "and the first one goes on: " + elsewhere.Status() + " [" + last + "]");
        elsewhere.RequestStop();
        WaitForProgram(elsewhere);
    }

    // A game that draws nothing leaves its score: there was nothing else to see.
    Check(window.Launch(Command::Inference), "Play starts: " + window.Status());
    WaitForProgram(window);
    Check(!window.StatusIsError() && window.Status().rfind("Play finished: return per episode ", 0) == 0 && window.Status().back() == '.',
        "Play without a player ends with the score: " + window.Status());

    // A file the user chose that is not there.
    window.Launching().inference.role = "CUSTOM";
    std::snprintf(window.Launching().inference.customFile.data(), window.Launching().inference.customFile.size(), "elsewhere.ppokit");
    Check(said(Command::Inference, "Play of a file that is not there") == "No agent file at elsewhere.ppokit. Choose another one in Launch settings.",
        "a custom agent file that does not exist is named: " + window.Status());
    window.Launching().inference.role.clear();

    // A file broken after the window read it: the program refuses it, and the status says which and where.
    std::string const kept = ReadText(folder / "eval" / "smoke.json");
    std::ofstream(folder / "eval" / "smoke.json") << "{ \"schema\": ,,, }";
    std::string const broken = said(Command::Evaluate, "Evaluate with a broken test file");
    std::string const fix = " Fix the file, then press Evaluate.";
    Check(broken.rfind("Nothing was started: smoke.json cannot be read, line 1.", 0) == 0
            && broken.find("json.exception") == std::string::npos && broken.size() > fix.size()
            && broken.compare(broken.size() - fix.size(), fix.size(), fix) == 0,
        "a file that does not read is named with the place and what to do: " + broken);
    Check(ConsoleHas(window, "json.exception"), "the Console keeps the error as the program gave it");
    std::ofstream(folder / "eval" / "smoke.json") << kept;

#ifndef _WIN32
    // A training that can only start from scratch: the message has the button that asks for it.
    {
        std::filesystem::path const refusing = root / "refusing";
        std::filesystem::create_directories(refusing);
        std::ofstream(refusing / "ppokit-run") << "#!/bin/sh\necho \"$@\"\n"
            "case \"$*\" in *--fresh*) exit 0;; esac\necho 'ppokit-run: the task changed: start from scratch (--fresh)' >&2\nexit 1\n";
        std::filesystem::permissions(refusing / "ppokit-run", std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
        std::filesystem::path const trained = CopyReach(root / "refused");
        std::filesystem::copy(folder / "checkpoints", trained / "checkpoints", std::filesystem::copy_options::recursive);
        studio::ProjectWindow refused(trained, {refusing / "ppokit-run"});
        Check(refused.Launch(Command::Train), "a training of another task starts: " + refused.Status());
        WaitForProgram(refused);
        Check(refused.StatusIsError() && refused.Status() == "Train failed: the task changed: start from scratch.",
            "the status says the way out: " + refused.Status());
        ImVec2 const fresh = FindItem(refused, "Start from scratch");
        Check(fresh.x >= 0.F, "and offers it");
        Click(refused, fresh);
        Check(refused.Launching().start == studio::LaunchSettings::Start::Fresh
                && refused.Status() == "The next Train starts from scratch. The former agent will be archived.",
            "one click asks for it: " + refused.Status());
        std::string text;
        Frame(refused, &text);
        Check(text.find("[ Start from scratch ]") == std::string::npos, "the offer goes with its message: " + text);
        Check(refused.Launch(Command::Train), "the next Train starts: " + refused.Status());
        WaitForProgram(refused);
        Check(ConsoleHas(refused, "--fresh") && !refused.StatusIsError(), "from scratch: " + refused.Status());
    }

    // A program ended from outside, and one that crashes: a shell that sends itself the signal.
    auto const endedBy = [&](char const* signal) {
        std::filesystem::path const own = CopyReach(root / (std::string("ended_by_") + signal));
        std::filesystem::path const program = own / "own_trainer";
        std::ofstream(program) << "#!/bin/sh\nkill -" << signal << " $$\n";
        std::filesystem::permissions(program, std::filesystem::perms::owner_all, std::filesystem::perm_options::add);
        auto project = schema::LoadProject(own);
        project.program.executable = "own_trainer";
        project.program.train = schema::ProjectCommandLine{{}, {}};
        schema::SaveProject(project);
        studio::ProjectWindow owned(own, {program});
        Check(owned.Launch(Command::Train), std::string("a program that ends by ") + signal + " starts: " + owned.Status());
        WaitForProgram(owned);
        Check(owned.StatusIsError(), "a program ended by a signal is a failure");
        return owned.Status();
    };
    std::string const killed = endedBy("KILL");
    Check(killed == "Train was killed from outside (often a lack of memory).", "a killed program says so: " + killed);
    std::string const crashed = endedBy("SEGV");
    Check(crashed == "Train crashed: see the Console.", "a crash is called a crash: " + crashed);
#endif
}

/**
 * @brief A configuration file repaired in another editor is read by itself: the page is back with
 *        its form, without a click and without opening the project again.
 */
void RepairedFileIsReadAgain(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    auto const breakFile = [&](char const* file) {
        std::string kept = ReadText(folder / file);
        std::ofstream(folder / file) << "{ this is not JSON";
        return kept;
    };
    {
        std::string const kept = breakFile("training.json");
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Training);
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(window.Training() == nullptr && !window.IssueText(Section::Training).empty() && page.find("cannot be read") != std::string::npos,
            "a training.json that does not read leaves the page without its form: " + page);
        std::ofstream(folder / "training.json") << kept;
        PollUntil(window, [&] { return window.Issues().empty(); }, std::chrono::seconds(5));
        Frame(window, &page);
        Check(window.Training() != nullptr && window.Issues().empty() && page.find("cannot be read") == std::string::npos,
            "the repaired file is read by itself: the form is back: " + window.IssueText(Section::Training));
        Check(std::count_if(window.ConsoleLines().begin(), window.ConsoleLines().end(),
                  [](std::string const& line) { return line.rfind("! training.json", 0) == 0; }) == 1,
            "the Console said the error once, not at each reading");
    }
    for (char const* const file : {"training.json", "eval/smoke.json", "task.json"})
    {
        std::string const kept = breakFile(file);
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Frame(window);
        Check(!window.Issues().empty() && (window.Training() == nullptr || window.Evaluation() == nullptr),
            std::string("a broken ") + file + " is a problem of the project");
        // Train asked on the broken project: the status names the file, not an exit code.
        if (window.Launch(schema::ProjectCommand::Train)) WaitForProgram(window);
        Check(window.Status() == "Nothing was started: " + std::filesystem::path(file).filename().string()
                    + " cannot be read, line 1. Fix the file, then press Train."
                && window.StatusIsError(),
            std::string("Train with a broken ") + file + " says which file does not read: " + window.Status());
        std::ofstream(folder / file) << kept;
        Check(PollUntil(window, [&] { return window.Issues().empty(); }, std::chrono::seconds(5))
                && window.Network() != nullptr && window.Training() != nullptr && window.Evaluation() != nullptr,
            std::string("a repaired ") + file + " is read by itself, and every page is back: " + window.IssueText(Section::Training)
                + window.IssueText(Section::Evaluation) + window.IssueText(Section::Task));
        Check(window.Status().empty(), "what the status said of the broken file goes with the problem: " + window.Status());
        window.Show(Section::Evaluation);
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(page.find("smoke") != std::string::npos && window.Evaluation()->SelectedSuite() == "reach_smoke",
            "the tests are on their page again: " + page);
    }
    // A suite that is refused closes the page of them all, not the export of the BEST another one keeps.
    std::filesystem::path const manifest = eval::BestManifest(folder / "checkpoints", "reach_smoke");
    std::filesystem::create_directories(manifest.parent_path());
    std::ofstream(manifest) << "{}";
    std::ofstream(folder / "eval" / "refused.json") << R"({"suite": "refused"})";
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Evaluation);
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(window.Evaluation() == nullptr && page.find("[ Export BEST ]") != std::string::npos,
            "the BEST of a suite that reads is still offered: " + page);
    }
    std::filesystem::remove(folder / "eval" / "refused.json");
    std::filesystem::remove_all(manifest.parent_path());
}

/**
 * @brief The files of the project written by another editor while the window is open: a page
 *        without unsaved changes shows them by itself; one with unsaved changes keeps them, and
 *        its Save overwrites nothing.
 */
void FilesChangedInAnotherEditor(std::filesystem::path const& into);

/**
 * @brief training.json, then project.json, written while the window is open, as someone who
 *        makes a project file by file does: nothing was changed in Studio, so nothing stands in the way.
 */
void FilesWrittenWhileOpen(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const training = folder / "training.json";
    std::filesystem::path const manifest = folder / "project.json";
    std::string const trainingText = ReadText(training);
    auto const soon = std::chrono::seconds(5);
    std::filesystem::remove(training);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    Check(window.Training() != nullptr && !window.Unsaved(), "the defaults of a missing training.json are no unsaved change");
    std::ofstream(training, std::ios::binary) << trainingText;
    Check(window.SaveAll() && ReadText(training) == trainingText, "a file just written is not overwritten: " + window.Status());
    nlohmann::ordered_json const ppo = ReadOrderedJson(training).at("ppo");
    Check(PollUntil(window,
              [&] { return window.Training() != nullptr && window.Issues().empty()
                      && window.Training()->Document().Values()[core::PpoParameter::Epochs] == ppo.at("epochs"); }, soon),
        "the new training.json is read by itself");

    std::string const kept = ReadText(manifest);
    nlohmann::ordered_json changed = ReadOrderedJson(manifest);
    changed["name"] = "renamed";
    WriteOrderedJson(manifest, changed);
    Check(PollUntil(window, [&] { return window.Project().name == "renamed"; }, soon) && window.Issues().empty(),
        "a project.json written in another editor is taken by itself");
    std::ofstream(manifest) << "{ broken";
    Check(PollUntil(window, [&] { return !window.Issues().empty(); }, soon) && window.Project().name == "renamed"
            && window.Training() != nullptr, "broken, it is a problem and the project stays as it was");
    std::ofstream(manifest, std::ios::binary) << kept;
    Check(PollUntil(window, [&] { return window.Issues().empty() && window.Project().name != "renamed"; }, soon),
        "and it is taken once repaired");
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    WriteOrderedJson(manifest, changed);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(1500));
    Check(window.Project().name != "renamed" && window.Unsaved(), "an unsaved change is not dropped for project.json");
    Check(window.SaveAll() && PollUntil(window, [&] { return window.Project().name == "renamed"; }, soon),
        "once saved, project.json is taken");
}

void FilesChangedInAnotherEditor(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const training = folder / "training.json";
    std::filesystem::path const suite = folder / "eval" / "smoke.json";
    auto const writeEpochs = [&](int epochs) {
        nlohmann::ordered_json json = ReadOrderedJson(training);
        json["ppo"]["epochs"] = epochs;
        WriteOrderedJson(training, json);
    };
    auto const epochs = [](studio::ProjectWindow& window) {
        return window.Training() == nullptr ? -1. : window.Training()->Document().Values()[core::PpoParameter::Epochs];
    };
    auto const soon = std::chrono::seconds(5);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    Frame(window);
    Check(window.Training() != nullptr && window.Evaluation() != nullptr, "the project opens with its pages");

    writeEpochs(7);
    Check(PollUntil(window, [&] { return epochs(window) == 7.; }, soon), "a value written in another editor is shown by itself");
    std::string const kept = ReadText(training);
    std::ofstream(training) << "{ broken";
    Check(PollUntil(window, [&] { return window.Training() == nullptr; }, soon) && !window.Issues().empty(),
        "a file broken in another editor is a problem of its page, not old values");
    std::ofstream(training) << kept;
    Check(PollUntil(window, [&] { return epochs(window) == 7. && window.Issues().empty(); }, soon), "and it is back once repaired");

    // Changed on both sides: neither the page nor the file loses anything.
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    writeEpochs(9);
    std::string const theirs = ReadText(training);
    PollUntil(window, [] { return false; }, std::chrono::milliseconds(1500));
    Check(epochs(window) == 3. && window.Unsaved(), "an unsaved change is not replaced by the file");
    Check(!window.SaveAll() && ReadText(training) == theirs
            && window.Status() == "training.json was not saved: the file changed on disk. Press Revert, then change it again.",
        "Save overwrites nothing and says what to do: " + window.Status());
    window.Training()->Revert();
    Check(epochs(window) == 9. && !window.Unsaved(), "Revert shows the file as it is");
    window.Training()->Document().Set(core::PpoParameter::Epochs, 3.0);
    Check(window.SaveAll() && ReadOrderedJson(training).at("ppo").at("epochs") == 3, "then a change is saved: " + window.Status());

    // A metric added to the task is a change its pages have to know: a test may use it at once.
    nlohmann::ordered_json task = ReadOrderedJson(folder / "task.json");
    task["metrics"]["laps"] = nlohmann::ordered_json::object({{"kind", "number"}});
    WriteOrderedJson(folder / "task.json", task);
    nlohmann::ordered_json changed = ReadOrderedJson(suite);
    changed["gates"]["laps.mean"] = ">= 1";
    WriteOrderedJson(suite, changed);
    Check(PollUntil(window,
              [&] { return window.Issues().empty() && window.Evaluation() != nullptr
                      && window.Evaluation()->Document().Suites().front().gates.size() == 3; }, soon),
        "a metric added in another editor is known to the tests: " + window.IssueText(studio::ProjectWindow::Section::Evaluation));
    changed["episodes"] = 11;
    WriteOrderedJson(suite, changed);
    Check(PollUntil(window,
              [&] { return window.Evaluation() != nullptr && window.Evaluation()->Document().Suites().front().episodesPerSeed == 11; }, soon),
        "a test written in another editor is shown by itself");
    window.Evaluation()->Document().Suite(0).episodesPerSeed = 5;
    changed["episodes"] = 12;
    WriteOrderedJson(suite, changed);
    std::string const theirSuite = ReadText(suite);
    Check(!window.SaveAll() && ReadText(suite) == theirSuite && window.Status().find("the file changed on disk") != std::string::npos,
        "Save overwrites no test changed meanwhile: " + window.Status());
}

void Checks(std::filesystem::path const& root)
{
    std::vector<std::filesystem::path> const programs{RunnerProgram()};
    TaskChangedWhileUnsaved(root / "task_changed");
    FailuresInPlainWords(root / "failures", programs);
    RepairedFileIsReadAgain(root / "read_again");
    FilesChangedInAnotherEditor(root / "other_editor");
    FilesWrittenWhileOpen(root / "written_while_open");
}

} // namespace

int main()
{
    return RunChecks("files", Checks);
}
