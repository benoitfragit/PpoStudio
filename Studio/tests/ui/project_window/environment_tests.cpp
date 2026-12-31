// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The pages of the environment: actions, rewards and their weights, the check.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

/**
 * @brief The Task page changes the kind of an action: task.json is rewritten, the project is
 *        reloaded with the new kind, and the confirmation names the saved models it invalidates.
 */
void ActionKindEditing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::filesystem::create_directories(folder / "checkpoints");
    std::ofstream(folder / "checkpoints" / "latest.ppokit") << "a model saved for the continuous action";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    ImGuiID scope = 0;
    auto const observations = TaskTab(window, "Observations", &scope);
    auto const original = ReadText(window.Project().Task());
    auto& io = ImGui::GetIO();
    auto const size = io.DisplaySize;
    io.DisplaySize = ImVec2(640.F, 480.F);
    Frame(window);
    Frame(window);
    ImVec2 const add = FindItem(window, "+ Add observation", scope);
    Check(add.x >= 0.F, "an observation can be added from a compact window");
    if (add.x >= 0.F)
    {
        Click(window, add);
        Check(!ImGui::GetCurrentContext()->OpenPopupStack.empty(), "adding opens an editor");
        io.AddKeyEvent(ImGuiKey_Escape, true);
        Frame(window);
        io.AddKeyEvent(ImGuiKey_Escape, false);
        Frame(window);
        Check(ImGui::GetCurrentContext()->OpenPopupStack.empty() && ReadText(window.Project().Task()) == original
                && !window.Unsaved(), "Escape cancels the draft without changing a byte");
    }
    io.DisplaySize = size;
    auto const rewards = TaskTab(window, "Rewards");
    auto page = TaskTab(window, "Actions");
    Check(observations.find("The agent sees") != std::string::npos && observations.find("+ Add observation") != std::string::npos
            && rewards.find("It is rewarded for") != std::string::npos && rewards.find("+ Add reward") != std::string::npos
            && page.find("The agent controls") != std::string::npos && page.find("+ Add action") != std::string::npos
            && page.find("(read-only)") == std::string::npos && page.find("Continuous") != std::string::npos
            && page.find("Edit") != std::string::npos && page.find("Validated schema") == std::string::npos,
        "the three Task tabs offer editing, 'move' being continuous: " + page);
    for (auto const* tab : std::initializer_list<std::string const*>{&observations, &rewards, &page})
        Check(tab->find("Check environment") != std::string::npos && tab->find("Open task.json") != std::string::npos
                && InOrder(*tab, {"It is judged on", "Evaluation", "Show details"}),
            "common Task controls remain available from every tab: " + *tab);

    auto const manifest = window.Project().Manifest();
    auto const savedManifest = ReadText(manifest);
    std::ofstream(manifest, std::ios::binary) << savedManifest << '\n';
    Check(!window.ChangeActionMap({"move"}, "none") && window.Status().find("project changed") != std::string::npos
            && ReadText(window.Project().Task()) == original, "a changed project prevents writing the previous task");
    std::ofstream(manifest, std::ios::binary) << savedManifest;

    Check(!window.ChangeActionKind("flaps", ppokit::editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Status().find("no action group 'flaps'") != std::string::npos,
        "an unknown action is refused with the reason, and task.json is kept");
    std::string const before = ReadOrderedJson(folder / "task.json").dump();
    Check(ReadOrderedJson(folder / "task.json").at("actions").at("move").at("head") == "gaussian",
        "the refused change left the action continuous");

    Check(window.ChangeActionKind("move", ppokit::editor::ActionKind{schema::ActionHead::Bernoulli})
            && window.Status().find("'move' is now on/off") != std::string::npos
            && window.Status().find("Rebuild the environment library") != std::string::npos,
        "a change of kind is saved and says what to do next: " + window.Status());
    auto const saved = ReadOrderedJson(folder / "task.json");
    Check(saved.at("actions").at("move").at("head") == "bernoulli" && !saved.at("actions").at("move").contains("bounds")
            && saved.dump() != before,
        "task.json holds the on/off action, without the bounds of the continuous one");
    Frame(window, &page);
    Check(page.find("On/off") != std::string::npos && page.find("+ Add action") != std::string::npos,
        "the reloaded Task page stays on Actions and shows the new kind: " + page);
    auto const models = ppokit::editor::ModelsBoundToTask(window.Project());
    Check(models.size() == 1 && models.front().filename() == "latest.ppokit",
        "the confirmation can name the saved model the change invalidates");

    // The actor still has its Gaussian head: Train starts nothing and names the block to change.
    bool const started = window.Launch(schema::ProjectCommand::Train);
    Check(!started && !window.Running() && window.Shown() == studio::ProjectWindow::Section::Network
            && window.Status().rfind("Nothing was started: the network has a problem. Block ", 0) == 0
            && window.Status().find("the task has no Gaussian action") != std::string::npos,
        "training with the head of the former kind is refused, and the block to change is named: " + window.Status());
    Check(!std::filesystem::exists(folder / "checkpoints" / "policy.ppokit"), "and no policy was written");
}

void AddCurriculumFromTask(std::filesystem::path const& folder)
{
    using Section = studio::ProjectWindow::Section;
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculum.clear();
    schema::SaveProject(project);
    std::filesystem::remove(folder / "curriculum.json");
    auto const task = ReadOrderedJson(project.Task());
    auto withoutParameters = task;
    withoutParameters.erase("scenario");
    WriteOrderedJson(project.Task(), withoutParameters);
    std::string page = CurriculumPage(folder);
    Check(page.find("The agent sees") != std::string::npos && page.find("Curriculum") == std::string::npos
            && page.find("+ Add curriculum") == std::string::npos && page.find("Create curriculum") == std::string::npos,
        "a task without scenario parameters has no curriculum link or tab");

    WriteOrderedJson(project.Task(), task);
    {
        auto custom = project;
        custom.program.executable = "own_trainer";
        schema::SaveProject(custom);
        studio::ProjectWindow customWindow(folder, {RunnerProgram()});
        ImGuiID scope = 0;
        page = TaskTab(customWindow, "Rewards", &scope);
        Check(FindItem(customWindow, "Progress", scope).x >= 0.F
                && page.find("Change them during a training") == std::string::npos
                && page.find("+ Add curriculum") == std::string::npos,
            "a custom trainer keeps the Progress link without instructions or a runner-only action");
        schema::SaveProject(project);
    }
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Task);
    Frame(window);
    Frame(window, &page);
    Check(InOrder(page, {"Show details", "+ Add curriculum"}) && page.find("Curriculum") == std::string::npos,
        "the link at the bottom of Task precedes the first curriculum");
    Check(InOrder(page, {"It is judged on", "Evaluation", "Show details"})
            && page.find("Set the values to reach") == std::string::npos,
        "Task keeps the evaluation link and leaves its instructions in help");
    if (page.find("+ Add curriculum") == std::string::npos) return;
    ImVec2 const details = FindItem(window, "Show details###task-details");
    ImVec2 const add = FindItem(window, "+ Add curriculum");
    Check(add.x >= 0.F, "the curriculum link is reachable");
    Check(details.x >= 0.F && details.y == add.y && details.x < add.x,
        "the collapsed footer fits both links on one line");
    if (add.x < 0.F) return;
    Click(window, add);
    Frame(window, &page);
    Check(window.Shown() == Section::Curriculum && page.find("Curriculum") != std::string::npos
            && page.find("1  stage1") != std::string::npos && schema::LoadProject(folder).RunsCommonCurriculum(),
        "one click creates the enabled plan and opens its first stage: " + page);
    window.Show(Section::Task);
    Frame(window, &page);
    Check(page.find("+ Add curriculum") == std::string::npos, "an existing plan hides the creation link");
}

/** @brief Click both buttons without racing the end of a real game. */
void EnvironmentCheckOnTask()
{
    struct Header final
    {
        bool runner = true;
        bool checking = false;
        std::optional<editor::EnvironmentReport> report;
        void Draw()
        {
            auto const action = studio::DrawTaskHeader(runner, checking, report);
            if (action == studio::TaskAction::Check) checking = true;
            if (action == studio::TaskAction::Stop) checking = false;
        }
    } page;
    std::string text;
    Frame(page);
    Click(page, studio::ViewActionCenter(0));
    Frame(page, &text);
    Check(page.checking && text.find("[ Stop ]") != std::string::npos, "Stop replaces Check environment: " + text);
    Click(page, studio::ViewActionCenter(0));
    Check(!page.checking, "Stop ends the check");
    auto& report = page.report.emplace();
    report.episodes = 123;
    Frame(page, &text);
    Check(text.find("No problem found") != std::string::npos && text.find("Details") != std::string::npos
            && text.find("123") == std::string::npos, "a clean check keeps the figures in Details: " + text);
    report.findings.push_back({false, "throttle", "Check the motor."});
    Frame(page, &text);
    Check(text.find("Watch") != std::string::npos && text.find("throttle") != std::string::npos
            && text.find("No problem found") == std::string::npos, "a warning replaces the green verdict: " + text);
    report.insufficient = true;
    report.findings = {{true, "velocity", "Check the sensor."}};
    Frame(page, &text);
    Check(text.find("No problem found") == std::string::npos && text.find("Not enough play to tell") != std::string::npos
            && text.find("velocity") != std::string::npos && text.find("Check the sensor.") != std::string::npos,
        "short play keeps a named problem and its advice: " + text);
    page.runner = false;
    Frame(page, &text);
    Check(text.find("Check environment") == std::string::npos && text.find("velocity") == std::string::npos,
        "a custom training program has no runner check");
}

/** @brief A click directly into the next weight must still commit against the first field's snapshot. */
void SwitchingRewardRows(studio::ProjectWindow& window)
{
    ImGuiID scope = 0;
    TaskTab(window, "Rewards", &scope);
    ImGuiID const tableId = ImHashStr("rewards", 0, scope);
    auto const* table = ImGui::TableFindByID(tableId);
    Check(table && table->ColumnsCount > 1, "the reward table has a weight column");
    if (!table || table->ColumnsCount < 2) return;
    ImRect const bounds = table->OuterRect;
    float const x = table->Columns[1].WorkMinX + 5.F;
    auto& io = ImGui::GetIO();
    auto const weight = [&](char const* channel) {
        ImGuiID const id = ImHashStr("##weight", 0, ImHashStr(channel, 0, tableId));
        for (float y = bounds.Min.y; y < std::min(bounds.Max.y, io.DisplaySize.y); y += 6.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(window);
            if (ImGui::GetCurrentContext()->HoveredId == id) return ImVec2(x, y);
        }
        Check(false, std::string("weight field for ") + channel);
        return ImVec2(-1.F, -1.F);
    };
    auto const first = weight("Progress");
    auto const next = weight("Time");
    if (first.x < 0.F || next.x < 0.F) return;
    // Ctrl+S takes the weight being typed, as it does on the other pages.
    Click(window, next);
    io.AddInputCharactersUTF8("0.375");
    Frame(window);
    Frame(window);
    for (bool const down : {true, false})
    {
        io.AddKeyEvent(ImGuiMod_Ctrl, down);
        io.AddKeyEvent(ImGuiKey_S, down);
        Frame(window);
    }
    Frame(window);
    Check(ReadOrderedJson(window.Project().Task())["rewards"]["Time"]["weight"] == 0.375 && !io.WantTextInput,
        "Ctrl+S saves the weight being typed: " + ReadOrderedJson(window.Project().Task())["rewards"]["Time"].dump());
    Check(window.ChangeRewardWeight("Time", 1.0), "and it is put back: " + window.Status());
    Click(window, first);
    io.AddInputCharactersUTF8("0.8125");
    std::string text;
    Frame(window);
    Frame(window, &text);
    Check(text.find("0.8125") != std::string::npos, "the first weight is being edited");
    auto const file = window.Project().Task();
    auto const original = ReadText(file);
    auto const stamp = std::filesystem::last_write_time(file);
    auto external = ReadOrderedJson(file);
    external["rewards"]["Progress"]["weight"] = 7.5;
    WriteOrderedJson(file, external);
    std::filesystem::last_write_time(file, stamp);
    std::this_thread::sleep_for(std::chrono::milliseconds(1100)); // allow the once-a-second refresh
    Frame(window);
    Click(window, next);
    Check(ReadOrderedJson(file) == external && window.StatusIsError(),
        "switching rows cannot overwrite another editor's change: " + window.Status());
    Click(window, ImVec2(1.F, 1.F));
    Frame(window, &text);
    Check(text.find("7.5") != std::string::npos, "the current weight is shown even after a same-timestamp edit: " + text);
    std::ofstream(file, std::ios::binary) << original;
}

/** @brief A weight changed on the Task page: the next Train takes it, resumed, and the run after keeps it. */
void RewardWeightsOnTheTaskPage(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, programs);
    auto const train = [&] {
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts: " + window.Status());
        WaitForProgram(window);
    };
    auto const inForce = [&] {
        auto const log = runtime::LoadRunLog(window.Project().Journal());
        return log.weightChanges.empty() ? log.header.channels.at(1).weight : log.weightChanges.back().weights.at(1);
    };
    auto const page = [&] { return TaskTab(window, "Rewards"); };
    // Whether the last Train was given weights.
    auto const given = [&] {
        for (std::size_t line = window.ConsoleLines().size(); line-- > 0;)
        {
            std::string const& text = window.ConsoleLines()[line];
            if (text.rfind("> ", 0) == 0) return text.find("--reward-weights") != std::string::npos;
        }
        return false;
    };
    // Before any training: the game is played at random, and each reward has its estimate.
    std::string before = page();
    Check(before.find("Check environment") != std::string::npos, "the check is on the Task page: " + before);
    for (int wait = 0; wait < 500 && before.find("Seen from the start") == std::string::npos; ++wait)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        before = page();
    }
    Check(before.find("Seen from the start") != std::string::npos && before.find("Longest episode") != std::string::npos,
        "the rewards of an episode are estimated before any training: " + before);
    Check(!std::filesystem::exists(folder / "checkpoints"), "and nothing is written in the project");
    SwitchingRewardRows(window);
    {
        // The order of the rewards is the order of their values: another one is another task, shown at once.
        auto const original = ReadOrderedJson(folder / "task.json");
        auto reordered = original;
        reordered["rewards"] = nlohmann::ordered_json::object();
        std::vector<std::string> names;
        for (auto const& reward : original["rewards"].items()) names.push_back(reward.key());
        for (auto name = names.rbegin(); name != names.rend(); ++name) reordered["rewards"][*name] = original["rewards"][*name];
        auto const written = [&](nlohmann::ordered_json const& task) {
            WriteOrderedJson(folder / "task.json", task);
            std::string text;
            // The files of the project are looked at once a second.
            for (int wait = 0; wait < 60; ++wait)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                text = page();
            }
            return text;
        };
        // Confirming an unchanged weight must not adopt a new on-disk order without reloading it.
        WriteOrderedJson(folder / "task.json", reordered);
        (void)window.ChangeRewardWeight("Time", 1.0);
        std::string const other = written(reordered);
        Check(other.find("Time spent") < other.find("Progress to the target") && other.find("Seen from the start") == std::string::npos,
            "rewards in another order: the page follows, without the measure of the former task: " + other);
        std::string const back = written(original);
        Check(back.find("Seen from the start") != std::string::npos, "and the measure is back with the task it is of: " + back);
    }
    train();
    Check(inForce() == 1.0 && page().find("At the next Train") == std::string::npos, "the first training has the weights of the task");
    train();
    Check(!given() && inForce() == 1.0, "a resumed training keeps them by itself");
    Check(window.ChangeRewardWeight("Time", 0.25), "a weight is changed: " + window.Status());
    Check(page().find("At the next Train: Time spent 0.25 (now 1).") != std::string::npos, "the page says when it applies: " + page());
    Check(window.TrainStart().find("Time spent 0.25") != std::string::npos, "and so does Train: " + window.TrainStart());
    train();
    Check(given() && inForce() == 0.25, "the resumed training takes it: " + window.Status());
    Check(page().find("At the next Train") == std::string::npos, "then it no longer waits: " + page());
    train();
    Check(!given() && inForce() == 0.25, "the training after keeps it by itself");
    // Edited outside, the file is read again; the training keeps its weight, and the page says which.
    auto task = ReadOrderedJson(folder / "task.json");
    task["rewards"]["Time"]["weight"] = 0.75;
    WriteOrderedJson(folder / "task.json", task);
    std::filesystem::last_write_time(folder / "task.json", std::filesystem::file_time_type::clock::now() + std::chrono::seconds(5));
    studio::ProjectWindow opened(folder, programs);
    std::string const text = TaskTab(opened, "Rewards");
    Check(text.find("The training keeps Time spent 0.25.") != std::string::npos, "a hand edit is not mistaken for a taken weight: " + text);
    // The checkpoints deleted to start over: the first training has the weights the page shows.
    std::filesystem::remove_all(folder / "checkpoints");
    train();
    Check(given() && inForce() == 0.75, "a training from zero takes the weights of the page, also after an edit in another editor");

    // The network changed since: the agent no longer fits it, and the way out is next to the reason.
    std::uint64_t const updates = artifacts::ReadArtifactHeader(window.Project().LatestCheckpoint()).updates;
    window.Network()->Change("a wider block", [](editor::GraphDocument& network) {
        for (editor::EditorNode const& node : network.At(editor::Network::Actor).nodes)
        {
            if (!node.parameters.contains("width")) continue;
            network.SetParameter(editor::Network::Actor, node.name, "width", node.parameters.at("width").get<int>() + 8);
            return;
        }
        Check(false, "the actor has a block with a width");
    });
    Check(window.Network()->Dirty() && !window.Launch(schema::ProjectCommand::Train) && window.StatusIsError(),
        "a training cannot go on with another network: " + window.Status());
    ImVec2 const fresh = FindItem(window, "From scratch");
    Check(fresh.x > 0.F, "the refusal offers to start from scratch");
    Click(window, fresh);
    train();
    Check(artifacts::ReadArtifactHeader(window.Project().LatestCheckpoint()).updates <= updates && !window.StatusIsError(),
        "and the next Train does: " + window.Status());
}

/** @brief "Check environment" plays the library of the project: before it is built the button says so and starts nothing. */
void NoCheckBeforeTheBuild(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.environmentLibrary = "never_built_environment";
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Task);
    Frame(window);
    Frame(window);
    ImVec2 const check = studio::ViewActionCenter(0);
    ImGui::GetIO().AddMousePosEvent(check.x, check.y);
    std::string text;
    bool told = false;
    for (int frame = 0; frame < 60 && !told; ++frame)
    {
        Frame(window, &text);
        told = text.find(studio::ProjectWindow::NotBuiltTooltip) != std::string::npos;
    }
    Check(told && text.find("Check environment") != std::string::npos, "hovering Check environment says that the project is not built: " + text);
    Click(window, check);
    Frame(window, &text);
    Check(text.find("Checking environment") == std::string::npos && text.find("[ Stop ]") == std::string::npos, "and a click starts nothing: " + text);
}

void Checks(std::filesystem::path const& root)
{
    std::vector<std::filesystem::path> const programs{RunnerProgram()};
    EnvironmentCheckOnTask();
    RewardWeightsOnTheTaskPage(root / "weights", programs);
    AddCurriculumFromTask(root / "add_curriculum");
    ActionKindEditing(root / "action_kind");
    NoCheckBeforeTheBuild(root / "check_before_build");
}

} // namespace

int main()
{
    return RunChecks("environment", Checks);
}
