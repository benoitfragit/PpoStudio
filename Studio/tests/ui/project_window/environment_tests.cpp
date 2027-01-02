// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The pages of the environment: actions, rewards and their weights, the check.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;
using Section = studio::ProjectWindow::Section;

/** @brief The table of the rewards in the last frame: the first one with a column of weights. */
ImGuiTable* TableWithWeights()
{
    ImGuiContext& context = *ImGui::GetCurrentContext();
    for (int index = 0; index < context.Tables.GetMapSize(); ++index)
    {
        ImGuiTable* const table = context.Tables.TryGetMapData(index);
        if (table != nullptr && table->LastFrameActive == context.FrameCount && table->ColumnsCount > 1
            && std::string(ImGui::TableGetColumnName(table, 1)) == "Weight")
            return table;
    }
    return nullptr;
}

/** @brief Opens the "..." menu of the header, whose first action is the check. @return The text of the page and of the menu. */
std::string OpenHeaderMenu(studio::ProjectWindow& window)
{
    Click(window, studio::ViewActionCenter(1));
    Frame(window);
    return Shown(window);
}

/**
 * @brief The Actions page changes the kind of an action: task.json is rewritten, the project is
 *        reloaded with the new kind, and the confirmation names the saved models it invalidates.
 */
void ActionKindEditing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::filesystem::create_directories(folder / "checkpoints");
    std::ofstream(folder / "checkpoints" / "latest.ppokit") << "a model saved for the continuous action";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    auto const observations = TaskTab(window, "Observations");
    auto const original = ReadText(window.Project().Task());
    auto& io = ImGui::GetIO();
    auto const size = io.DisplaySize;
    io.DisplaySize = ImVec2(640.F, 480.F);
    Frame(window);
    Frame(window);
    ImVec2 const add = FindItem(window, "Add");
    Check(add.x >= 0.F, "an observation can be added from a compact window");
    if (add.x >= 0.F)
    {
        Click(window, add);
        Check(!ImGui::GetCurrentContext()->OpenPopupStack.empty(), "adding opens an editor");
        // In a field Escape gives the text back; outside of one it closes the dialog.
        Press(window, ImGuiKey_Escape);
        Press(window, ImGuiKey_Escape);
        Check(ImGui::GetCurrentContext()->OpenPopupStack.empty() && ReadText(window.Project().Task()) == original
                && !window.Unsaved(), "Escape cancels the draft without changing a byte");
    }
    io.DisplaySize = size;
    auto const rewards = TaskTab(window, "Rewards");
    auto page = TaskTab(window, "Actions");
    Check(observations.find("The agent sees") != std::string::npos && observations.find("[ Add ]") != std::string::npos
            && rewards.find("It is rewarded for") != std::string::npos && rewards.find("[ Add ]") != std::string::npos
            && page.find("The agent controls") != std::string::npos && page.find("[ Add ]") != std::string::npos
            && page.find("(read-only)") == std::string::npos && page.find("Amount") != std::string::npos
            && page.find("Copy the path") == std::string::npos,
        "the three pages of the task offer editing, 'move' being an amount: " + page);
    ImVec2 const pencil = FindInTables(window, "edit", "move");
    Check(pencil.x >= 0.F, "the action has its pencil");
    Click(window, pencil);
    Check(Shown(window).find("Edit action") != std::string::npos, "which opens its editor: " + Shown(window));
    Click(window, studio::FormButtonCenter(studio::FormAnswer::Cancel));
    for (char const* const part : {"Observations", "Rewards", "Actions"})
    {
        std::string const shown = TaskTab(window, part);
        Check(shown.find("Check environment") != std::string::npos && OpenHeaderMenu(window).find("Open task.json") != std::string::npos,
            std::string("the check and the file are in the header of ") + part + ": " + shown);
        Press(window, ImGuiKey_Escape);
        // One subject, one page: the metrics are with the rewards, the file and the modules with the observations.
        Check((shown.find("It is judged on") != std::string::npos && shown.find("Open evaluation") != std::string::npos)
                    == (std::string(part) == "Rewards")
                && (shown.find("Details") != std::string::npos) == (std::string(part) == "Observations"),
            std::string("each page has its own cards: ") + part + ": " + shown);
    }
    page = TaskTab(window, "Actions");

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
    Check(page.find("On or off") != std::string::npos && page.find("The agent controls") != std::string::npos,
        "the reloaded page is still Actions and shows the new kind: " + page);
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
            && page.find("Create curriculum") == std::string::npos,
        "a task without scenario parameters has no curriculum tab");
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        (void)TaskTab(window, "Observations");
        page = OpenHeaderMenu(window);
        Check(page.find("Open task.json") != std::string::npos && page.find("Add a curriculum") == std::string::npos,
            "nor anything to make one: " + page);
        Press(window, ImGuiKey_Escape);
    }

    WriteOrderedJson(project.Task(), task);
    {
        auto custom = project;
        custom.program.executable = "own_trainer";
        schema::SaveProject(custom);
        studio::ProjectWindow customWindow(folder, {RunnerProgram()});
        page = TaskTab(customWindow, "Rewards");
        ImVec2 const progress = FindInTables(customWindow, "Open progress");
        Check(progress.x >= 0.F && page.find("Change them during a training") == std::string::npos,
            "a custom trainer has the link to the weights of its training, without instructions: " + page);
        page = OpenHeaderMenu(customWindow);
        Check(page.find("Open task.json") != std::string::npos && page.find("Add a curriculum") == std::string::npos,
            "and no action that only the runner has: " + page);
        Press(customWindow, ImGuiKey_Escape);
        Click(customWindow, progress);
        Check(customWindow.Shown() == Section::Run, "the link opens the progress of the training");
        schema::SaveProject(project);
    }
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Task);
    Frame(window);
    Frame(window, &page);
    Check(page.find("Curriculum") == std::string::npos && page.find("Set the values to reach") == std::string::npos,
        "without a curriculum there is no tab for one, and no instruction: " + page);
    page = OpenHeaderMenu(window);
    Check(page.find("Add a curriculum") != std::string::npos, "the menu of the page offers the first curriculum: " + page);
    ImVec2 const add = FindItem(window, "Add a curriculum");
    Check(add.x >= 0.F, "the entry of the menu is reachable");
    if (add.x < 0.F) return;
    Click(window, add);
    Frame(window, &page);
    Check(window.Shown() == Section::Curriculum && page.find("Curriculum") != std::string::npos
            && page.find("1 stage1") != std::string::npos && schema::LoadProject(folder).RunsCommonCurriculum(),
        "one click creates the enabled plan and opens its first stage: " + page);
    (void)TaskTab(window, "Observations");
    page = OpenHeaderMenu(window);
    Check(page.find("Open task.json") != std::string::npos && page.find("Add a curriculum") == std::string::npos,
        "an existing plan hides the entry that creates one: " + page);
}

/** @brief Start and stop the check, then read its result, without racing the end of a real game. */
void EnvironmentCheckOnTask()
{
    struct Page final
    {
        bool runner = true;
        bool checking = false;
        std::optional<editor::EnvironmentReport> report;
        bool asked = false;
        void Draw()
        {
            studio::TaskHeaderModel model;
            model.check = {runner, checking, nullptr, report ? &*report : nullptr};
            Do(studio::DrawTaskHeader("Observations", nullptr, model));
            Do(studio::DrawEnvironmentCheck(model.check, std::exchange(asked, false)));
        }
        void Do(studio::TaskAction action)
        {
            if (action == studio::TaskAction::Check) checking = asked = true;
            if (action == studio::TaskAction::Check || action == studio::TaskAction::Stop) report.reset();
            if (action == studio::TaskAction::Stop) checking = false;
        }
    } page;
    std::string text;
    auto const dialogOpen = [] { return !ImGui::GetCurrentContext()->OpenPopupStack.empty(); };
    Frame(page);
    Click(page, studio::ViewActionCenter(0));
    Frame(page, &text);
    ImVec2 const stop = studio::FormButtonCenter(studio::FormAnswer::Cancel);
    Check(page.checking && dialogOpen() && text.find("[ Stop ]") != std::string::npos && text.find("Playing a few games") != std::string::npos,
        "Check environment opens its dialog, where Stop ends it: " + text);
    Click(page, stop);
    Check(!page.checking && !dialogOpen(), "Stop ends the check and closes the dialog");
    Click(page, studio::ViewActionCenter(0));
    page.checking = false;
    auto& report = page.report.emplace();
    report.episodes = 123;
    Frame(page);
    Frame(page, &text);
    Check(text.find("No problem found") != std::string::npos && text.find("Details") != std::string::npos
            && text.find("123") == std::string::npos, "a clean check keeps the figures in Details: " + text);
    Check(studio::FormButtonCenter(studio::FormAnswer::Cancel).y == stop.y, "the buttons stay where they were when the result arrives");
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
    Frame(page);
    Click(page, studio::FormButtonCenter(studio::FormAnswer::Cancel));
    Check(!dialogOpen() && page.report, "Close leaves the result");
    page.runner = false;
    Frame(page, &text);
    Check(text.find("Check environment") == std::string::npos && text.find("velocity") == std::string::npos,
        "a custom training program has no runner check");
}

/** @brief A click directly into the next weight must still commit against the first field's snapshot. */
void SwitchingRewardRows(studio::ProjectWindow& window)
{
    TaskTab(window, "Rewards");
    auto const* table = TableWithWeights();
    Check(table != nullptr, "the reward table has a weight column");
    if (table == nullptr) return;
    ImGuiID const tableId = table->ID;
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

/** @brief What stands where an estimate is not known yet, and where the game could not be played. */
constexpr char NoEstimate[] = "\xE2\x80\x94";
constexpr char NotPlayed[] = "not played";

/** @brief Whether the page of the rewards has the estimate of every one. */
bool HasEstimates(std::string const& page)
{
    return page.find("Seen from the start") != std::string::npos && page.find("Longest episode") != std::string::npos
        && page.find(NoEstimate) == std::string::npos;
}

/** @brief Where the page of the rewards has its weights, and the height of the page. */
struct RewardLayout final
{
    int columns = 0;
    ImVec2 weights;
    float height = 0.F;

    bool operator==(RewardLayout const& other) const
    {
        return columns == other.columns && weights.x == other.weights.x && weights.y == other.weights.y && height == other.height;
    }
    std::string Text() const
    {
        return std::to_string(columns) + " columns, weights at " + std::to_string(weights.x) + " x " + std::to_string(weights.y) + ", "
            + std::to_string(height) + " high";
    }
};

RewardLayout LayoutOfRewards()
{
    RewardLayout layout;
    if (ImGuiTable const* const table = TableWithWeights())
    {
        layout.columns = table->ColumnsCount;
        layout.weights = ImVec2(table->Columns[1].WorkMinX, table->OuterRect.Min.y);
    }
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
        if (window->Active && std::string(window->Name).find("/task_") != std::string::npos) layout.height = std::max(layout.height, window->SizeFull.y);
    return layout;
}

/** @brief The estimates arrive about a second after the page: they fill a room that was kept, and nothing moves. */
void EstimatesMoveNothing(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, programs);
    (void)TaskTab(window, "Rewards");
    Frame(window);
    RewardLayout const first = LayoutOfRewards();
    auto const measured = [&] { return HasEstimates(Shown(window)); };
    Check(!measured(), "the page is drawn before the game was played at random");
    Check(PollUntil(window, measured, std::chrono::seconds(15)), "the estimates arrive: " + Shown(window));
    Frame(window);
    RewardLayout const then = LayoutOfRewards();
    Check(first.columns > 0 && first.height > 0.F && first == then,
        "the weights stay where they were: " + first.Text() + ", then " + then.Text());
}

/** @brief A game that random play cannot start: the page of the rewards says so where it had promised the estimates, without moving. */
void RewardsOfAGameThatCannotBePlayed(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    // The library was built for a task without this reward: it refuses to play.
    auto task = ReadOrderedJson(folder / "task.json");
    task["rewards"]["Bonus"] = {{"weight", 1.0}};
    WriteOrderedJson(folder / "task.json", task);
    studio::ProjectWindow window(folder, programs);
    (void)TaskTab(window, "Rewards");
    Frame(window);
    RewardLayout const first = LayoutOfRewards();
    auto const refused = [&] { return Occurrences(Shown(window), NotPlayed) == task["rewards"].size(); };
    Check(PollUntil(window, refused, std::chrono::seconds(15)), "each reward says that the game was not played: " + Shown(window));
    Frame(window);
    Check(first.columns > 0 && LayoutOfRewards() == first, "without moving a field: " + first.Text() + ", then " + LayoutOfRewards().Text());
    std::string const help = TooltipAt(window, FindInTables(window, "##longest-episode"));
    Check(help.find("The game could not be played at random: Check environment says why.") != std::string::npos
            && help.find("Known once") == std::string::npos,
        "and the length of an episode says why it stays empty: " + help);
}

/** @brief A weight changed on the Rewards page: the next Train takes it, resumed, and the run after keeps it. */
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
    Check(before.find("Check environment") != std::string::npos, "the check is on the page of the rewards: " + before);
    for (int wait = 0; wait < 500 && !HasEstimates(before); ++wait)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        before = page();
    }
    Check(HasEstimates(before), "the rewards of an episode are estimated before any training: " + before);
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
        Check(other.find("Time spent") < other.find("Progress to the target")
                && Occurrences(other, NoEstimate) + Occurrences(other, NotPlayed) == names.size(),
            "rewards in another order: the page follows, without the measure of the former task: " + other);
        std::string const back = written(original);
        Check(HasEstimates(back), "and the measure is back with the task it is of: " + back);
    }
    train();
    Check(inForce() == 1.0 && page().find("At the next Train") == std::string::npos, "the first training has the weights of the task");
    train();
    Check(!given() && inForce() == 1.0, "a resumed training keeps them by itself");
    (void)page();
    RewardLayout const quiet = LayoutOfRewards();
    Check(window.ChangeRewardWeight("Time", 0.25), "a weight is changed: " + window.Status());
    Check(page().find("At the next Train: Time spent 0.25 (now 1).") != std::string::npos, "the page says when it applies: " + page());
    Check(quiet.columns > 0 && LayoutOfRewards() == quiet, "without moving a field: " + quiet.Text() + ", then " + LayoutOfRewards().Text());
    Check(window.TrainStart().find("Time spent 0.25") != std::string::npos, "and so does Train: " + window.TrainStart());
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts with it: " + window.Status());
    std::string const during = page();
    Check(during.find("Open progress") != std::string::npos && during.find("At the next Train") == std::string::npos,
        "while the training that took it runs, nothing waits for the next one: " + during);
    WaitForProgram(window);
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
    ImVec2 const fresh = FindItem(window, "Start from scratch");
    Check(fresh.x > 0.F, "the refusal offers to start from scratch");
    Click(window, fresh);
    train();
    Check(artifacts::ReadArtifactHeader(window.Project().LatestCheckpoint()).updates <= updates && !window.StatusIsError(),
        "and the next Train does: " + window.Status());
}

/** @brief What the page says of the weights stays true while a program runs: only the training that took one no longer waits. */
void WeightsWhileAProgramRuns(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    {
        studio::ProjectWindow window(folder, programs);
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts: " + window.Status());
        WaitForProgram(window);
        Check(window.ChangeRewardWeight("Time", 0.25), "a weight is changed: " + window.Status());
        std::string const waits = TaskTab(window, "Rewards");
        Check(waits.find("At the next Train: Time spent 0.25 (now 1).") != std::string::npos, "it waits: " + waits);
        Check(window.Launch(schema::ProjectCommand::Evaluate), "an evaluation starts: " + window.Status());
        std::string const evaluating = TaskTab(window, "Rewards");
        Check(window.Running(), "the evaluation runs");
        Check(evaluating.find("At the next Train: Time spent 0.25 (now 1).") != std::string::npos,
            "an evaluation takes no weight: it still waits: " + evaluating);
        WaitForProgram(window);
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts again: " + window.Status());
        WaitForProgram(window);
    }
    auto task = ReadOrderedJson(folder / "task.json");
    task["rewards"]["Time"]["weight"] = 0.75;
    WriteOrderedJson(folder / "task.json", task);
    std::filesystem::last_write_time(folder / "task.json", std::filesystem::file_time_type::clock::now() + std::chrono::seconds(5));
    studio::ProjectWindow opened(folder, programs);
    std::string const text = TaskTab(opened, "Rewards");
    Check(text.find("The training keeps Time spent 0.25.") != std::string::npos, "the training keeps its weight: " + text);
    Check(opened.Launch(schema::ProjectCommand::Train), "Train goes on: " + opened.Status());
    std::string const during = TaskTab(opened, "Rewards");
    Check(opened.Running(), "the training runs");
    Check(during.find("The training keeps Time spent 0.25.") != std::string::npos,
        "while it runs with 0.25, the page that shows 0.75 says so: " + during);
    WaitForProgram(opened);
}

/** @brief A training whose length was reached before it started trained nothing, also when it takes another weight. */
void NothingTrainedWithAnotherWeight(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& programs)
{
    CopyReach(folder);
    schema::Project project = schema::LoadProject(folder);
    project.program.train = schema::ProjectCommandLine{{}, {"train", "--project", "{project}", "--until-update", "1"}};
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, programs);
    auto const train = [&] {
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts: " + window.Status());
        WaitForProgram(window);
        return window.Status();
    };
    std::string const first = train();
    Check(first.find("Nothing was trained") == std::string::npos, "the first one trains: " + first);
    std::string const again = train();
    Check(again.find("Nothing was trained") == 0, "its length is reached: " + again);
    Check(window.ChangeRewardWeight("Time", 0.25), "a weight is changed: " + window.Status());
    std::string const weighted = train();
    Check(weighted.find("Nothing was trained") == 0, "it is still reached with another weight: " + weighted);
    Check(artifacts::ReadArtifactHeader(window.Project().LatestCheckpoint()).updates == 1, "no update was made");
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
    Check(check.x > 0.F, "the button is there");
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
    Check(text.find("Playing a few games") == std::string::npos && text.find("[ Stop ]") == std::string::npos, "and a click starts nothing: " + text);
}

/** @brief The dialog of an entry says what is wrong under the fields without moving a button, and asks before what cannot be undone. */
void EntryDialog(std::filesystem::path const& folder)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    auto const observations = [&] {
        auto const task = ReadOrderedJson(folder / "task.json");
        std::string names;
        for (auto const& group : task.at("observation").items()) names += group.key() + " ";
        return names;
    };
    auto const answer = [&](studio::FormAnswer button) {
        // A question is shorter than the fields: the dialog takes its new height in the next frames.
        Frame(window);
        Frame(window);
        Click(window, studio::FormButtonCenter(button));
    };
    auto const open = [] { return !ImGui::GetCurrentContext()->OpenPopupStack.empty(); };
    auto const type = [&](char const* text) {
        for (; *text != '\0'; ++text)
        {
            ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(*text));
            Frame(window);
        }
        return Shown(window);
    };
    (void)TaskTab(window, "Observations");
    Click(window, FindItem(window, "Add"));
    std::string text = Shown(window);
    ImVec2 const save = studio::FormButtonCenter(studio::FormAnswer::Accept);
    Check(open() && text.find("Add observation") != std::string::npos && text.find("Give it a name.") == std::string::npos,
        "a new entry starts without a reproach: " + text);
    // The keyboard is in the name.
    text = type("2nd");
    ImVec2 const then = studio::FormButtonCenter(studio::FormAnswer::Accept);
    Check(text.find("Start the name with a letter.") != std::string::npos && then.x == save.x && then.y == save.y,
        "what is wrong is said and the buttons stay where they were: " + text);
    answer(studio::FormAnswer::Accept);
    Check(open() && observations() == "target clock ", "a name the game cannot use is not saved");
    Press(window, ImGuiKey_Escape);
    Press(window, ImGuiKey_Escape);
    Check(!open(), "Escape leaves the dialog");

    Click(window, FindItem(window, "Add"));
    (void)type("wind");
    answer(studio::FormAnswer::Accept);
    text = Shown(window);
    Check(text.find("Save 'wind'?") != std::string::npos
            && text.find("Change the game and the network to match. Then build the environment again.") != std::string::npos
            && observations() == "target clock ",
        "another observation changes the network: the dialog asks first: " + text);
    answer(studio::FormAnswer::Other);
    Check(Shown(window).find("Add observation") != std::string::npos, "Back returns to the fields: " + Shown(window));
    answer(studio::FormAnswer::Accept);
    answer(studio::FormAnswer::Accept);
    Check(!open() && observations() == "target clock wind ", "the observation is in task.json: " + observations());

    for (bool const sure : {false, true})
    {
        Click(window, FindInTables(window, "delete", "wind"));
        text = Shown(window);
        Check(text.find("Delete 'wind'?") != std::string::npos && text.find("The agent no longer sees it.") != std::string::npos,
            "the bin asks first: " + text);
        answer(sure ? studio::FormAnswer::Accept : studio::FormAnswer::Cancel);
        Check(!open() && observations() == (sure ? "target clock " : "target clock wind "), "and does what was answered: " + observations());
    }

    (void)TaskTab(window, "Rewards");
    Click(window, FindInTables(window, "delete", "Time"));
    text = Shown(window);
    Check(text.find("Delete 'Time spent'?") != std::string::npos, "a reward is asked about by the text of its line: " + text);
    answer(studio::FormAnswer::Cancel);

    (void)TaskTab(window, "Actions");
    ImVec2 const bin = FindInTables(window, "delete", "move");
    ImGui::GetIO().AddMousePosEvent(bin.x, bin.y);
    for (int frame = 0; frame < 30; ++frame) Frame(window, &text);
    Check(bin.x > 0.F && text.find("The only action: add another one first.") != std::string::npos, "the bin of the only action says why it is dimmed: " + text);
    Click(window, bin);
    Check(!open(), "and does nothing");

    // A game in Python is not built.
    schema::Project project = schema::LoadProject(folder);
    project.environmentLibrary = "game.py";
    schema::SaveProject(project);
    studio::ProjectWindow python(folder, {RunnerProgram()});
    (void)TaskTab(python, "Observations");
    Click(python, FindInTables(python, "delete", "clock"));
    text = Shown(python);
    Check(text.find("Delete 'clock'?") != std::string::npos && text.find("Change the game and the network to match.") != std::string::npos
            && text.find("build the environment") == std::string::npos,
        "there is nothing to build for a game in Python: " + text);
}

/** @brief A task that does not read: its three pages say why they are empty, and the first one has the mark. */
void TaskThatDoesNotRead(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::ofstream(folder / "task.json") << "{ \"schema\": ";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    constexpr char Problem[] = "task.json cannot be read.";
    for (Section const page : {Section::Task, Section::Actions, Section::Rewards})
    {
        window.Show(page);
        Frame(window);
        std::string const text = Shown(window);
        Check(Occurrences(text, Problem) == 1 && text.find("[ Add ]") == std::string::npos && text.find("The agent") == std::string::npos,
            "the page says why it is empty: " + text);
        // The tooltip of the tab with the mark says it a second time.
        for (Section const tab : {Section::Task, Section::Actions, Section::Rewards})
        {
            std::string const hovered = HoverMenuEntry(window, tab);
            Check(Occurrences(hovered, Problem) == (tab == Section::Task ? 2U : 1U), "one problem has one mark: " + hovered);
        }
    }
    Check(TooltipAt(window, FindItem(window, "Check environment")).find("needs a valid task.json first") != std::string::npos,
        "nothing can be checked, and the button says why");
    // The pages that need the task say it with the same words, and the Overview names the file.
    for (auto const& [page, why] : {std::pair{Section::Network, "The network needs a valid task.json first."},
             std::pair{Section::Evaluation, "The suites need a valid task.json first."}, std::pair{Section::Overview, "task.json cannot be read"}})
    {
        window.Show(page);
        std::string const text = Shown(window);
        Check(Occurrences(text, why) == 1, std::string("the page says \"") + why + "\": " + text);
    }
}

/** @brief A project without a suite: the page offers to add one, and does not say the same thing above it. */
void ProjectWithoutSuite(std::filesystem::path const& folder)
{
    CopyReach(folder);
    for (auto const& file : std::filesystem::directory_iterator(folder / "eval")) std::filesystem::remove(file.path());
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Evaluation);
    std::string const text = Shown(window);
    Check(Occurrences(text, "No suite yet") == 1 && text.find("[ Add a suite ]") != std::string::npos
            && text.find("no evaluation suite") == std::string::npos,
        "the missing suite is said once: " + text);
    std::string const hovered = HoverMenuEntry(window, Section::Evaluation);
    Check(hovered.find("no evaluation suite") != std::string::npos, "and its entry of the menu keeps the mark: " + hovered);
}

/** @brief The rewards and the evaluation link to each other: the metrics of the one are what the other judges. */
void LinksOfTheMetrics(std::filesystem::path const& folder)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    (void)TaskTab(window, "Rewards");
    Click(window, FindItem(window, "Open evaluation"));
    Check(window.Shown() == Section::Evaluation, "the metrics lead to the evaluation");
    Click(window, studio::PageTabCenter(1));
    Click(window, FindInTables(window, "Metrics"));
    Check(window.Shown() == Section::Rewards && Shown(window).find("It is judged on") != std::string::npos,
        "and the evaluation to the metrics: " + Shown(window));
}

/** @brief In a small window, and in a page beside the game, no column runs out and nothing scrolls sideways. */
void NarrowPages(std::filesystem::path const& folder)
{
    CopyReach(folder);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const size = io.DisplaySize;
    for (float const width : {900.F, 800.F})
    {
        io.DisplaySize = ImVec2(width, 600.F);
        for (char const* const part : {"Observations", "Actions", "Rewards"})
        {
            (void)TaskTab(window, part);
            std::string const where = std::string(part) + " at " + std::to_string(static_cast<int>(width));
            ImGuiContext& context = *ImGui::GetCurrentContext();
            for (ImGuiWindow const* shown : context.Windows)
                Check(!shown->Active || shown->ScrollMax.x == 0.F, where + ": no horizontal scroll in " + shown->Name);
            for (int index = 0; index < context.Tables.GetMapSize(); ++index)
            {
                ImGuiTable* const table = context.Tables.TryGetMapData(index);
                if (table == nullptr || table->LastFrameActive != context.FrameCount) continue;
                for (int column = 0; column < table->ColumnsCount; ++column)
                {
                    if (std::string(ImGui::TableGetColumnName(table, column)) != "Values") continue;
                    float const room = table->Columns[column].WidthGiven;
                    Check(room >= 5.F * context.FontSize, where + ": the values have room: " + std::to_string(room));
                }
            }
        }
    }
    io.DisplaySize = size;
}

/** @brief A team can change the normalizer without editing the observation layout. */
void TeamObservationDialog(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto const file = folder / "task.json";
    auto task = ReadOrderedJson(file);
    task["agents"] = {{"min", 1}, {"max", 2}};
    WriteOrderedJson(file, task);
    for (bool const save : {true, false})
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        (void)TaskTab(window, "Observations");
        Click(window, FindInTables(window, "edit", "target"));
        std::string const text = Shown(window);
        Check(text.find("Automatic") != std::string::npos, "a team can normalize the group: " + text);
        if (text.find("Automatic") == std::string::npos) return;
        Click(window, FindInTables(window, "Automatic"));
        if (save)
        {
            Click(window, studio::FormButtonCenter(studio::FormAnswer::Accept));
            Check(Shown(window).find("The game can stay as it is.") != std::string::npos,
                "a change of statistics alone needs no game edit: " + Shown(window));
            Frame(window);
            Click(window, studio::FormButtonCenter(studio::FormAnswer::Accept));
            task["observation"]["target"]["normalize"] = "running";
        }
        else
        {
            Press(window, ImGuiKey_Escape);
        }
        Check(ReadOrderedJson(file) == task, "save and reopen keep the switch, Escape cancels the next edit");
    }
}

void Checks(std::filesystem::path const& root)
{
    std::vector<std::filesystem::path> const programs{RunnerProgram()};
    TeamObservationDialog(root / "team_observation");
    EnvironmentCheckOnTask();
    EstimatesMoveNothing(root / "estimates", programs);
    RewardsOfAGameThatCannotBePlayed(root / "not_played", programs);
    RewardWeightsOnTheTaskPage(root / "weights", programs);
    WeightsWhileAProgramRuns(root / "weights_while", programs);
    NothingTrainedWithAnotherWeight(root / "nothing", programs);
    AddCurriculumFromTask(root / "add_curriculum");
    ActionKindEditing(root / "action_kind");
    NoCheckBeforeTheBuild(root / "check_before_build");
    EntryDialog(root / "entry_dialog");
    TaskThatDoesNotRead(root / "broken_task");
    ProjectWithoutSuite(root / "no_suite");
    LinksOfTheMetrics(root / "metrics_links");
    NarrowPages(root / "narrow");
}

} // namespace

int main()
{
    return RunChecks("environment", Checks);
}
