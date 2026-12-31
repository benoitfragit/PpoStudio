// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The curriculum in the window: made, edited, switched off and on, followed by Train.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

/** @brief Whether the list of the stages of the reach project says where a training stands. */
bool Marked(std::string const& page)
{
    for (char const* stage : {"near", "far"})
        for (char const* mark : {" done", " now"})
            if (page.find(std::string(stage) + mark) != std::string::npos) return true;
    return false;
}

/** @brief Whether a dialog, a menu or a list is open. */
bool PopupOpen()
{
    return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
}

/** @brief While a program runs the actions of the stages keep their places, and a click on one changes nothing. */
template<typename Host>
void NothingEditedWhileRunning(Host& running)
{
    std::vector<std::string> const stages = running.view.CurriculumStageNames();
    for (char const* id : {"Add", "##stage-rename", "##stage-duplicate", "##stage-later", "##stage-remove"})
    {
        ImVec2 const action = FindItem(running, id);
        Check(action.x >= 0.F, std::string("while a program runs the action keeps its place: ") + id);
        if (action.x < 0.F) continue;
        Check(TooltipAt(running, action).find("Read only while a program runs.") != std::string::npos,
            std::string("it says why it is not offered: ") + id);
        Click(running, action);
        Check(running.view.CurriculumStageNames() == stages && !running.view.Dirty() && !PopupOpen(),
            std::string("a click on it changes nothing: ") + id);
    }
}

/**
 * @brief The curriculum ppokit-run executes is a list of stages; the page says where the
 *        training stands in it, and nothing about the file but the link that opens it.
 */
void CommonCurriculumPage(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
    schema::SaveProject(project);

    std::string page = CurriculumPage(folder);
    Check(InOrder(page, {"Stages", "[ Add ]", "1 near", "2 far", "near Stage 1"}) && !Marked(page),
        "the stages are listed in training order; before a training none is marked: " + page);
    Check(page.find("Moves on when { 80 } % of { 50 } episodes succeed.") != std::string::npos
            && page.find("| Start distance | from { 0.2 } to { 0.5 } |") != std::string::npos
            && page.find("{ 1.5 }") == std::string::npos && page.find("| Source |") == std::string::npos,
        "the selected stage says its promotion rule as a sentence and shows only what it sets: the two ends of a "
        "range the task declares read \"from\" and \"to\": " + page);
    Check(page.find("For every stage") == std::string::npos && page.find("Schema") == std::string::npos
            && page.find("ppokit.curriculum/1") == std::string::npos && page.find("| Id |") == std::string::npos
            && page.find("reach-distance") == std::string::npos,
        "what only the file format needs (its schema, its id) is not on the page: " + page);
    Check(page.find("Not started yet. [x] Use a curriculum") != std::string::npos,
        "before a training, the line of the state says that nothing has progressed, with the switch at its end: " + page);
    Check(page.find("Revert") == std::string::npos && page.find("Save") == std::string::npos,
        "Revert and Save are not there while there is nothing to save: " + page);
    Check(page.find("curriculum.json") == std::string::npos && page.find("Open the file") == std::string::npos
            && page.find("Copy the path") == std::string::npos && page.find("Read the file again") == std::string::npos
            && page.find("\nFile") == std::string::npos,
        "the page says nothing of the file: " + page);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        // The page keeps one action on the file, in the menu of the rare ones.
        Click(window, studio::ViewActionCenter(2));
        std::string menu;
        Frame(window, &menu);
        Check(menu.find("Open the file") != std::string::npos && menu.find("Read the file again") == std::string::npos,
            "the menu \"...\" opens the file: " + menu);
        Press(window, ImGuiKey_Escape);
        Check(!PopupOpen(), "Escape closes the menu");
    }

    // Curriculum switched off: the header, the switch and the explanation; the stages are kept but not shown.
    {
        auto switched = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(switched, false);
    }
    page = CurriculumPage(folder);
    Check(InOrder(page, {"No curriculum: Train uses the environment as it is.", "[ Use a curriculum ]"})
            && page.find("1 near") == std::string::npos && page.find("Moves on") == std::string::npos
            && page.find("Not started yet.") == std::string::npos,
        "a curriculum switched off shows only the sentence that says so and its button: " + page);
    {
        auto switched = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(switched, true);
    }

    std::filesystem::create_directories(folder / "checkpoints");
    WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", nlohmann::ordered_json::parse(R"({
        "schema": "ppokit.curriculum-status/1", "plan": "reach-distance", "stage": "far", "active_stage": "far",
        "index": 1, "count": 2, "completed": false, "window": {"episodes": 31, "successes": 22},
        "updates": {"stage_start": 40, "last": 52},
        "criterion": {"source": "episode", "threshold": 0.8, "window": 50, "updates": 0, "suite": "", "metric": "success",
            "auto_advance": true, "max_seconds": 0.0},
        "last_evaluation": "", "reason": "Maintained: 22/31 successes; validation requires 80% over 50 episodes."})"));
    page = CurriculumPage(folder);
    Check(page.find("Stage 2 of 2: far 71 % success over 31 of 50 episodes [x] Use a curriculum\n") != std::string::npos
            && page.find("Current window") == std::string::npos && page.find("Last decision") == std::string::npos
            && page.find("Show the progress file") == std::string::npos,
        "where the training stands is one line: the stage and the share of its episodes that succeed: " + page);
    Check(page.find("The curriculum is completed when { 80 } % of { 50 } episodes succeed.") != std::string::npos
            && page.find("Moves on") == std::string::npos,
        "nothing follows the last stage: its rule says what completes the curriculum: " + page);
    Check(InOrder(page, {"1 near done", "2 far now", "far Stage 2"})
            && page.find("| Start distance | from { 0.5 } to { 1.5 } |") != std::string::npos && page.find("{ 0.2 }") == std::string::npos,
        "the stage training is at is marked in the list, as the one it passed, and shown first: " + page);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        ImVec2 const first = FindItem(window, "###stage-0");
        ImVec2 const second = FindItem(window, "###stage-1");
        Check(first.x >= 0.F && first.x == second.x && first.y < second.y, "wide windows offer a vertical list of stages");
        if (first.x >= 0.F) Click(window, first);
        std::string chosen;
        Frame(window, &chosen);
        Check(chosen.find("near Stage 1") != std::string::npos && chosen.find("far Stage 2") == std::string::npos
                && chosen.find("2 far now") != std::string::npos
                && chosen.find("| Start distance | from { 0.2 } to { 0.5 } |") != std::string::npos
                && chosen.find("Moves on when { 80 } % of { 50 } episodes succeed.") != std::string::npos,
            "another stage can be looked at: " + chosen);
        Check(!window.Unsaved(), "looking at a stage changes nothing");
    }

    // Every stage passed: the page says so, and no stage is marked as the one being trained.
    {
        auto status = ReadOrderedJson(folder / "checkpoints" / "curriculum-status.json");
        status["completed"] = true;
        status["window"] = {{"episodes", 0}, {"successes", 0}};
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("Completed: all 2 stages passed [x] Use a curriculum\n") != std::string::npos
                && InOrder(page, {"1 near done", "2 far done"}) && page.find("far now") == std::string::npos
                && page.find("Stage 2 of 2") == std::string::npos,
            "a completed curriculum says it is completed, not that a stage is in progress: " + page);

        status["plan"] = "another-plan";
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("does not match this curriculum") != std::string::npos
                && page.find("Completed:") == std::string::npos && !Marked(page),
            "a different plan with the same length cannot mark the stages passed: " + page);
        status["plan"] = "reach-distance";
        status["completed"] = false;
        status["count"] = 3;
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("does not match this curriculum") != std::string::npos && !Marked(page),
            "a status with another stage count cannot select a current stage: " + page);

        status["count"] = 2;
        status["index"] = 0;
        status["stage"] = status["active_stage"] = "near";
        status["completed"] = true;
        WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json", status);
        page = CurriculumPage(folder);
        Check(page.find("does not match this curriculum") != std::string::npos
                && page.find("Completed:") == std::string::npos && !Marked(page),
            "only the final stage can complete a plan: " + page);
    }

    WriteOrderedJson(folder / "checkpoints" / "curriculum-status.json",
        nlohmann::ordered_json::parse(R"({"schema": "another/1", "stage": 3})"));
    page = CurriculumPage(folder);
    Check(page.find("not a curriculum status") != std::string::npos && page.find(" of 2: ") == std::string::npos
            && !Marked(page) && page.find("1 near") != std::string::npos,
        "an unknown progress file is said to be unknown, never read as a stage; the stages stay shown: " + page);

    // A file that reads but that ppokit-run would refuse: the page and the menu say so, with its message.
    auto refused = ReadOrderedJson(folder / "curriculum.json");
    refused["stages"][0]["promotion"]["window"] = 0;
    WriteOrderedJson(folder / "curriculum.json", refused);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        std::string text;
        Frame(window, &text);
        Check(text.find("ppokit-run would refuse this curriculum.") != std::string::npos
                && text.find("invalid episode criterion of stage 'near'") != std::string::npos
                && text.find("1 near") == std::string::npos,
            "a curriculum ppokit-run would refuse is reported with its message: " + text);
        Check(window.IssueText(studio::ProjectWindow::Section::Curriculum).find("ppokit-run would refuse this curriculum.") == 0,
            "and the Curriculum entry of the menu carries the problem");
    }
}

/**
 * @brief The values a stage sets and the numbers of its rule are changed in the page. Save
 *        checks the file as a training would find it, and writes nothing it would refuse.
 */
void CommonCurriculumEditing(std::filesystem::path const& folder)
{
    using Section = studio::ProjectWindow::Section;
    CopyReach(folder);
    std::filesystem::path const file = folder / "curriculum.json";
    nlohmann::ordered_json const original = ReadOrderedJson(file);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Curriculum);
    Frame(window);
    studio::ScenarioView& view = window.Scenario();
    Check(view.CurriculumEditable() && view.CanEditExternal("/stages/0/payload/start_distance/1")
            && view.CanEditExternal("/stages/0/promotion/threshold") && view.CanEditExternal("/stages/1/promotion/window"),
        "what a stage sets and the numbers of its rule can be changed in the page");
    Check(!view.CanEditExternal("/stages/0/name") && !view.CanEditExternal("/id")
            && !view.CanEditExternal("/stages/0/promotion/metric") && !view.SetExternalScalar("/stages/0/name", "close"),
        "names and what the rule counts stay with the file");

    // A value that cannot be one is refused as it is typed, in plain words.
    Check(!view.SetExternalScalar("/stages/0/promotion/threshold", 1.5)
            && view.Status() == "The share of episodes that must succeed is between 1 and 100 %.",
        "a share of episodes above 100 % is refused: " + view.Status());
    Check(!view.SetExternalScalar("/stages/0/promotion/threshold", 0.0)
            && view.Status() == "The share of episodes that must succeed is between 1 and 100 %." && !window.Unsaved(),
        "a share of 0 %, which every episode passes, is never taken: " + view.Status());
    Check(!view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{0}) && view.Status() == "At least 1 episode is counted.",
        "a window without episode is refused: " + view.Status());
    Check(!view.SetExternalScalar("/stages/0/payload/start_distance/1", "far") && view.Status() == "A number is expected."
            && !window.Unsaved(),
        "a text is not taken for a number, and a refused value changes nothing: " + view.Status());

    Check(view.SetExternalScalar("/stages/0/promotion/threshold", 0.9)
            && view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40})
            && view.SetExternalScalar("/stages/0/payload/start_distance/1", 0.6) && window.Unsaved(),
        "the threshold, the window and a value of the list a stage sets are changed: " + view.Status());
    std::string page;
    Frame(window, &page);
    Check(page.find("Moves on when { 90 } % of { 40 } episodes succeed.") != std::string::npos
            && page.find("| Start distance | from { 0.2 } to { 0.6 } |") != std::string::npos,
        "the page shows the changed values, the threshold in percent: " + page);
    Check(ReadOrderedJson(file) == original, "nothing is written before Save");
    Click(window, studio::ViewActionCenter(1));
    Check(!window.Unsaved() && view.Status() == "Curriculum saved.", "Save, in the header of the page, writes the curriculum: " + view.Status());
    nlohmann::ordered_json expected = original;
    expected["stages"][0]["promotion"]["threshold"] = 0.9;
    expected["stages"][0]["promotion"]["window"] = 40U;
    expected["stages"][0]["payload"]["start_distance"][1] = 0.6;
    Check(ReadOrderedJson(file) == expected, "the file holds the changed values, and the rest as it was");
    runtime::OrchestrationPlan const plan = runtime::LoadOrchestrationPlan(file);
    Check(plan.stages.size() == 2 && plan.stages[0].promotion.window == 40 && std::fabs(plan.stages[0].promotion.threshold - 0.9) < 1e-12,
        "ppokit-run reads the saved file with its new rule");

    // A value the task does not let a stage set: Save says why and leaves the file alone.
    Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 9.), "a number is taken as typed");
    Check(!window.SaveAll() && window.Unsaved()
            && view.Status() == "Not saved: Stage 'far' sets Start distance from 0.5 to 9: the task allows 0.2 to 1.5.",
        "a value outside what task.json allows is not saved, and the reason is said in plain words: " + view.Status());
    Check(window.Status() == view.Status() && window.StatusIsError(), "the status line of the window says the same: " + window.Status());
    Check(ReadOrderedJson(file) == expected, "a refused curriculum is not written");
    window.Scenario().SelectCurriculumStage(1);
    Frame(window, &page);
    Check(page.find("Not saved: Stage 'far' sets Start distance from 0.5 to 9") != std::string::npos
            && page.find("| Start distance | from { 0.5 } to { 9 } |") != std::string::npos,
        "the page says why, with the value still there to correct: " + page);
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running()
            && window.Status().find("Not saved: Stage 'far' sets Start distance") == 0,
        "Train does not start on a curriculum that was refused: " + window.Status());
    Click(window, studio::ViewActionCenter(0));
    Frame(window, &page);
    Check(!window.Unsaved() && page.find("| Start distance | from { 0.5 } to { 1.5 } |") != std::string::npos
            && ViewText(page).find("Not saved") == std::string::npos,
        "Revert, in the header of the page, comes back to the saved file: " + page);
    Check(window.Status().empty(), "and the status line no longer says \"Not saved\": " + window.Status());

    // The same line goes when the page answers something else: a Save that passes.
    Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 9.) && !window.SaveAll()
            && window.Status().find("Not saved: ") == 0,
        "refused again: " + window.Status());
    Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 1.5), "the value is corrected");
    Check(view.SetExternalScalar("/stages/1/promotion/window", std::uint64_t{45}), "and another one changed");
    // Save is in the header once a frame has shown the change.
    Frame(window);
    Click(window, studio::ViewActionCenter(1));
    Frame(window, &page);
    Check(!window.Unsaved() && view.Status() == "Curriculum saved." && window.Status().empty()
            && page.find("Not saved") == std::string::npos,
        "a Save that passes leaves no \"Not saved\" beside \"Curriculum saved.\": [" + window.Status() + "] " + page);
    expected["stages"][1]["promotion"]["window"] = 45U;

    // A value written by hand that the environment alone reads (a list, largest first) never
    // blocks the save of another value: only what the page changed is compared with the task.
    {
        nlohmann::ordered_json byHand = expected;
        byHand["stages"][0]["payload"]["start_distance"] = nlohmann::ordered_json::parse("[0.6, 0.2]");
        byHand["stages"][1]["payload"]["start_distance"] = nlohmann::ordered_json::parse("[1, 1]");
        WriteOrderedJson(file, byHand);
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(4));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window);
        Check(view.SetExternalScalar("/stages/1/promotion/window", std::uint64_t{50}) && window.SaveAll()
                && view.Status() == "Curriculum saved.",
            "the rule of a stage is saved beside a value written by hand: " + view.Status());
        Check(view.SetExternalScalar("/stages/1/payload/start_distance/1", 1.2),
            "a number that the task declares with decimals takes them, also written \"1\" by hand: " + view.Status());
        Check(view.SetExternalScalar("/stages/0/payload/start_distance/0", 0.7) && !window.SaveAll()
                && view.Status() == "Not saved: Stage 'near' sets Start distance from 0.7 to 0.2: the first number cannot be above the second.",
            "that value is checked once the page changes it: " + view.Status());
        Frame(window);
        Click(window, studio::ViewActionCenter(0));
        WriteOrderedJson(file, expected);
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(6));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window);
    }

    // The file changed under unsaved changes: nothing is overwritten, and the line says what to press.
    {
        Check(view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{35}), "a change waits to be saved");
        nlohmann::ordered_json other = expected;
        other["stages"][0]["promotion"]["window"] = 60U;
        WriteOrderedJson(file, other);
        Check(!window.SaveAll() && view.Status() == "Not saved: the file changed on disk. Press Revert, then change it again."
                && ReadOrderedJson(file) == other,
            "a file changed by another program is not overwritten, and the way out is said: " + view.Status());
        Frame(window);
        Click(window, studio::ViewActionCenter(0));
        window.Scenario().SelectCurriculumStage(0);
        Frame(window, &page);
        Check(!window.Unsaved() && page.find("Moves on when { 90 } % of { 60 } episodes succeed.") != std::string::npos
                && window.Status().empty(),
            "Revert reads the file as it is now: " + page);
        WriteOrderedJson(file, expected);
        std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(8));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        Frame(window);
        Frame(window);
        window.Scenario().SelectCurriculumStage(1);
    }

    // Changed by another program while the page is shown: read again within a second.
    expected["stages"][1]["promotion"]["window"] = 30U;
    WriteOrderedJson(file, expected);
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &page);
    Check(page.find("The curriculum is completed when { 80 } % of { 30 } episodes succeed.") != std::string::npos,
        "a file written by another program is read again without leaving the page: " + page);

    // A run reads the file: the values are shown, not offered.
    struct RunningHost final
    {
        studio::ScenarioView view;
        void Draw()
        {
            view.DrawCurriculum();
        }
    };
    schema::Project const project = schema::LoadProject(folder);
    RunningHost running{studio::ScenarioView(project)};
    running.view.SetEditingAllowed(false);
    running.view.SelectCurriculumStage(1);
    Frame(running);
    Frame(running, &page);
    Check(!running.view.CanEditExternal("/stages/1/promotion/window")
            && !running.view.SetExternalScalar("/stages/1/promotion/window", std::uint64_t{20})
            && page.find("The curriculum is completed when 80 % of 30 episodes succeed.") != std::string::npos
            && page.find("{ 30 }") == std::string::npos && page.find("| Start distance | from 0.5 to 1.5 |") != std::string::npos,
        "while a program runs the rule is a plain sentence and nothing can be changed: " + page);
    Check(page.find("Read only while a program runs.") != std::string::npos && page.find("process") == std::string::npos,
        "the page says why in plain words: " + page);
    running.view.SetEditingAllowed(false, true);
    Frame(running, &page);
    Check(page.find("Read only while a program runs.") != std::string::npos, "in the same words during a training: " + page);

    // At a narrow width, the list of the stages stands above the one chosen, and is still usable during a run.
    auto& io = ImGui::GetIO();
    ImVec2 const originalSize = io.DisplaySize;
    io.DisplaySize = ImVec2(480.F, 720.F);
    Frame(running);
    ImVec2 const first = FindItem(running, "###stage-0");
    Check(first.x >= 0.F, "the first stage can be inspected during training");
    if (first.x >= 0.F)
    {
        Click(running, first);
        Frame(running, &page);
        Check(page.find("near Stage 1") != std::string::npos && page.find("{ ") == std::string::npos && !running.view.Dirty(),
            "inspecting another stage during training offers no field: " + page);
    }
    io.DisplaySize = originalSize;
    NothingEditedWhileRunning(running);
    // A change waiting when a training starts elsewhere: its two buttons are dimmed, and say why.
    running.view.SetEditingAllowed(true);
    Check(running.view.SetExternalScalar("/stages/0/promotion/window", std::uint64_t{41}) && running.view.Dirty(), "a change waits to be saved");
    running.view.SetEditingAllowed(false, true);
    Frame(running);
    Frame(running);
    for (std::size_t const button : {0U, 1U})
        Check(TooltipAt(running, studio::ViewActionCenter(button)).find("Read only while a program runs.") != std::string::npos,
            "Revert and Save say why they cannot be clicked");

    // Hovering the name of a value says what the task allows, never where the value is in the file.
    RunningHost hovered{studio::ScenarioView(project)};
    hovered.view.SelectCurriculumStage(1);
    Frame(hovered);
    // The names stand at the left of the card of the stage.
    float nameX = -1.F;
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
        if (window->Active && std::string(window->Name).find("/stage_") != std::string::npos)
            nameX = window->Pos.x + window->WindowPadding.x + ImGui::GetFontSize();
    Check(nameX > 0.F, "the stage chosen has a card");
    std::string tips;
    for (float y = 0.F; y < 420.F; y += 6.F)
    {
        ImGui::GetIO().AddMousePosEvent(nameX, y);
        // A tooltip waits a little.
        for (int frame = 0; frame < 30; ++frame)
        {
            std::string shown;
            Frame(hovered, &shown);
            if (frame == 29) tips += shown;
        }
    }
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(hovered);
    Check(tips.find("The task allows 0.2 to 1.5.") != std::string::npos && tips.find("/stages/") == std::string::npos
            && tips.find("/payload") == std::string::npos,
        "the tooltip of a value a stage sets is what the task allows, not its place in the file: " + tips.substr(0, 4000));
}

/**
 * @brief True when the status says that the curriculum ended at `update` with its test still failing,
 *        and how to train further: the test project learns too little to pass it.
 */
bool CompletedShortOfItsGoal(studio::ProjectWindow const& window, std::string const& update)
{
    return window.Status().rfind("Curriculum completed at update " + update + ", goal not reached: 'reach_smoke' at ", 0) == 0
        && window.Status().find("To train further, change a stage or switch off \"Use a curriculum\".") != std::string::npos;
}

/**
 * @brief Train after the curriculum changed: ppokit-run refuses the progress saved for the
 *        curriculum as it was. The Studio asks it to keep the agent and to start again the
 *        stage the training had reached, and says so; a Train never ends on that refusal.
 *        A curriculum whose stages are all passed is not started again for nothing.
 */
void TrainAfterCurriculumChange(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    // Two short stages: the second one is reached after one update, and passed after a second one.
    nlohmann::ordered_json curriculum = ReadOrderedJson(folder / "curriculum.json");
    curriculum["stages"][0]["promotion"] = {{"source", "updates"}, {"updates", 1}};
    curriculum["stages"][1]["promotion"] = {{"source", "updates"}, {"updates", 50}};
    WriteOrderedJson(folder / "curriculum.json", curriculum);
    auto const trained = [&folder] { return artifacts::ReadArtifactHeader(folder / "checkpoints" / "latest.ppokit").updates; };

    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", "Train starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0") && trained() == 3 && LastCommand(window).find("--restart-curriculum") == std::string::npos,
        "a first training runs the curriculum as it is: " + ConsoleText(window));
    std::string text;
    Frame(window, &text);
    Check(ViewText(text).find("\nStage 2 of 2: far \xC2\xB7 completes after 50 updates\n") != std::string::npos,
        "Progress names the stage the training reached: " + ViewText(text));

    // The rule of the stage is changed in the page: the save says what the next Train does.
    window.Show(Section::Curriculum);
    Frame(window);
    Frame(window, &text);
    Check(InOrder(ViewText(text), {"Stage 2 of 2: far", "stage updates completed", "1 near done", "2 far now", "Earlier stages", "[ Check earlier stages ]"}),
        "the page says where the training stands, and offers to play the stage it passed again: " + ViewText(text));
    // A training from scratch continues nothing: the save then promises nothing about a stage.
    window.Launching().start = studio::LaunchSettings::Start::Fresh;
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{3}) && window.SaveAll()
            && window.Scenario().Status() == "Curriculum saved.",
        "with \"Start from scratch\" in the launch settings the save says nothing of a stage to start again: "
            + window.Scenario().Status());
    Frame(window, &text);
    Check(ViewText(text).find("Train restarts") == std::string::npos, "nor does the page: " + ViewText(text));
    window.Launching().start = studio::LaunchSettings::Start::Project;
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{2}) && window.SaveAll()
            && window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).",
        "saving a curriculum a training has progress in says what Train will do: " + window.Scenario().Status());
    // The answer stays true when the launch settings change what Train does, within a second.
    window.Launching().start = studio::LaunchSettings::Start::Fresh;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    Check(window.Scenario().Status() == "Curriculum saved." && ViewText(text).find("Train restarts") == std::string::npos,
        "\"Train restarts at stage 2\" is not left on the page once Train starts from scratch: " + ViewText(text));
    window.Launching().start = studio::LaunchSettings::Start::Project;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    Check(window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).", "and it comes back with the setting: "
        + window.Scenario().Status());
    Check(ViewText(text).find("Saved. Train restarts at stage 2 (far).") != std::string::npos
            && ViewText(text).find("The curriculum changed.") == std::string::npos
            && !Marked(ViewText(text)) && ViewText(text).find("Stage 2 of 2: far") == std::string::npos
            && ViewText(text).find("far Stage 2") != std::string::npos,
        "the page says it once, shows that stage, and no longer the standing of the curriculum as it was: " + ViewText(text));
    Check(window.Launch(schema::ProjectCommand::Train)
            && window.Status() == "Training. The curriculum changed: stage 2 (far) starts again with the trained agent.",
        "Train starts on the changed curriculum and says what becomes of the progress: " + window.Status());
    Check(window.Scenario().Status().empty(), "what the save said about the next Train is not left on the page once it started");
    WaitForProgram(window);
    Check(LastCommand(window).find(" --restart-curriculum") != std::string::npos
            && LastCommand(window).find("--curriculum-stage") == std::string::npos
            && ConsoleHas(window, "Resuming from") && ConsoleHas(window, "starts again at stage 'far'")
            && ConsoleHas(window, "< exit code 0") && !ConsoleHas(window, "< exit code 1") && trained() == 5,
        "the agent is kept and ppokit-run starts the stage reached again by itself: the training goes on to the end "
        "of the stage: " + ConsoleText(window));
    Check(CompletedShortOfItsGoal(window, "5") && !window.StatusIsError(),
        "a training that passed the last stage says so, with what to do next: " + window.Status());
    Frame(window);
    Check(window.Overview().latest.note == "Curriculum completed"
            && window.TrainStart().find("Latest checkpoint: update 5. Its curriculum is completed: nothing is left to train.") == 0,
        "and nothing promises that Train resumes: " + window.Overview().latest.note + " / " + window.TrainStart());
    Frame(window, &text);
    Check(ViewText(text).find("\nCurriculum completed: all 2 stages passed\n") != std::string::npos,
        "once the stage is passed Progress says the curriculum is completed: " + ViewText(text));

    // Every stage is passed: ppokit-run would load the agent and end at once.
    std::size_t const lines = window.ConsoleLines().size();
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.ConsoleLines().size() == lines,
        "Train on a completed curriculum starts nothing");
    Check(window.Status() == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" "
                             "to train further."
            && window.StatusIsError(),
        "and says how to train further, on the line of a refusal: " + window.Status());
    Frame(window);
    Check(window.Status().find("Curriculum completed: nothing left to train.") == 0, "the line stays while it is true");

    // An unchanged curriculum that is not completed simply continues.
    window.Show(Section::Curriculum);
    Frame(window);
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{50}) && window.SaveAll()
            && window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).",
        "the stage is given more updates, and the save says in one short line what Train does: " + window.Scenario().Status());
    Frame(window);
    // The status on disk still says "completed": the other pages say what is true now.
    std::string const restarts = "hanged: Train restarts at stage 2 (far).";
    std::optional<studio::OverviewCurriculum> const shown = window.Overview().curriculum;
    Check(shown && shown->stage == "C" + restarts && !shown->progress,
        "the Overview no longer calls it completed: " + (shown ? shown->stage : std::string("no line")));
    window.Show(Section::Run);
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("Curriculum c" + restarts) != std::string::npos && ViewText(text).find("Curriculum completed") == std::string::npos,
        "nor does Progress: " + ViewText(text));
    window.Show(Section::Curriculum);
    Frame(window);
    Check(window.Status().empty(), "the refusal of the Train before is no longer true, and no longer shown: " + window.Status());
    Check(window.Launch(schema::ProjectCommand::Train), "Train starts again: " + window.Status());
    WaitForProgram(window);
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training."
            && LastCommand(window).find("--restart-curriculum") == std::string::npos,
        "a Train on the curriculum the progress belongs to asks for nothing more: " + LastCommand(window));
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0") && trained() == 11, "and it continues: " + ConsoleText(window));
}

/**
 * @brief The progress of a curriculum is kept while it is switched off. Switched on again,
 *        Train finds it as it would have without the pause: a curriculum that changed
 *        meanwhile starts again at the stage reached, and it is said; one whose stages are
 *        all passed starts nothing, instead of a Train that ends at once on "finished".
 */
void CurriculumSwitchedOffAndOn(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    nlohmann::ordered_json curriculum = ReadOrderedJson(folder / "curriculum.json");
    curriculum["stages"][0]["promotion"] = {{"source", "updates"}, {"updates", 1}};
    curriculum["stages"][1]["promotion"] = {{"source", "updates"}, {"updates", 50}};
    WriteOrderedJson(folder / "curriculum.json", curriculum);
    auto const trained = [&folder] { return artifacts::ReadArtifactHeader(folder / "checkpoints" / "latest.ppokit").updates; };
    auto const use = [&folder](bool curriculumOn) {
        schema::Project project = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(project, curriculumOn);
    };
    auto const train = [&](char const* what) {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", std::string(what) + ": " + window.Status());
        WaitForProgram(window);
        Check(ConsoleHas(window, "< exit code 0"), std::string(what) + " ends well: " + ConsoleText(window));
    };

    train("a first training reaches the second stage");
    use(false);
    train("a training with the curriculum switched off");
    Check(trained() == 6, "both trained");
    use(true);
    {
        // (a) The rule of the stage reached is changed while the progress is the one kept since the pause.
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Curriculum);
        Frame(window);
        Check(window.Scenario().SetExternalScalar("/stages/1/promotion/updates", std::uint64_t{2}) && window.SaveAll()
                && window.Scenario().Status() == "Saved. Train restarts at stage 2 (far).",
            "the save knows the stage the training had reached before the pause: " + window.Scenario().Status());
        Check(window.Launch(schema::ProjectCommand::Train)
                && window.Status() == "Training. The curriculum changed: stage 2 (far) starts again with the trained agent.",
            "Train says that the curriculum starts again, and where: " + window.Status());
        WaitForProgram(window);
        Check(LastCommand(window).find(" --restart-curriculum") != std::string::npos
                && ConsoleHas(window, "The curriculum changed while it was switched off")
                && ConsoleHas(window, "starts again at stage 'far'") && !ConsoleHas(window, "Curriculum stage 1/2 'near'")
                && ConsoleHas(window, "< exit code 0") && trained() == 8,
            "ppokit-run starts the stage reached again, not the first one without a word: " + ConsoleText(window));
        Check(CompletedShortOfItsGoal(window, "8"),
            "the two updates the stage now asks for complete the curriculum: " + window.Status());
    }
    // (b) Completed, switched off, trained, switched on: Train has nothing left to train.
    use(false);
    train("a training without the completed curriculum");
    Check(trained() == 11, "it trained three more updates");
    use(true);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Frame(window);
        Check(window.Overview().latest.note == "Curriculum completed"
                && window.TrainStart().find("Its curriculum is completed: nothing is left to train.") != std::string::npos,
            "before any click, nothing promises that Train resumes: " + window.Overview().latest.note + " / " + window.TrainStart());
        std::size_t const lines = window.ConsoleLines().size();
        Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.ConsoleLines().size() == lines,
            "Train starts nothing: no program that ends at once on \"Train finished.\"");
        Check(window.Status() == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" "
                                 "to train further."
                && window.StatusIsError(),
            "and says why, with the two ways out: " + window.Status());
        // From scratch the curriculum starts again with the training: nothing is refused.
        window.Launching().start = studio::LaunchSettings::Start::Fresh;
        Frame(window);
        Check(window.Status().empty(), "the refusal goes once the launch settings make it untrue: " + window.Status());
        Check(window.Launch(schema::ProjectCommand::Train), "a training from scratch starts: " + window.Status());
        WaitForProgram(window);
        Check(ConsoleHas(window, "Curriculum stage 1/2 'near'") && trained() == 3, "at the first stage: " + ConsoleText(window));
        Check(window.Launching().start == studio::LaunchSettings::Start::Project,
            "the next Train continues that new training: from scratch is chosen for one Train");
        // Trained from a terminal now: the bar says so, and says it no longer as soon as that training ends.
        schema::Project const project = schema::LoadProject(folder);
        std::string text;
        {
            runtime::WriterLock const terminal({project.Journal()});
            std::filesystem::last_write_time(project.Journal(), std::filesystem::file_time_type::clock::now() + std::chrono::seconds(2));
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            Frame(window, &text);
            Check(text.find("Training elsewhere") != std::string::npos, "a training of a terminal is not \"Idle\": " + ViewText(text));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        text.clear();
        Frame(window, &text);
        Check(text.find("Training elsewhere") == std::string::npos && text.find("Idle") != std::string::npos, "its end is seen: " + ViewText(text));
    }
}

/**
 * @brief A train command that chooses its curriculum itself (here: its last stage) runs
 *        another plan than the file. The Studio compares nothing with the file then: it
 *        neither announces a restart nor refuses, and ppokit-run decides.
 */
void CurriculumChosenByTheCommand(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        project.program.train->arguments.insert(project.program.train->arguments.end(), {"--curriculum-last-stage", "near"});
        schema::SaveProject(project);
    }
    nlohmann::ordered_json curriculum = ReadOrderedJson(folder / "curriculum.json");
    curriculum["stages"][0]["promotion"] = {{"source", "updates"}, {"updates", 1}};
    WriteOrderedJson(folder / "curriculum.json", curriculum);

    studio::ProjectWindow window(folder, {RunnerProgram()});
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training.", "Train starts: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "The curriculum ended the training at update 1")
            && CompletedShortOfItsGoal(window, "1"),
        "the plan of the command, cut at its first stage, is completed: " + window.Status());
    // Against the file, which has two stages, this progress would read as the one of a changed curriculum.
    window.Show(Section::Curriculum);
    Frame(window);
    std::string text;
    Frame(window, &text);
    std::string const page = ViewText(text);
    Check(page.find("Train restarts") == std::string::npos, "the page announces no restart: " + page);
    Check(page.find("does not match") == std::string::npos && page.find("1 near done") != std::string::npos
            && page.find("far done") == std::string::npos,
        "only the stage included by the command is marked as passed: " + page);
    Check(window.Scenario().SetExternalScalar("/stages/1/promotion/window", std::uint64_t{40}) && window.SaveAll()
            && window.Scenario().Status() == "Curriculum saved.",
        "nor does a save: " + window.Scenario().Status());
    Check(window.Launch(schema::ProjectCommand::Train) && window.Status() == "Training."
            && LastCommand(window).find(" --restart-curriculum") != std::string::npos,
        "Train lets ppokit-run compare the plan of the command with the training, and announces nothing: "
            + LastCommand(window) + " / " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "< exit code 0") && ConsoleHas(window, "nothing is left to train")
            && window.Status() == "Curriculum completed: nothing left to train. Change a stage or switch off \"Use a curriculum\" "
                                  "to train further.",
        "ppokit-run finds its plan completed, and the end says so instead of \"finished\": " + window.Status());

    // The stage the command plays really changed: the agent goes on, no option has to be typed.
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/updates", std::uint64_t{2}) && window.SaveAll()
            && window.Launch(schema::ProjectCommand::Train),
        "Train starts after a change of the stage it plays: " + window.Status());
    WaitForProgram(window);
    Check(ConsoleHas(window, "The curriculum changed since the checkpoint") && ConsoleHas(window, "starts again at stage 'near'")
            && !window.StatusIsError() && window.Status().rfind("Curriculum completed at update 3", 0) == 0,
        "and trains that stage again instead of failing: " + window.Status());
}

/**
 * @brief A curriculum file that does not read: Train starts nothing and the status says the
 *        file, the line and the page; the page says the reason once, in plain words, and
 *        both go by themselves once the file is repaired.
 */
void BrokenCurriculumFile(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const file = folder / "curriculum.json";
    std::string const good = ReadText(file);
    // A comma is lost at the end of the third line.
    std::string broken = good;
    std::size_t const third = broken.find('\n', broken.find('\n', broken.find('\n') + 1) + 1);
    std::size_t const comma = broken.rfind(',', third);
    Check(comma != std::string::npos && third != std::string::npos, "the fixture has a comma to lose");
    broken.erase(comma, 1);
    std::ofstream(file, std::ios::binary) << broken;

    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    std::size_t const lines = window.ConsoleLines().size();
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.ConsoleLines().size() == lines,
        "Train starts nothing on a curriculum file that does not read");
    Check(window.Status().find("Nothing was started: curriculum.json cannot be read, line ") == 0
            && window.Status().find(". Fix the file, then press Train (Environment > Curriculum).") != std::string::npos
            && window.Status().find("json.exception") == std::string::npos && window.StatusIsError(),
        "the status names the file, the line and the page: " + window.Status());
    Check(window.Shown() == Section::Curriculum, "and the page that shows the whole reason is opened");
    Frame(window);
    std::string text;
    Frame(window, &text);
    std::string const page = ViewText(text);
    auto const count = [&page](std::string const& part) {
        std::size_t found = 0;
        for (std::size_t at = page.find(part); at != std::string::npos; at = page.find(part, at + 1)) ++found;
        return found;
    };
    Check(count("cannot be read") == 1 && count("parse error") == 1 && page.find("curriculum.json cannot be read.") != std::string::npos
            && page.find("json.exception") == std::string::npos
            && page.find("Fix the file and save it: it is read again at once.") != std::string::npos,
        "the page says it once, without the code of the JSON reader, with what to do: " + page);

    // Repaired in a text editor: the page and the status follow within a second.
    std::ofstream(file, std::ios::binary) << good;
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(2));
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("cannot be read") == std::string::npos && ViewText(text).find("1 near") != std::string::npos
            && window.Status().empty(),
        "once the file reads again, neither the page nor the status says it does not: [" + window.Status() + "] " + ViewText(text));
    Check(window.Launch(schema::ProjectCommand::Train), "and Train starts: " + window.Status());
    WaitForProgram(window);
}

/** @brief A curriculum written after the project was opened is read, whatever the page shown. */
void CurriculumWrittenLater(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const file = folder / "curriculum.json";
    std::string const good = ReadText(file);
    std::filesystem::remove(file);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    Check(!window.IssueText(Section::Curriculum).empty(), "a declared curriculum that is not written yet is a problem");
    std::ofstream(file, std::ios::binary) << good;
    std::this_thread::sleep_for(std::chrono::milliseconds(1100));
    Frame(window);
    Check(window.IssueText(Section::Curriculum).empty() && window.Shown() == Section::Overview,
        "once written, its problem goes without opening its page: " + window.IssueText(Section::Curriculum));
}

void BuildCurriculumInStudio(std::filesystem::path const& folder)
{
    using editor::StageEdit;
    CopyReach(folder);
    auto task = ReadOrderedJson(folder / "task.json");
    task["metrics"]["caught"] = {{"kind", "flag"}};
    WriteOrderedJson(folder / "task.json", task);
    auto const file = folder / "curriculum.json";
    auto const initial = ReadOrderedJson(file);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    auto& view = window.Scenario();
    std::string text;
    Frame(window, &text);
    for (auto part : {"[ Add ]", "Promotion and evaluation", "Choose parameters", "Rehearsals"})
        Check(text.find(part) != std::string::npos, std::string("stage editor offers ") + part);
    // Each action of the stage is an icon at the end of its title, named by its tooltip.
    for (auto const& [id, help] : std::map<std::string, std::string>{{"##stage-rename", "Rename"}, {"##stage-duplicate", "Duplicate"},
             {"##stage-later", "Move down"}, {"##stage-remove", "Remove"}})
    {
        ImVec2 const icon = FindItem(window, id.c_str());
        Check(icon.x >= 0.F, "the action is reachable: " + help);
        if (icon.x >= 0.F) Check(TooltipAt(window, icon).find(help) != std::string::npos, "its tooltip names it: " + help);
    }
    Check(!window.Unsaved(), "looking for an action changes nothing");
    Check(view.ChangeStage(StageEdit::Rename, 0, "narrow"), "choose a meaningful name for the first stage");
    ImVec2 const duplicate = FindItem(window, "##stage-duplicate");
    if (duplicate.x >= 0.F) Click(window, duplicate);
    Frame(window, &text);
    Check(text.find("2 narrow-2") != std::string::npos, "the duplicate carries the original stage name: " + text);
    Check(view.ChangeStage(StageEdit::Duplicate, 0), "copy the original again");
    Frame(window, &text);
    Check(InOrder(text, {"2 narrow-3", "3 narrow-2"}), "the next copy avoids an existing stage name");
    Check(view.ChangeStage(StageEdit::Remove, 1) && view.ChangeStage(StageEdit::Rename, 1, "middle")
            && view.ChangeStage(StageEdit::Later, 1) && view.ChangeStage(StageEdit::Remove, 1)
            && view.ChangeStage(StageEdit::Add, 1), "edit a stage without leaving Studio");
    Check(window.Unsaved() && ReadOrderedJson(file) == initial, "stages remain a draft until Save");
    Frame(window, &text);
    Check(text.find("2 middle") != std::string::npos && text.find("3 stage1") != std::string::npos,
        "an unsaved stage appears in the list");
    Check(window.SaveAll(), "save edited stages");
    auto const plan = runtime::LoadOrchestrationPlan(file);
    Check(plan.stages.size() == 3 && plan.stages[1].name == "middle"
            && plan.stages[1].payload == plan.stages[0].payload, "runner reads reordered duplicate");
    view.SetEditingAllowed(false, true);
    Check(!view.ChangeStage(StageEdit::Remove, 1) && !window.Unsaved(), "a running program locks structural edits");
    view.SetEditingAllowed(true);
    auto const saved = ReadOrderedJson(file);
    auto draft = saved;
    draft["stages"][1]["promotion"] = {
        {"source", "evaluation"}, {"suite", "reach_smoke"}, {"metric", "success.rate"}, {"threshold", 0.75}};
    draft["stages"][1]["rehearsal_weights"] = {{"narrow", 1}, {"middle", 3}};
    Check(view.SetCurriculumDraft(draft, 1), "inspect a rate criterion with custom rehearsal weights");
    Frame(window, &text);
    Check(InOrder(text, {"success.rate", "{ 0.75 }", "Target  75 %", "Rehearsals", "1 of 4 blocks"})
            && ReadOrderedJson(file) == saved,
        "the percentage explains the editable rate, and the block share counts only earlier stages: " + text);
    draft = saved;
    draft["stages"][0]["promotion"]["metric"] = "caught";
    Check(view.SetCurriculumDraft(draft, 0), "choose a custom success metric");
    Frame(window, &text);
    Check(InOrder(text, {"Success metric", "caught"}) && text.find("Success is measured by") == std::string::npos,
        "the selected success metric has a label and a value");
    draft["stages"][0]["promotion"] = {{"source", "evaluation"}, {"suite", "reach_smoke"}};
    Check(view.SetCurriculumDraft(draft, 0), "choose a training suite without setting a metric");
    Frame(window, &text);
    Check(text.find("when the evaluation passes") != std::string::npos
            && text.find("(as saved)") == std::string::npos && text.find("Set the threshold above") == std::string::npos
            && window.Unsaved() && ReadOrderedJson(file) == saved,
        "the suite rule is a draft with no threshold to set: " + text);
    draft["stages"][0]["promotion"]["threshold"] = 0.0;
    Check(view.SetCurriculumDraft(draft, 0), "accept an existing zero threshold on a suite");
    Frame(window, &text);
    Check(text.find("even a failed evaluation") != std::string::npos && text.find("reach_smoke") != std::string::npos
            && text.find("when the evaluation passes") == std::string::npos && ReadOrderedJson(file) == saved,
        "explain the existing rule without changing the saved curriculum: " + text);
    draft["stages"][0]["promotion"] = {{"source", "evaluation"}, {"suite", "absent"}};
    Check(view.SetCurriculumDraft(draft, 0) && !view.Save() && view.Status().find("during training") != std::string::npos,
        "no promotion on a missing or held-out suite");
    Frame(window);
    Click(window, studio::ViewActionCenter(0));
    Check(!window.Unsaved() && view.CurriculumStageCount() == 3, "revert restores the saved plan");
}

/** @brief A suite written with a threshold of 0 accepts a failed evaluation: "Suite passes" chosen again, as the page advises, requires a pass. */
void RequireAPassAgain(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto const file = folder / "curriculum.json";
    auto curriculum = ReadOrderedJson(file);
    curriculum["stages"][0]["promotion"] = {{"source", "evaluation"}, {"suite", "reach_smoke"}, {"threshold", 0.0}};
    WriteOrderedJson(file, curriculum);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    std::string page = Shown(window);
    Check(page.find("even a failed evaluation") != std::string::npos, "the page warns: " + page);
    OpenFold(window, {}, "Promotion and evaluation");
    auto const choose = [&] {
        Click(window, FindInTables(window, "##metric"));
        Click(window, FindItem(window, "Suite passes"));
        return Shown(window);
    };
    page = choose();
    Check(page.find("even a failed evaluation") == std::string::npos && page.find("when the evaluation passes") != std::string::npos && window.Unsaved(),
        "the suite has to pass, once saved: " + page);
    Check(window.SaveAll() && !ReadOrderedJson(file)["stages"][0]["promotion"].contains("threshold"), "no threshold is left in the file: " + window.Status());
    (void)choose();
    Check(!window.Unsaved(), "choosing it once more changes nothing");
}

/** @brief A value written by hand that is neither one number nor a range: its list says "Set here", and another way replaces it. */
void ParametersWrittenByHand(std::filesystem::path const& folder)
{
    using Json = nlohmann::ordered_json;
    CopyReach(folder);
    auto task = ReadOrderedJson(folder / "task.json");
    task["scenario"]["mode"] = Json::parse(R"({"type": "enum", "values": ["easy", "hard"]})");
    task["scenario"]["count"] = Json::parse(R"({"type": "int", "range": [1, 5]})");
    task["scenario"]["speed"] = Json::parse(R"({"type": "float", "range": [2, 4]})");
    WriteOrderedJson(folder / "task.json", task);
    auto const file = folder / "curriculum.json";
    auto curriculum = ReadOrderedJson(file);
    curriculum["stages"][0]["payload"]["mode"] = Json::parse(R"(["easy", "hard"])");
    curriculum["stages"][0]["payload"]["count"] = "many";
    curriculum["stages"][0]["payload"]["speed"] = Json::parse("[2, 3, 4]");
    WriteOrderedJson(file, curriculum);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    OpenFold(window, {}, "Choose parameters");
    std::string page = Shown(window);
    Check(InOrder(page, {"Choose parameters", "Mode | { Set here }", "Count | { Set here }", "Speed | { Set here }"}),
        "each list says that the stage sets the parameter: " + page);
    auto const choose = [&](char const* parameter, char const* way) {
        Click(window, FindInTables(window, "##how", parameter));
        Click(window, FindItem(window, way));
    };
    choose("mode", "hard");
    choose("count", "One number");
    choose("speed", "A range");
    page = Shown(window);
    Check(InOrder(page, {"Choose parameters", "Mode | { hard }", "Count | { One number }", "Speed | { A range }"}),
        "each list has what was chosen: " + page);
    Check(window.SaveAll(), "the stage is saved: " + window.Status());
    Json const payload = ReadOrderedJson(file)["stages"][0]["payload"];
    Check(payload["mode"] == "hard" && payload["count"] == 1 && payload["speed"] == Json::array({2., 2.}),
        "the parameters start again from the values of the task: " + payload.dump());
}

/**
 * @brief ppokit-run runs the curriculum file project.json declares and no other: without one
 *        the page says so, and a training.json that holds stages is refused as ppokit-run
 *        refuses it, with where they go.
 */
void NoCurriculumUnderTheRunner(std::filesystem::path const& folder)
{
    CopyReach(folder);
    {
        auto project = schema::LoadProject(folder);
        project.externalCurriculum.clear();
        schema::SaveProject(project);
    }
    std::string page = CurriculumPage(folder);
    Check(page.find("Curriculum") == std::string::npos && page.find("The agent sees") != std::string::npos,
        "a ppokit-run project without a declared curriculum has no Curriculum page: " + page);
    {
        // The details of the Observations page list what a stage could set: the link to the Curriculum
        // page is offered only where that page exists.
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Task);
        window.ShowTaskDetails(true);
        Frame(window);
        Frame(window, &page);
        Check(InOrder(page, {"Details", "File", "Copy the path"}) && page.find("Create curriculum") == std::string::npos,
            "the details are open: " + page);
        Check(page.find("Scenario parameters") == std::string::npos
                && page.find("Open curriculum") == std::string::npos && page.find("curriculum stage") == std::string::npos
                && page.find("start_distance") == std::string::npos,
            "without a curriculum the details of the task say nothing of what a stage could set: " + page);
    }
    {
        // With one, they name it and lead to its page.
        std::filesystem::path const withCurriculum = CopyReach(folder.parent_path() / "details_with_curriculum");
        studio::ProjectWindow window(withCurriculum, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Task);
        window.ShowTaskDetails(true);
        Frame(window);
        Frame(window, &page);
        Check(InOrder(page, {"Scenario parameters", "start_distance", "Open curriculum"}),
            "with a curriculum they list what a stage sets, and the way to it: " + page);
    }

    auto training = ReadOrderedJson(folder / "training.json");
    training["curriculum"] = nlohmann::ordered_json::parse(R"({"window": 4, "promote_at": 0.5,
        "stages": [{"name": "near", "sample": {"start_distance": 0.2}}, {"name": "far", "sample": {"start_distance": 1.5}}]})");
    WriteOrderedJson(folder / "training.json", training);
    {
        studio::ProjectWindow window(folder, {});
        std::string const problem = window.IssueText(studio::ProjectWindow::Section::Training);
        Check(problem.find("curriculum: a curriculum is not declared in this file") != std::string::npos
                && problem.find("\"externalCurriculum\": \"curriculum.json\"") != std::string::npos,
            "a training.json that holds stages is reported in Training, with where they go: " + problem);
        Check(window.Training() == nullptr, "and the file ppokit-run would refuse is not offered for editing");
    }
    Check(ReadOrderedJson(folder / "training.json") == training, "and they are left as they are in the file");
}

#if defined(PPOKIT_FLIGHT_ENVIRONMENT)

/** @brief Exercise the actual Flight provider on a scratch project: accepted and rejected draft saves. */
void FlightScenarioEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    std::filesystem::path const source = PPOKIT_FLIGHT_PC7_PROJECT;
    for (char const* file : {"project.json", "task.json", "scenario.json", "curriculum.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto const project = schema::LoadProject(into);
    studio::ScenarioView scenario(project, {PPOKIT_FLIGHT_ENVIRONMENT});
    // A setting of the start scale: the share of rolling starts, in [0, 1).
    std::string const share = "/training/startScale/rolloutStartShare";
    Check(scenario.Editable(), "native flight environment exposes a validated editor");
    auto const before = ReadOrderedJson(into / "scenario.json");
    Check(!scenario.SetScalar("/aircraft", "t6texan2"), "scenario editor cannot modify model contract");
    Check(scenario.SetScalar(share, 1.0) && scenario.Dirty(), "a setting of the start scale becomes an unsaved draft");
    Check(!scenario.Save() && scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == before,
        "provider rejects an invalid start scale without modifying scenario.json: " + scenario.Status());
    scenario.Reload();
    Check(scenario.Dirty(), "refresh does not discard a pending draft");
    Check(scenario.SetScalar(share, 0.2) && scenario.Save(),
        "the real provider validates and saves a corrected start scale: " + scenario.Status());
    auto expected = before;
    expected["training"]["startScale"]["rolloutStartShare"] = 0.2;
    Check(!scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == expected,
        "only the edited scalar changes on disk");
    auto const oldSeconds = before["mission"]["maxSeconds"];
    nlohmann::ordered_json seconds = oldSeconds.is_number_float() ? nlohmann::ordered_json(901.0)
        : nlohmann::ordered_json(std::uint64_t{901});
    Check(scenario.SetScalar("/mission/maxSeconds", seconds) && scenario.Save(),
        "a real environment setting can also be edited and saved");
    expected["mission"]["maxSeconds"] = seconds;
    Check(ReadOrderedJson(into / "scenario.json") == expected, "environment save preserves the remaining settings");
    // An external edit must survive a conflicting Studio draft.
    Check(scenario.SetScalar(share, 0.25), "create conflicting draft");
    auto external = expected;
    external["training"]["startScale"]["rolloutStartShare"] = 0.3;
    WriteOrderedJson(into / "scenario.json", external);
    Check(!scenario.Save() && scenario.Dirty() && ReadOrderedJson(into / "scenario.json") == external,
        "save refuses to overwrite externally modified settings");
    scenario.Revert();
    Check(!scenario.Dirty() && scenario.SetScalar(share, 0.3) && !scenario.Dirty(),
        "discard reloads the actual on-disk value");
    scenario.SetEditingAllowed(false);
    Check(!scenario.SetScalar(share, 0.25), "scenario editing is disabled during a run");
}

#endif

#if defined(PPOKIT_BLUE_ENVIRONMENT) && defined(PPOKIT_REPOSITORY_ROOT)

/** @brief Locate a reward by its schema name so the test follows the actual channel order. */
std::size_t RewardChannelIndex(schema::TaskSchema const& task, std::string const& name)
{
    for (std::size_t index = 0; index < task.rewards.size(); ++index)
        if (task.rewards[index].name == name) return index;
    throw std::runtime_error("Missing Blue reward channel: " + name);
}

/** @brief Validate Blue scenario edits through the real environment on a disposable project. */
void BlueScenarioEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    std::filesystem::path const source = std::filesystem::path(PPOKIT_REPOSITORY_ROOT)
        / "Examples/BlueDefense/projects/BluePatrol";
    for (char const* file : {"project.json", "task.json", "scenario.json", "blue_patrol_training.json"})
        std::filesystem::copy_file(source / file, into / file, std::filesystem::copy_options::overwrite_existing);
    auto original = ReadOrderedJson(into / "scenario.json");
    original["agentProfiles"] = std::filesystem::absolute(source / original["agentProfiles"].get<std::string>())
        .lexically_normal().generic_string();
    WriteOrderedJson(into / "scenario.json", original);
    auto const project = schema::LoadProject(into);
    studio::ScenarioView view(project, {PPOKIT_BLUE_ENVIRONMENT});
    Check(view.Editable(), "Blue environment exposes a validated scenario editor");

    // The Environment page: the editable settings by group, the search, "changed" with Reset, the unsaved count.
    struct EnvironmentPage final
    {
        studio::ScenarioView* view;
        void Draw() { view->DrawEnvironment(); }
    };
    EnvironmentPage page{&view};
    std::string const teamTitle = ppokit::editor::FieldCaption("blueTeam");
    std::string const countLabel = ppokit::editor::FieldCaption("activeCount");
    std::string text;
    Frame(page, &text);
    Check(text.find("Search settings") != std::string::npos && text.find(teamTitle) != std::string::npos
            && text.find(countLabel) != std::string::npos,
        "the Environment page lists the settings the environment lets edit, by group: " + text);
    Check(text.find("unsaved") == std::string::npos && text.find("Reset") == std::string::npos
            && text.find("[ Save ]") == std::string::npos
            && text.find("The whole file") != std::string::npos && text.find("Environment module") == std::string::npos,
        "nothing is changed, and the whole file stays folded");
    std::uint64_t const count = original["blueDefense"]["blueTeam"]["activeCount"].get<std::uint64_t>();
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", count + 1) && view.UnsavedScenarioChanges() == 1,
        "one value changed is one unsaved change");
    Frame(page, &text);
    Check(text.find("1 unsaved change") != std::string::npos && text.find("changed") != std::string::npos
            && text.find("Reset") != std::string::npos,
        "the header counts the change and its row offers Reset: " + text);
    view.SetFind("REDTEAM");
    Frame(page, &text);
    Check(text.find(ppokit::editor::FieldCaption("redTeam")) != std::string::npos && text.find(teamTitle) == std::string::npos,
        "the search keeps the settings whose name or place matches, whatever the case");
    view.SetFind("no such setting");
    Frame(page, &text);
    Check(text.find("No editable setting matches this search.") != std::string::npos, "a search without match says so");
    view.SetFind("");
    view.SetWholeFileShown(true);
    Frame(page, &text);
    Check(text.find("The whole file") != std::string::npos && text.find("Environment module") != std::string::npos
            && text.find("scenario.json") != std::string::npos,
        "the whole file is shown on demand, with its path and its module");
    view.SetWholeFileShown(false);
    view.Revert();
    Check(!view.Dirty() && view.UnsavedScenarioChanges() == 0, "Revert drops the change");

    Check(!view.SetScalar("/formatVersion", std::uint64_t{1}), "scenario contract is read-only");
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{0}), "invalid team draft is editable");
    Check(!view.Save() && ReadOrderedJson(into / "scenario.json") == original,
        "invalid team is rejected without modifying the source");
    Check(view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{1})
            && view.SetScalar("/blueDefense/redTeam/activeCount", std::uint64_t{0}) && view.Save(),
        "a valid 1v0 scenario is saved: " + view.Status());
    Frame(page, &text);
    Check(text.find("Scenario validated by the environment and saved.") != std::string::npos,
        "the page shows what the environment answered to Save");
    auto expected = original;
    expected["blueDefense"]["blueTeam"]["activeCount"] = 1U;
    expected["blueDefense"]["redTeam"]["activeCount"] = 0U;
    Check(ReadOrderedJson(into / "scenario.json") == expected, "save preserves all unrelated fields");
    // The real ABI receives a full vector even when Studio edits just one channel.
    auto const library = ppokit::environment::EnvironmentLibrary::Open(PPOKIT_BLUE_ENVIRONMENT);
    ppokit::environment::Environment environment(library, into, 42U);
    auto const task = schema::LoadTaskSchema(into / "task.json");
    Check(library->Info().rewardChannels == task.rewards.size(), "Blue task and environment channel counts match");
    std::vector<double> weights(library->Info().rewardChannels);
    environment.Weights(weights.data());
    std::vector<double> const masterWeights{
        1., 4., 2., 1., 1.5, 2., 2., 2., 1.5, 1.5, 1., 1., 0.01, 5., 24.};
    bool matchesMaster = weights.size() == masterWeights.size();
    for (std::size_t index = 0; matchesMaster && index < weights.size(); ++index)
        matchesMaster = std::abs(weights[index] - masterWeights[index]) < 1.e-6;
    Check(matchesMaster, "Blue environment exposes master's 15 mapped reward weights in task order");
    auto const ownLoss = RewardChannelIndex(task, "OwnLoss");
    auto const patrol = RewardChannelIndex(task, "PatrolTracking");
    if (ownLoss >= weights.size() || patrol >= weights.size())
        throw std::runtime_error("Blue task reward channel is outside the environment's channel range");
    Check(weights[ownLoss] == 24., "Blue environment starts with master's own-loss weight");
    weights[patrol] = 2.;
    environment.SetWeights(weights.data());
    std::vector<double> applied(weights.size());
    environment.Weights(applied.data());
    Check(applied == weights, "the environment applies a live edit while preserving own loss");
    view.SetEditingAllowed(false);
    Check(!view.SetScalar("/blueDefense/blueTeam/activeCount", std::uint64_t{2}),
        "Blue scenario cannot be edited during a run");
}

#endif

/** @brief Edit the CI gate schedule on a copy, including bounds and conflict handling. */
void ExternalCurriculumEditing(std::filesystem::path const& into)
{
    std::filesystem::create_directories(into);
    auto const source = std::filesystem::path(PPOKIT_FIXTURES) / "curriculum/gates.json";
    std::filesystem::copy_file(source, into / "gates.json", std::filesystem::copy_options::overwrite_existing);
    schema::Project project;
    project.root = into;
    project.externalCurriculum = "gates.json";
    studio::ScenarioView view(project);
    auto const original = ReadOrderedJson(into / "gates.json");
    Check(!view.SetExternalScalar("/gates/0/blue", std::uint64_t{2}), "fixed gate dimensions are read-only");
    Check(!view.SetExternalScalar("/gates/0/thresholdPercent", std::uint64_t{101}), "threshold is bounded");
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{0}), "duration must be positive");
    Check(!view.SetExternalScalar("/rehearsalEveryBlocks", std::uint64_t{1}), "rehearsal period is bounded");
    Check(view.SetExternalScalar("/gates/0/thresholdPercent", std::uint64_t{80})
            && view.SetExternalScalar("/gates/0/autoAdvance", false) && view.Dirty(),
        "gate parameters are editable");
    view.Reload();
    Check(view.Dirty() && view.Save(), "refresh retains and save writes a curriculum draft");
    Check(view.Status() == "Curriculum saved.",
        "a save answers the same short line for every format, and promises nothing it cannot know: " + view.Status());
    auto expected = original;
    expected["gates"][0]["thresholdPercent"] = 80U;
    expected["gates"][0]["autoAdvance"] = false;
    Check(ReadOrderedJson(into / "gates.json") == expected, "save preserves the gate sequence");
    Check(view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "prepare conflicting draft");
    expected["gates"][0]["maxSeconds"] = 200U;
    WriteOrderedJson(into / "gates.json", expected);
    Check(!view.Save() && ReadOrderedJson(into / "gates.json") == expected, "external changes are not overwritten");
    Check(view.Status() == "Not saved: the file changed on disk. Press Revert, then change it again.",
        "and the line says what to press: " + view.Status());
    view.SetEditingAllowed(false);
    Check(!view.SetExternalScalar("/gates/0/maxSeconds", std::uint64_t{100}), "editing is disabled during a run");
}

/** @brief Ctrl+S on the Curriculum page saves as its Save button does, also while a field has the cursor. */
void ControlSSavesTheCurriculum(std::filesystem::path const& folder)
{
    CopyReach(folder);
    std::filesystem::path const file = folder / "curriculum.json";
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    Frame(window);
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40}) && window.Unsaved(), "a value is changed");
    Press(window, ImGuiKey_S, true);
    Check(!window.Unsaved() && ReadOrderedJson(file)["stages"][0]["promotion"]["window"] == 40U,
        "Ctrl+S writes it: " + window.Scenario().Status());

    ImVec2 const threshold = FirstTextField(window);
    Check(threshold.x > 0.F, "the share of episodes to succeed is a field of the page");
    Retype(window, threshold, "95");
    Check(window.Unsaved(), "it is being typed");
    Press(window, ImGuiKey_S, true);
    Check(!window.Unsaved() && std::fabs(ReadOrderedJson(file)["stages"][0]["promotion"]["threshold"].get<double>() - 0.95) < 1e-12,
        "Ctrl+S in the field takes what is typed and writes it: " + ReadOrderedJson(file)["stages"][0]["promotion"].dump());

    window.Scenario().SetEditingAllowed(false);
    auto const written = ReadText(file);
    Press(window, ImGuiKey_S, true);
    Check(ReadText(file) == written, "nothing is written while a program runs");
}

/** @brief The curriculum is switched on by the button of its page and off by the small switch of its line, and the file follows. */
void SwitchedFromItsPage(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto const used = [&folder] { return schema::LoadProject(folder).RunsCommonCurriculum(); };
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Curriculum);
    Frame(window);
    std::string page;
    Frame(window, &page);
    ImVec2 const field = FirstTextField(window);
    ImVec2 const off = FindItem(window, "Use a curriculum");
    Check(used() && off.x > ImGui::GetIO().DisplaySize.x * 0.5F && off.y < field.y,
        "the switch is at the right end of the line above the stages: " + page);
    Check(TooltipAt(window, off).find("Train follows the stages, from easy to hard.") != std::string::npos, "its tooltip explains it");
    Click(window, off);
    Frame(window, &page);
    Check(!used() && InOrder(page, {"No curriculum: Train uses the environment as it is.", "[ Use a curriculum ]"})
            && page.find("Stages") == std::string::npos,
        "switched off, the page says it in one sentence: " + page);
    ImVec2 const on = FindItem(window, "Use a curriculum");
    Check(on.x > 0.F && TooltipAt(window, on).find("the stages and the progress are kept.") != std::string::npos,
        "the button has the explanation in its tooltip");
    if (on.x > 0.F) Click(window, on);
    Frame(window, &page);
    ImVec2 const back = FirstTextField(window);
    Check(used() && page.find("1 near") != std::string::npos && back.x == field.x && back.y == field.y,
        "switched on again, the stages are back where they were: " + page);

    // A program that runs keeps the curriculum it was started with.
    struct PageAlone final
    {
        studio::ScenarioView view;
        int asked = 0;
        void Draw() { asked += view.DrawCurriculum() ? 1 : 0; }
    };
    for (bool const enabled : {true, false})
    {
        schema::Project project = schema::LoadProject(folder);
        project.curriculumEnabled = enabled;
        PageAlone alone{studio::ScenarioView(project)};
        alone.view.SetEditingAllowed(false);
        Frame(alone);
        ImVec2 const locked = FindItem(alone, "Use a curriculum");
        Check(locked.x > 0.F && TooltipAt(alone, locked).find("Stop the running program to change this.") != std::string::npos,
            "while a program runs the switch says why it is locked");
        Click(alone, locked);
        Check(alone.asked == 0, "and a click on it asks for nothing");
        alone.view.SetEditingAllowed(true);
        Click(alone, locked);
        Check(alone.asked == 1, "once the program ended, one click asks once");
    }
}

/** @brief What the page says of the training stands on one line: it changes without moving a field of the page. */
void TheStateMovesNothing(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
    schema::SaveProject(project);
    std::filesystem::create_directories(folder / "checkpoints");
    auto const file = folder / "checkpoints" / "curriculum-status.json";
    auto const fieldAfter = [&](char const* status) {
        if (status) WriteOrderedJson(file, nlohmann::ordered_json::parse(status));
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(studio::ProjectWindow::Section::Curriculum);
        Frame(window);
        Frame(window);
        return FirstTextField(window);
    };
    ImVec2 const before = fieldAfter(nullptr);
    Check(before.x > 0.F, "the page has a field");
    for (char const* status : {R"({"schema": "another/1", "stage": 3})",
             R"({"schema": "ppokit.curriculum-status/1", "plan": "reach-distance", "stage": "near", "active_stage": "near",
                 "index": 0, "count": 2, "completed": false, "window": {"episodes": 31, "successes": 22},
                 "updates": {"stage_start": 0, "last": 12},
                 "criterion": {"source": "episode", "threshold": 0.8, "window": 50, "updates": 0, "suite": "", "metric": "success",
                     "auto_advance": true, "max_seconds": 0.0},
                 "last_evaluation": "", "reason": ""})"})
    {
        ImVec2 const after = fieldAfter(status);
        Check(after.x == before.x && after.y == before.y,
            "the fields stay where they were: " + std::to_string(before.y) + " then " + std::to_string(after.y));
    }
}

/** @brief A curriculum that is not saved is called a curriculum: in the question asked before leaving, and by its own page alone. */
void NamesTheUnsavedCurriculum(std::filesystem::path const& folder)
{
    CopyReach(folder);
    auto project = schema::LoadProject(folder);
    project.settings = "scenario.json";
    WriteOrderedJson(folder / "scenario.json", {{"speed", 1}});
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Overview);
    Check(window.Scenario().SetExternalScalar("/stages/0/promotion/window", std::uint64_t{40}) && window.Unsaved(), "the curriculum is changed");
    std::vector<std::string> const lines = window.UnsavedQuestion().lines;
    Check(lines == std::vector<std::string>{"The curriculum has unsaved changes."},
        "the question names the curriculum: " + (lines.empty() ? std::string("nothing") : lines.front()));
    Frame(window);
    // The tooltip of the menu entry speaks of its pages one by one; it waits a little.
    ImVec2 const entry = window.NavigationEntryCenter(studio::ProjectWindow::Section::Curriculum);
    ImGui::GetIO().AddMousePosEvent(entry.x, entry.y);
    std::string menu;
    for (int frame = 0; frame < 60 && Occurrences(menu, "Unsaved changes.") == 0; ++frame) Frame(window, &menu);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Check(Occurrences(menu, "Unsaved changes.") == 1, "one page of the menu entry has unsaved changes, not two: " + menu);
}

void Checks(std::filesystem::path const& root)
{
    ExternalCurriculumEditing(root / "external_curriculum_editor");
    CommonCurriculumPage(root / "common_curriculum_page");
    CommonCurriculumEditing(root / "common_curriculum_editing");
    TrainAfterCurriculumChange(root / "train_after_curriculum_change");
    CurriculumSwitchedOffAndOn(root / "curriculum_off_and_on");
    CurriculumChosenByTheCommand(root / "curriculum_of_the_command");
    BrokenCurriculumFile(root / "broken_curriculum");
    CurriculumWrittenLater(root / "curriculum_written_later");
    BuildCurriculumInStudio(root / "build_curriculum");
    RequireAPassAgain(root / "require_a_pass");
    ParametersWrittenByHand(root / "written_by_hand");
    NoCurriculumUnderTheRunner(root / "no_curriculum");
    ControlSSavesTheCurriculum(root / "control_s");
    SwitchedFromItsPage(root / "switched_from_its_page");
    TheStateMovesNothing(root / "state_moves_nothing");
    NamesTheUnsavedCurriculum(root / "unsaved_curriculum");
#if defined(PPOKIT_FLIGHT_ENVIRONMENT)
    FlightScenarioEditing(root / "flight_editor");
#endif
#if defined(PPOKIT_BLUE_ENVIRONMENT) && defined(PPOKIT_REPOSITORY_ROOT)
    BlueScenarioEditing(root / "blue_editor");
#endif
}

} // namespace

int main()
{
    return RunChecks("curriculum", Checks);
}
