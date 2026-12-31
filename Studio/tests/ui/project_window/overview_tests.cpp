// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Overview of a project: its figures, its parts and how it learns.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

/** @brief The Overview drawn alone, as the project window hosts it; remembers a click on "Open progress". */
struct OverviewHost final
{
    studio::OverviewModel model;
    studio::OverviewState state;
    bool openRun = false;
    bool openReadme = false;
    float columnHeight = 0.F;

    void Draw()
    {
        studio::OverviewClick const click = studio::DrawOverview(model, state);
        openRun = click.run || openRun;
        openReadme = click.readme || openReadme;
        columnHeight = ImGui::GetItemRectSize().y;
    }
};

/**
 * @brief "How it learns" opens behind its link: the steps of an update with the project's numbers,
 *        the step chosen explained under them, and for a team the MAPPO diagram.
 */
void OverviewGuide(OverviewHost& host)
{
    core::PpoParameterValues values;
    values.Set(core::PpoParameter::RolloutSteps, 2048.0);
    values.Set(core::PpoParameter::Environments, 8.0);
    values.Set(core::PpoParameter::Epochs, 4.0);
    values.Set(core::PpoParameter::Minibatch, 64.0);
    host.model.trained = true;
    host.model.guide = studio::GuideOf(editor::NumbersOf(values), 0, "Numbers from training.json.");
    host.state = {};
    std::string text;
    Frame(host, &text);
    Check(text.find("How it learns") != std::string::npos && text.find("Collect experience") == std::string::npos,
        "the guide is folded under its name: " + text);
    host.state.guideShown = true;
    Frame(host, &text);
    for (char const* part : {"How it learns", "one update of PPO", "Collect experience", "2048 steps",
             "Compute advantages", "GAE", "Update the policy", "Update the critic", "Repeat",
             "Each update collects 2048 steps, then makes 4 passes over them in minibatches of 64: 128 optimizer steps.",
             "256 steps each", "Numbers from training.json."})
    {
        Check(text.find(part) != std::string::npos, std::string("How it learns shows: ") + part);
    }
    Check(text.find("MAPPO") == std::string::npos, "a single agent has no team diagram");
    host.state.step = 2;
    Frame(host, &text);
    Check(text.find("PPO clips each change") != std::string::npos, "the step chosen is explained under the boxes: " + text);

    host.model.guide = studio::GuideOf(editor::NumbersOf(values), 3, "");
    Frame(host, &text);
    for (char const* part : {"one update of MAPPO", "A team: MAPPO", "One shared policy acts for every teammate",
             "Agents 1 to 3", "Shared policy", "Team state", "Centralized critic", "At play time only the first row runs."})
    {
        Check(text.find(part) != std::string::npos, std::string("a team project shows: ") + part);
    }
    // A narrow window still holds every step, on several rows.
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const previousSize = io.DisplaySize;
    io.DisplaySize = ImVec2(480.F, 900.F);
    Frame(host, &text);
    Check(text.find("Repeat") != std::string::npos && text.find("Centralized critic") != std::string::npos,
        "a narrow window keeps every box");
    // A log contains even clipped text. Check that the column actually grows for the
    // full update sentence. AutoResizeY uses the previous frame's content height.
    host.model.trained = false;
    host.model.guide = studio::GuideOf(editor::NumbersOf(values), 0, "");
    // One more frame for each card in the column.
    for (int frame = 0; frame < 4; ++frame) Frame(host);
    float const wrappedHeight = host.columnHeight;
    host.model.guide.updateSentence = "One line.";
    for (int frame = 0; frame < 4; ++frame) Frame(host);
    Check(wrappedHeight > host.columnHeight, "a narrow Overview wraps the update sentence above the boxes");
    io.DisplaySize = previousSize;
    host.state = {};
    host.model.guide = {};
}

/** @brief The figures of the Overview say what they mean, and the block draws them. */
void OverviewFigures()
{
    using Json = nlohmann::ordered_json;
    // When: today, yesterday, then the date.
    std::time_t const now = std::time(nullptr);
    Check(studio::WhenText(now, now).find("today ") == 0, "a journal written today says so");
    Check(studio::WhenText(now - 24 * 60 * 60, now).find("yesterday ") == 0, "a journal written yesterday says so");
    std::string const older = studio::WhenText(now - 5 * 24 * 60 * 60, now);
    Check(older.size() == 16 && older[4] == '-' && older[13] == ':', "an older journal gives its date and time: " + older);

    // BEST: the metric that ranks it, else the share of terminated episodes.
    Check(studio::BestFigure(std::nullopt, "stopped.rate").value == "\xE2\x80\x94", "without BEST the figure is a dash");
    eval::BestRecord best;
    best.update = 4200;
    best.report.successRate = 0.95;
    best.report.aggregates = {{"stopped.rate", 0.875}};
    studio::OverviewFigure const ranked = studio::BestFigure(best, "stopped.rate");
    Check(ranked.value == "88 %" && ranked.note == "stopped.rate \xC2\xB7 update 4200", "the BEST shows the metric that ranks it: " + ranked.note);
    studio::OverviewFigure const builtIn = studio::BestFigure(best, "success_rate");
    Check(builtIn.value == "95 %" && builtIn.note.find("termination rate") == 0,
        "the built-in success_rate counts terminations");
    studio::OverviewFigure const unranked = studio::BestFigure(best, "");
    Check(unranked.value == "95 %" && unranked.note == "termination rate \xC2\xB7 update 4200", "without ranking the BEST shows terminations");
    best.report.aggregates = {{"distance.mean", 12.345}};
    Check(studio::BestFigure(best, "distance.mean").value == "12.3", "a metric that is not a share keeps its number");
    best.report.successRate = 1.0;
    best.report.aggregates = {{"success.rate", 0.9375}};
    auto const taskSuccess = studio::BestFigure(best, "success.rate");
    Check(taskSuccess.value == "94 %" && studio::BestFigure(best, "success_rate").value == "100 %"
            && taskSuccess.note.find("success.rate") == 0,
        "a missed ball terminates Pong without counting as a task success");

    // LATEST: the checkpoint and what Train does with it.
    editor::TrainCheckpoint checkpoint;
    checkpoint.update = 4210;
    studio::OverviewFigure const resumes = studio::LatestFigure(checkpoint, editor::TrainStart::Default);
    Check(resumes.value == "4210" && resumes.note == "Train resumes here", "LATEST says where Train resumes");
    // The project itself may ask for it: the launch settings are not named.
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Fresh).note == "Train starts from scratch.",
        "a start from scratch is said, wherever it was chosen");
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Environment).note == "The environment decides the start",
        "no resume is promised in the place of an environment that decides");
    Check(studio::LatestFigure(std::nullopt, editor::TrainStart::Default).value == "\xE2\x80\x94", "without checkpoint the figure is a dash");
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Default, true).note == "Curriculum completed"
            && studio::LatestFigure(checkpoint, editor::TrainStart::Fresh, true).note.find("from scratch") != std::string::npos,
        "a completed curriculum leaves nothing to resume: LATEST does not promise it");
    Check(studio::LatestFigure(checkpoint, editor::TrainStart::Fresh, false, true).note == "Last save of this training",
        "while it trains, LATEST says nothing about the next Train");

    // Last evaluation.
    runtime::RunLog log;
    Check(studio::EvaluationFigure(log).value == "\xE2\x80\x94", "a run without evaluation shows a dash");
    runtime::EvaluationRecord campaign;
    campaign.update = 4200;
    campaign.suite = "validation";
    campaign.passed = true;
    log.evaluations.push_back(campaign);
    campaign.update = 4300;
    campaign.passed = false;
    log.evaluations.push_back(campaign);
    studio::OverviewFigure const evaluation = studio::EvaluationFigure(log);
    Check(evaluation.value == "failed" && evaluation.note == "validation \xC2\xB7 update 4300", "the last evaluation gives its result, suite and update");

    // Curriculum line: only from a status ppokit-run published.
    Check(!studio::CurriculumLine(Json()) && !studio::CurriculumLine(Json{{"schema", "other/1"}}),
        "without a published status there is no curriculum line");
    Json status = {{"schema", "ppokit.curriculum-status/1"}, {"stage", "downwind"}, {"index", 2U}, {"count", 6U},
        {"window", {{"episodes", 50U}, {"successes", 39U}}}, {"criterion", {{"threshold", 0.92}}}};
    std::optional<studio::OverviewCurriculum> const line = studio::CurriculumLine(status);
    Check(line && line->stage == "Stage 3 of 6: downwind" && line->progress && std::fabs(*line->progress - 0.78F) < 1e-4F
            && line->figures == "78 % / 92 %",
        "the curriculum line gives the stage, the progress and the threshold");
    // The end of the line in a narrow column (the viewer docked beside): the figures are never cut.
    {
        float const font = 16.F;
        studio::CurriculumRow const wide = studio::LayOutCurriculumRow(600.F, 90.F, 8.F, font);
        Check(wide.bar > 0.F && wide.bar <= 600.F - 90.F - 8.F && !wide.figuresBelow, "a wide column has a bar, then the figures");
        studio::CurriculumRow const tight = studio::LayOutCurriculumRow(140.F, 90.F, 8.F, font);
        Check(tight.bar > 0.F && tight.bar + 8.F + 90.F <= 140.F && !tight.figuresBelow,
            "a tight column shortens the bar by the whole width of the figures: " + std::to_string(tight.bar));
        studio::CurriculumRow const narrow = studio::LayOutCurriculumRow(100.F, 90.F, 8.F, font);
        Check(narrow.bar == 0.F && !narrow.figuresBelow, "without room for a bar the figures follow the stage");
        studio::CurriculumRow const none = studio::LayOutCurriculumRow(60.F, 90.F, 8.F, font);
        Check(none.bar == 0.F && none.figuresBelow, "without room for the figures they go on a line of their own, whole");
    }
    status["criterion"]["auto_advance"] = false;
    std::optional<studio::OverviewCurriculum> const held = studio::CurriculumLine(status);
    Check(held && held->stage == "Stage 3 of 6: downwind" && !held->progress && held->figures.empty(),
        "a stage that never passes by itself has no share to reach");
    status["criterion"].erase("auto_advance");
    status["window"]["episodes"] = 0U;
    std::optional<studio::OverviewCurriculum> const empty = studio::CurriculumLine(status);
    Check(empty && !empty->progress && empty->figures.empty(), "before any counted episode the line only names the stage");
    status["completed"] = true;
    std::optional<studio::OverviewCurriculum> const completed = studio::CurriculumLine(status);
    Check(completed && completed->stage == "Completed: all 6 stages passed" && !completed->progress && completed->figures.empty(),
        "a curriculum that passed its last stage says it is completed, and no longer names a stage to pass");

    // The block: everything with a curriculum, no curriculum line without one, nothing when never trained.
    OverviewHost host;
    host.model.trained = true;
    host.model.journal = true;
    host.model.when = "today 06:10";
    host.model.duration = "2 h 04 min";
    host.model.meanReturn.updates = {1., 2., 3.};
    host.model.meanReturn.values = {0.1, 0.4, 0.6};
    host.model.best = ranked;
    host.model.latest = resumes;
    host.model.evaluation = evaluation;
    host.model.curriculum = line;
    std::string text;
    Frame(host, &text);
    for (char const* part : {"Last training", "today 06:10", "2 h 04 min", "Open progress", "Return per episode", "BEST", "88 %",
             "LATEST", "4210", "Train resumes here", "Last evaluation", "failed", "Curriculum", "Stage 3 of 6: downwind", "78 % / 92 %"})
    {
        Check(text.find(part) != std::string::npos, std::string("the Overview shows: ") + part);
    }
    Check(text.find("gamma") == std::string::npos && text.find("Actor") == std::string::npos,
        "the Overview shows neither PPO parameters nor the former diagram");
    ImVec2 const progress = FindItem(host, "Open progress");
    // The curve is under this link: like any other, it gives its numbers under the pointer.
    ImGui::GetIO().AddMousePosEvent(progress.x, progress.y + 5.F * ImGui::GetFontSize());
    Frame(host);
    Frame(host, &text);
    Check(InOrder(text, {"Update 3", "0.6"}), "the pointer reads the curve: [" + text + "]");
    Check(progress.x > 0.F && !host.openRun, "the link to the curves is there");
    Click(host, progress);
    Check(host.openRun, "a click on Open progress is reported");
    host.model.curriculum.reset();
    Frame(host, &text);
    Check(text.find("Curriculum") == std::string::npos && text.find("Stage ") == std::string::npos && text.find("BEST") != std::string::npos,
        "a project without curriculum has no curriculum line");
    host.model.journal = false;
    Frame(host, &text);
    Check(text.find("Trained") != std::string::npos && text.find("curves not on this computer") != std::string::npos
            && text.find("BEST") != std::string::npos && text.find("4210") != std::string::npos
            && text.find("Open progress") == std::string::npos && text.find("Return per episode") == std::string::npos
            && text.find("Last evaluation") == std::string::npos,
        "trained elsewhere: its models, neither curve nor evaluation of a journal that is not here: [" + text + "]");
    host.model.trained = false;
    Frame(host, &text);
    Check(text.find("Not trained yet") != std::string::npos && text.find("Press Train to start.") != std::string::npos
            && text.find("BEST") == std::string::npos && text.find("Open progress") == std::string::npos,
        "never trained: the next step, and no figure: [" + text + "]");
    // Not built: said before anything about training, with one link to the README.md and no command.
    host.model.notBuilt = true;
    host.model.readme = true;
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "How to build it"}) && text.find("Not trained yet") == std::string::npos
            && text.find("Press Train to start.") == std::string::npos && text.find("cmake") == std::string::npos,
        "never trained and not built: Not built yet and where to read how: [" + text + "]");
    ImVec2 const link = FindItem(host, "How to build it");
    Check(link.x >= 0.F && !host.openReadme, "the link is there");
    Click(host, link);
    Check(host.openReadme, "a click on How to build it is reported");
    // Trained elsewhere and not built here: its figures stay, and Not built yet with the same link.
    host.model.trained = true;
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "How to build it", "Trained", "BEST"}),
        "a trained project that is not built says so before its figures: [" + text + "]");
    host.model.trained = false;
    host.model.readme = false;
    Frame(host, &text);
    Check(InOrder(text, {"Not built yet", "Put its libraries beside project.json."}) && FindItem(host, "How to build it").x < 0.F,
        "without a README.md there is no link to it: [" + text + "]");
    host.model.notBuilt = false;

    // No BEST: the figure says how one comes, and why a passing evaluation did not promote one.
    runtime::EvaluationRecord passed;
    passed.suite = "team_validation";
    passed.passed = true;
    Check(studio::NoBestFigure({}, passed).note.find("No suite keeps one. See Evaluation > Suite settings.") != std::string::npos,
        "a project whose suites keep no BEST says so, even after a pass");
    Check(studio::NoBestFigure({"team_confirmation"}, passed).note
            == "No BEST yet: 'team_validation' passed but keeps no BEST; a pass of 'team_confirmation' promotes one.",
        "a pass of a suite that keeps no BEST is not a contradiction: " + studio::NoBestFigure({"team_confirmation"}, passed).note);
    Check(studio::NoBestFigure({"team_validation"}, std::nullopt).note
            == "No BEST yet: a passing evaluation of 'team_validation' promotes one.",
        "before any evaluation, the suite that promotes is named");

    OverviewGuide(host);
}

/**
 * @brief After a training the Overview says where the project stands, and the curriculum
 *        line is there only while the project has a curriculum switched on.
 */
void OverviewAfterTraining(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    {
        schema::Project project = schema::LoadProject(folder);
        project.externalCurriculumProgress = "checkpoints/curriculum-status.json";
        schema::SaveProject(project);
    }
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        Check(window.Launch(schema::ProjectCommand::Train), "Train starts the program: " + window.Status());
        WaitForProgram(window);
        window.Show(Section::Overview);
        Frame(window);
        std::string text;
        Frame(window, &text);
        studio::OverviewModel const model = window.Overview();
        Check(model.trained && model.meanReturn.values.size() == 3 && model.when.find("today ") == 0,
            "after three updates the Overview has the curve of the training: " + model.when);
        Check(model.latest.value == "3" && model.latest.note == "Train resumes here", "LATEST is the checkpoint of update 3");
        Check(model.guide.pipeline.size() == 5 && model.guide.teamAgents == 0 && !model.guide.source.empty(),
            "How it learns is ready, for a single agent, with the source of its numbers: " + model.guide.source);
        Check(model.curriculum && model.curriculum->stage == "Stage 1 of 2: near",
            "the project's curriculum gives its stage: " + (model.curriculum ? model.curriculum->stage : std::string("none")));
        std::string const view = ViewText(text);
        Check(view.find("Last training") != std::string::npos && view.find("LATEST") != std::string::npos
                && view.find("Curriculum") != std::string::npos,
            "the Overview draws the last training and the curriculum line: " + view);

        // Run: the verdict, the run in figures, the views, the last console line.
        window.Show(Section::Run);
        Frame(window);
        Frame(window, &text);
        std::string const run = ViewText(text);
        Check(run.find("\n    Update\n    3\n") != std::string::npos && run.find("\n    Trained\n") != std::string::npos
                && run.find("Open viewer") == std::string::npos,
            "the first card of Run sums the run up; without a visualiser no viewer is offered: " + run);
        Check(run.find("\nStage 1 of 2: near \xC2\xB7 ") != std::string::npos && run.find(", moves on at 80 %\n") != std::string::npos
                && run.find("curriculum stage") == std::string::npos,
            "the stage of the curriculum has a line of its own under the run, which no width cuts: " + run);
        Check(run.find("Rewards") != std::string::npos && run.find("Learning") != std::string::npos
                && run.find("Probes") != std::string::npos && run.find("Settings") != std::string::npos
                && run.find("Reward weights") == std::string::npos && run.find("PPO \\") == std::string::npos,
            "Run has four tabs: Rewards, Learning, Probes, Settings: " + run);
        Check(run.find("Return per episode") != std::string::npos && run.find("Where the return comes from") != std::string::npos,
            "Rewards opens on the return and where it comes from");
        std::vector<std::string> const written = window.ConsoleLines();
        Check(written.size() > 1 && written.back() == "< exit code 0" && run.find("< exit code") == std::string::npos
                && run.find(written[written.size() - 2].substr(0, 12)) != std::string::npos && run.find("Open console") != std::string::npos,
            "the last line the program wrote closes the page, with the link that opens it: " + run);
        window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Learning);
        Frame(window);
        Frame(window, &text);
        Check(ViewText(text).find("Is the policy changing at a safe pace?") != std::string::npos,
            "Learning asks its questions on the journal of the project: " + ViewText(text));
        window.Dashboard().SelectTab(studio::TrainingDashboardView::Tab::Rewards);
        window.OpenTrainingSetting("critic_learning_rate");
        Check(window.Shown() == Section::Training && window.Training() != nullptr && window.Training()->AdvancedShown()
                && window.Training()->Focused() == std::optional<core::PpoParameter>(core::PpoParameter::CriticLearningRate),
            "a verdict link opens Training on its setting, advanced settings open");
        Frame(window);
        window.Training()->SetAdvancedShown(false);

        // Console: every line, those about evaluations, the warnings; a search; Clear.
        using Filter = studio::ProjectWindow::ConsoleFilter;
        Check(window.Launch(schema::ProjectCommand::Evaluate), "Evaluate starts the program: " + window.Status());
        WaitForProgram(window);
        std::vector<std::string> const lines = window.ConsoleLines();
        std::vector<std::size_t> const evaluations = window.ConsoleShown(Filter::Evaluations, "");
        Check(window.ConsoleShown(Filter::All, "").size() == lines.size() && !evaluations.empty()
                && evaluations.size() < lines.size(),
            "the console has the lines of the training and of the evaluation; some are about evaluations");
        bool about = true;
        for (std::size_t const line : evaluations)
        {
            about = about && (lines[line].find("evaluation") != std::string::npos || lines[line].find("BEST") != std::string::npos);
        }
        Check(about, "the Evaluations tab keeps the lines about campaigns and the BEST");
        std::vector<std::size_t> const exits = window.ConsoleShown(Filter::All, "EXIT CODE");
        Check(exits.size() == 2 && lines[exits.front()].find("< exit code") == 0,
            "the search keeps the lines that hold the text, whatever the case");
        window.Show(Section::Console);
        Frame(window);
        Frame(window, &text);
        std::string const console = ViewText(text);
        Check(console.find("Console") != std::string::npos && console.find("[ Copy ]") != std::string::npos && console.find("[ Clear ]") != std::string::npos
                && console.find("[x] Follow the end") != std::string::npos
                && console.find("All \xC2\xB7 " + std::to_string(lines.size())) != std::string::npos
                && console.find("Evaluations \xC2\xB7 " + std::to_string(evaluations.size())) != std::string::npos
                && console.find("Warnings \xC2\xB7 " + std::to_string(window.ConsoleShown(Filter::Warnings, "").size()))
                    != std::string::npos,
            "the Console page has its actions and its three tabs with their counts: " + console);
        Check(console.find(lines[evaluations.front()]) != std::string::npos && console.find(lines.front()) != std::string::npos,
            "All lists every line");
        window.FilterConsole(Filter::Evaluations, "");
        Frame(window, &text);
        Check(ViewText(text).find(lines[evaluations.front()]) != std::string::npos
                && ViewText(text).find(lines.front()) == std::string::npos,
            "Evaluations leaves the other lines out: " + ViewText(text));
        window.FilterConsole(Filter::All, "no such text anywhere");
        Frame(window, &text);
        Check(ViewText(text).find("No line matches this filter and this search.") != std::string::npos,
            "a search without match says so");
        window.FilterConsole(Filter::All, "");
        Frame(window);
        Click(window, studio::ViewActionCenter(1));
        Frame(window, &text);
        Check(window.ConsoleLines().empty() && ViewText(text).find("Nothing yet") != std::string::npos,
            "Clear empties the console");
    }
    {
        schema::Project project = schema::LoadProject(folder);
        schema::SetCurriculumEnabled(project, false);
    }
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    std::string text;
    Frame(window, &text);
    Check(window.Overview().trained && !window.Overview().curriculum && ViewText(text).find("Curriculum") == std::string::npos,
        "with its curriculum switched off the Overview has no curriculum line");
}

/** @brief A new project whose network has blocks of its own: they are not built yet, and nothing else is wrong with the network. */
void OverviewOfANewProject(std::filesystem::path const& into)
{
    for (char const* const example : {"team", "memory"})
    {
        std::string const name = std::string("new_") + example;
        tools::WriteNewProject(name, into, false, example);
        studio::ProjectWindow window(into / name, {RunnerProgram()});
        std::string text;
        for (int frame = 0; frame < 3; ++frame) Frame(window, &text);
        Check(InOrder(text, {"Not built yet", name + "_environment, not built yet", "Network", "not built yet"}) && text.find("cannot train") == std::string::npos,
            std::string(example) + ": the Overview says what is to build, not that the network is wrong: [" + text + "]");
    }
}

void Checks(std::filesystem::path const& root)
{
    OverviewFigures();
    OverviewAfterTraining(root / "overview");
    OverviewOfANewProject(root / "new");
}

} // namespace

int main()
{
    return RunChecks("overview", Checks);
}
