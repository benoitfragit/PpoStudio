// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief One project open in the studio: a top bar (the project, what runs, Train, Evaluate
 *        and Play, or Pause and Stop while a program runs), a menu in three groups (Set up,
 *        Train, Follow) and the view of the section chosen. Follow holds Run, the Time machine
 *        (the snapshots of the training replayed, time_machine_view.hpp) and the Console.
 * @details Everything is read from and written to the project folder (schema/project.hpp).
 * A section whose configuration has a problem carries an amber dot in the menu: hovering it
 * shows the message, and the same message is the first line of its view.
 * Train, Evaluate and Play start the project's program in the background
 * (editor/process.hpp): its console shows live in Console, its curves in Run. Unsaved
 * network or training changes are saved before a launch, so that the program sees them.
 * Stop asks the supervised process to finish using UDP; training saves at an update boundary.
 * Kill ends it at once. Needs current ImGui, imnodes and ImPlot contexts.
 */
#pragma once

#include "evaluation_view.hpp"
#include "computers_panel.hpp"
#include "console_view.hpp"
#include "export_panel.hpp"
#include "graph_editor_view.hpp"
#include "overview_view.hpp"
#include "reward_view.hpp"
#include "scenario_view.hpp"
#include "side_menu.hpp"
#include "launch_settings.hpp"
#include "studio_icons.hpp"
#include "task_dialog.hpp"
#include "task_view.hpp"
#include "time_machine_view.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"

#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/environment_check.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/loaded_model.hpp"
#include "ppokit/editor/console_lines.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/editor/reward_estimate.hpp"
#include "ppokit/editor/task_actions.hpp"
#include "ppokit/editor/train_start.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/ipc/control.hpp"
#include "ppokit/schema/project.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

class ProjectWindow final
{
public:
    enum class Section
    {
        Overview,
        Network,
        Training,
        Evaluation,
        /** @brief What the agent sees: the first page of the environment, which every project has. */
        Task,
        Environment,
        Curriculum,
        Run,
        Console,
        /** @brief The snapshots of the training replayed on the same episodes; in the menu after Run. */
        TimeMachine,
        /** @brief The other parts of task.json, beside its observations (Task). */
        Actions,
        Rewards,
    };
    /** @brief Number of sections. */
    static constexpr std::size_t SectionCount = 12;

    /** @brief A problem in the configuration of a section: what is wrong, and why or what to do. */
    struct SectionIssue final
    {
        Section section;
        ViewProblem problem;
        /** @brief True when the view of the section says the problem itself: the frame does not repeat it there. */
        bool shownByView = false;
        /** @brief What the "Fix" button beside it does; None for a problem without one. */
        editor::ReadinessFix fix = editor::ReadinessFix::None;
        /** @brief True for a problem of the algorithm: one line, the detail behind "?". */
        bool readiness = false;
        /** @brief The command that solves it in a terminal, offered to copy; empty without one. */
        std::string command{};
    };

    /** @brief What is asked before leaving a project with unsaved changes. */
    struct LeaveQuestion final
    {
        /** @brief "Save the network before leaving?" when only the network changed, else about the project. */
        std::string title;
        /** @brief One line per file with unsaved changes; the network lists its changes in plain words. */
        std::vector<std::string> lines;
    };

    /**
     * @param folder The project folder.
     * @param programs Programs the build registered (schema::ReadProgramRegistry).
     * @throws std::runtime_error when the folder holds no valid project.json.
     */
    ProjectWindow(std::filesystem::path const& folder, std::vector<std::filesystem::path> programs);
    ~ProjectWindow();
    ProjectWindow(ProjectWindow const&) = delete;
    ProjectWindow& operator=(ProjectWindow const&) = delete;

    void Draw();
    /** @brief In place of Draw while the window is minimised: the output and the end of the run, its stop time-out, its journal. */
    void Follow();

    /** @brief Where the window of the studio is on the desktop, for the player to open over a part of it. */
    void SetDesktopPosition(ImVec2 position) noexcept { desktopPosition_ = position; }

    schema::Project const& Project() const noexcept { return project_; }
    Section Shown() const noexcept { return section_; }
    void Show(Section section) noexcept { section_ = section; }
    /** @brief Shows or hides the details of the Observations page, as a click on "Details" does. */
    void ShowTaskDetails(bool shown) noexcept { taskView_.detailsShown = shown; }

    /** @brief Unsaved network, training, scenario or evaluation settings. */
    bool Unsaved() const noexcept;
    /** @brief The question to ask before leaving while Unsaved(): its title and what is not saved. */
    LeaveQuestion UnsavedQuestion() const;
    /**
     * @brief Saves changed project files, as the user asked; false with a status on failure.
     * @details A network that does not validate is saved as a draft. What saves on its own before
     *          running a program refuses such a network first and writes nothing.
     */
    bool SaveAll();

    /** @brief Whether the user asked to go back to the start screen. */
    bool CloseRequested() const noexcept { return closeRequested_; }
    /** @brief Forgets the request to go back (it was handled, or cancelled). */
    void ClearCloseRequest() noexcept { closeRequested_ = false; }

    /**
     * @brief Starts the project's program for `command` (saving first).
     * @param suite Evaluate only: the suite to play, by its name; empty for what the project command says
     *        (every suite of eval/ unless it names one).
     * @return False, with the reason in Status(), when it cannot start.
     */
    bool Launch(schema::ProjectCommand command, std::string const& suite = {});
    /**
     * @brief The demo of the start screen: trains from zero (a former run is archived), with the
     *        player beside the curves, then plays the BEST in the same player.
     * @param busy Another program trains this project already: nothing starts, and Status() says so.
     * @param where A sentence on where the demo is, said with the start and again when its
     *        best agent plays; empty for nothing.
     * @return False, with the reason in Status(), when it cannot start.
     */
    bool TrainThenPlay(bool busy, std::string const& where = {});
    /** @brief Whether a command of the project may start now: it exists, nothing runs, no viewer is closing. */
    bool CanLaunch(schema::ProjectCommand command) const;
    /**
     * @brief Why Evaluate or Play has nothing to run yet: "Train first." for a project never trained,
     *        or why there is no BEST when BEST is asked (editor/trained_agents.hpp). The button is then
     *        dimmed with this as its tooltip, and Launch refuses with it.
     * @param suite Evaluate only: the suite "Evaluate now" plays; empty for the command of the top bar.
     * @return Empty when the agent is there, for Train, and when the studio cannot know (a program
     *         of its own, a role of models.json, a custom file).
     */
    std::string NothingToRun(schema::ProjectCommand command, std::string const& suite = {}) const;
    /**
     * @brief Starts `ppokit-run timeline` on the project (saving first): each snapshot of the
     *        learning history plays the suite, for the Time machine. Its console shows in
     *        Console, its progress on the Time machine page; Stop ends it.
     * @param suite Suite to play; empty for every suite of the project.
     * @return False, with the reason in Status(), when it cannot start.
     */
    bool LaunchTimeline(std::string const& suite);
    /** @brief Whether a timeline is being built. */
    bool BuildingTimeline() const noexcept { return timelineRunning_; }
    /**
     * @brief Starts `ppokit-run tune` on the project (saving first): "Find good settings" of
     *        the Training page. Its console shows in Console, its progress and its leaderboard
     *        on the Training page; Stop ends it. training.json is not changed.
     * @param budgetUpdates Updates the finalists train for (the button uses the default).
     * @return False, with the reason in Status(), when it cannot start.
     */
    bool LaunchTune(std::uint64_t budgetUpdates = editor::DefaultTuneBudgetUpdates);
    /** @brief Whether a search of settings is running. */
    bool SearchingSettings() const noexcept { return tuneRunning_ && !trialRunning_; }
    /**
     * @brief Starts `ppokit-run sweep` on one change (saving first): "Try one change on several
     *        seeds" of the Training page. Its files go to checkpoints/seed-trials; training.json
     *        is not changed; Stop ends it.
     * @return False, with the reason in Status(), when it cannot start.
     */
    bool LaunchTrial(editor::SeedTrial const& trial);
    /** @brief Whether such a trial is running. */
    bool TryingChange() const noexcept { return trialRunning_; }
    /**
     * @brief Writes the winner of the last search into training.json (editor::ApplyTuneWinner,
     *        as `ppokit-run tune --apply` does) and shows the new values on the Training page.
     * @return False, with the reason in Status(), when nothing was applied.
     */
    bool ApplyTune();
    /**
     * @brief Opens ppokit-viewer on replays (the snapshots of a timeline), in place of a
     *        viewer already open.
     * @details A viewer already open is ended first; the new one starts at a later poll,
     *          once the old process has exited (ReplayViewerPending() until then). A second
     *          request while one waits replaces it.
     * @param request The replays, with their labels, and the one shown first.
     * @return False, with the reason in Status(), when the viewer cannot open them.
     */
    bool OpenReplayViewer(ReplayRequest const& request);
    /** @brief Whether a replay viewer waits for the previous viewer to exit before it starts. */
    bool ReplayViewerPending() const noexcept { return pendingReplay_.has_value(); }
    /**
     * @brief Whether one of the libraries `command` needs is not built yet: none, for a program of its own. Until it is, Train,
     *        Evaluate, Play, Build timeline and the search of settings start nothing and say
     *        NotBuiltStatus in Status(); the Overview links to the README.md that says how.
     */
    bool NotBuilt(schema::ProjectCommand command = schema::ProjectCommand::Train) const { return !MissingLibraries(command).empty(); }
    /** @brief What Status() says when a launch is refused because the project is not built yet. */
    static constexpr char NotBuiltStatus[] = "Not built yet: see the Overview.";
    /** @brief The tooltip of Train, Evaluate and Play while the project is not built yet. */
    static constexpr char NotBuiltTooltip[] = "Not built yet.";
    /** @brief What the Training page says while EnvironmentOutdated(). */
    static constexpr char OutdatedSummary[] = "The environment must be built again.";
    /** @brief Whether ppokit-viewer runs (a run's viewer or a replay viewer). */
    bool ViewerRunning() noexcept { return viewer_.Running(); }
    /** @brief Asks the program to save and stop after its current update. */
    void RequestStop();
    /** @brief Starts graceful training shutdown. False while a checkpoint is still pending. */
    bool ReadyToClose();
    /** @brief Ends the program at once. */
    void Kill();
    bool Running() noexcept;
    /**
     * @brief Changes the kind of an action of task.json (continuous, on/off, choice) and
     *        reloads the project.
     * @details Refused while a program runs or while other changes are unsaved (reloading would
     *          lose them). The saved models and the environment library no longer fit the task
     *          afterwards (ppokit/editor/task_actions.hpp): the status says what to do next.
     * @return False, with the reason in Status(), when task.json was not changed.
     */
    bool ChangeActionKind(std::string const& group, editor::ActionKind const& kind);
    /**
     * @brief Changes the weight of a reward in task.json; the next Train takes it, resumed or not
     *        (ppokit/editor/task_rewards.hpp).
     * @return False, with the reason in Status(), when task.json was not changed.
     */
    bool ChangeRewardWeight(std::string const& channel, double weight);
    /**
     * @brief Changes the "map" of continuous actions in task.json (atomically); the pages keep their unsaved
     *        changes. UndoActionMap puts the file back.
     * @return False, with the reason in Status(), when task.json was not changed.
     */
    bool ChangeActionMap(std::vector<std::string> const& groups, std::string const& map);
    /** @brief Whether the last change of an action map can be undone: task.json still holds what it wrote. */
    bool CanUndoActionMap() const;
    /**
     * @brief Whether the compiled environment still has the actions task.json had before a change made here.
     * @details Until its library is built again, or the change is undone: a training would refuse to start.
     */
    bool EnvironmentOutdated() const;
    bool UndoActionMap();
    /**
     * @brief What the "Fix" button of a problem does. A change of the network stays unsaved on the Network page,
     *        where Ctrl+Z undoes it; the actions of task.json are changed only after a confirmation.
     */
    void Repair(editor::ReadinessFix fix);

    /**
     * @brief Chooses the environment the viewer watches, for a training that steps several
     *        together (the selector next to the viewer button does the same).
     * @details The training is asked at the next poll and shows the environment from its next
     * step. Ignored without such a training, or for an environment it does not have.
     */
    void WatchEnvironment(std::uint32_t environment) noexcept;
    /** @brief Environment chosen for the viewer (0 until another is chosen). */
    std::uint32_t WatchedEnvironment() const noexcept { return watchedEnvironment_; }

    std::string const& Status() const noexcept { return status_; }
    /** @brief Whether Status() is shown as a problem (a failure), not as information. */
    bool StatusIsError() const noexcept { return statusIsError_; }
    /**
     * @brief Where the next Train starts from ("Latest checkpoint: update 870. Train continues
     *        from it by default."), as the tooltip of Train says it; empty when it does not apply.
     */
    std::string const& TrainStart() const noexcept { return trainStart_; }
    std::vector<std::string> const& ConsoleLines() const noexcept { return console_.Lines(); }
    /** @brief What the Console page lists. */
    using ConsoleFilter = editor::ConsoleFilter;
    /**
     * @brief The lines the Console page shows for a filter and a search.
     * @param filter The tab chosen.
     * @param search Text of the search field; empty for none. The case is ignored.
     * @return Positions in ConsoleLines(), in order.
     */
    std::vector<std::size_t> const& ConsoleShown(ConsoleFilter filter, std::string const& search) const
    {
        return console_.Shown(filter, search);
    }
    /** @brief Chooses the tab of the Console page and fills its search field, as the user would. */
    void FilterConsole(ConsoleFilter filter, std::string const& search);
    /** @brief Model the last evaluation or inference reported loading, if it did. */
    std::optional<editor::LoadedModel> const& LoadedModel() const noexcept { return loadedModel_.Model(); }
    /**
     * @brief The configuration problems of the project, section by section: those found
     *        while opening it, then those its views report now (a network that no longer
     *        validates, a scenario that does not read). Empty when everything is fine.
     */
    std::vector<SectionIssue> Issues() const;
    /** @brief The problems of Issues() about `section`, one per line; empty when it has none. */
    std::string IssueText(Section section) const;
    /** @brief Middle of the menu entry of `section` in the last Draw, for headless input tests. */
    ImVec2 NavigationEntryCenter(Section section) const noexcept;
    /** @brief What the Overview shows now, read from the journal and the checkpoints of the project. */
    OverviewModel Overview() const;
    /** @brief Location of the visible stop button for headless input tests. */
    ImVec2 StopButtonCenter() const noexcept { return stopButtonCenter_; }
    GraphEditorView* Network() noexcept { return network_.get(); }
    /** @brief The view of the scenario and of the curriculum the project declares. */
    ScenarioView& Scenario() noexcept { return scenario_; }
    TrainSettingsView* Training() noexcept { return training_.get(); }
    /** @brief The dashboard of the Run page: its tabs, its journal. */
    TrainingDashboardView& Dashboard() noexcept { return *dashboard_; }
    /**
     * @brief Opens Training on a setting a verdict of Run says to change: the page is shown,
     *        the setting is brought into view and its row marked.
     * @param setting Name of a PPO parameter ("actor_learning_rate"); another name only opens the page.
     */
    void OpenTrainingSetting(std::string const& setting);
    EvaluationView* Evaluation() noexcept { return evaluation_.get(); }
    /** @brief The Time machine page. */
    TimeMachineView& TimeMachine() noexcept { return timeMachine_; }
    /** @brief The choices of the next launches ("Keep learning history", the training start...). */
    LaunchSettings& Launching() noexcept { return launchSettings_; }
    /** @brief "Computers" of the launch settings. */
    ComputersPanel& Computers() noexcept { return computers_; }

private:
    /** @brief Reads the files of the project and builds the views that are not built yet; the problems go to openIssues_. */
    void Open();
    /**
     * @brief Records a file of `section` that does not open: the view says so in plain words
     *        with the reason, and the Console keeps the error as the reader gave it.
     * @param file Name of the file, as the user knows it ("training.json").
     * @param error What the reader of the file reported.
     */
    void ReportUnreadable(Section section, std::string const& file, std::string const& error);
    /** @brief Reads the project's files again and rebuilds its views, after a file every view depends on changed. */
    void Reload();
    /**
     * @brief Reads again the files that did not read, or were missing: the page of a file repaired
     *        since is back, and its problem gone. The views already there keep their unsaved changes.
     */
    void ReadAgain();
    /**
     * @brief Forgets the pages of the files another program changed, so that ReadAgain builds
     *        them from what the files hold now; a page with unsaved changes is kept as it is.
     * @return Whether a page was forgotten.
     */
    bool DropPagesOfChangedFiles();
    /**
     * @brief Takes the project.json another program changed: every page is forgotten, for ReadAgain
     *        to build. With unsaved changes the project stays as it is.
     * @return Whether the file changed: it is then taken, or its error kept in projectError_.
     */
    bool ReadChangedProject();
    /** @brief True when task.json changed only in the weights of its rewards, which are then taken. */
    bool SameTaskOnDisk();
    /** @brief Forgets the task and every page built for it. */
    void ForgetPages();
    /** @brief Why the algorithm chosen cannot train the project; empty for a project ready for it. */
    std::vector<editor::ReadinessProblem> ProblemsOfAlgorithm() const;
    /** @brief What the project has to copy, read again when its files change; null unless its algorithm copies a teacher. */
    editor::DemonstrationSummary const* DemonstrationsNow() const;
    /** @brief Runs `ppokit-run demonstrate`: the teacher of the environment plays and is recorded. */
    void RecordTeacher(std::size_t episodes);
    /** @brief Runs `ppokit-run improve`: the next training goes on from the copy. */
    void ImproveCopy();
    /** @brief Adds `--reward-weights` with those of task.json, which the next new training is given too; false, and said, when it cannot. */
    bool AddTaskWeights(std::vector<std::string>& arguments);
    /** @brief Whether the last run of the project trained a copy. */
    bool HasCopy() const;
    /** @brief The text of task.json as last read. */
    std::string const& TaskText() const;
    /** @brief Parse the very same bytes used to detect conflicting edits. */
    void ReadTaskSnapshot();
    void CheckTaskWrite() const;
    /** @brief Takes task.json as the studio just wrote it, without forgetting any page. */
    void TakeTask();
    /** @brief task.json changed outside while other changes wait to be saved: takes it when the network still fits it. */
    bool TakeTaskChangedOutside();
    /** @brief The algorithm of the training checkpoint; empty: none, or not known. */
    std::string AlgorithmToContinue();
    /** @brief The compiled library of the environment; empty for a Python file or before the first build. */
    std::filesystem::path CompiledEnvironment() const;
    /** @brief Remembers the contract the environment was compiled with, before task.json changes. */
    void NoteCompiledContract();
    /** @brief The command that builds the environment again, with the folder it was built in when it is known. */
    std::string RebuildCommand() const;
    /** @brief Asks before changing the "map" of actions: the saved models no longer load. */
    void AskActionMap(std::vector<std::string> groups, std::string map);
    void DrawActionMapConfirmation();
    /** @brief The link that puts task.json back after a change of an action map. */
    void DrawActionMapUndo();
    /** @brief Refuses Train for an algorithm the project is not ready for, on the Training page. */
    bool RefuseUnreadyAlgorithm();
    /** @brief The project, the last message, what runs and the run actions (top_bar.hpp). */
    void DrawTopBar();
    /** @brief "Idle", "Training · 1 h 12 min", "Paused · 3 min"...: what runs, in two or three words. */
    std::string RunStateText() const;
    /** @brief What keeps the algorithm from training, one line per problem; empty when nothing does. */
    std::string UnreadyText() const;
    /** @brief A button of the top bar, its tooltip and what it does. */
    struct TopButton final
    {
        ViewAction action;
        std::string help;
        std::function<void()> press;
    };
    /** @brief Pause or Resume of a run the studio controls: only while Pausable(). */
    TopButton PauseButton();
    /** @brief Train, Evaluate or Play; dimmed, with the reason, when it cannot start. */
    TopButton LaunchButton(schema::ProjectCommand command);
    /** @brief What the top bar offers while nothing runs here: Train, Evaluate and Play. */
    std::vector<TopButton> LaunchButtons();
    /** @brief What it offers while a program runs: Pause or Resume, then Stop. */
    std::vector<TopButton> RunningButtons();
    /** @brief The line "Computers" of the launch settings, and what it asks. */
    void DrawComputers();
    /** @brief Whether the algorithm of the project shares its trainings: PPO and MAPPO. */
    bool AlgorithmShares() const;
    /**
     * @brief Adds `--computers` to a command of ppokit-run that the other computers enabled can share.
     * @return What to add to the status: a training that cannot be shared yet runs here. Empty otherwise.
     */
    std::string ShareWithComputers(std::vector<std::string>& arguments);
    /** @brief Whether there is a run to pause now. */
    bool Pausable() const noexcept;
    /** @brief Whether the program that runs is held by Pause. */
    bool Paused() const noexcept;
    /** @brief Under the top bar: what went wrong between the studio and the run. */
    void DrawRunProblems();
    /** @brief "Stop" until a stop was asked, then "Kill". */
    char const* StopLabel() const noexcept;
    /**
     * @brief Says how the program ended: finished (a training with how far its goal is when it
     *        missed it), stopped by the user (not an error, whatever its exit code), or failed
     *        with the cause in plain words (Failure).
     */
    void ReportEnd(std::string const& what, int code);
    /** @brief ": return per episode 3.2 over 5 episodes" after a Play that opened no player: there was nothing else to see. */
    std::string ScoreOfPlay() const;
    /**
     * @brief Why the program that just ended failed: what ppokit-run wrote last, said for a
     *        beginner with what to do (editor/program_failure.hpp), else its exit code.
     */
    editor::ProgramFailure Failure(std::string const& what, int code) const;
    /**
     * @brief The end of a training that ran to its end: "Goal reached at update N...", or
     *        "Goal not reached: 'suite' at 40 % of 95 %. Press Train to continue." when its last test
     *        did not pass (editor::GoalNotReachedText), or "Nothing was trained: ..." when its length
     *        was already reached, or "Train finished.".
     * @param goalMissed ppokit-run said itself that the suite to pass did not (exit code 3).
     */
    std::string TrainingEndText(std::string const& what, bool goalMissed);
    /** @brief What the training on the page is for: the goal of the last Train, before one that of the project. */
    editor::RunGoal GoalOfRun() const;
    /** @brief The arguments the next launch of `command` gives, with the choices of the launch settings; empty without such a command. */
    std::vector<std::string> NextArguments(schema::ProjectCommand command) const;
    /** @brief "BEST (update 150)" when Play, as the launch settings are, shows a BEST agent; empty otherwise. */
    std::string BestPlayWouldShow() const;
    /** @brief The agents the project has on disk now (editor::ReadTrainedAgents). */
    editor::TrainedAgents ReadAgents() const;
    /** @brief Why no BEST can be loaded and what to do (editor::NoBestText), for `suite` or for any suite when empty. */
    std::string NoBestHelp(std::string const& suite) const;
    /**
     * @brief Ends a Play whose game window was closed (Esc, its close button): nothing is left
     *        to watch. A training goes on without its viewer.
     */
    void StopUnwatchedPlay();
    void StopOrKill();
    /** @brief The part of this window the player covers during a training: its right side, under the top bar. */
    ImVec4 PlayerPlace() const;
    /** @brief Whether the player is still over its place here, on a window wide enough for a page beside it. */
    bool PlayerFits() const;
    /** @brief Stop the viewer independently, with a short forced-termination deadline. */
    void RequestViewerStop();
    /** @brief On Progress, for a training that steps several environments: the one its observers (the viewer) watch. */
    void DrawWatchedEnvironment();
    /**
     * @brief Where the curriculum the project runs stands, for the Progress page: its stage and the
     *        figures of its rule, or that it is completed. Empty without a curriculum.
     */
    std::string StageLine() const;
    /**
     * @brief Reads again, once a second, what a run publishes about its curriculum, and on the
     *        Curriculum page the file itself when another program wrote it. The pages that show a
     *        stage call it: none of them waits for a visit to the Overview.
     */
    void RefreshCurriculum();
    /** @brief The card of a training started from a terminal: what gives it to the studio, then what steers it. */
    void DrawCommandLineRun();
    /** @brief Opens the session a ppokit-run of a terminal can join (`--control`). */
    void ConnectTerminalRun();
    /** @brief At the bottom of Run: the last line of the console, and the link that opens it. */
    void DrawLastConsoleLine();
    /**
     * @brief Whether the training in progress has several environments to choose from, and
     *        observers to show the chosen one to.
     */
    bool ChoosesWatchedEnvironment() const noexcept;
    /** @brief Whether the project's network has observers (a Visualiseur): what a viewer shows. */
    bool HasObservers() const;
    /** @brief Asks the training to show the chosen environment, until it has taken the request. */
    void SendWatchedEnvironment();
    /**
     * @brief Removes "--until-passed SUITE" when that suite no longer runs during training: ppokit-run would refuse it.
     * @return The suite removed, empty when the arguments are kept.
     */
    std::string DropGoalWithoutTest(std::vector<std::string>& arguments) const;
    /**
     * @brief What Train must be told to continue a training under the curriculum, and what resuming
     *        with it means for the curriculum as it is now (editor::ResumeOfCurriculum).
     * @details A curriculum that changed since the checkpoint is refused by ppokit-run: the
     *          arguments then ask it to keep the agent (--restart-curriculum); it starts again
     *          the stage the training had reached, by the rule the Studio announces
     *          (editor::ResumeOfCurriculumState), so that Train never ends on that refusal.
     *          Arguments that decide themselves what the curriculum does are left as they are
     *          (editor::TrainChoosesCurriculum).
     * @param arguments Arguments of the launch; completed for a changed curriculum.
     * @return What to add to the status of the launch (empty when the curriculum simply goes
     *         on), or nothing when every stage is passed: such a Train would end at once.
     */
    std::optional<std::string> ContinueCurriculum(std::vector<std::string>& arguments) const;
    /**
     * @brief Whether the next Train continues the saved training with the curriculum file as it
     *        is: the launch settings do not start from scratch, and the train command names no
     *        other curriculum nor a stage of its own.
     */
    bool TrainContinuesCurriculum() const;
    /**
     * @brief Refuses a Train on a curriculum file ppokit-run would not read: nothing starts,
     *        the page of the curriculum opens and the status names the file and the line.
     * @param arguments Arguments of the launch.
     * @return True when the launch was refused.
     */
    bool RefuseBrokenCurriculum(std::vector<std::string> const& arguments);
    /** @brief The update at which the training in the console completed its curriculum; empty when it did not. */
    std::string CurriculumCompletedAt() const;
    /** @brief Drops a status that spoke of the curriculum once what it said is no longer sure. */
    void DropStaleCurriculumStatus();
    /**
     * @brief Launch, with the arguments `instead` of those of the project and of the launch settings; empty for those.
     *        Such a launch leaves the page where it is.
     */
    bool Start(schema::ProjectCommand command, std::string const& suite, std::vector<std::string> const& instead);
    /** @brief Plays `suite` with the latest agent to record what "Check evaluation X-ray" audits next. */
    void RecordXray(std::string const& suite);
    /** @brief The update at which the training in the console passed the suite it was asked to pass; empty when it did not. */
    std::string GoalReached() const;
    /** @brief The menu (side_menu.hpp): a line opens the page last shown among its own. */
    void DrawNavigation();
    /** @brief One line of the menu, by its position: its name, its icon and the most pressing dot of its pages. */
    MenuEntry MenuEntryOf(std::size_t entry) const;
    /** @brief The page an entry opens: the last one shown, or the one that suits the project now. */
    Section PageOfEntry(std::size_t entry) const;
    /** @brief Whether the project has something for a page: Settings needs a settings file, Curriculum a curriculum. */
    bool HasPage(Section section) const;
    /** @brief Pages of an entry this project has. */
    std::vector<Section> PagesOfEntry(std::size_t entry) const;
    /** @brief Opens a page; the curriculum is read again. */
    void Open(Section section);
    /** @brief The dot of a page: a problem first, then a live training, then unsaved changes. */
    PageMark MarkOf(Section section) const;
    /** @brief Tooltip of a page: its problem, or what it is for. */
    std::string HelpOf(Section section) const;
    /** @brief The section edits a file with unsaved changes. */
    bool SectionUnsaved(Section section) const;
    /** @brief The page shown, under the tabs of its menu entry when it has several. */
    void DrawSection();
    void DrawPage();
    /** @brief First lines of a view: the problems of its section, each as an amber status line. */
    void DrawSectionIssues();
    void DrawOverview();
    void DrawNetwork();
    void DrawTraining();
    /**
     * @brief The Curriculum page: the curriculum the project declares; without one, what a
     *        curriculum is and where ppokit-run reads it.
     */
    void DrawCurriculum();
    /** @brief Whether Train starts ppokit-run, which runs the curriculum file of project.json and no other. */
    bool TrainsWithRunner() const;
    /** @brief Whether a training started from a terminal can be followed and steered: ppokit-run, or a program that says so. */
    bool TrainingTakesOrders() const;
    /** @brief Whether the training reads network.json: the graph network of PPOStudio, not one compiled into a program. */
    bool ReadsNetworkFile() const;
    /** @brief Whether the network file can replace the drawing; the page says why not. */
    bool NetworkFileReads();
    /** @brief Opens the network file in place of the drawing; a file that does not read leaves the drawing. */
    void TakeNetworkFile();
    /** @brief Switches the curriculum of the project on or off, and says what the next Train does. */
    void SwitchCurriculum(bool enabled);
    void DrawEvaluation();
    /** @brief Opens an episode of the evaluation shown; without its replay, records it first and opens it then. */
    void WatchEpisode(std::size_t index);
    /** @brief Plays the evaluation shown again to record it; false when nothing started, with the reason. */
    bool RecordEvaluationReplay();
    void DrawTask();
    /** @brief What the pages of the task show: their header alone while task.json does not read. */
    TaskModel TaskShown() const;
    RewardModel RewardsShown();
    EnvironmentCheckModel CheckShown() const;
    /** @brief Does what was asked in the header of these pages, in the dialog of the check and on the pages. */
    void Answer(TaskAction action);
    void Answer(TaskClick click);
    void Answer(RewardClick click);
    /** @brief Creates and enables a curriculum of one stage, and opens it. */
    void AddCurriculum();
    /** @brief Starts playing the game at random, when it changed since the last time. */
    void ProbeRewards();
    /** @brief Takes what that measured once it is over; ends a game that does not answer, whatever the page shown. */
    void PollRewardProbe();
    /** @brief Keeps the longest episode typed on the page for the next time the project is opened. */
    void KeepLongestEpisode();
    /** @brief The gamma of the settings as the Training page shows them. */
    double TrainingGamma() const;
    /** @brief Reads the weights of task.json again when the file changed, here or in a text editor. */
    void ReadRewardWeights();
    /** @brief The rewards whose weight is not the one the agent was trained with. */
    struct WaitingWeights final
    {
        /** @brief "At the next Train: Ball missed 2 (now 1)."; empty when the next one takes none. */
        std::string taken;
        /** @brief "The training keeps Ball missed 1."; empty when none was changed out of the Studio. */
        std::string kept;
        /** @brief Both, one per line. */
        std::string Text() const { return taken + (taken.empty() || kept.empty() ? "" : "\n") + kept; }
    };
    WaitingWeights ReadWaitingWeights() const;
    /** @brief Adds "--reward-weights FILE" to a Train that has weights to take (task_rewards.hpp). */
    void GiveRewardWeights(std::vector<std::string>& arguments);
    /** @brief One line of the program that runs, on its way to the console. */
    void ReadProgramLine(std::string line);
    char const* TaskEditBlocked() const noexcept;
    void DrawTaskDialog();
    void InvalidateRewardProbe();
    void TaskKeyboard(bool enabled);
    void DrawRun();
    /** @brief "Open viewer" or "Close viewer", hidden for a project without a game to show; the network is read once a second. */
    ViewAction ViewerAction();
    bool viewerOffered_ = false;
    std::optional<std::chrono::steady_clock::time_point> viewerOfferedAt_;
    /** @brief The Time machine page, and what it asks to start (a timeline, the viewer on replays). */
    void DrawTimeMachine();
    /** @brief What the Time machine page cannot know by itself: the suites, what runs, the viewer. */
    TimeMachineContext TimeMachineState() const;
    /** @brief Checks again, now and then, whether the viewer can open a replay of the project. */
    void RefreshReplayViewerProblem();
    /** @brief The console lines of the timeline being built, from its command line on. */
    std::vector<std::string> TimelineConsole() const;
    /** @brief The console lines after the last command line that holds `commandWord` (" tune "). */
    std::vector<std::string> ConsoleSince(char const* commandWord) const;
    /** @brief What the section "Find good settings" cannot know by itself: what runs, whether a suite ranks. */
    TuneContext TuneState() const;
    /** @brief Settings that change nothing with the task and the network of the project. */
    std::vector<core::PpoParameter> IdleSettings() const;
    /**
     * @brief Saves, then starts ppokit-run on copies of the project: a search of settings or a trial.
     * @param command Gives the arguments, once the project is saved.
     * @param what What the status says ("Searching for good settings").
     */
    bool LaunchSearch(std::function<std::vector<std::string>()> const& command, std::string const& what);
    /** @brief Marks the window as running a program that reads the project (a timeline, a search). */
    void BeginReadOnlyRun();
    /**
     * @brief The view library of the project's Visualiseur: the first observer of network.json
     *        that sends frames (a "port" setting).
     * @return Its library; empty, with the reason in `problem`, when the project has none.
     */
    std::filesystem::path VisualiseurLibrary(std::string& problem) const;
    void DrawConsole();
    /** @brief Opens Curriculum, on the curriculum as it is on disk. */
    void OpenCurriculum();
    /** @brief The parts of the project for the Overview, each named after its page. */
    std::vector<OverviewPart> PartsOfProject() const;
    /** @brief Whether a suite of the project has a BEST policy that reads. */
    bool HasBest() const;
    /** @brief The BEST figure of the Overview: the BEST of the first suite that keeps one. */
    /** @param lastEvaluation The last evaluation of the training, to say why it promoted no BEST. */
    OverviewFigure BestOfProject(std::optional<runtime::EvaluationRecord> const& lastEvaluation) const;
    /**
     * @brief "How it learns" of the Overview: the numbers of training.json (else of the journal),
     *        and the MAPPO diagram for a team project.
     */
    OverviewGuide GuideOfProject(runtime::RunLog const& log) const;
    /** @brief New console lines, and the end of the program. */
    void Poll();
    /** @brief Whether a local or attached active run owns the persisted configuration. */
    bool ConfigurationLocked() const noexcept;
    /** @brief Propagates the current configuration lock to every persistent editor. */
    void ApplyEditingPolicy() noexcept;
    /** @brief Refuses a selected graph artifact incompatible with the current semantic graph. */
    void VerifyLaunchCompatibility(schema::ProjectCommand command,
        std::vector<std::string> const& arguments) const;
    void Report(std::string message, bool error);
    /**
     * @brief Reads again where the next Train starts from: the checkpoint on disk and the
     *        command the launch settings give. Only for a project run by ppokit-run, whose
     *        resume rules the studio knows.
     */
    void RefreshTrainStart();
    /** @brief Once a training that started from scratch has saved an agent, the next Train continues it. */
    void StartOverOnlyOnce();
    /**
     * @brief Opens ppokit-viewer on the first observer of network.json that sends frames
     *        (a "port" setting): the window on the world of the run.
     * @param quietWithoutVisualiseur True: a project without one says nothing (automatic opening).
     */
    void OpenViewer(bool quietWithoutVisualiseur = false);
    /**
     * @brief Libraries of a project trained by ppokit-run that are not found: the environment
     *        and network of project.json, the components of network.json.
     */
    std::vector<std::string> MissingLibraries(schema::ProjectCommand command) const;
    /** @brief Says NotBuiltStatus and returns true when libraries are missing. */
    bool RefuseWithoutLibraries(schema::ProjectCommand command = schema::ProjectCommand::Train);
    /**
     * @brief Refuses what would save or run a network that does not validate: shows the Network
     *        page, says so ("<refused> and nothing was saved: ...") and returns true. Nothing is written.
     * @details With unsaved changes the draft of the editor is checked. Without, the files the
     *          program reads are: they may have been repaired or broken outside the studio.
     */
    bool RefuseBrokenNetwork(char const* refused);
    /** @brief Starts ppokit-viewer on replays; the previous viewer has exited. False with a status on failure. */
    bool StartReplayViewer(ReplayRequest const& request);
    /** @brief Copies the messages of the viewer to the console; says when a replay viewer ends with an error. */
    void PollViewerOutput();
    /** @brief Starts the replay viewer waiting in pendingReplay_ once the previous viewer has exited. */
    void StartPendingReplayViewer();

    schema::Project project_;
    /** @brief project.json as it was when project_ was read. */
    editor::FileTexts projectOnDisk_;
    /** @brief Why the project.json on disk is not project_: it does not read. Empty otherwise. */
    std::string projectError_;
    ScenarioView scenario_;
    LaunchSettings launchSettings_;
    ComputersPanel computers_;
    /** @brief The Time machine page: it reads the checkpoints folder, which a reload does not move. */
    TimeMachineView timeMachine_;
    /** @brief Why the viewer cannot open a replay (no viewer, no Visualiseur); empty when it can. And when it was checked. */
    std::string replayViewerProblem_;
    std::optional<std::chrono::steady_clock::time_point> replayViewerCheckedAt_;
    /** @brief Whether the program that runs is `ppokit-run timeline` (running_ then says Evaluate). */
    bool timelineRunning_ = false;
    /** @brief Whether the program that runs is a search on copies: `ppokit-run tune` or a trial (running_ then says Evaluate). */
    bool tuneRunning_ = false;
    /** @brief Whether that search is a trial of one change (`ppokit-run sweep`). */
    bool trialRunning_ = false;
    std::vector<schema::PolicyReference> references_;
    std::vector<std::filesystem::path> programs_;
    std::optional<schema::TaskSchema> task_;
    std::unique_ptr<GraphEditorView> network_;
    std::unique_ptr<TrainSettingsView> training_;
    /** @brief The suites of eval/, once task.json reads (their metrics come from it). */
    std::unique_ptr<EvaluationView> evaluation_;
    std::unique_ptr<ExportPanel> exportPanel_;
    std::filesystem::path lastOnnxExport_;
    std::unique_ptr<TrainingDashboardView> dashboard_;
    /** @brief The Overview as last read, and when: it is read again after OverviewPeriod. */
    OverviewModel overview_;
    /** @brief Whether "How it learns" is open on the Overview, and the step it explains. */
    OverviewState overviewState_;
    std::optional<std::chrono::steady_clock::time_point> overviewReadAt_;
    /** @brief When RefreshCurriculum last read the files of the curriculum. */
    std::optional<std::chrono::steady_clock::time_point> curriculumReadAt_;
    /** @brief What the launch settings ask of the training checkpoint, as of the last RefreshTrainStart. */
    editor::TrainStart trainStartMode_ = editor::TrainStart::Default;
    std::unique_ptr<ipc::Supervisor> control_;
    std::chrono::steady_clock::time_point stopAt_{};
    std::optional<std::chrono::steady_clock::time_point> savingAt_;
    bool viewerForRun_ = false;
    /** @brief Environments the training in progress steps together (training.json "environments"). */
    std::size_t runEnvironments_ = 1;
    /** @brief Whether the training in progress has observers: without any, no environment is watched. */
    bool runObserved_ = false;
    /** @brief Environment chosen for the viewer, and the last one the training was asked to show. */
    std::uint32_t watchedEnvironment_ = 0;
    std::uint32_t requestedEnvironment_ = 0;
    std::unique_ptr<ipc::Supervisor> viewerControl_;
    std::optional<std::chrono::steady_clock::time_point> viewerStopAt_;
    /** @brief Replays to open once the viewer that was ended for them has exited. */
    std::optional<ReplayRequest> pendingReplay_;
    bool escalated_ = false;
    /** @brief Whether the user asked the program in progress to stop (Stop or Kill). */
    bool userStopped_ = false;
    /** @brief The suite the training was to pass, when it was left out of the last Train (DropGoalWithoutTest). */
    std::string droppedGoal_;
    /** @brief The suite the last Train of this window stops at when it passes, empty without one; nothing before a Train. */
    std::optional<std::string> goalSuite_;
    /** @brief The update the last Train was to reach (`--until-update`), if it had one, and whether the launch settings set it. */
    std::optional<std::uint64_t> trainLimit_;
    bool limitFromLaunchSettings_ = false;
    /** @brief When the checkpoint was written before the program that runs; none when there was none. */
    std::optional<std::filesystem::file_time_type> checkpointBefore_;
    /** @brief The checkpoint the last Train continued; none when it started from scratch. */
    std::optional<editor::TrainCheckpoint> trainedFrom_;
    /** @brief Whether the last Train left its start to the environment, which may have started over. */
    bool startLeftToEnvironment_ = false;
    /** @brief What the project has to evaluate or play, read again with trainStart_. */
    editor::TrainedAgents agents_;
    /** @brief The Play in progress has shown its game window: once that window is gone, Play ends. */
    bool playWatched_ = false;
    /** @brief What the status says of a Play ended because its game window closed; empty otherwise. */
    std::string gameClosed_;
    bool gameClosedIsError_ = false;
    /** @brief A Train starts and has not said yet that its checkpoint holds the weights it was given. */
    bool weightsGiven_ = false;
    /** @brief When the task.json the weights come from was written. */
    std::filesystem::file_time_type taskWrittenAt_{};
    /** @brief ReadWaitingWeights(), again with trainStart_. */
    WaitingWeights waitingWeights_;
    /** @brief The weight being typed, and the longest episode of the estimates. */
    RewardViewState rewardView_;
    /** @brief On demand only, independent of the program launched by Train. */
    editor::EnvironmentCheck environmentCheck_;
    /** @brief The random play that measures the points of each reward (`ppokit-run rewards --probe`), and when it started. */
    editor::Process rewardProbeProcess_;
    std::chrono::steady_clock::time_point rewardProbeStarted_{};
    std::vector<std::string> rewardProbeLines_;
    bool rewardProbeRuns_ = false;
    /** @brief What it measured; empty before, or when the game could not be played. */
    std::optional<editor::RewardProbe> rewardProbe_;
    /** @brief The game it measured: its task without the weights, its files and when each was written. */
    std::string rewardProbeOf_;
    std::optional<std::chrono::steady_clock::time_point> rewardProbeCheckedAt_;
    ImVec2 stopButtonCenter_{};
    editor::Process process_;
    /** @brief ppokit-viewer, opened from the View button; independent of the run. */
    editor::Process viewer_;
    /** @brief A replay viewer runs that nothing asked to stop: an error at its end is news. */
    bool replayViewerWatched_ = false;
    /** @brief The same for the viewer of a live game. */
    bool liveViewerWatched_ = false;
    /** @brief Last message of the viewer: it may arrive some frames before the end of the program. */
    std::string viewerMessage_;
    std::optional<schema::ProjectCommand> running_;
    std::chrono::steady_clock::time_point started_{};
    bool stopRequested_ = false;
    /** @brief What the Console page lists, and how. */
    ConsoleState consoleState_;
    /** @brief The last lines the program wrote (its full history is its journal). */
    editor::ConsoleLog console_{editor::Process::MaximumLines};
    /** @brief The line of console_ that started the last program; a long run pushes it out of the console. */
    std::string consoleCommand_;
    /** @brief Model the running evaluation or inference reported loading (shown in the header). */
    editor::LoadedModelTracker loadedModel_;
    /** @brief The training that runs is followed by the BEST playing (TrainThenPlay). */
    bool playAfterTraining_ = false;
    /** @brief The sentence of TrainThenPlay on where the demo is, with a leading space; empty once said. */
    std::string demoPlace_;
    /**
     * @brief The problem of the network the status refuses a launch for, as the editor words
     *        it; the status goes when the editor no longer says the same. Empty otherwise.
     */
    std::string networkRefusal_;
    /** @brief The status is the refusal of a file that does not read, by a program: cleared when the file reads again. */
    bool fileRefused_ = false;
    /** @brief What the status says of the curriculum, if anything: it goes when that is no longer sure. */
    enum class CurriculumSaid
    {
        Nothing,
        /** @brief Its file does not read: until it reads again. */
        Unreadable,
        /** @brief Nothing is left to train: while the next Train would find every stage passed. */
        Completed,
        /** @brief What the page answered to a Save (ScenarioView::Status): until the page says something else. */
        SaveAnswer,
        /** @brief What Train does once the curriculum is switched on: until its file changes (CurriculumRevision). */
        SwitchedOn,
    };
    CurriculumSaid curriculumSaid_ = CurriculumSaid::Nothing;
    /** @brief ScenarioView::CurriculumRevision when the status was said. */
    std::uint64_t curriculumSaidAt_ = 0;
    /** @brief True when every stage of the curriculum is passed and the next Train would continue it: nothing is left to train. */
    bool curriculumCompleted_ = false;
    /** @brief The evaluation that runs records the X-ray "Check evaluation X-ray" asked for. */
    bool recordingXray_ = false;
    /** @brief The evaluation that runs records the replay Watch asked for. */
    bool recordingReplay_ = false;
    /** @brief The episode to open once that replay is recorded, and its suite. */
    std::optional<std::size_t> episodeToWatch_;
    std::string suiteToWatch_;
    /** @brief The evaluation that runs is the teacher being recorded (RecordTeacher). */
    bool recordingTeacher_ = false;
    /** @brief The program that runs prepares the improvement of the copy (ImproveCopy). */
    bool improving_ = false;
    /** @brief The demonstrations as last read, and what they were read from (DemonstrationsNow). */
    mutable editor::DemonstrationSummary demonstrations_;
    mutable std::string demonstrationsReadFrom_;
    mutable std::optional<std::chrono::steady_clock::time_point> demonstrationsReadAt_;
    /** @brief Position and size of this window when the player was placed over its right; none for another viewer. */
    std::optional<ImVec4> playerWindow_;
    /** @brief The live viewer opens once the replay one it replaces is closed. */
    bool livePending_ = false;
    std::optional<ImVec2> desktopPosition_;
    /** @brief "Latest checkpoint: update 870. Train resumes from it.", empty when it does not apply. */
    std::string trainStart_;
    /** @brief Whether NotBuilt() had something to say when trainStart_ was last read: the launch buttons are then dimmed. */
    bool notBuilt_ = false;
    /** @brief The same for Evaluate and for Play, which may have a program of their own. */
    bool evaluationNotBuilt_ = false;
    bool playNotBuilt_ = false;
    /** @brief The algorithm of the agent the next Train would continue; empty: none, or not known. */
    std::string continuedAlgorithm_;
    /** @brief The next Train follows the common curriculum. */
    bool curriculumRuns_ = false;
    /** @brief "Start from scratch" was asked because of the algorithm: undone when the former one is chosen again. */
    bool freshForAlgorithm_ = false;
    /** @brief The algorithm of the training checkpoint, and the file it was read from. */
    std::string checkpointAlgorithm_;
    std::optional<std::filesystem::file_time_type> checkpointRead_;
    /** @brief When trainStart_ was last read from the disk; it is read again after TrainStartPeriod. */
    std::optional<std::chrono::steady_clock::time_point> trainStartReadAt_;
    /** @brief task.json as it was when task_ was read. */
    editor::FileTexts taskOnDisk_;
    /** @brief What it does with the outputs of each group of task_->actions that is continuous; empty for the others. */
    std::vector<std::string> actionMaps_;
    /** @brief The suite the Evaluation page showed when it was last forgotten: shown again when it is back. */
    std::string suiteShown_;
    /** @brief Problems found while opening the project. */
    std::vector<SectionIssue> openIssues_;
    /** @brief When the files of the project were last looked at; they are after ReadAgainPeriod. */
    std::optional<std::chrono::steady_clock::time_point> readAgainAt_;
    /** @brief The console lines already written for files that do not read: each error is said once. */
    std::vector<std::string> unreadableSaid_;
    /** @brief Issues() as of the frame being drawn: read once, used by the menu and by the view. */
    std::vector<SectionIssue> frameIssues_;
    /** @brief The page last shown by each menu entry. */
    std::array<std::optional<Section>, SectionCount> lastPages_;
    /** @brief Where each page is opened in the last Draw: its tab when it is drawn, else its menu entry. */
    std::array<ImVec2, SectionCount> navigationCenters_{};
    std::string status_;
    bool statusIsError_ = false;
    /** @brief The status is a training that can only start from scratch: a button beside it asks for that. */
    bool statusOffersFresh_ = false;
    Section section_ = Section::Overview;
    bool closeRequested_ = false;
    TaskViewState taskView_;
    /** @brief The check of the environment was just started: its dialog opens. */
    bool checkAsked_ = false;
    std::optional<TaskDialog> taskDialog_;
    bool taskKeyboardEnabled_ = false;
    /** @brief Snapshots from activation, independent of automatic reads of the open project. */
    std::string weightBefore_;
    std::string actionMapSource_;
    /** @brief The change of an action map that waits for its confirmation, and whether to open it. */
    std::vector<std::string> actionMapGroups_;
    std::string actionMap_;
    bool actionMapAsked_ = false;
    /** @brief task.json before and after the last change of an action map; empty when there is none to undo. */
    std::string actionMapBefore_;
    std::string actionMapAfter_;
    /** @brief The contract the environment was compiled with, and when; unset while nothing was changed here. */
    std::uint64_t compiledContract_ = 0;
    std::optional<std::filesystem::file_time_type> compiledAt_;
    /** @brief EnvironmentOutdated() when the launch buttons were last read, to say when the build is done. */
    bool environmentOutdated_ = false;
};

} // namespace ppokit::studio
