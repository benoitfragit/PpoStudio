// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The network in the window: what is wrong with it, saved, refused, left unsaved.
 */
#include "window_support.hpp"

namespace {

using namespace window_tests;

/**
 * @brief A problem the view finds while the network is edited: the dot of the menu appears
 *        when a block the network needs is removed, and goes once it is back.
 */
void NetworkIssueFollowsTheEdits(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Network);
    Frame(window);
    Frame(window);
    Check(window.IssueText(Section::Network).empty(), "the network of the project validates");
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);
    std::string const broken = window.IssueText(Section::Network);
    Check(broken.find("The network cannot train yet. Block ") == 0 && window.Unsaved(),
        "removing a block the network needs is a problem of Network, said in plain words: " + broken);
    window.Show(Section::Console);
    Frame(window);
    Check(HoverMenuEntry(window, Section::Network).find(broken) != std::string::npos,
        "the tooltip of the Network entry shows that message");
    window.Show(Section::Network);
    Frame(window);
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    Frame(window);
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(window);
    Check(window.IssueText(Section::Network).empty() && !window.Unsaved(), "once the block is back the problem is gone");
    window.Show(Section::Console);
    Frame(window);
    Check(HoverMenuEntry(window, Section::Network).find("cannot train") == std::string::npos,
        "and so is the message of the menu entry");
}

/** @brief Ctrl+Z on the page shown. */
void Undo(studio::ProjectWindow& window)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    Frame(window);
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(window);
}

/**
 * @brief What saves on its own before running a program never writes a network that does not
 *        validate: the files stay byte for byte, the draft and its history stay in the editor.
 */
void BrokenNetworkIsNeverSavedByALaunch(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    using Command = schema::ProjectCommand;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const graph = folder / "network.json";
    std::filesystem::path const layout = folder / "network.layout.json";
    std::string const valid = ReadText(graph);
    Check(!std::filesystem::exists(layout), "the project starts without a layout file");
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Network);
    Frame(window);
    Frame(window);
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);

    editor::SeedTrial trial;
    trial.current = window.Training()->Document().Values()[trial.parameter];
    trial.tried = 2.0 * trial.current;
    trial.updates = 1;
    trial.seeds = 6;
    trial.suite = window.Evaluation()->Document().Suites().front().name;
    struct Attempt
    {
        char const* name;
        std::function<bool()> run;
        char const* refusal;
    };
    std::vector<Attempt> const attempts{
        {"Train", [&] { return window.Launch(Command::Train); }, "Nothing was started"},
        {"Evaluate", [&] { return window.Launch(Command::Evaluate); }, "Nothing was started"},
        {"Play", [&] { return window.Launch(Command::Inference); }, "Nothing was started"},
        {"Train then Play", [&] { return window.TrainThenPlay(false); }, "Nothing was started"},
        {"Build timeline", [&] { return window.LaunchTimeline(""); }, "Nothing was started"},
        {"Find good settings", [&] { return window.LaunchTune(3); }, "Nothing was started"},
        {"Try a change", [&] { return window.LaunchTrial(trial); }, "Nothing was started"},
        {"Apply the settings found", [&] { return window.ApplyTune(); }, "Nothing was applied"},
    };
    // The same checks whether the layout file exists or not: the second round has one.
    for (bool const withLayout : {false, true})
    {
        std::string const graphBefore = ReadText(graph);
        std::string const layoutBefore = withLayout ? ReadText(layout) : std::string();
        for (Attempt const& attempt : attempts)
        {
            window.Show(Section::Overview);
            bool const started = attempt.run();
            std::string const expected = std::string(attempt.refusal)
                + " and nothing was saved: the network has a problem. Block ";
            Check(!started && !window.Running() && window.StatusIsError() && window.Status().rfind(expected, 0) == 0,
                std::string(attempt.name) + " is refused in plain words: " + window.Status());
            Check(ReadText(graph) == graphBefore && std::filesystem::exists(layout) == withLayout
                    && (!withLayout || ReadText(layout) == layoutBefore),
                std::string(attempt.name) + " leaves network.json and its layout byte for byte");
            Check(window.Unsaved() && window.Network()->UnsavedChanges().size() == 1
                    && !window.Network()->LastValidation().valid,
                std::string(attempt.name) + " keeps the draft and what changed in it");
            Check(window.Shown() == Section::Network, std::string(attempt.name) + " shows the Network page");
        }
        Check(!std::filesystem::exists(folder / "checkpoints" / editor::SeedTrialFolderName),
            "a refused trial leaves no file behind");
        std::string page;
        Frame(window);
        Frame(window, &page);
        Check(page.find("Show") != std::string::npos, "the page still offers to show the block: " + page);

        // Ctrl+Z brings the block back: the same Train starts, and writes nothing since nothing changed.
        Undo(window);
        Check(window.Network()->LastValidation().valid && !window.Unsaved(), "Ctrl+Z gives the valid network back");
        Check(window.Status().empty(), "and the refusal goes away with the problem: " + window.Status());
        Check(window.Launch(Command::Train), "once valid again the training starts: " + window.Status());
        WaitForProgram(window);
        Check(ReadText(graph) == graphBefore && std::filesystem::exists(layout) == withLayout,
            "a launch with nothing to save writes nothing");
        if (!withLayout)
        {
            // A save the user asks for writes the layout; then the block is removed again.
            Check(window.Network()->Save() && std::filesystem::exists(layout), "Save writes the layout file");
            window.Show(Section::Network);
            Frame(window);
            window.Network()->SelectNode("trunk");
            window.Network()->RemoveSelection();
            Frame(window);
        }
    }

    // A draft is saved when the user asks for it, with a warning; it still does not run.
    window.Show(Section::Network);
    window.Network()->SelectNode("trunk");
    window.Network()->RemoveSelection();
    Frame(window);
    studio::ProjectWindow::LeaveQuestion const question = window.UnsavedQuestion();
    Check(question.lines.size() == 2
            && question.lines.back() == "This network has a problem: Save keeps it as a draft that cannot train yet.",
        "leaving warns that Save keeps a draft: " + (question.lines.empty() ? std::string() : question.lines.back()));
    Check(window.Network()->Save() && !window.Unsaved() && ReadText(graph) != valid, "the user may save a draft");
    std::string page;
    Frame(window);
    Frame(window, &page);
    Check(page.find("Saved network.json as a draft: it cannot train until its problem is fixed.") != std::string::npos,
        "and the page says it is a draft: " + page);
    std::string const draft = ReadText(graph);
    window.Show(Section::Overview);
    Check(!window.Launch(Command::Train) && !window.Running() && window.Shown() == Section::Network
            && window.Status().rfind("Nothing was started: the network has a problem. Block ", 0) == 0
            && ReadText(graph) == draft,
        "a saved draft is not run either, and nothing is said about saving: " + window.Status());

    // With nothing to save, what counts is the file the program reads. Repaired outside the
    // studio, it trains although the editor still shows the draft.
    std::ofstream(graph, std::ios::binary) << valid;
    Check(window.Launch(Command::Train), "a network repaired outside the studio trains: " + window.Status());
    WaitForProgram(window);
    // Broken outside the studio, it does not, although the editor shows a valid network.
    studio::ProjectWindow reopened(folder, {RunnerProgram()});
    Frame(reopened);
    Check(reopened.Network()->LastValidation().valid && !reopened.Unsaved(), "reopened, the project shows the valid network");
    std::ofstream(graph, std::ios::binary) << draft;
    Check(!reopened.Launch(Command::Train) && !reopened.Running()
            && reopened.Status().rfind("Nothing was started: the network has a problem. ", 0) == 0,
        "a network broken outside the studio is refused before the program starts: " + reopened.Status());
    Frame(reopened);
    Frame(reopened);
    Check(!reopened.Status().empty(), "and that refusal stays while the file is broken");

    // A refusal names a block: once the network has another problem, it no longer says what is true.
    std::ofstream(graph, std::ios::binary) << valid;
    studio::ProjectWindow other(folder, {RunnerProgram()});
    other.Show(Section::Network);
    Frame(other);
    other.Network()->SelectNode("trunk");
    other.Network()->RemoveSelection();
    Frame(other);
    Check(!other.Launch(Command::Train) && other.Status().find("Block ") != std::string::npos, "a first refusal");
    std::string const first = other.Network()->ValidationText();
    other.Network()->SelectNode(other.Network()->LastValidation().node);
    other.Network()->RemoveSelection();
    Frame(other);
    Check(other.Network()->ValidationText() != first && other.Status().empty(),
        "the refusal goes when the block it names is no longer the problem: " + other.Status());
}

/**
 * @brief Leaving with an unsaved network: the question names the network, lists its changes
 *        in plain words and offers Cancel, Discard and Save.
 */
void LeavingAsksAboutTheNetwork(std::filesystem::path const& into)
{
    std::filesystem::path const folder = CopyReach(into);
    std::string const saved = ReadText(folder / "network.json");
    studio::StudioApp app(into / "recent.json", {RunnerProgram()});
    Check(app.OpenProject(folder) && app.Project() != nullptr, "the application opens the project");
    AppFrame(app);
    AppFrame(app);
    Check(app.RequestQuit(), "with nothing unsaved the application may quit at once");

    studio::StudioApp edited(into / "recent.json", {RunnerProgram()});
    edited.OpenProject(folder);
    AppFrame(edited);
    AppFrame(edited);
    std::string const added = edited.Project()->Network()->DropBlock("GRU (memory)", ImVec2(300.F, 300.F));
    edited.Project()->Network()->SelectNode(added);
    edited.Project()->Network()->RemoveSelection();
    Check(!edited.Project()->Unsaved(), "a block added then removed leaves nothing to save");
    edited.Project()->Network()->DropBlock("GRU (memory)", ImVec2(300.F, 300.F));
    edited.Project()->Network()->DropBlock("MLP", ImVec2(300.F, 420.F));
    studio::ProjectWindow::LeaveQuestion const question = edited.Project()->UnsavedQuestion();
    // The two blocks are wired to nothing yet: the question also warns that Save keeps a draft.
    Check(question.title == "Save the network before leaving?" && question.lines.size() == 2
            && question.lines.back() == "This network has a problem: Save keeps it as a draft that cannot train yet.",
        "only the network changed: the question is about the network, and warns about the draft");
    Check(question.lines.front() == "2 changes to network.json are not saved: added GRU (memory), added MLP.",
        "the changes are listed in plain words: " + question.lines.front());

    Check(!edited.RequestQuit(), "with an unsaved network the application asks before quitting");
    AppFrame(edited);
    std::string const asked = AppFrame(edited);
    Check(asked.find(question.lines.front()) != std::string::npos && asked.find("[ Cancel ]") != std::string::npos
            && asked.find("[ Discard ]") != std::string::npos && asked.find("[ Save ]") != std::string::npos,
        "the question shows the changes and offers Cancel, Discard and Save: " + asked);
    AppClick(edited, studio::FormButtonCenter(studio::FormAnswer::Cancel));
    Check(!edited.QuitConfirmed() && edited.Project() != nullptr && edited.Project()->Unsaved()
            && ReadText(folder / "network.json") == saved,
        "Cancel stays in the project and writes nothing");

    Check(!edited.RequestQuit(), "the question is asked again");
    AppFrame(edited);
    AppFrame(edited);
    AppClick(edited, studio::FormButtonCenter(studio::FormAnswer::Accept));
    Check(edited.QuitConfirmed() && ReadText(folder / "network.json").find("mlp_") != std::string::npos,
        "Save writes the network, then the application quits");

    studio::StudioApp discarded(into / "recent.json", {RunnerProgram()});
    discarded.OpenProject(folder);
    AppFrame(discarded);
    AppFrame(discarded);
    std::string const kept = ReadText(folder / "network.json");
    discarded.Project()->Network()->DropBlock("Dense", ImVec2(300.F, 300.F));
    Check(!discarded.RequestQuit(), "a new change asks again");
    AppFrame(discarded);
    AppFrame(discarded);
    AppClick(discarded, studio::FormButtonCenter(studio::FormAnswer::Other));
    Check(discarded.QuitConfirmed() && ReadText(folder / "network.json") == kept, "Discard quits without writing the change");
}

/**
 * @brief ppokit-run refuses a team whose network.json has no "team_critic": the Network page says it
 *        and Train starts nothing. A project with its own trainer is not asked for it.
 */
void TeamWithoutItsCritic(std::filesystem::path const& into)
{
    using Section = studio::ProjectWindow::Section;
    std::filesystem::path const folder = CopyReach(into);
    std::filesystem::path const team = std::filesystem::path(PPOKIT_FIXTURES) / "team_graph";
    std::filesystem::copy_file(team / "task.json", folder / "task.json", std::filesystem::copy_options::overwrite_existing);
    nlohmann::ordered_json network = ReadOrderedJson(team / "network.json");
    network.erase("team_critic");
    WriteOrderedJson(folder / "network.json", network);
    schema::Project project = schema::LoadProject(folder);
    project.networkLibrary = "ppokit_graph_network";
    schema::SaveProject(project);
    {
        studio::ProjectWindow window(folder, {RunnerProgram()});
        window.Show(Section::Overview);
        Frame(window);
        Check(window.IssueText(Section::Network).find("team_critic: missing") != std::string::npos,
            "a team without its critic is not ready to train: " + window.IssueText(Section::Network));
        // The answer to Train comes from the file, not from the page.
        Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running(), "and Train starts nothing");
    }
    project.program.executable = "own_trainer";
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(Section::Overview);
    Frame(window);
    Check(window.IssueText(Section::Network).empty(),
        "a project with its own trainer needs no team_critic: " + window.IssueText(Section::Network));
}

#if defined(PPOKIT_GRAPH_NETWORK)

/** @brief A project without network.json: the network comes first, Train writes nothing, and the page draws it. */
void NetworkStillToDraw(std::filesystem::path const& into)
{
    std::filesystem::path const folder = into / "network_to_draw";
    CopyReach(folder);
    std::filesystem::path const network = folder / "network.json";
    std::filesystem::path const training = folder / "training.json";
    std::string const complete = ReadText(network);
    std::filesystem::remove(network);
    std::filesystem::remove(training);
    std::string text;
    {
        // The network of this project is compiled into its library: no file is needed.
        studio::ProjectWindow compiled(folder, {RunnerProgram()});
        compiled.Show(studio::ProjectWindow::Section::Overview);
        Frame(compiled);
        Frame(compiled, &text);
        Check(compiled.Network() == nullptr && ViewText(text).find("Press Train to start.") != std::string::npos,
            "a compiled network has nothing to draw: [" + ViewText(text) + "]");
    }
    auto project = schema::LoadProject(folder);
    project.networkLibrary = PPOKIT_GRAPH_NETWORK;
    schema::SaveProject(project);
    studio::ProjectWindow window(folder, {RunnerProgram()});
    window.Show(studio::ProjectWindow::Section::Overview);
    Frame(window);
    Frame(window, &text);
    Check(ViewText(text).find("Draw the network first") != std::string::npos && ViewText(text).find("Press Train") == std::string::npos,
        "the Overview names the next step: [" + ViewText(text) + "]");
    Check(!window.Launch(schema::ProjectCommand::Train) && !window.Running() && window.Status().find("Nothing was started") == 0
            && !std::filesystem::exists(training) && !std::filesystem::exists(network),
        "Train starts nothing and writes no file: " + window.Status());
    Check(window.Network() != nullptr && !window.Network()->Dirty(), "the page is an empty drawing, with nothing to save");

    // The file is typed while a drawing waits: the drawing stays until the user takes the file.
    auto const soon = std::chrono::seconds(5);
    window.Network()->DropBlock("MLP", ImVec2(500.F, 400.F));
    auto const write = [&network](std::string const& text) { std::ofstream(network, std::ios::binary) << text; };
    write("{ broken");
    window.Show(studio::ProjectWindow::Section::Network);
    char const* const useFile = "Open the file and lose this drawing";
    Check(PollUntil(window, [&] { Frame(window, &text); return text.find(useFile) != std::string::npos; }, soon), "the page offers the file");
    Click(window, window.Network()->LastHotspots().useFile);
    Frame(window);
    Frame(window, &text);
    Check(window.Network() != nullptr && window.Network()->Dirty() && text.find("the drawing is kept") != std::string::npos,
        "a file that does not read leaves the drawing: " + text);
    ImVec2 const link = window.Network()->LastHotspots().useFile;
    std::filesystem::remove(network);
    Click(window, link);
    Frame(window);
    Frame(window, &text);
    Check(window.Network() != nullptr && window.Network()->Dirty() && text.find("no longer there: the drawing is kept") != std::string::npos,
        "a file removed meanwhile does not empty the page: " + text);
    window.Network()->WatchFile();
    Frame(window, &text);
    Check(text.find(useFile) == std::string::npos, "and it is not offered any more");
    write(complete);
    window.Network()->WatchFile();
    Frame(window);
    Click(window, window.Network()->LastHotspots().useFile);
    Frame(window);
    Frame(window, &text);
    auto const shown = [&] {
        return window.Network() != nullptr && !window.Network()->Dirty() && window.Network()->ValidationText().empty();
    };
    Check(shown() && ReadText(network) == complete && text.find("network.json opened.") != std::string::npos,
        "then the page shows the file, which is unchanged");

    // Nothing to save, and the file goes: the page may be its last copy.
    std::filesystem::remove(network);
    Check(PollUntil(window, [&] { Frame(window); return window.Network()->Dirty(); }, soon) && window.Network()->ValidationText().empty(),
        "the drawing of a removed file stays, to be saved");
    Check(window.Network()->Save() && std::filesystem::exists(network) && shown(), "one Save writes it again");
    std::filesystem::remove(network);
    Check(PollUntil(window, [&] { Frame(window); return window.Network()->Dirty(); }, soon), "removed again");
    write("{");
    Check(PollUntil(window, [&] { Frame(window, &text); return text.find("cannot be read") != std::string::npos; }, soon)
            && window.Network() != nullptr && window.Network()->ValidationText().empty(),
        "a file that comes back broken does not take the drawing: " + text);
    write(complete);
    Check(PollUntil(window, [&] { Frame(window); return shown(); }, soon) && ReadText(network) == complete,
        "a file that comes back is read again by itself");
}

#endif

void Checks(std::filesystem::path const& root)
{
#if defined(PPOKIT_GRAPH_NETWORK)
    NetworkStillToDraw(root);
#endif
    TeamWithoutItsCritic(root / "team_without_its_critic");
    NetworkIssueFollowsTheEdits(root / "network_issue");
    BrokenNetworkIsNeverSavedByALaunch(root / "broken_network");
    LeavingAsksAboutTheNetwork(root / "leaving");
}

} // namespace

int main()
{
    return RunChecks("network", Checks);
}
