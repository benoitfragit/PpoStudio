/**
 * @file studio/tests/pong_demo_tests.cpp
 * @brief The one-click Pong demo of the start screen, headless, with the real ppokit-run: a
 *        click creates the project, trains it and plays its BEST; a second click learns again
 *        and keeps the changes of the user; a folder in use or not writable is explained.
 */
#include "pong_demo.hpp"
#include "studio_app.hpp"
#include "studio_theme.hpp"

#include "ppokit/eval/best_store.hpp"
#include "ppokit/runtime/writer_lock.hpp"

#include <imgui.h>
#include <imnodes.h>
#include <implot.h>

#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Frame(studio::StudioApp& app)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("studio", nullptr, ImGuiWindowFlags_NoDecoration);
    app.Draw();
    ImGui::End();
    ImGui::Render();
}

void Click(studio::StudioApp& app, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(app);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(app);
    io.AddMousePosEvent(-1.F, -1.F);
}

/** @brief Draws frames until `done`, or two minutes. */
bool Until(studio::StudioApp& app, std::function<bool()> const& done)
{
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::minutes(2);
    while (std::chrono::steady_clock::now() < deadline)
    {
        Frame(app);
        if (done()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

bool ConsoleHas(studio::StudioApp& app, std::string const& part)
{
    for (std::string const& line : app.Project()->ConsoleLines())
    {
        if (line.find(part) != std::string::npos) return true;
    }
    return false;
}

std::string ReadText(fs::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

/** @brief The programs a studio of the build tree knows; no viewer, since there is no screen. */
std::vector<fs::path> Programs()
{
    return {PPOKIT_RUN_PROGRAM, PPOKIT_GRAPH_NETWORK, PPOKIT_PONG_ENVIRONMENT, PPOKIT_PONG_VISUALISER};
}

/** @brief Clicks the button, waits for the best agent to play, then stops everything. */
void LearnsThenPlays(studio::StudioApp& app, fs::path const& folder, std::string const& when)
{
    Frame(app);
    Frame(app);
    Check(app.Start().LastHotspots().demo.x > 0.F, when + ": the start screen offers the demo");
    Click(app, app.Start().LastHotspots().demo);
    Frame(app);
    Check(app.Project() != nullptr && app.Project()->Project().root == folder && app.Project()->Running(),
        when + ": one click opens the project and trains it");
    if (app.Project() == nullptr) return;
    Check(app.Project()->Shown() == studio::ProjectWindow::Section::Run && app.Project()->BuildHint().empty(),
        when + ": the curves are shown, and there is nothing to build");
    // The training may end just after a frame: the next one starts the game.
    auto const ended = [&] {
        if (app.Project()->Running()) return false;
        Frame(app);
        return !app.Project()->Running();
    };
    Check(Until(app, [&] { return app.Project()->LoadedModel().has_value() || ended(); })
            && app.Project()->LoadedModel() && app.Project()->LoadedModel()->role == "BEST",
        when + ": once it has learned, the BEST plays: " + app.Project()->Status());
    Check(app.Project()->Status() == "It learned! The best agent plays." && !app.Project()->StatusIsError(),
        when + ": the status says so: " + app.Project()->Status());
    Check(app.Project()->Shown() == studio::ProjectWindow::Section::Run, when + ": the page does not change");
    auto const best = eval::ReadBest(folder / "checkpoints", "pong_validation");
    Check(best && best->report.Passed(), when + ": a BEST that passed the validation is kept");
    Check(fs::exists(folder / "checkpoints" / "history"), when + ": the Time machine has its history");
    Check(ConsoleHas(app, "--fresh"), when + ": it learns from zero");
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), when + ": Stop ends the game");
    Check(!app.Project()->Running(), when + ": nothing starts after a Stop");
}

/** @brief A Stop during the training is obeyed: the best agent does not start playing. */
void StopStaysStopped(studio::StudioApp& app)
{
    Check(app.StartDemo(), "the demo starts again");
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), "Stop ends the training");
    Frame(app);
    Check(!app.Project()->Running() && !app.Project()->LoadedModel(), "a stopped demo does not go on with a game");
}

/** @brief A project that names no pace plays at the speed of the game, until Stop, since it has a visualiser. */
void PlaysToBeWatched(studio::StudioApp& app, fs::path const& folder)
{
    schema::Project project = schema::LoadProject(folder);
    project.program.inference = schema::ProjectCommandLine{{}, {"play", "--project", "{project}"}};
    schema::SaveProject(project);
    Check(app.OpenProject(folder) && app.Project()->Launch(schema::ProjectCommand::Inference), "Play starts");
    Check(ConsoleHas(app, "--realtime --episodes 1000"), "Play lasts long enough to be watched");
    app.Project()->RequestStop();
    Check(Until(app, [&] { return !app.Project()->Running(); }), "and Stop ends it");
}

int Run(fs::path const& root)
{
    fs::path const projects = root / "projects";
    fs::path const folder = projects / studio::PongDemoName;
    {
        studio::StudioApp without(root / "recent.txt", {PPOKIT_RUN_PROGRAM}, {projects, root / "nowhere"});
        Frame(without);
        Frame(without);
        Check(without.Start().LastHotspots().demo.x < 0.F && !without.StartDemo(),
            "a studio built without Pong offers no demo");
        Check(!fs::exists(projects), "and it writes nothing");
    }
    {
        studio::StudioApp app(root / "recent.txt", Programs(), {projects, root / "nowhere"});
        LearnsThenPlays(app, folder, "first click");
    }
    {
        // An installed studio: the libraries are in the Pong example, and no registry names them.
        fs::path const installed = root / "installed";
        fs::create_directories(installed);
        for (char const* library : {PPOKIT_GRAPH_NETWORK, PPOKIT_PONG_ENVIRONMENT, PPOKIT_PONG_VISUALISER})
        {
            fs::copy_file(library, installed / fs::path(library).filename());
        }
        // What the user changed stays; what is missing, or older than the studio, comes back.
        std::string const changed = ReadText(folder / "training.json") + "\n";
        std::ofstream(folder / "training.json", std::ios::binary) << changed;
        fs::remove(folder / "network.json");
        fs::path const environment = folder / fs::path(PPOKIT_PONG_ENVIRONMENT).filename();
        std::ofstream(environment, std::ios::binary) << "an older library";
        std::ofstream(folder / "task.json", std::ios::binary) << "a task the user changed";
        studio::StudioApp app(root / "recent.txt", {PPOKIT_RUN_PROGRAM}, {projects, installed});
        LearnsThenPlays(app, folder, "second click");
        Check(ReadText(folder / "training.json") == changed, "the settings the user changed are kept");
        Check(fs::file_size(environment) == fs::file_size(PPOKIT_PONG_ENVIRONMENT), "an older library is replaced");
        Check(ReadText(folder / "task.json.before-update") == "a task the user changed",
            "the task that goes with the library follows, and the user's is kept beside it");
        Check(fs::exists(folder / "checkpoints" / "archive"), "the former training is archived, not lost");
        StopStaysStopped(app);
        PlaysToBeWatched(app, folder);
    }
    {
        // Held as a training of another window holds it. Each lock belongs to its own open file.
        runtime::WriterLock const other({folder / "checkpoints" / "generation.json"});
        studio::StudioApp app(root / "recent.txt", Programs(), {projects, root / "nowhere"});
        Check(!app.StartDemo() && app.Project() != nullptr && !app.Project()->Running()
                && app.Project()->Status() == "Already training in another window.",
            "a demo that trains in another window is opened, and nothing starts");
    }
    {
        // A file where the folder should be: refused on every system, by any user.
        std::ofstream(root / "blocked") << "not a folder";
        studio::StudioApp app(root / "recent.txt", Programs(), {root / "blocked", root / "nowhere"});
        std::string reason;
        try
        {
            studio::PreparePongDemo(root / "blocked", *studio::FindPongLibraries(root / "nowhere", Programs()));
        }
        catch (std::exception const& error)
        {
            reason = error.what();
        }
        Check(reason.rfind("The demo cannot be written in ", 0) == 0 && reason.find("blocked") != std::string::npos,
            "a folder that cannot be written is named: " + reason);
        Check(!app.StartDemo() && app.Project() == nullptr, "and the start screen stays");
    }
    return failures;
}

} // namespace

int main()
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1366.F, 768.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    // Letters outside every western code page, as in the home folder of some users.
    fs::path const root = fs::temp_directory_path() / fs::u8path(u8"ppokit_pong_demo_tests \u00e9\u65e5\u672c");
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::create_directories(root);
    try
    {
        if (Run(root) != 0)
        {
            std::cerr << failures << " Pong demo check(s) failed\n";
            return 1;
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    fs::remove_all(root, ignored);
    std::cout << "Pong demo checks passed\n";
    return 0;
}
