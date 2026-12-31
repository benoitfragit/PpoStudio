// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The templates of ppokit-new (tools::WriteNewProject): the list, the default one
 *        that writes what it always wrote, and for each template a project whose files load
 *        (project.json, task.json, network.json, training.json, the evaluation suites) and
 *        carry the project's name everywhere. Then the project written around a task of one's
 *        own (tools::WriteTaskProject): the task as it was given, files that fit it, and C++
 *        with one line to fill in for each thing it names.
 * @details The files of each template are compared byte for byte with tests/scaffold/ by the
 * PPOKitScaffold tests, which also compile them; whether a template learns is measured by real trainings. That the
 * commands build each template from its own folder is checked against an installation by the
 * PPOKitScaffoldBuildsAlone tests.
 */
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "ppokit/tools/project_build.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <csignal>
#include <sys/resource.h>
#endif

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

bool Has(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief Every file below `folder`, by its path relative to it. */
std::map<std::string, std::string> FilesOf(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (entry.is_regular_file())
        {
            std::ifstream stream(entry.path(), std::ios::binary);
            files[fs::relative(entry.path(), folder).generic_string()] =
                std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
        }
    }
    return files;
}

/** @brief The lines of `text`. */
std::vector<std::string> LinesOf(std::string const& text)
{
    std::vector<std::string> lines;
    std::istringstream stream(text);
    for (std::string line; std::getline(stream, line);)
    {
        lines.push_back(line);
    }
    return lines;
}

/** @brief The index of the first line of `lines` that is `line`; their count when there is none. */
std::size_t LineAt(std::vector<std::string> const& lines, std::string const& line)
{
    return static_cast<std::size_t>(std::find(lines.begin(), lines.end(), line) - lines.begin());
}

/** @brief What `write` says when it refuses; empty when it writes. */
std::string RefusalOf(std::function<void()> const& write)
{
    try
    {
        write();
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
    return {};
}

/** @brief The message of the std::invalid_argument WriteNewProject throws; empty when it throws none. */
std::string Refusal(std::string const& name, fs::path const& into, bool curriculum, std::string const& projectTemplate)
{
    try
    {
        tools::WriteNewProject(name, into, curriculum, projectTemplate);
    }
    catch (std::invalid_argument const& error)
    {
        return error.what();
    }
    return {};
}

/**
 * @brief A task with every kind of action and several groups, whose words C++ or the generated code keeps for itself.
 * @details Its lines end like those of a file typed on Windows, and it does not end with a line.
 */
constexpr char OwnTask[] = "{ \"schema\": \"ppokit.task/1\", \"name\": \"lander\", \"namespace\": \"lander_game\",\r\n"
                           "  \"observation\": { \"ship\": { \"fields\": [\"ship_x\", \"angle\"] }, \"trunk\": { \"fields\": [\"trunk_x\"] },\r\n"
                           "                   \"value\": { \"fields\": [\"class\", \"int\"] } },\r\n"
                           "  \"actions\": { \"move\": { \"head\": \"gaussian\", \"names\": [\"thrust\", \"action\"], \"bounds\": [-1, 0.5] },\r\n"
                           "               \"trunk\": { \"head\": \"gaussian\", \"names\": [\"new\"], \"map\": \"tanh\" },\r\n"
                           "               \"fire\": { \"head\": \"bernoulli\", \"names\": [\"fire\"] },\r\n"
                           "               \"features\": { \"head\": \"categorical\", \"names\": [\"gear\"], \"categories\": 4 } },\r\n"
                           "  \"rewards\": { \"goal\": { \"weight\": 1 }, \"fuel_used\": { \"weight\": -0.1 } },\r\n"
                           "  \"metrics\": { \"success\": { \"kind\": \"flag\" } } }";

/** @brief How often `part` is in `text`. */
std::size_t Count(std::string const& text, std::string const& part)
{
    std::size_t count = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size())) ++count;
    return count;
}

void TemplateList()
{
    std::vector<tools::ProjectTemplate> const& templates = tools::ProjectTemplates();
    Check(templates.size() == 4 && templates.front().name == tools::DefaultProjectTemplate,
        "four templates, the default one first");
    std::string names;
    for (tools::ProjectTemplate const& known : templates)
    {
        names += known.name + " ";
        Check(!known.title.empty() && !known.teaches.empty() && !known.summary.empty(),
            known.name + ": a title, what it teaches and one sentence");
        Check(tools::FindProjectTemplate(known.name) == &known, known.name + ": found by its name");
    }
    Check(names == "reach pong team memory ", "the templates are reach, pong, team and memory: " + names);
    Check(tools::FindProjectTemplate("Team") == nullptr && tools::FindProjectTemplate("") == nullptr,
        "a name that is not a template's is not found");
    Check(!tools::FindProjectTemplate("reach")->watchable && tools::FindProjectTemplate("team")->watchable,
        "reach has no world; the others can be watched");
    Check(tools::FindProjectTemplate("team")->ValidationSuite("squad") == "squad_validation"
            && tools::FindProjectTemplate("reach")->ValidationSuite("squad").empty(),
        "a watchable template names its validation suite after the project");
}

void DefaultTemplateIsUnchanged(fs::path const& root)
{
    for (bool const curriculum : {false, true})
    {
        std::string const tag = curriculum ? "staged" : "plain";
        tools::WriteNewProject("lander", root / ("three-" + tag), curriculum);
        tools::WriteNewProject("lander", root / ("four-" + tag), curriculum, tools::DefaultProjectTemplate);
        Check(FilesOf(root / ("three-" + tag)) == FilesOf(root / ("four-" + tag)),
            "the default template writes what WriteNewProject wrote before templates (" + tag + ")");
    }
    Check(!fs::exists(root / "three-plain" / "lander" / "world.hpp")
            && !fs::exists(root / "three-plain" / "lander" / "network.layout.json"),
        "the default template has no file of the watchable ones");
}

void Refusals(fs::path const& root)
{
    std::string const unknown = Refusal("lander", root / "refused", false, "chess");
    Check(Has(unknown, "'chess' is not a template") && Has(unknown, "reach, pong, team, memory"),
        "an unknown template is refused with the list of the templates: " + unknown);
    Check(Has(Refusal("Lander", root / "refused", false, "team"), "not a valid project name"),
        "an invalid name is refused whatever the template");
    for (tools::ProjectTemplate const& known : tools::ProjectTemplates())
        Check(Has(Refusal("ppokit", root / "refused", false, known.name), "'ppokit' is the name of the library"),
            "the name of the library is refused whatever the template: its C++ would have the class of the library");
    Check(!fs::exists(root / "refused"), "a refused project writes nothing");
}

#if !defined(_WIN32)
/**
 * @brief A disk that fills while the files are written (here a limit on the size of a file):
 *        an error, and nothing left of the project.
 */
void FullDiskLeavesNothing(fs::path const& root)
{
    fs::create_directories(root / "empty" / "lander");
    rlimit whole{};
    getrlimit(RLIMIT_FSIZE, &whole);
    auto const former = std::signal(SIGXFSZ, SIG_IGN);
    rlimit small = whole;
    small.rlim_cur = 1000;
    setrlimit(RLIMIT_FSIZE, &small);
    std::vector<std::string> said;
    for (std::string const place : {"new", "empty"})
    {
        for (std::string const kind : {"reach", "pong", "task"})
        {
            try
            {
                if (kind == "task") tools::WriteTaskProject("lander", root / place, OwnTask);
                else tools::WriteNewProject("lander", root / place, false, kind);
                said.push_back(place + " " + kind + ": created");
            }
            catch (std::runtime_error const& error)
            {
                if (!Has(error.what(), "no project was created")) said.push_back(error.what());
            }
        }
    }
    setrlimit(RLIMIT_FSIZE, &whole);
    std::signal(SIGXFSZ, former);
    Check(said.empty(), "files that cannot be written whole are an error: " + (said.empty() ? std::string() : said.front()));
    Check(!fs::exists(root / "new" / "lander") && fs::is_empty(root / "empty" / "lander"),
        "a project that cannot be written whole leaves nothing, and an empty folder that was there stays");
    Check(!FilesOf(tools::WriteNewProject("lander", root / "new", false)).empty(), "the name is free for another try");
}

/** @brief A link of the user to a folder that is away, as a disk that is not mounted: nothing can be written, the link stays. */
void LinkToMissingFolderStays(fs::path const& root)
{
    fs::create_directories(root);
    fs::create_directory_symlink(root / "away", root / "lander");
    std::string const said = RefusalOf([&] { tools::WriteNewProject("lander", root, false); });
    Check(Has(said, "no project was created"), "a project is not written through a link to nothing: " + said);
    Check(fs::is_symlink(root / "lander"), "the link is still there");
}
#endif

/** @brief The three lines of a project that builds alone, for an unknown installation. */
std::vector<std::string> LinesToCopy(std::string const& folder)
{
    return {"cd \"" + folder + "\"",
        "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"<where PPOStudio is installed>\"",
        "cmake --build build --config Release"};
}

/**
 * @brief The one answer to "how is this project built" that ppokit-new, ppokit-run and the
 *        studio give (tools::HowToBuild): the lines to copy, the installation they name, and
 *        which CMakeLists.txt they are for.
 */
void LinesToBuild(fs::path const& root)
{
    // An installation: <prefix>/bin/<program> beside <prefix>/lib/cmake/PPOStudio/PPOStudioConfig.cmake.
    fs::path const prefix = root / "my tools" / "ppostudio";
    fs::create_directories(prefix / "bin");
    fs::create_directories(prefix / "lib" / "cmake" / "PPOStudio");
    Check(tools::InstalledPrefixOf(prefix / "bin" / "ppokit-new").empty(), "a program beside no CMake package is not installed");
    std::ofstream(prefix / "lib" / "cmake" / "PPOStudio" / "PPOStudioConfig.cmake") << "# package\n";
    Check(tools::InstalledPrefixOf(prefix / "bin" / "ppokit-new") == prefix, "an installed program knows its installation");
    Check(tools::InstalledPrefixOf("ppokit-new").empty() && tools::InstalledPrefixOf({}).empty(),
        "a bare program name names no installation");
    Check(tools::InstalledPrefix().empty(), "this test does not run from an installation");
    Check(tools::PrefixText({}) == "<where PPOStudio is installed>" && tools::PrefixText(prefix) == prefix.generic_string()
            && !Has(tools::PrefixText(prefix), "\\"),
        "an installation is written with forward slashes, an unknown one as a placeholder");

    // Which CMakeLists.txt builds alone: one that calls project(), however CMake lets it be written.
    fs::path const project = root / "games(old)" / "R&D" / "my game";
    fs::create_directories(project);
    fs::path const lists = project / "CMakeLists.txt";
    Check(tools::HowToBuild(project, prefix).lines.empty() && tools::HowToBuild(project, prefix).hint.empty(),
        "a folder without CMakeLists.txt has no lines and no hint: its libraries are made another way");
    for (char const* const call : {"project(Mine LANGUAGES CXX)", "project (Mine)", "PROJECT(Mine)", "Project\t( Mine )",
             "  project(Mine)"})
    {
        std::ofstream(lists) << "cmake_minimum_required(VERSION 3.21)\n" << call << "\n";
        Check(tools::BuildsAlone(lists), std::string("a CMakeLists.txt with '") + call + "' builds alone");
    }
    for (char const* const other : {"# project(Commented)", "project_options(Mine)", "set(project (x))", "projects(Mine)",
             "project", ""})
    {
        std::ofstream(lists) << other << "\nadd_library(x SHARED x.cpp)\n";
        Check(!tools::BuildsAlone(lists), std::string("a CMakeLists.txt with '") + other + "' declares no project");
    }
    Check(!tools::BuildsAlone(root / "missing.txt"), "a file that is not there builds nothing");

    // A CMakeLists.txt of an older ppokit-new: no line to copy, where it is built from instead.
    tools::ProjectBuild const above = tools::HowToBuild(project, prefix);
    Check(above.lines.empty() && Has(above.hint, "from the folder above") && Has(above.hint, "add_subdirectory(my game)")
            && above.Text().empty(),
        "a project of an older ppokit-new is built from the folder above: " + above.hint);

    // Its own project: three lines, every path between double quotes whatever it holds.
    std::ofstream(lists) << "cmake_minimum_required(VERSION 3.21)\nproject(Mine LANGUAGES CXX)\n";
    tools::ProjectBuild const alone = tools::HowToBuild(project, prefix);
    Check(alone.hint.empty() && alone.lines.size() == 3 && alone.lines[0] == "cd \"" + project.string() + "\""
            && alone.lines[1]
                == "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"" + prefix.generic_string() + "\""
            && alone.lines[2] == "cmake --build build --config Release",
        "cd, configure with the installation, build: " + alone.Text());
    Check(alone.Text("  ") == "  " + alone.lines[0] + "\n  " + alone.lines[1] + "\n  " + alone.lines[2] + "\n",
        "the lines as a text: one per line, indented, the last one ended too");
    Check(tools::QuotedPath("games(old)/R&D") == "\"games(old)/R&D\"" && tools::QuotedPath("plain") == "\"plain\"",
        "a path is always quoted: bash, PowerShell and cmd read double quotes the same way");
    Check(tools::QuotedPath("a$HOME b") == "'a$HOME b'" && tools::QuotedPath("a`b") == "'a`b'",
        "a path a shell would change between double quotes stands between single ones: " + tools::QuotedPath("a$HOME b"));
    Check(tools::HowToBuild(project / "", {}).lines == LinesToCopy(project.string()),
        "a folder given with its last separator is named without it, an unknown installation by a placeholder");
    fs::create_directories(root / "relative");
    std::ofstream(root / "relative" / "CMakeLists.txt") << "project(Mine)\n";
    fs::path const here = fs::current_path();
    fs::current_path(root);
    std::vector<std::string> const relative = tools::HowToBuild("relative", {}).lines;
    fs::current_path(here);
    Check(relative == LinesToCopy("relative"), "ppokit-new names the folder as it was asked for, not its full path");
}

/** @brief "My Game" is a welcome name: what the project is called then, and when its folder is taken. */
void NamesAsTyped(fs::path const& root)
{
    struct Case final
    {
        char const* typed;
        char const* name;
    };
    for (Case const& example : {Case{"My Game", "my_game"}, Case{"my_game", "my_game"}, Case{"Lander-2D", "lander_2d"},
             Case{"  Space  Race  ", "space_race"}, Case{"2d game", "d_game"}, Case{"__x", "x"}, Case{"pong.v2", "pong_v2"},
             Case{"caf\xC3\xA9 racer!", "caf_racer"}, Case{"a__b_", "a__b_"}, Case{"123", ""}, Case{"", ""},
             Case{"---", ""}})
    {
        std::string const name = tools::ProjectNameFrom(example.typed);
        Check(name == example.name, std::string("'") + example.typed + "' is named '" + example.name + "', not '" + name + "'");
        Check(name.empty() || tools::ValidProjectName(name), "'" + name + "' is a name WriteNewProject accepts");
    }
    Check(!tools::ProjectFolderTaken("lander", root), "a folder that does not exist is free");
    fs::create_directories(root / "lander");
    Check(!tools::ProjectFolderTaken("lander", root), "so is an empty one");
    std::ofstream(root / "lander" / "notes.txt") << "mine\n";
    Check(tools::ProjectFolderTaken("lander", root), "a folder that holds something is taken");
    std::string refused;
    try
    {
        tools::WriteNewProject("lander", root, false, "reach");
    }
    catch (std::runtime_error const& error)
    {
        refused = error.what();
    }
    Check(Has(refused, "already exists and is not empty: nothing written") && FilesOf(root / "lander").size() == 1,
        "and WriteNewProject refuses it, writing nothing: " + refused);
}

/** @brief The value that follows `option` in the arguments of a command; empty when it is not there. */
std::string OptionOf(std::vector<std::string> const& arguments, std::string const& option)
{
    auto const at = std::find(arguments.begin(), arguments.end(), option);
    return at == arguments.end() || std::next(at) == arguments.end() ? std::string() : *std::next(at);
}

/**
 * @brief One training line per project: the one ppokit-new prints is the one of its
 *        README.md, with the updates and the history of the Train of the studio
 *        (project.json), so that the Time machine has snapshots whichever way it was trained.
 */
void CheckOneTrainLine(fs::path const& folder, fs::path const& staged, tools::ProjectTemplate const& known,
    std::string const& name, std::string const& what)
{
    std::string const line = known.TrainCommand(name, false);
    schema::Project const project = schema::LoadProject(folder);
    std::vector<std::string> const& studio = project.program.train->arguments;
    std::string const updates = OptionOf(studio, "--updates");
    std::string const history = OptionOf(studio, "--history-every");
    Check(updates == (known.updates == 0 ? std::string() : std::to_string(known.updates))
            && history == (known.historyEvery == 0 ? std::string() : std::to_string(known.historyEvery)),
        what + ": the Train of the studio has the updates and the history of the template: '" + updates + "' '" + history + "'");
    std::string expected = "ppokit-run train --project .";
    if (!updates.empty()) expected += " --updates " + updates;
    if (known.watchable) expected += " --until-passed " + name + "_validation";
    if (!history.empty()) expected += " --history-every " + history;
    Check(line == expected, what + ": the line to type trains as the studio does: " + line);
    // A project that can be watched keeps the history its Time machine needs.
    Check(known.watchable == !history.empty(), what + ": a history exactly when the project can be watched");
    std::vector<std::string> const readme = LinesOf(FilesOf(folder).at("README.md"));
    Check(LineAt(readme, line) < readme.size(), what + ": the README gives that line");

    // With its curriculum switched on, a training ends with the last stage, not at the first pass of the suite.
    std::string const curriculum = known.TrainCommand(name, true);
    Check(curriculum == "ppokit-run train --project . --until-curriculum"
                            + (history.empty() ? std::string() : " --history-every " + history),
        what + ": with a curriculum the line trains through the stages: " + curriculum);
    std::string const stagedReadme = FilesOf(staged).at("README.md");
    Check(LineAt(LinesOf(stagedReadme), curriculum) < LinesOf(stagedReadme).size() && !Has(stagedReadme, "--until-passed"),
        what + ": and the README of a project created with --curriculum gives that one");
}

/**
 * @brief The project builds from its own folder with the two commands, and still through
 *        add_subdirectory: CMakeLists.txt, README.md and .gitignore say the same.
 */
void CheckBuildsFromItsFolder(fs::path const& folder, std::string const& name, std::string const& what,
    std::string const& sources = "environment.cpp")
{
    std::map<std::string, std::string> const files = FilesOf(folder);
    std::vector<std::string> const lists = LinesOf(files.at("CMakeLists.txt"));
    std::size_t const minimum = LineAt(lists, "cmake_minimum_required(VERSION 3.21)");
    std::size_t const project = LineAt(lists, "project(" + tools::ProjectTypeName(name) + " LANGUAGES CXX)");
    std::size_t const alone = LineAt(lists, "if (PROJECT_IS_TOP_LEVEL)");
    std::size_t const package = LineAt(lists, "    find_package(PPOStudio CONFIG REQUIRED)");
    std::size_t const library = LineAt(lists, "add_library(" + name + "_environment SHARED " + sources + ")");
    Check(minimum < project && project < alone && alone < package && package < library && library < lists.size(),
        what + ": CMakeLists.txt declares its project, finds the installed PPOStudio of any version when built alone, "
               "then builds the environment");
    Check(tools::BuildsAlone(folder / "CMakeLists.txt"), what + ": the studio sees a project that builds alone");
    std::size_t const closed = LineAt(lists, "endif()");
    Check(package < closed && closed < library,
        what + ": through add_subdirectory the folder above still provides PPOStudio");

    // The lines of the shared answer: here for an unknown installation, as this test runs from the build.
    tools::ProjectBuild const build = tools::HowToBuild(folder, {});
    Check(build.lines == LinesToCopy(folder.string()), what + ": the lines to copy are those of its folder");
    std::vector<std::string> const readme = LinesOf(files.at("README.md"));
    std::size_t const configure = LineAt(readme, LinesToCopy({})[1]);
    Check(configure + 1 < readme.size() && readme[configure + 1] == LinesToCopy({})[2],
        what + ": the README gives the two commands, one after the other");
    Check(LineAt(lists, "#   " + LinesToCopy({})[1]) < minimum, what + ": CMakeLists.txt starts with the same commands");
    // Copied by a target of every build, not after a link: a build with nothing to compile restores a missing copy.
    Check(LineAt(lists, "    add_custom_target(" + name + "_libraries ALL") < lists.size()
            && !Has(files.at("CMakeLists.txt"), "POST_BUILD"),
        what + ": every build copies the libraries beside project.json");
    Check(!Has(files.at("README.md"), "add_subdirectory"),
        what + ": the README asks for no CMakeLists.txt written by hand");
    Check(LineAt(LinesOf(files.at(".gitignore")), "build/") < LinesOf(files.at(".gitignore")).size(),
        what + ": the build folder, now inside the project, is ignored by git");
}

/**
 * @brief A new project keeps a BEST: one suite declares "best", the validation suite when the
 *        template has one. It runs during training, since only a campaign of a training promotes
 *        a BEST. Its first criterion is the metric of its first gate, in the direction of that
 *        gate, so that sweeps and tune rank as they did without it.
 */
void CheckKeepsABest(fs::path const& folder, schema::TaskSchema const& task, std::string const& validation, std::string const& what)
{
    std::vector<eval::EvaluationSuite> keeping;
    for (fs::directory_entry const& entry : fs::directory_iterator(folder / "eval"))
    {
        eval::EvaluationSuite suite = eval::LoadEvaluationSuite(entry.path(), task.metrics);
        if (!suite.best.empty())
        {
            keeping.push_back(std::move(suite));
        }
    }
    Check(keeping.size() == 1, what + ": one suite keeps the BEST, not " + std::to_string(keeping.size()));
    if (keeping.size() != 1)
    {
        return;
    }
    eval::EvaluationSuite const& suite = keeping.front();
    Check(suite.everyUpdates != 0, what + ": the suite that keeps the BEST runs while the project trains");
    Check(validation.empty() || suite.name == validation,
        what + ": the validation suite keeps the BEST, not " + suite.name);
    Check(!suite.gates.empty() && suite.best.front().metric == suite.gates.front().metric
            && suite.best.front().higher == (suite.gates.front().comparison == eval::Comparison::GreaterOrEqual),
        what + ": the BEST is ranked first on what the suite asks, " + suite.best.front().metric);
    Check(suite.best.size() == 2 && suite.best.back().metric != suite.best.front().metric,
        what + ": a second criterion separates two agents that are equal on the first");
}

/** @brief The files a watchable template writes besides those of every project. */
void CheckWatchableFiles(fs::path const& folder, std::string const& what)
{
    for (char const* file : {"world.hpp", "visualiser.cpp", "network.layout.json", "eval/validation.json",
             "eval/confirmation.json", "curriculum.json", "task.hpp", "environment.cpp", "CMakeLists.txt", "README.md",
             ".gitignore", "components/README.md"})
    {
        Check(fs::exists(folder / file), what + ": writes " + file);
    }
}

/** @brief Nothing refuses an observation the network has no input for, and it learns nothing from it: the README says so. */
void CheckTellsWhatAnObservationNeeds(std::string const& readme, std::string const& what)
{
    Check(Has(readme, "an input in `network.json`"), what + ": the README tells the whole path of a new observation");
}

void TemplateWritesAProject(fs::path const& root, tools::ProjectTemplate const& known)
{
    std::string const name = "probe_" + known.name;
    std::string const what = "template " + known.name;
    fs::path const folder = tools::WriteNewProject(name, root / known.name, false, known.name);
    schema::Project const project = schema::LoadProject(folder);
    Check(project.name == name && !project.RunsCommonCurriculum(), what + ": project.json loads, curriculum off");
    schema::TaskSchema const task = schema::LoadTaskSchema(folder / "task.json");
    Check(task.name == name, what + ": task.json loads and carries the project's name");
    Check(task.world.has_value() == known.watchable, what + ": a world exactly when it can be watched");
    schema::TrainingPlan const plan = schema::LoadTrainingPlan(folder / "training.json");
    // Studio's Probes page has something to show: a team reads training.json, a single agent the command.
    std::vector<std::string> const& train = project.program.train->arguments;
    bool const byCommand = std::find(train.begin(), train.end(), "--probe-every") != train.end();
    Check(byCommand == (task.maximumAgents == 1) && (plan.probeEvery > 0) != byCommand,
        what + ": training.json loads, the blocks are measured the way its trainer reads");
    for (auto const& [path, text] : FilesOf(folder))
    {
        Check(!Has(text, "@NAME@") && !Has(text, "@TYPE@") && !Has(text, "@CURRICULUM") && !Has(text, "@PREFIX@")
                && !Has(text, "@TRAIN@") && !Has(text, "\r"),
            what + ": " + path + " keeps no placeholder and no carriage return");
    }
    CheckBuildsFromItsFolder(folder, name, what);
    CheckKeepsABest(folder, task, known.ValidationSuite(name), what);
    if (known.watchable)
    {
        CheckWatchableFiles(folder, what);
        Check(Has(FilesOf(folder).at("network.json"), "\"" + name + "_visualiser\"")
                && Has(FilesOf(folder).at("CMakeLists.txt"), "add_library(" + name + "_visualiser MODULE"),
            what + ": network.json names the Visualiseur the project builds");
        Check(Has(FilesOf(folder).at("eval/validation.json"), "\"" + known.ValidationSuite(name) + "\""),
            what + ": the validation suite is named after the project");
        Check(Has(FilesOf(folder).at("environment.cpp"), "static constexpr bool ParallelInstances = true;"),
            what + ": its games, which share nothing, may run on several threads");
    }
    if (known.hasCurriculum)
    {
        fs::path const staged = tools::WriteNewProject(name, root / (known.name + "-staged"), true, known.name);
        Check(schema::LoadProject(staged).RunsCommonCurriculum(), what + ": --curriculum switches its curriculum on");
        CheckOneTrainLine(folder, staged, known, name, what);
    }
    Check(Has(FilesOf(folder).at("README.md"), known.name == tools::DefaultProjectTemplate ? "ppokit-new " + name
                                                                                           : "--template " + known.name),
        what + ": the README says how the project was created");
    CheckTellsWhatAnObservationNeeds(FilesOf(folder).at("README.md"), what);
}

void TeamAndMemoryDeclareWhatTheyTeach(fs::path const& root)
{
    schema::TaskSchema const team = schema::LoadTaskSchema(root / "team" / "probe_team" / "task.json");
    Check(team.maximumAgents == 3 && team.critic.has_value(), "team: three agents and a critic input (MAPPO)");
    std::string const teamNetwork = FilesOf(root / "team" / "probe_team").at("network.json");
    Check(Has(teamNetwork, "\"team_critic\"") && Has(teamNetwork, "entity_encoder")
            && Has(teamNetwork, "masked_attention") && Has(teamNetwork, "masked_pool"),
        "team: a centralized critic, an entity encoder, masked attention and a masked pool");
    std::string const memoryNetwork = FilesOf(root / "memory" / "probe_memory").at("network.json");
    Check(Has(memoryNetwork, "\"type\": \"gru\""), "memory: a gru block");
    Check(Has(FilesOf(root / "memory" / "probe_memory").at("README.md"), "lstm"),
        "memory: the README says lstm is a drop-in");
    std::string const pongTask = FilesOf(root / "pong" / "probe_pong").at("task.json");
    Check(Has(pongTask, "\"categorical\""), "pong: a categorical action");
}

/** @brief The heads of a network and the blocks its inputs are joined in, as the learner reads them. */
void CheckNetworkFits(fs::path const& folder, schema::TaskSchema const& task, std::string const& what)
{
    schema::BlockGraphSchema const graph = schema::LoadBlockGraph(folder / "network.json", task);
    std::set<schema::ActionHead> kinds;
    for (schema::ActionGroup const& group : task.actions) kinds.insert(group.head);
    Check(graph.actor.outputs.size() == kinds.size() && graph.critic.outputs.size() == 1,
        what + ": network.json has one head per kind of action, and a value");
    for (schema::BlockNetworkSpec const* const network : {&graph.actor, &graph.critic})
        Check(network->inputs.size() == task.observation.groups.size()
                && network->blocks.size() == network->inputs.size() + 2 + network->outputs.size(),
            what + ": each network reads every observation, through one trunk");
}

/**
 * @brief The project around a task of one's own: the task byte for byte, files that load and fit it, and in task.cpp
 *        one line to fill in for each thing it names, in its words.
 */
void TaskProjectHoldsTheTask(fs::path const& root)
{
    std::string const what = "a task of one's own";
    fs::path const folder = tools::WriteTaskProject("moon_lander", root, OwnTask);
    std::map<std::string, std::string> const files = FilesOf(folder);
    std::string names;
    for (auto const& [path, text] : files)
    {
        names += path + " ";
        for (char const* const mark : {"@NAME", "@TYPE", "@FIRST", "@ACTIONS", "@REWARDS", "@OBSERVATIONS", "@SOURCES", "@CURRICULUM", "@PREFIX"})
            Check(!Has(text, mark), what + ": " + path + " keeps no " + mark);
        Check(path == "task.json" || !Has(text, "\r"), what + ": " + path + " has the same bytes on every system");
    }
    Check(names == ".gitignore CMakeLists.txt README.md components/README.md environment.cpp eval/validation.json network.json "
                   "project.json task.cpp task.hpp task.json training.json ",
        what + ": the files of the project are " + names);
    Check(files.at("task.json") == OwnTask, what + ": task.json is the text given, byte for byte");

    schema::Project const project = schema::LoadProject(folder);
    Check(project.name == "moon_lander" && project.environmentLibrary == "moon_lander_environment" && project.externalCurriculum.empty(),
        what + ": project.json names the project and its library, and no curriculum");
    schema::TaskSchema const task = schema::LoadTaskSchema(folder / "task.json");
    CheckNetworkFits(folder, task, what);
    Check(files.at("training.json") == FilesOf(tools::WriteNewProject("probe", root, false)).at("training.json"),
        what + ": it learns with the settings of the default template");
    CheckKeepsABest(folder, task, "moon_lander_validation", what);
    CheckBuildsFromItsFolder(folder, "moon_lander", what, "environment.cpp task.cpp");

    std::string const& game = files.at("task.cpp");
    for (char const* const line : {"    seen[At(Slot::ShipX)] = 0.0F;\n", "    seen[At(Slot::Angle)] = 0.0F;\n",
             "    seen[At(Slot::TrunkX)] = 0.0F;\n", "    seen[At(Slot::Class)] = 0.0F;\n", "    seen[At(Slot::Int)] = 0.0F;\n",
             "    rewards[At(Channel::Goal)] = 0.0;\n", "    rewards[At(Channel::FuelUsed)] = 0.0;\n",
             " float const thrust = std::clamp(action[At(Component::Thrust)], -1.0F, 0.5F);\n",
             // Words that the function or C++ has already.
             " float const action_ = std::clamp(action[At(Component::Action)], -1.0F, 0.5F);\n",
             // "tanh" gives a value within the bounds: nothing to clip.
             " float const new_ = action[At(Component::New)];\n",
             " bool const fire = action[At(Component::Fire)] > 0.5F;\n",
             " int const gear = static_cast<int>(action[At(Component::Gear)]); // 0 to 3\n"})
        Check(Count(game, line) == 1, what + ": task.cpp has the line" + line + game);
    Check(Count(game, "Slot::") == 5 && Count(game, "Channel::") == 2 && Count(game, "Component::") == 5,
        what + ": and one line only for each thing the task names");
    Check(Has(game, "namespace lander_game {") && Has(game, "void MoonLanderTask::Reset()")
            && Has(files.at("task.hpp"), "class MoonLanderTask final") && Has(files.at("task.hpp"), "#include \"moon_lander_layout.hpp\"")
            && Has(files.at("environment.cpp"), "PPOKIT_ENVIRONMENT(MoonLanderEnvironment, TaskLayout::Name,"),
        what + ": the C++ is named after the project, in the namespace of the task");
    // The README sends to files that exist, and to the line that trains.
    for (std::string const& line : LinesOf(files.at("README.md")))
        if (line.rfind("| `", 0) == 0)
            Check(files.count(line.substr(3, line.find('`', 3) - 3)) == 1 || line.rfind("| `components/`", 0) == 0
                    || line.rfind("| `checkpoints/`", 0) == 0,
                what + ": the README lists a file that is there: " + line);
    Check(Has(files.at("README.md"), "until you fill in `task.cpp`") && Has(files.at("README.md"), "\nppokit-run train --project .\n"),
        what + ": the README says which file to fill in and how to train");
    CheckTellsWhatAnObservationNeeds(files.at("README.md"), what);
}

/** @brief The smallest tasks and a large one: always a network that fits and a line for each value. */
void TaskProjectsOfEverySize(fs::path const& root)
{
    std::string rays;
    for (int ray = 0; ray < 300; ++ray) rays += (ray == 0 ? "\"ray" : ", \"ray") + std::to_string(ray) + "\"";
    struct Case final
    {
        std::string name;
        std::string values;
        std::string action;
        std::size_t lines;
    };
    for (Case const& example : {Case{"amount", "\"x\"", R"({ "head": "gaussian", "names": ["x"] })", 1},
             Case{"button", "\"x\"", R"({ "head": "bernoulli", "names": ["x"] })", 1},
             Case{"choice", "\"x\"", R"({ "head": "categorical", "names": ["x"], "categories": 2 })", 1},
             Case{"radar", rays, R"({ "head": "bernoulli", "names": ["left", "right"] })", 300}})
    {
        // Without "namespace": the layout then has its own, which the C++ must use too.
        fs::path const folder = tools::WriteTaskProject(example.name, root,
            R"({ "schema": "ppokit.task/1", "name": ")" + example.name + R"(", "observation": { "seen": { "fields": [)" + example.values
                + R"(] } }, "actions": { "x": )" + example.action
                + R"( }, "rewards": { "x": {} }, "metrics": { "success": { "kind": "flag" } } })");
        CheckNetworkFits(folder, schema::LoadTaskSchema(folder / "task.json"), example.name);
        std::map<std::string, std::string> const files = FilesOf(folder);
        Check(Count(files.at("task.cpp"), "seen[At(Slot::") == example.lines, example.name + ": one line for each value the agent sees");
        Check(Has(files.at("task.hpp"), "namespace ppokit::tasks::" + example.name + " {"), example.name + ": the namespace of the layout");
    }
    // A choice may be allowed or not by the observation: all are, until the game says otherwise.
    fs::path const masked = tools::WriteTaskProject("masked", root, R"({ "schema": "ppokit.task/1", "name": "masked",
        "observation": { "seen": { "fields": ["x"] }, "allowed": { "fields": ["left", "right"] } },
        "actions": { "go": { "head": "categorical", "names": ["go"], "categories": 2, "mask": "allowed" } },
        "rewards": { "goal": {} }, "metrics": { "success": { "kind": "flag" } } })");
    std::string const game = FilesOf(masked).at("task.cpp");
    Check(Has(game, "seen[At(Slot::X)] = 0.0F;") && Has(game, "seen[At(Slot::Left)] = 1.0F;") && Has(game, "seen[At(Slot::Right)] = 1.0F;"),
        "the choices of an empty game are all allowed");
}

/** @brief What a project cannot be written around is refused in a few words, and nothing is written. */
void TaskProjectRefusals(fs::path const& root)
{
    struct Case final
    {
        char const* former;
        char const* changed;
        char const* said;
    };
    for (Case const& example : {Case{"\"rewards\": {", "\"reward\": {", "task.json: "},
             Case{"\"angle\"", "\"ShipX\"", "names collide"},
             Case{"{ \"schema\"", "{ \"agents\": { \"min\": 2, \"max\": 2 }, \"schema\"", "cannot have several agents: start from a template instead"},
             Case{"\"metrics\"", "\"world\": { \"ball\": { \"size\": 2 } }, \"metrics\"", "cannot have a world"},
             Case{"\"metrics\"", "\"scenario\": { \"wind\": { \"type\": \"bool\" } }, \"metrics\"", "cannot have scenario parameters"},
             Case{"{ \"fields\": [\"trunk_x\"] }", "{ \"size\": 3 }", "observation.trunk: name its values"},
             Case{"\"success\"", "\"landed\"", "metrics: declare whether an episode was won"},
             Case{"\"flag\"", "\"number\"", "metrics: declare whether an episode was won"},
             // The game holds floats.
             Case{"[-1, 0.5]", "[-1e39, 0.5]", "actions.move.bounds: give two different numbers between -3.4e+38 and 3.4e+38"},
             Case{"[-1, 0.5]", "[0, 1e300]", "actions.move.bounds: give two different numbers between -3.4e+38 and 3.4e+38"},
             Case{"[-1, 0.5]", "[0, 1e-300]", "actions.move.bounds: give two different numbers between -3.4e+38 and 3.4e+38"},
             // Macros of the headers the project includes: its C++ would not compile.
             Case{"\"angle\"", "\"NAN\"", "observation.ship.NAN: 'NAN' is not a valid C++ name, rename it"},
             Case{"\"trunk\": { \"fields\"", "\"EOF\": { \"fields\"", "observation.EOF: 'EOF' is not a valid C++ name"},
             Case{"\"thrust\"", "\"INFINITY\"", "actions.INFINITY: 'INFINITY' is not a valid C++ name"},
             Case{"\"move\"", "\"OVERFLOW\"", "actions.OVERFLOW: 'OVERFLOW' is not a valid C++ name"},
             Case{"\"fuel_used\"", "\"BUFSIZ\"", "rewards.BUFSIZ: 'BUFSIZ' is not a valid C++ name"}})
    {
        std::string task = OwnTask;
        std::size_t const at = task.find(example.former);
        Check(at != std::string::npos, std::string("the task has ") + example.former);
        task.replace(at, std::string(example.former).size(), example.changed);
        std::string const said = RefusalOf([&] { tools::WriteTaskProject("lander", root, task); });
        Check(Has(said, example.said), std::string(example.changed) + " is refused: " + said);
    }
    Check(Has(RefusalOf([&] { tools::WriteTaskProject("Lander", root, OwnTask); }), "not a valid project name"),
        "an invalid name is refused, as for a template");
    Check(Has(RefusalOf([&] { tools::WriteTaskProject("ppokit", root, OwnTask); }), "'ppokit' is the name of the library"),
        "so is the name of the library");
    Check(!fs::exists(root), "a refused project writes nothing");
    fs::create_directories(root / "lander");
    std::ofstream(root / "lander" / "notes.txt") << "mine\n";
    Check(Has(RefusalOf([&] { tools::WriteTaskProject("lander", root, OwnTask); }), "already exists and is not empty: nothing written")
            && FilesOf(root / "lander").size() == 1,
        "a folder that holds something is left as it is");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_scaffold_tests";
    std::error_code removed;
    fs::remove_all(root, removed);
    try
    {
        TemplateList();
        DefaultTemplateIsUnchanged(root);
        Refusals(root);
#if !defined(_WIN32)
        FullDiskLeavesNothing(root / "full_disk");
        LinkToMissingFolderStays(root / "links");
#endif
        LinesToBuild(root / "build_lines");
        NamesAsTyped(root / "names");
        for (tools::ProjectTemplate const& known : tools::ProjectTemplates())
        {
            TemplateWritesAProject(root, known);
        }
        TeamAndMemoryDeclareWhatTheyTeach(root);
        TaskProjectHoldsTheTask(root / "own");
        TaskProjectsOfEverySize(root / "sizes");
        TaskProjectRefusals(root / "refused_tasks");
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, removed);
    if (failures != 0)
    {
        std::cerr << failures << " scaffold check(s) failed\n";
        return 1;
    }
    std::cout << "scaffold checks passed\n";
    return 0;
}
