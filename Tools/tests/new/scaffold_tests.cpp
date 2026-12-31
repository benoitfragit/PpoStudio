// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/scaffold_tests.cpp
 * @brief The templates of ppokit-new (tools::WriteNewProject): the list, the default one
 *        that writes what it always wrote, and for each template a project whose files load
 *        (project.json, task.json, network.json, training.json, the evaluation suites) and
 *        carry the project's name everywhere.
 * @details The files of each template are compared byte for byte with tests/scaffold/ by the
 * PPOKitScaffold tests; whether a template learns is measured by real trainings. That the
 * commands build each template from its own folder is checked against an installation by the
 * PPOKitScaffoldBuildsAlone tests.
 */
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "ppokit/tools/project_build.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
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
        for (std::string const kind : {"reach", "pong"})
        {
            try
            {
                tools::WriteNewProject("lander", root / place, false, kind);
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
void CheckBuildsFromItsFolder(fs::path const& folder, std::string const& name, std::string const& what)
{
    std::map<std::string, std::string> const files = FilesOf(folder);
    std::vector<std::string> const lists = LinesOf(files.at("CMakeLists.txt"));
    std::size_t const minimum = LineAt(lists, "cmake_minimum_required(VERSION 3.21)");
    std::size_t const project = LineAt(lists, "project(" + tools::ProjectTypeName(name) + " LANGUAGES CXX)");
    std::size_t const alone = LineAt(lists, "if (PROJECT_IS_TOP_LEVEL)");
    std::size_t const package = LineAt(lists, "    find_package(PPOStudio CONFIG REQUIRED)");
    std::size_t const library = LineAt(lists, "add_library(" + name + "_environment SHARED environment.cpp)");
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
void CheckKeepsABest(fs::path const& folder, schema::TaskSchema const& task, tools::ProjectTemplate const& known,
    std::string const& name, std::string const& what)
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
    Check(!known.watchable || suite.name == known.ValidationSuite(name),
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
    CheckKeepsABest(folder, task, known, name, what);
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
#endif
        LinesToBuild(root / "build_lines");
        NamesAsTyped(root / "names");
        for (tools::ProjectTemplate const& known : tools::ProjectTemplates())
        {
            TemplateWritesAProject(root, known);
        }
        TeamAndMemoryDeclareWhatTheyTeach(root);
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
