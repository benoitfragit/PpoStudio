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

/** @brief The two commands to copy, the installation they name, and which CMakeLists.txt they build. */
void CommandsToCopy(fs::path const& root)
{
    tools::BuildCommands const unknown = tools::ProjectBuildCommands({});
    Check(unknown.configure
            == "cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=\"<where PPOStudio is installed>\""
            && unknown.build == "cmake --build build --config Release",
        "the two commands, with a placeholder for an unknown installation: " + unknown.configure + " / " + unknown.build);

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
    std::string const known = tools::ProjectBuildCommands(prefix).configure;
    Check(Has(known, "-DCMAKE_PREFIX_PATH=\"" + prefix.generic_string() + "\"") && !Has(known, "\\"),
        "a known installation is named, quoted, with forward slashes: " + known);

    // What the studio reads to give these commands: a line that starts with project(.
    fs::path const lists = root / "CMakeLists.txt";
    std::ofstream(lists) << "# project(Commented)\nif (TOP)\n    project(Indented)\nendif()\nadd_library(x SHARED x.cpp)\n";
    Check(!tools::BuildsAlone(lists) && !tools::BuildsAlone(root / "missing.txt"),
        "a CMakeLists.txt without its own project (an older ppokit-new) does not build alone");
    std::ofstream(lists) << "cmake_minimum_required(VERSION 3.21)\nproject(Mine LANGUAGES CXX)\n";
    Check(tools::BuildsAlone(lists), "a CMakeLists.txt that declares its project builds alone");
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
    std::size_t const package = LineAt(lists, "    find_package(PPOStudio " PPOSTUDIO_SDK_VERSION " CONFIG REQUIRED)");
    std::size_t const library = LineAt(lists, "add_library(" + name + "_environment SHARED environment.cpp)");
    Check(minimum < project && project < alone && alone < package && package < library && library < lists.size(),
        what + ": CMakeLists.txt declares its project, finds the PPOStudio that wrote it when built alone, "
               "then builds the environment");
    Check(tools::BuildsAlone(folder / "CMakeLists.txt"), what + ": the studio sees a project that builds alone");
    std::size_t const closed = LineAt(lists, "endif()");
    Check(package < closed && closed < library,
        what + ": through add_subdirectory the folder above still provides PPOStudio");

    tools::BuildCommands const commands = tools::ProjectBuildCommands({});
    std::vector<std::string> const readme = LinesOf(files.at("README.md"));
    std::size_t const configure = LineAt(readme, commands.configure);
    Check(configure + 1 < readme.size() && readme[configure + 1] == commands.build,
        what + ": the README gives the two commands, one after the other");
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
        Check(!Has(text, "@NAME@") && !Has(text, "@TYPE@") && !Has(text, "@CURRICULUM") && !Has(text, "\r"),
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
    }
    if (known.hasCurriculum)
    {
        fs::path const staged = tools::WriteNewProject(name, root / (known.name + "-staged"), true, known.name);
        Check(schema::LoadProject(staged).RunsCommonCurriculum(), what + ": --curriculum switches its curriculum on");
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
        CommandsToCopy(root / "build_commands");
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
