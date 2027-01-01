// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief ppokit-new: creates a PPOStudio project, from a template that already trains or around a task of one's own.
 * @details
 * @verbatim
 *   ppokit-new <name> [--into DIR] [--template NAME] [--curriculum]
 *   ppokit-new <name> [--into DIR] --task FILE
 *   ppokit-new --list-templates
 * @endverbatim
 * writes DIR/<name>/ (DIR defaults to the current folder) from a template (reach by
 * default: a point that moves to a target), or around the task.json given; see ppokit/tools/scaffold.hpp.
 */

#include "ppokit/schema/task_schema.hpp"
#include "ppokit/tools/project_build.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

void PrintUsage(std::ostream& stream)
{
    stream << "Usage: ppokit-new <name> [--into DIR] [--template NAME] [--curriculum]\n"
              "       ppokit-new <name> [--into DIR] --task FILE\n"
              "       ppokit-new --list-templates | --version\n"
              "Creates DIR/<name>/ (DIR defaults to the current folder): a PPOStudio project that\n"
              "already trains, to be changed into your own task. <name> uses lowercase letters,\n"
              "digits and '_', and starts with a letter (e.g. lander, patrol_2d).\n"
              "--template chooses the starting project (reach by default); --list-templates\n"
              "describes them.\n"
              "--task starts from your own task.json instead: the project builds and trains, and\n"
              "its game, task.cpp, is left empty, with one line to fill in for each thing FILE names.\n"
              "--curriculum switches on the generated curriculum (stages from easy to hard).\n"
              "Without it Train runs standard training; curriculum.json is still written and\n"
              "can be switched on later (project.json \"curriculumEnabled\", or the studio).\n";
}

/** @brief After an error of the command line: one line, so that what is wrong stays the last thing read. */
void PointToHelp()
{
    std::cerr << "Every option: ppokit-new --help\n";
}

/** @brief One line per template: its name, what it teaches and what it is. */
void PrintTemplates(std::ostream& stream)
{
    for (ppokit::tools::ProjectTemplate const& known : ppokit::tools::ProjectTemplates())
    {
        bool const isDefault = known.name == ppokit::tools::DefaultProjectTemplate;
        stream << known.name << (isDefault ? " (default)" : "") << "\n"
               << "    " << known.teaches << (known.watchable ? "; can be watched in ppokit-viewer" : "") << "\n"
               << "    " << known.summary << "\n";
    }
}

/** @brief What was asked of the command line. */
struct Request final
{
    std::string name;
    std::filesystem::path into = ".";
    /** @brief The template, when one is named: the default one otherwise. */
    std::optional<std::string> projectTemplate;
    bool curriculum = false;
    /** @brief The task.json to start from, when one is given: a template otherwise. */
    std::optional<std::filesystem::path> task;
};

/** @brief Reads the arguments that follow the program. @return False, once said why, when one is not known. */
bool Read(int argc, char** argv, Request& request)
{
    request.name = argv[1];
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        bool const hasValue = index + 1 < argc;
        if (argument == "--into" && hasValue) request.into = argv[++index];
        else if (argument == "--template" && hasValue) request.projectTemplate = argv[++index];
        else if (argument == "--task" && hasValue) request.task = argv[++index];
        else if (argument == "--curriculum") request.curriculum = true;
        else
        {
            std::cerr << "ppokit-new: unknown argument '" << argument << "'\n";
            return false;
        }
    }
    if (request.task && request.task->empty())
    {
        std::cerr << "ppokit-new: --task needs the path of your task.json\n";
        return false;
    }
    if (request.task && (request.projectTemplate || request.curriculum))
    {
        std::cerr << "ppokit-new: --task starts from your own task: it takes no "
                  << (request.projectTemplate ? "--template" : "--curriculum") << "\n";
        return false;
    }
    return true;
}

/** @brief What the lines printed after "Created" say of the project that was written. */
struct Created final
{
    std::filesystem::path folder;
    /** @brief The libraries its build makes: "lander_environment". */
    std::string targets;
    /** @brief The line that trains it, as its README.md says. */
    std::string train;
    /** @brief The file to fill in before it is worth training; empty when it already plays. */
    std::string toWrite;
};

/** @brief Writes the project `request` names around the task.json `task`. @throws schema::SchemaError naming that file. */
Created FromTask(Request const& request, std::filesystem::path const& task)
{
    // Read once: a pipe has nothing left to give the second time.
    std::ifstream file(task, std::ios::binary);
    if (!file) throw ppokit::schema::SchemaError(task.string() + ": cannot open the file");
    std::string const text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    (void)ppokit::schema::ParseTaskSchema(text, task.filename().string());
    return {ppokit::tools::WriteTaskProject(request.name, request.into, text), request.name + "_environment",
        "ppokit-run train --project .", "task.cpp"};
}

/** @brief Writes the project of a template. */
Created FromTemplate(Request const& request)
{
    std::string const name = request.projectTemplate.value_or(ppokit::tools::DefaultProjectTemplate);
    std::filesystem::path const folder = ppokit::tools::WriteNewProject(request.name, request.into, request.curriculum, name);
    ppokit::tools::ProjectTemplate const& chosen = *ppokit::tools::FindProjectTemplate(name);
    std::string targets = request.name + "_environment";
    if (chosen.watchable)
    {
        targets += " and " + request.name + "_visualiser";
    }
    return {folder, targets, chosen.TrainCommand(request.name, request.curriculum), {}};
}

/**
 * @brief What to do with the new project: the lines printed after "Created".
 * @details The three lines of the build are copied as they are, in bash, PowerShell or cmd: the
 * folder is the one just written, and the installation is the one this program runs from
 * (tools::HowToBuild). The line that trains the project is the one of its README.md.
 */
void PrintNextSteps(std::ostream& stream, Created const& created)
{
    // "my_game", not "./my_game": the name to type after cd.
    std::filesystem::path const folder = created.folder.lexically_normal();
    ppokit::tools::ProjectBuild const build = ppokit::tools::HowToBuild(folder, ppokit::tools::InstalledPrefix());
    std::string const readme = (folder / "README.md").generic_string();
    int step = 0;
    stream << "Created " << folder.string() << ".\nNext:\n";
    if (!created.toWrite.empty())
    {
        stream << "  " << ++step << ". write the game: fill in " << (folder / created.toWrite).generic_string() << "\n";
    }
    stream << "  " << ++step << ". build it once (it builds " << created.targets << "):\n"
           << build.Text("       ");
    stream << "  " << ++step << ". open the folder in ppokit-studio: Train, Evaluate, Play\n"
           << "     or stay in the terminal:\n"
           << "       " << created.train << "\n"
           << "See " << readme << (created.toWrite.empty() ? " to make it your own task.\n" : " for each of these steps.\n");
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "help")
    {
        PrintUsage(argc < 2 ? std::cerr : std::cout);
        return argc < 2 ? 2 : 0;
    }
    if (std::string(argv[1]) == "--version")
    {
        std::cout << "ppokit-new " PPOSTUDIO_VERSION "\n";
        return 0;
    }
    if (std::string(argv[1]) == "--list-templates")
    {
        PrintTemplates(std::cout);
        return 0;
    }
    Request request;
    if (!Read(argc, argv, request))
    {
        PointToHelp();
        return 2;
    }
    try
    {
        PrintNextSteps(std::cout, request.task ? FromTask(request, *request.task) : FromTemplate(request));
    }
    catch (std::invalid_argument const& error)
    {
        std::cerr << "ppokit-new: " << error.what() << '\n';
        PointToHelp();
        return 2;
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-new: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
