// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/ppokit_new.cpp
 * @brief ppokit-new: creates a PPOStudio project that already trains, to start from.
 * @details
 * @verbatim
 *   ppokit-new <name> [--into DIR] [--template NAME] [--curriculum]
 *   ppokit-new --list-templates
 * @endverbatim
 * writes DIR/<name>/ (DIR defaults to the current folder) from a template (reach by
 * default: a point that moves to a target); see ppokit/tools/scaffold.hpp.
 */

#include "ppokit/tools/project_build.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void PrintUsage(std::ostream& stream)
{
    stream << "Usage: ppokit-new <name> [--into DIR] [--template NAME] [--curriculum]\n"
              "       ppokit-new --list-templates | --version\n"
              "Creates DIR/<name>/ (DIR defaults to the current folder): a PPOStudio project that\n"
              "already trains, to be changed into your own task. <name> uses lowercase letters,\n"
              "digits and '_', and starts with a letter (e.g. lander, patrol_2d).\n"
              "--template chooses the starting project (reach by default); --list-templates\n"
              "describes them.\n"
              "--curriculum switches on the generated curriculum (stages from easy to hard).\n"
              "Without it Train runs standard training; curriculum.json is still written and\n"
              "can be switched on later (project.json \"curriculumEnabled\", or the studio).\n";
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

/**
 * @brief What to do with the new project: the lines printed after "Created".
 * @details The three lines of step 1 are copied as they are, in bash, PowerShell or cmd: the
 * folder is the one just written, and the installation is the one this program runs from
 * (tools::HowToBuild). The line of step 2 trains the project as its README.md says.
 */
void PrintNextSteps(std::ostream& stream, std::filesystem::path const& folder, std::string const& name,
    ppokit::tools::ProjectTemplate const& chosen, bool curriculum)
{
    std::string targets = name + "_environment";
    if (chosen.watchable)
    {
        targets += " and " + name + "_visualiser";
    }
    ppokit::tools::ProjectBuild const build = ppokit::tools::HowToBuild(folder, ppokit::tools::InstalledPrefix());
    stream << "Next:\n"
           << "  1. build it once (it builds " << targets << "):\n"
           << build.Text("       ")
           << "  2. open the folder in ppokit-studio: Train, Evaluate, Play\n"
           << "     or stay in the terminal:\n"
           << "       " << chosen.TrainCommand(name, curriculum) << "\n"
           << "See " << (folder / "README.md").generic_string() << " to make it your own task.\n";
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
    std::string const name = argv[1];
    std::filesystem::path into = ".";
    std::string projectTemplate = ppokit::tools::DefaultProjectTemplate;
    bool enableCurriculum = false;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--into" && index + 1 < argc)
        {
            into = argv[++index];
            continue;
        }
        if (argument == "--template" && index + 1 < argc)
        {
            projectTemplate = argv[++index];
            continue;
        }
        if (argument == "--curriculum")
        {
            enableCurriculum = true;
            continue;
        }
        std::cerr << "ppokit-new: unknown argument '" << argument << "'\n";
        PrintUsage(std::cerr);
        return 2;
    }
    try
    {
        // "my_game", not "./my_game": the name to type after cd.
        std::filesystem::path const folder =
            ppokit::tools::WriteNewProject(name, into, enableCurriculum, projectTemplate).lexically_normal();
        std::cout << "Created " << folder.string() << ".\n";
        PrintNextSteps(std::cout, folder, name, *ppokit::tools::FindProjectTemplate(projectTemplate), enableCurriculum);
    }
    catch (std::invalid_argument const& error)
    {
        std::cerr << "ppokit-new: " << error.what() << '\n';
        PrintUsage(std::cerr);
        return 2;
    }
    catch (std::exception const& error)
    {
        std::cerr << "ppokit-new: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
