/**
 * @file pong_demo.cpp
 * @brief Writes the folder of the one-click Pong demo.
 */
#include "pong_demo.hpp"

// The files of the demo, embedded at build time (Studio/CMakeLists.txt).
#include "pong_demo_files.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/project.hpp"

#include <algorithm>
#include <exception>
#include <fstream>
#include <iterator>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;

/** @brief One file of the project: its path in the folder and its text. */
struct DemoFile final
{
    char const* path;
    char const* text;
};

constexpr char TaskFile[] = "task.json";
/** @brief project.json is last: a folder left half written by a full disk is not a project yet. */
constexpr DemoFile Files[] = {
    {TaskFile, pong_demo::TaskJson},
    {"network.json", pong_demo::NetworkJson},
    {"training.json", pong_demo::TrainingJson},
    {"eval/validation.json", pong_demo::ValidationJson},
    {"eval/confirmation.json", pong_demo::ConfirmationJson},
    {"project.json", pong_demo::ProjectJson},
};

void WriteText(fs::path const& path, std::string text)
{
    // A checkout with CRLF writes the same bytes.
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    fs::create_directories(path.parent_path());
    artifacts::WriteFileAtomically(path, [&text](std::ostream& stream) { stream << text; },
        artifacts::AtomicWriteOptions::Binary(), "Pong demo");
}

bool SameFile(fs::path const& left, fs::path const& right)
{
    std::error_code error;
    if (!fs::is_regular_file(right, error) || fs::file_size(left, error) != fs::file_size(right, error))
    {
        return false;
    }
    std::ifstream first(left, std::ios::binary);
    std::ifstream second(right, std::ios::binary);
    return std::equal(std::istreambuf_iterator<char>(first), std::istreambuf_iterator<char>(),
        std::istreambuf_iterator<char>(second), std::istreambuf_iterator<char>());
}

/** @brief Copies a library beside project.json, in one step, unless the same one is there. */
void CopyLibrary(fs::path const& library, fs::path const& folder)
{
    fs::path const target = folder / library.filename();
    if (SameFile(library, target))
    {
        return;
    }
    fs::path temporary = target;
    temporary += ".new";
    try
    {
        fs::copy_file(library, temporary, fs::copy_options::overwrite_existing);
        fs::rename(temporary, target);
    }
    catch (fs::filesystem_error const&)
    {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        // Windows does not replace a library in use.
        throw std::runtime_error(target.filename().u8string() + " cannot be replaced: close the other windows of the demo.");
    }
}

/** @brief The demo is looked for, then created, under these names: pong_demo, pong_demo_2 ... pong_demo_99. */
constexpr int LastDemoNumber = 99;
constexpr char ProjectFile[] = "project.json";
constexpr char DemoEnvironment[] = "pong_environment";
constexpr char DemoNetwork[] = "ppokit_graph_network";

std::string DemoName(int number)
{
    return number == 1 ? std::string(PongDemoName) : PongDemoName + ("_" + std::to_string(number));
}

/**
 * @brief Whether `folder` is a demo PreparePongDemo wrote: its project.json has the name of the
 *        demo and the libraries of Pong, which no project created with a template has.
 * @details Reads only. Anything else, a project.json that does not read included, is not a demo.
 */
bool IsDemo(fs::path const& folder)
{
    std::error_code error;
    if (!fs::is_regular_file(folder / ProjectFile, error))
    {
        return false;
    }
    try
    {
        schema::Project const project = schema::LoadProject(folder);
        return (project.name == PongDemoName || project.name == folder.filename().u8string())
            && project.environmentLibrary == DemoEnvironment && project.networkLibrary == DemoNetwork
            && project.externalCurriculum.empty();
    }
    catch (std::exception const&)
    {
        return false;
    }
}

/** @brief Whether nothing is there to protect: no entry of that name, or an empty folder. Reads only. */
bool IsFree(fs::path const& folder)
{
    std::error_code error;
    fs::file_status const status = fs::symlink_status(folder, error);
    if (status.type() == fs::file_type::not_found)
    {
        return true;
    }
    return fs::is_directory(status) && fs::is_empty(folder, error) && !error;
}

/**
 * @brief Where the demo goes: the first folder that is a demo already, else the first free one.
 * @details Nothing is written. A folder of the name that holds anything else is never chosen.
 */
PongDemo ChooseFolder(fs::path const& projects)
{
    fs::path const usual = projects / PongDemoName;
    fs::path free;
    fs::path chosen;
    for (int number = 1; number <= LastDemoNumber && chosen.empty(); ++number)
    {
        fs::path const folder = projects / DemoName(number);
        if (IsDemo(folder))
        {
            chosen = folder;
        }
        else if (free.empty() && IsFree(folder))
        {
            free = folder;
        }
    }
    if (chosen.empty())
    {
        chosen = free;
    }
    if (chosen.empty())
    {
        throw std::runtime_error("The demo cannot be written in " + projects.u8string() + ": the folders "
            + DemoName(1) + " to " + DemoName(LastDemoNumber) + " all hold something else.");
    }
    PongDemo demo{chosen};
    if (chosen != usual && !IsFree(usual))
    {
        demo.avoided = usual;
    }
    return demo;
}

/** @brief project.json of the demo, named after its folder. */
std::string ProjectText(fs::path const& folder)
{
    std::string text = pong_demo::ProjectJson;
    std::string const name = std::string("\"") + PongDemoName + "\"";
    if (std::size_t const at = text.find(name); at != std::string::npos)
    {
        text.replace(at, name.size(), "\"" + folder.filename().u8string() + "\"");
    }
    return text;
}

/** @brief Keeps a file about to be replaced under a free name: NAME.before-update, then -2, -3... */
void KeepCopy(fs::path const& path)
{
    fs::path copy = path;
    copy += ".before-update";
    for (int number = 2; fs::exists(copy); ++number)
    {
        copy = path;
        copy += ".before-update-" + std::to_string(number);
    }
    fs::copy_file(path, copy);
}

} // namespace

std::optional<PongLibraries> FindPongLibraries(fs::path const& installed, std::vector<fs::path> const& programs)
{
    schema::Project example;
    example.root = installed;
    PongLibraries const libraries{schema::FindLibrary(example, "pong_environment", programs),
        schema::FindLibrary(example, "pong_visualiser", programs),
        schema::FindLibrary(example, "ppokit_graph_network", programs)};
    if (libraries.environment.empty() || libraries.visualiser.empty() || libraries.network.empty())
    {
        return std::nullopt;
    }
    return libraries;
}

PongDemo PreparePongDemo(fs::path const& projects, PongLibraries const& libraries)
{
    if (projects.empty())
    {
        throw std::runtime_error("The demo needs a home folder to be written in, and this account has none.");
    }
    // Before anything is written, the lock included: a project of the user is never touched.
    PongDemo demo = ChooseFolder(projects);
    try
    {
        fs::path const checkpoints = demo.folder / "checkpoints";
        fs::create_directories(checkpoints);
        // Held while the files change: a training that starts elsewhere waits for the next click.
        runtime::WriterLock const writer({checkpoints / "generation.json"});
        fs::path const environment = demo.folder / libraries.environment.filename();
        bool const updated = fs::exists(environment) && !SameFile(libraries.environment, environment);
        CopyLibrary(libraries.visualiser, demo.folder);
        CopyLibrary(libraries.network, demo.folder);
        for (DemoFile const& file : Files)
        {
            fs::path const path = demo.folder / file.path;
            bool const exists = fs::exists(path);
            bool const outdated = exists && updated && std::string_view(file.path) == TaskFile;
            if (outdated) KeepCopy(path);
            if (!exists || outdated)
            {
                WriteText(path, std::string_view(file.path) == ProjectFile ? ProjectText(demo.folder) : std::string(file.text));
            }
        }
        // Last: until it is there, the next click does all of this again.
        CopyLibrary(libraries.environment, demo.folder);
    }
    catch (runtime::WriterLockHeld const&)
    {
        demo.busy = true;
    }
    catch (std::exception const& error)
    {
        throw std::runtime_error("The demo cannot be written in " + demo.folder.u8string() + ": " + error.what());
    }
    return demo;
}

} // namespace ppokit::studio
