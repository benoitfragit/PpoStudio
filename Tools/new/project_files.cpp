// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The files of a new project: written whole, or not at all (documented in the header).
 */
#include "project_files.hpp"

#include "ppokit/tools/project_build.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <system_error>

namespace ppokit::tools::detail {
namespace {

/** @brief Undoes a project that could not be written whole: its files, then the folders they leave empty. */
void RemoveWritten(std::filesystem::path const& folder, std::vector<std::filesystem::path> const& files, bool keepFolder)
{
    std::error_code ignored;
    for (std::filesystem::path const& file : files)
    {
        std::filesystem::remove(file, ignored);
    }
    for (std::filesystem::path const& file : files)
    {
        // Only empty folders go: remove() refuses the others.
        for (std::filesystem::path parent = file.parent_path(); parent != folder && parent.has_relative_path();
             parent = parent.parent_path())
        {
            std::filesystem::remove(parent, ignored);
        }
    }
    if (!keepFolder)
    {
        std::filesystem::remove(folder, ignored);
    }
}

/** @brief `text` without carriage returns: a template checked out with CRLF writes the same bytes. */
std::string WithoutCarriageReturns(std::string text)
{
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
}

} // namespace

void RequireProjectName(std::string const& name)
{
    if (!ValidProjectName(name))
    {
        throw std::invalid_argument("'" + name + "' is not a valid project name: use lowercase letters, digits and "
                                    "'_', starting with a letter (e.g. lander, patrol_2d)");
    }
    if (ReservedProjectName(name))
    {
        throw std::invalid_argument("'" + name + "' is the name of the library: choose another one");
    }
}

std::string Replace(std::string text, std::string const& placeholder, std::string const& value)
{
    for (std::size_t at = text.find(placeholder); at != std::string::npos; at = text.find(placeholder, at + value.size()))
    {
        text.replace(at, placeholder.size(), value);
    }
    return text;
}

std::string Filled(std::string text, std::string const& name)
{
    text = Replace(Replace(WithoutCarriageReturns(std::move(text)), "@NAME@", name), "@TYPE@", ProjectTypeName(name));
    return LinesForThisInstallation(Replace(std::move(text), "@PREFIX@", PrefixText(InstalledPrefix())));
}

std::filesystem::path WriteProjectFiles(std::string const& name, std::filesystem::path const& into,
    std::vector<ProjectFile> const& files)
{
    std::filesystem::path const folder = into / name;
    if (ProjectFolderTaken(name, into))
    {
        throw std::runtime_error(folder.string() + " already exists and is not empty: nothing written");
    }
    std::error_code error;
    // A link counts even when its folder is away: it is not ours to remove.
    bool const hadFolder = std::filesystem::exists(std::filesystem::symlink_status(folder, error));
    std::vector<std::filesystem::path> written;
    try
    {
        for (ProjectFile const& file : files)
        {
            std::filesystem::path const path = folder / file.path;
            std::filesystem::create_directories(path.parent_path(), error);
            written.push_back(path);
            // Binary mode: the same bytes on every platform (the committed example is compared to them).
            std::ofstream stream(path, std::ios::binary);
            stream << file.text;
            // A full disk may only show when the last bytes leave the buffer.
            stream.close();
            if (!stream)
            {
                throw std::runtime_error("cannot write " + path.string()
                    + ": no project was created; check the free space and the permissions of the folder");
            }
        }
    }
    catch (...)
    {
        RemoveWritten(folder, written, hadFolder);
        throw;
    }
    return folder;
}

} // namespace ppokit::tools::detail
