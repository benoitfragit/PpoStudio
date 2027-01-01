// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The compiled library of the environment of a project: where it is, its contract, how it is built again.
 */
#include "compiled_environment.hpp"

#include "ppokit/schema/task_schema.hpp"

#include <system_error>

namespace ppokit::studio {

std::filesystem::path CompiledEnvironment::Library() const
{
    if (project_.environmentLibrary.empty()) return {};
    std::filesystem::path library = schema::FindLibrary(project_, project_.environmentLibrary, programs_);
    // A Python file reads task.json when it starts: there is nothing to build.
    return library.extension() == ".py" ? std::filesystem::path() : library;
}

void CompiledEnvironment::NoteContract(std::optional<schema::TaskSchema> const& task)
{
    std::filesystem::path const library = Library();
    if (library.empty() || !task) return;
    std::error_code error;
    std::filesystem::file_time_type const builtAt = std::filesystem::last_write_time(library, error);
    // Changed twice without a build between: the library still has the first contract.
    if (error || builtAt_ == builtAt) return;
    builtAt_ = builtAt;
    contract_ = schema::SemanticHash(*task);
}

bool CompiledEnvironment::Outdated(std::optional<schema::TaskSchema> const& task) const
{
    if (!builtAt_ || !task || schema::SemanticHash(*task) == contract_) return false;
    std::filesystem::path const library = Library();
    std::error_code error;
    return !library.empty() && std::filesystem::last_write_time(library, error) == *builtAt_ && !error;
}

std::string CompiledEnvironment::RebuildCommand() const
{
    std::filesystem::path folder = Library().parent_path();
    while (!folder.empty() && folder != folder.parent_path())
    {
        std::error_code error;
        if (std::filesystem::exists(folder / "CMakeCache.txt", error))
        {
            std::filesystem::path const relative = folder.lexically_relative(project_.root);
            bool const inside = !relative.empty() && *relative.begin() != "..";
            return "cmake --build \"" + (inside ? relative : folder).generic_u8string() + "\" --config Release";
        }
        folder = folder.parent_path();
    }
    return "cmake --build build --config Release";
}

} // namespace ppokit::studio
