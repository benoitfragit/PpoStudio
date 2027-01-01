// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The compiled library of the environment of a project, and whether it still has the actions of task.json.
 */
#pragma once

#include "ppokit/schema/project.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::schema {
struct TaskSchema;
}

namespace ppokit::studio {

class CompiledEnvironment final
{
public:
    /** @brief Both are read each time: they belong to the window, which takes them again when project.json changes. */
    CompiledEnvironment(schema::Project const& project, std::vector<std::filesystem::path> const& programs) noexcept
        : project_(project), programs_(programs) {}

    /** @brief The compiled library of the environment; empty for a Python file or before the first build. */
    std::filesystem::path Library() const;
    /** @brief Remembers the contract the environment was compiled with, before task.json changes. */
    void NoteContract(std::optional<schema::TaskSchema> const& task);
    /** @brief Whether the library still has the contract noted, and `task` another one. */
    bool Outdated(std::optional<schema::TaskSchema> const& task) const;
    /** @brief The command that builds the environment again, with the folder it was built in when it is known. */
    std::string RebuildCommand() const;

private:
    schema::Project const& project_;
    std::vector<std::filesystem::path> const& programs_;
    /** @brief The contract the environment was compiled with, and when; unset while nothing was changed here. */
    std::uint64_t contract_ = 0;
    std::optional<std::filesystem::file_time_type> builtAt_;
};

} // namespace ppokit::studio
