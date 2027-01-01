// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The recordings of a teacher a project has to copy, read again when its files change.
 */
#pragma once

#include "ppokit/editor/imitation_progress.hpp"

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace ppokit::schema {
struct TaskSchema;
}

namespace ppokit::studio {

class TeacherRecordings final
{
public:
    /**
     * @brief What the folder of the demonstrations holds for this task.
     * @param taskText The text of task.json.
     * @param every One episode kept aside out of these (the setting of the imitation).
     * @param recording A teacher is being recorded: the folder is not read before it ends.
     */
    editor::DemonstrationSummary const& Read(std::filesystem::path const& project, schema::TaskSchema const& task,
        std::string const& taskText, std::size_t every, bool recording);
    /** @brief Looks at the folder again at the next Read, without waiting. */
    void ReadSoon() noexcept { readAt_.reset(); }

private:
    /** @brief The demonstrations as last read, and what they were read from. */
    editor::DemonstrationSummary summary_;
    std::string readFrom_;
    std::optional<std::chrono::steady_clock::time_point> readAt_;
};

} // namespace ppokit::studio
