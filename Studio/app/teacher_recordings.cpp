// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The recordings of a teacher a project has to copy: when their folder is read again.
 */
#include "teacher_recordings.hpp"

#include <utility>

namespace ppokit::studio {
namespace {

/** @brief Time between two looks at the folder of the demonstrations. */
constexpr auto DemonstrationsPeriod = std::chrono::seconds(1);

} // namespace

editor::DemonstrationSummary const& TeacherRecordings::Read(std::filesystem::path const& project, schema::TaskSchema const& task,
    std::string const& taskText, std::size_t every, bool recording)
{
    auto const now = std::chrono::steady_clock::now();
    std::string const wanted = std::to_string(every) + "\n" + taskText + "\n";
    bool const sameQuestion = readFrom_.compare(0, wanted.size(), wanted) == 0;
    if (readAt_ && sameQuestion && (recording || now - *readAt_ < DemonstrationsPeriod)) return summary_;
    readAt_ = now;
    std::string from = wanted + editor::DemonstrationStamp(project);
    if (from == readFrom_) return summary_;
    readFrom_ = std::move(from);
    summary_ = editor::ReadDemonstrations(project, task, every);
    return summary_;
}

} // namespace ppokit::studio
