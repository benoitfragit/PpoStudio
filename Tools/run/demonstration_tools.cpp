// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file demonstration_tools.cpp
 * @brief The files of demonstrations/: writing a recording, telling what they hold.
 */
#include "demonstration_tools.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

constexpr char RecordingSchema[] = "ppokit.demonstrations/1";

fs::path OriginFile(fs::path file) { return file.replace_extension(".json"); }

std::string Counted(std::size_t count, char const* one, char const* several)
{
    return std::to_string(count) + " " + (count == 1 ? one : several);
}

} // namespace

fs::path RecordingPath(schema::Project const& project, std::string const& name)
{
    bool const plain = !name.empty() && std::all_of(name.begin(), name.end(), [](unsigned char character) {
        return (character >= '0' && character <= '9') || (character >= 'a' && character <= 'z')
            || (character >= 'A' && character <= 'Z') || character == '_' || character == '-';
    });
    if (!plain) throw std::runtime_error("--name takes letters, digits, - and _: '" + name + "'");
    return project.root / demonstrations::FolderName / (name + ".csv");
}

void RequireRecording(fs::path const& file)
{
    if (fs::exists(file) && !fs::exists(OriginFile(file)))
    {
        throw std::runtime_error(file.string() + " was not recorded by ppokit-run, so it is not replaced: give another "
                                                 "--name, or move it");
    }
}

void SaveRecording(fs::path const& file, demonstrations::Recorder const& lines, schema::TaskSchema const& task,
    RecordingOrigin const& origin)
{
    fs::create_directories(file.parent_path());
    std::ostringstream contract;
    contract << std::hex << std::setw(16) << std::setfill('0') << schema::SemanticHash(task);
    nlohmann::ordered_json const about = {{"schema", RecordingSchema}, {"task", task.name}, {"task_hash", contract.str()},
        {"source", origin.source}, {"source_sha256", origin.sha256}, {"seed", origin.seed}, {"episodes", origin.episodes},
        {"lines", lines.Lines()}, {"mean_return", origin.meanReturn}, {"created", artifacts::UtcNow()}};
    // The origin first: a file of lines alone would be taken for one of the user's.
    artifacts::WriteFileAtomically(
        OriginFile(file), [&](std::ostream& out) { out << about.dump(2) << '\n'; }, artifacts::AtomicWriteOptions{},
        "origin of the demonstrations");
    artifacts::WriteFileAtomically(
        file, [&](std::ostream& out) { out << lines.Text(); }, artifacts::AtomicWriteOptions{}, "demonstrations");
}

void PrintDemonstrations(std::ostream& stream, demonstrations::Demonstrations const& lines, schema::TaskSchema const& task)
{
    for (demonstrations::File const& file : lines.Files())
    {
        stream << "  " << file.path.filename().string() << ": " << Counted(file.episodes, "episode", "episodes") << ", "
               << Counted(file.lines, "decision", "decisions");
        if (!file.ignored.empty())
        {
            stream << " (columns not used:";
            for (std::string const& name : file.ignored) stream << ' ' << name;
            stream << ')';
        }
        stream << '\n';
    }
    for (demonstrations::ChoiceShare const& share : demonstrations::CountChoices(lines, task))
    {
        std::size_t total = 0;
        for (std::size_t const count : share.counts) total += count;
        if (total == 0) continue;
        stream << "  " << share.name << ":";
        for (std::size_t choice = 0; choice < share.counts.size(); ++choice)
        {
            stream << (choice == 0 ? " " : ", ") << choice << " in " << std::lround(1000.0 * static_cast<double>(share.counts[choice])
                / static_cast<double>(total)) / 10.0 << " %";
        }
        stream << '\n';
        for (std::size_t choice = 0; choice < share.counts.size(); ++choice)
        {
            if (share.counts[choice] == 0)
                stream << "  " << share.name << ": choice " << choice << " is never shown, so it cannot be learned.\n";
        }
    }
}

int CheckDemonstrations(schema::Project const& project)
{
    schema::TaskSchema const task = schema::LoadTaskSchema(project.Task());
    if (demonstrations::DemonstrationFiles(project.root).empty())
    {
        std::cout << "No demonstration yet. Record the teacher of the project, or a trained agent:\n"
                     "  ppokit-run demonstrate --project " << project.root.string()
                  << "\nor write .csv files in " << (project.root / demonstrations::FolderName).string()
                  << ", one line per decision, with this first line:\n" << demonstrations::HeaderLine(task) << '\n';
        return 1;
    }
    demonstrations::Demonstrations const lines = demonstrations::LoadDemonstrations(project.root, task);
    std::cout << Counted(lines.Episodes().size(), "episode", "episodes") << " to learn from, " << Counted(lines.Lines(), "decision", "decisions")
              << ":\n";
    PrintDemonstrations(std::cout, lines, task);
    return 0;
}

} // namespace ppokit::tools
