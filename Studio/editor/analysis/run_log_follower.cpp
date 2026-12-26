// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/run_log_follower.cpp
 * @brief Incremental reading of a run journal (ppokit/editor/run_log_follower.hpp).
 */
#include "ppokit/editor/run_log_follower.hpp"

#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <utility>

namespace ppokit::editor {
namespace {

/** @brief Bytes before the end compared at each reading: dozens of updates, each with its own clock times. */
constexpr std::size_t TailBytes = 64 * 1024;

/** @brief `size` bytes of `file` from `offset`; fewer at its end. */
std::string Bytes(std::ifstream& file, std::size_t offset, std::size_t size)
{
    std::string bytes(size, '\0');
    file.clear();
    file.seekg(static_cast<std::streamoff>(offset));
    file.read(bytes.data(), static_cast<std::streamsize>(size));
    bytes.resize(static_cast<std::size_t>(std::max<std::streamsize>(file.gcount(), 0)));
    return bytes;
}

/** @brief The rest of `file` from `offset`. */
std::string Rest(std::ifstream& file, std::size_t offset)
{
    file.clear();
    file.seekg(0, std::ios::end);
    std::streamoff const end = file.tellg();
    std::size_t const size = end < 0 ? 0 : static_cast<std::size_t>(end);
    return size > offset ? Bytes(file, offset, size - offset) : std::string();
}

template <class Events>
void MoveInto(Events& events, Events& added)
{
    events.insert(events.end(), std::make_move_iterator(added.begin()), std::make_move_iterator(added.end()));
}

} // namespace

RunLogFollower::Change RunLogFollower::Read(std::optional<runtime::RunLog>& log)
{
    std::error_code error;
    std::uintmax_t const size = std::filesystem::file_size(path_, error);
    std::filesystem::file_time_type const time = std::filesystem::last_write_time(path_, error);
    bool const known = known_ && log && !error;
    if (known && size == size_ && time == time_)
    {
        return Change::None;
    }
    // A file written again without growing is another one; one that grew may be the same and more.
    Change change = Change::Replaced;
    bool same = known && size > size_;
    if (same)
    {
        // The file is closed before anything is parsed: on Windows a run cannot replace it meanwhile.
        std::string added;
        {
            std::ifstream file(path_, std::ios::binary);
            same = file && Bytes(file, 0, first_.size()) == first_
                && Bytes(file, end_ - tail_.size(), tail_.size()) == tail_;
            if (same) added = Rest(file, end_);
        }
        if (same)
        {
            std::size_t const whole = added.rfind('\n') + 1; // 0 without a whole line
            added.resize(whole);
            // The parser gets the start event, for its channels, then the new lines at their own line numbers.
            runtime::RunLog next = runtime::ParseRunLog(first_ + std::string(lines_ - 1, '\n') + added, path_.filename().string());
            MoveInto(log->updates, next.updates);
            MoveInto(log->weightChanges, next.weightChanges);
            MoveInto(log->probes, next.probes);
            MoveInto(log->evaluations, next.evaluations);
            Remember(added);
            change = Change::Added;
        }
    }
    if (!same)
    {
        ReadAll(log);
    }
    size_ = size;
    time_ = time;
    known_ = !error;
    return change;
}

void RunLogFollower::ReadAll(std::optional<runtime::RunLog>& log)
{
    std::string text;
    {
        std::ifstream file(path_, std::ios::binary);
        if (!file)
        {
            throw schema::SchemaError(path_.filename().string(), "", "cannot open the journal");
        }
        text = Rest(file, 0);
    }
    log = runtime::ParseRunLog(text, path_.filename().string());
    text.resize(text.rfind('\n') + 1);
    end_ = 0;
    lines_ = 0;
    tail_.clear();
    first_ = text.substr(0, text.find('\n') + 1);
    Remember(text);
}

void RunLogFollower::Remember(std::string const& text)
{
    end_ += text.size();
    lines_ += static_cast<std::size_t>(std::count(text.begin(), text.end(), '\n'));
    tail_ += text.size() > TailBytes ? text.substr(text.size() - TailBytes) : text;
    if (tail_.size() > TailBytes) tail_.erase(0, tail_.size() - TailBytes);
}

} // namespace ppokit::editor
