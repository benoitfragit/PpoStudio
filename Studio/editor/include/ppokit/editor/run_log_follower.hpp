// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/run_log_follower.hpp
 * @brief Follows the journal of a run on disk at the cost of what was added, not of its length.
 * @details The journal grows by whole lines while the run trains, but it is not append-only: a
 * resumed run rewrites the history it keeps, a fresh one starts the file again. The follower reads
 * only the new lines when the file still holds what was read before, and everything otherwise.
 * The journal it gives is always the one runtime::LoadRunLog would read.
 */
#pragma once

#include "ppokit/runtime/run_log.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

namespace ppokit::editor {

class RunLogFollower final
{
public:
    explicit RunLogFollower(std::filesystem::path path) : path_(std::move(path)) {}

    /** @brief What Read did to the journal. */
    enum class Change : std::uint8_t
    {
        /** @brief The file is as it was. */
        None,
        /** @brief Events were added at the end; what `log` held is untouched. */
        Added,
        /** @brief The journal was read from its start. */
        Replaced,
    };

    /**
     * @brief Brings `log` up to date with the file.
     * @param log The journal of the last Read, or nothing before the first; nobody else changes it.
     * @throws schema::SchemaError as runtime::LoadRunLog does; `log` is then unchanged, and the next Read tries again.
     */
    Change Read(std::optional<runtime::RunLog>& log);

    /** @brief The next Read starts from the beginning of the file. */
    void Forget() noexcept { known_ = false; }

    /** @brief When the file last read was written. */
    std::filesystem::file_time_type WrittenAt() const noexcept { return time_; }

private:
    void ReadAll(std::optional<runtime::RunLog>& log);
    /** @brief Goes past `text`, the whole lines that follow `end_`. */
    void Remember(std::string const& text);

    std::filesystem::path path_;
    /** @brief Whether what follows describes the journal given to Read. */
    bool known_ = false;
    std::uintmax_t size_ = 0;
    std::filesystem::file_time_type time_{};
    /** @brief End of the last whole line read, in bytes from the start of the file, and the lines before it. */
    std::size_t end_ = 0;
    std::size_t lines_ = 0;
    /** @brief The start event, and the last bytes before `end_`: a file that no longer holds them was rewritten. */
    std::string first_;
    std::string tail_;
};

} // namespace ppokit::editor
