// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/temporary_folder.hpp
 * @brief A folder of this process, removed with its object, or by the next one when this process was killed.
 */
#pragma once

#include "ppokit/runtime/writer_lock.hpp"

#include <exception>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <vector>

namespace ppokit::tools {

/** @brief An empty folder among the temporary ones of the system, that no other process uses. */
class TemporaryFolder final
{
public:
    /** @param purpose Part of its name, for who finds it: "computers". */
    explicit TemporaryFolder(std::string const& purpose)
    {
        std::string const start = "ppokit-" + purpose + "-";
        RemoveAbandoned(start);
        std::random_device entropy;
        path_ = std::filesystem::temp_directory_path() / (start + std::to_string(entropy()) + "-" + std::to_string(entropy()));
        std::filesystem::create_directories(path_);
        used_.emplace(Inside(path_));
    }
    ~TemporaryFolder()
    {
        used_.reset(); // Windows does not remove a file that is open.
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TemporaryFolder(TemporaryFolder const&) = delete;
    TemporaryFolder& operator=(TemporaryFolder const&) = delete;

    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    /** @brief What a WriterLock takes to lock `folder` itself. */
    static std::vector<std::filesystem::path> Inside(std::filesystem::path const& folder) { return {folder / "any"}; }

    /**
     * @brief Removes the folders of the same purpose whose process is gone: Studio kills an estimate when Train is pressed,
     *        and each one holds a copy of the project. The system releases the lock of a process that ends in any way.
     */
    static void RemoveAbandoned(std::string const& start) noexcept
    {
        namespace fs = std::filesystem;
        try
        {
            std::vector<fs::path> found;
            for (fs::directory_entry const& entry : fs::directory_iterator(fs::temp_directory_path()))
                if (entry.path().filename().u8string().rfind(start, 0) == 0) found.push_back(entry.path());
            for (fs::path const& folder : found)
            {
                std::error_code ignored;
                // Without its lock yet, it is being made.
                if (!fs::is_directory(fs::symlink_status(folder, ignored)) || !fs::exists(folder / runtime::WriterLockFileName, ignored)) continue;
                try
                {
                    runtime::WriterLock const abandoned(Inside(folder));
                }
                catch (std::exception const&)
                {
                    continue; // In use, or of another user.
                }
                fs::remove_all(folder, ignored);
            }
        }
        catch (std::exception const&)
        {
            // What others left does not keep this process from working.
        }
    }

    std::filesystem::path path_;
    /** @brief Held as long as this process uses the folder. */
    std::optional<runtime::WriterLock> used_;
};

} // namespace ppokit::tools
