// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/temporary_folder.hpp
 * @brief A folder of this process, removed with its object.
 */
#pragma once

#include <filesystem>
#include <random>
#include <string>
#include <system_error>

namespace ppokit::tools {

/** @brief An empty folder among the temporary ones of the system, that no other process uses. */
class TemporaryFolder final
{
public:
    /** @param purpose Part of its name, for who finds it: "computers". */
    explicit TemporaryFolder(std::string const& purpose)
    {
        std::random_device entropy;
        path_ = std::filesystem::temp_directory_path()
            / ("ppokit-" + purpose + "-" + std::to_string(entropy()) + "-" + std::to_string(entropy()));
        std::filesystem::create_directories(path_);
    }
    ~TemporaryFolder()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TemporaryFolder(TemporaryFolder const&) = delete;
    TemporaryFolder& operator=(TemporaryFolder const&) = delete;

    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

} // namespace ppokit::tools
