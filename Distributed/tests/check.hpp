// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/check.hpp
 * @brief What the tests of Distributed/ share: a check that counts, a folder, a wait with an end.
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <system_error>
#include <thread>

namespace ppokit::distributed::test {

inline std::atomic<int> failures{0};

inline void Check(bool condition, std::string const& description)
{
    if (condition) return;
    static std::mutex mutex;
    std::lock_guard<std::mutex> const lock(mutex);
    std::cerr << "FAILED: " << description << std::endl;
    ++failures;
}

/** @brief `action` throws an Error whose message holds `words`. */
template<typename Error = std::exception, typename Action>
void CheckRefused(Action&& action, std::string const& words, std::string const& description)
{
    try
    {
        action();
    }
    catch (Error const& error)
    {
        bool const said = std::string(error.what()).find(words) != std::string::npos;
        Check(said, description + " (said: " + error.what() + ")");
        return;
    }
    catch (std::exception const& error)
    {
        Check(false, description + " (another error: " + error.what() + ")");
        return;
    }
    Check(false, description + " (accepted)");
}

/** @brief Whether `done()` became true within `patience`. */
template<typename Done>
bool Await(Done&& done, std::chrono::milliseconds patience = std::chrono::seconds(20))
{
    auto const end = std::chrono::steady_clock::now() + patience;
    while (!done())
    {
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return true;
}

/** @brief A folder of its own, removed at the end. */
class TemporaryFolder final
{
public:
    TemporaryFolder()
        : path_(std::filesystem::temp_directory_path() / ("ppokit-distributed-" + std::to_string(std::random_device{}())))
    {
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

/** @brief The end of a test program: its exit code. */
inline int Report(char const* name)
{
    if (failures != 0)
    {
        std::cerr << failures << " check(s) of " << name << " failed\n";
        return EXIT_FAILURE;
    }
    std::cout << name << " checks passed\n";
    return EXIT_SUCCESS;
}

} // namespace ppokit::distributed::test
