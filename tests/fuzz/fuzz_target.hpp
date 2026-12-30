// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/fuzz_target.hpp
 * @brief What is given damaged contents: one target per reader of PPOStudio.
 * @details A target reads one content. A std::exception is a clean refusal; anything else (a crash, an
 * endless read, a size nobody checked before asking for the memory, a promise that does not hold) is a defect. The same targets are run by the test
 * PPOKitFuzzTests, with a fixed number of tries, and by libFuzzer (docs/reference/fuzzing.md).
 */
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::fuzz {

struct Target final
{
    std::string name;
    /** @brief Reads `content`; calls Broken when a promise does not hold. */
    void (*run)(std::string const& content);
    /** @brief Sound contents, from which the damaged ones are made. */
    std::vector<std::string> (*seeds)();
    /** @brief Tries of the test: more for a reader that is fast. */
    unsigned tries;
    /** @brief Contents this target may refuse, whose pieces are put in the sound ones. */
    std::vector<std::string> (*pieces)() = nullptr;
    /** @brief For a target that proves nothing on what is refused: light damages (damage.hpp). */
    bool gentle = false;
};

std::vector<Target> ProjectTargets();
std::vector<Target> RecordTargets();
std::vector<Target> StudioTargets();
std::vector<Target> LearnerTargets();
/** @brief With PPOSTUDIO_BUILD_DISTRIBUTED only. */
std::vector<Target> DistributedTargets();
/** @brief All of the above. */
std::vector<Target> const& Targets();

/**
 * @brief Gives `content` to `target`.
 * @return Why it was refused; empty when it was accepted.
 */
std::string Refusal(Target const& target, std::string const& content);

/** @brief A promise does not hold: says which, then ends the program as a crash does. */
[[noreturn]] void Broken(std::string const& promise);

/** @brief The sources of PPOStudio, where the examples are. */
std::filesystem::path Sources();
/** @brief A folder of this process for the readers that open a file; removed at its end. */
std::filesystem::path const& Scratch();
std::string ReadFile(std::filesystem::path const& file);
/** @return `file`. */
std::filesystem::path const& WriteFile(std::filesystem::path const& file, std::string_view content);
/** @brief The contents of the files of this name in the examples and the fixtures of the tests. */
std::vector<std::string> FilesNamed(std::string const& name);
/** @brief The networks of the examples and of the tests, without the libraries they name, which are not built. */
std::vector<std::string> Networks();
/** @brief The same network without the libraries it names. */
std::string WithoutLibraries(std::string const& network);
/** @brief The contents of tests/fuzz/seeds/`folder`. */
std::vector<std::string> Seeds(std::string const& folder);

/** @brief Three episodes shown for the task of examples/tanks, as a spreadsheet writes them. */
std::string ShownTanks(char separator, char decimalMark);

/** @brief Between the two parts of a content, for a reader of two files. */
constexpr std::string_view Separator = "\n%%\n";
struct Parts final
{
    std::string first;
    std::string second;
    bool both = false;
};
Parts Split(std::string const& content);

} // namespace ppokit::fuzz
