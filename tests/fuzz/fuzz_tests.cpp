// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/fuzz_tests.cpp
 * @brief Gives each target its sound contents, then damaged ones, always the same: no compiler support is needed.
 * @details PPOKitFuzzTests [--target NAME] [--tries COUNT] [--from NUMBER] [FILE...]
 * A failure names its target and its number: --target NAME --from NUMBER --tries 1 runs it again. FILE...: only these contents,
 * such as those libFuzzer kept, with --target.
 */
#include "damage.hpp"
#include "fuzz_target.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>

namespace {

using namespace ppokit;
using Clock = std::chrono::steady_clock;

/** @brief A reader that takes longer than this on one content is stuck, or lets a small file cost too much. */
constexpr std::chrono::seconds Longest{20};

char const* target = "";
unsigned long number = 0;

/** @brief Says which content ended the program. */
void SayWhich(int signal)
{
    if (number == 0) std::fprintf(stderr, "FAILED (signal %d): --target %s, on a content that is not damaged\n", signal, target);
    else std::fprintf(stderr, "FAILED (signal %d): --target %s --from %lu --tries 1\n", signal, target, number);
    std::fflush(stderr);
    std::signal(signal, SIG_DFL);
    std::raise(signal);
}

/** @return Why the content was refused; empty when it was accepted. */
std::string Try(fuzz::Target const& tried, std::string const& content)
{
    Clock::time_point const start = Clock::now();
    std::string refusal = fuzz::Refusal(tried, content);
    if (Clock::now() - start > Longest) fuzz::Broken("a content is read in less than 20 seconds");
    return refusal;
}

/** @brief The whole number of an option; ends the program on anything else, which would check nothing. */
unsigned long Number(std::string const& option, std::string const& text)
{
    if (text.empty() || text.size() > 9 || text.find_first_not_of("0123456789") != std::string::npos)
    {
        std::fprintf(stderr, "%s expects a whole number, not '%s'\n", option.c_str(), text.c_str());
        std::exit(1);
    }
    return std::stoul(text);
}

} // namespace

int main(int argumentCount, char** arguments)
{
    std::string only;
    std::optional<unsigned long> tries;
    unsigned long from = 1;
    std::vector<std::string> files;
    for (int index = 1; index < argumentCount; ++index)
    {
        std::string const argument = arguments[index];
        bool const valued = index + 1 < argumentCount;
        if (argument == "--target" && valued) only = arguments[++index];
        else if (argument == "--tries" && valued) tries = Number(argument, arguments[++index]);
        else if (argument == "--from" && valued) from = Number(argument, arguments[++index]);
        else files.push_back(argument);
    }
    for (int const signal : {SIGABRT, SIGSEGV, SIGFPE, SIGILL}) std::signal(signal, SayWhich);

    int failures = 0;
    bool found = false;
    for (fuzz::Target const& tried : fuzz::Targets())
    {
        if (!only.empty() && tried.name != only) continue;
        found = true;
        target = tried.name.c_str();
        number = 0;
        for (std::string const& file : files) Try(tried, fuzz::ReadFile(std::filesystem::u8path(file)));
        if (!files.empty()) continue;

        Clock::time_point const start = Clock::now();
        fuzz::Damage const damage(tried.seeds(), tried.pieces == nullptr ? std::vector<std::string>() : tried.pieces(), tried.gentle);
        // Damaged from a content that is refused already, the others would be refused at once too, and prove nothing.
        for (std::string const& seed : damage.Sound())
        {
            std::string const refusal = Try(tried, seed);
            if (refusal.empty()) continue;
            std::fprintf(stderr, "FAILED: %s refuses a sound content: %s\n%.200s\n", target, refusal.c_str(), seed.c_str());
            ++failures;
        }
        unsigned long accepted = 0;
        unsigned long const count = tries.value_or(tried.tries);
        for (number = from; number < from + count; ++number)
        {
            std::string content = damage.Sound()[number % damage.Sound().size()];
            damage(content, static_cast<std::uint32_t>(number));
            accepted += Try(tried, content).empty() ? 1 : 0;
        }
        std::printf("%-18s %zu sound, %lu of %lu damaged accepted, %.1f s\n", target, damage.Sound().size(), accepted, count,
            std::chrono::duration<double>(Clock::now() - start).count());
        std::fflush(stdout);
    }
    if (!found)
    {
        std::fprintf(stderr, "no target is named '%s'\n", only.c_str());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
