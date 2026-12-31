// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/run_options_tests.cpp
 * @brief The help of ppokit-run names the options that it reads, and no other (Tools/run/run_options.hpp).
 */
#include "run_options.hpp"

#include <iostream>
#include <regex>
#include <set>
#include <sstream>
#include <string>

namespace {

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (condition) return;
    std::cerr << "FAILED: " << description << '\n';
    ++failures;
}

/** @brief Left out of the help on purpose: they serve scripts that already give them. */
std::set<std::string> const Silent{"--curriculum-last-stage", "--curriculum-threshold", "--curriculum-hostile-zones",
    "--curriculum-no-hostile-zones", "--curriculum-objective-layout"};

std::set<std::string> PrintedOptions()
{
    std::ostringstream help;
    ppokit::tools::PrintUsage(help);
    std::string const text = help.str();
    std::regex const option("--[a-z-]+");
    return {std::sregex_token_iterator(text.begin(), text.end(), option), std::sregex_token_iterator()};
}

} // namespace

int main()
{
    std::set<std::string> const printed = PrintedOptions();
    std::set<std::string> read;
    for (std::string_view const option : ppokit::tools::OptionNames()) read.emplace(option);
    Check(!printed.empty(), "the help names options");
    for (std::string const& option : printed) Check(read.count(option) == 1, "the help names " + option + ", which no command reads");
    for (std::string const& option : read)
        Check(printed.count(option) + Silent.count(option) == 1, option + " is read: name it in the help or in Silent, not in both");
    for (std::string const& option : Silent) Check(read.count(option) == 1, option + " is left out of the help, and no command reads it");
    if (failures != 0) return 1;
    std::cout << read.size() << " options, " << printed.size() << " of them in the help.\n";
    return 0;
}
