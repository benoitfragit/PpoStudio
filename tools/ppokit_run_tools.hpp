/**
 * @file tools/ppokit_run_tools.hpp
 * @brief The commands of ppokit-run that need no library of the project: `rewards` and `sweep`.
 */
#pragma once

#include <ostream>
#include <stdexcept>
#include <string>

namespace ppokit::tools {

/** @brief A mistake on the command line of a tool command (usage printed, exit code 2). */
class ToolUsageError final : public std::runtime_error
{
public:
    explicit ToolUsageError(std::string const& message);
};

/** @brief True when argv names a tool command (rewards, sweep). */
bool IsTool(int argc, char** argv);

/** @brief Runs the tool command; its exit code. @throws ToolUsageError, std::exception. */
int RunTool(int argc, char** argv);

void PrintToolUsage(std::ostream& stream);

} // namespace ppokit::tools
