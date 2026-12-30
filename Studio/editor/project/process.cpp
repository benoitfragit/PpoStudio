// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/process.cpp
 * @brief The lines of a program that runs (runtime::ChildProcess starts and ends it).
 */
#include "ppokit/editor/process.hpp"

#include "ppokit/runtime/child_process.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace ppokit::editor {

namespace {

/** @brief Bytes read from the pipe at once. */
constexpr std::size_t ReadChunk = 4096;

bool NeedsQuotes(std::string const& argument)
{
    return argument.empty() || argument.find_first_of(" \t\"") != std::string::npos;
}

/**
 * @brief `argument` quoted for a Windows command line (the rules CommandLineToArgvW reads
 *        back): backslashes before a quote are doubled, quotes are escaped.
 */
std::string QuoteArgument(std::string const& argument)
{
    if (!NeedsQuotes(argument))
    {
        return argument;
    }
    std::string quoted = "\"";
    std::size_t backslashes = 0;
    for (char const character : argument)
    {
        if (character == '\\')
        {
            ++backslashes;
            continue;
        }
        if (character == '"')
        {
            quoted.append(backslashes * 2 + 1, '\\');
        }
        else
        {
            quoted.append(backslashes, '\\');
        }
        backslashes = 0;
        quoted += character;
    }
    quoted.append(backslashes * 2, '\\');
    quoted += '"';
    return quoted;
}

} // namespace

/** @brief The program, the reader thread and the lines it collected. */
struct Process::State final
{
    std::mutex mutex;
    std::deque<std::string> lines;
    std::string partial;
    std::thread reader;
    std::atomic<bool> finishing{false};
    std::optional<int> exitCode;
    std::unique_ptr<runtime::ChildProcess> child;

    /** @brief Splits `bytes` into lines (CR before LF dropped) and keeps the last MaximumLines. */
    void Append(char const* bytes, std::size_t count)
    {
        std::lock_guard<std::mutex> const lock(mutex);
        for (std::size_t index = 0; index < count; ++index)
        {
            char const character = bytes[index];
            if (character == '\n')
            {
                if (!partial.empty() && partial.back() == '\r')
                {
                    partial.pop_back();
                }
                lines.push_back(std::move(partial));
                partial.clear();
                if (lines.size() > MaximumLines)
                {
                    lines.pop_front();
                }
                continue;
            }
            // Bound an unterminated console line as well as the number of queued lines.
            if (partial.size() < 64 * 1024)
            {
                partial += character;
            }
        }
    }

    void Flush()
    {
        std::lock_guard<std::mutex> const lock(mutex);
        if (!partial.empty())
        {
            lines.push_back(std::move(partial));
            partial.clear();
        }
    }

    void Read()
    {
        char buffer[ReadChunk];
        // Read only available bytes. After the direct child exits, preserve queued
        // output but never wait for an inherited writer or an endless output stream.
        std::size_t remainingDrain = 1024 * 1024;
        for (;;)
        {
            bool const ending = finishing.load();
            auto const read = child->ReadSome(runtime::ChildProcess::Output::Standard, buffer, sizeof buffer,
                std::chrono::milliseconds(ending ? 0 : 20));
            if (read.ended || (ending && read.bytes == 0)) break;
            Append(buffer, read.bytes);
            if (ending)
            {
                if (remainingDrain <= read.bytes) break;
                remainingDrain -= read.bytes;
            }
        }
        Flush();
    }

    /** @brief Ends what the program left behind, and waits for the reader. */
    void Finish()
    {
        finishing.store(true);
        if (child) child->Kill();
        if (reader.joinable()) reader.join();
        child.reset();
    }
};

Process::Process() : state_(std::make_unique<State>()) {}

Process::~Process() { state_->Finish(); }

void Process::Start(std::filesystem::path const& program, std::vector<std::string> const& arguments,
    std::filesystem::path const& folder)
{
    if (Running())
    {
        throw std::runtime_error("a program is already running: stop it first");
    }
    state_->Finish();
    state_ = std::make_unique<State>();
    commandLine_ = QuoteCommandLine(std::filesystem::absolute(program).lexically_normal(), arguments);
    state_->child = std::make_unique<runtime::ChildProcess>(program, arguments, folder, runtime::ChildProcess::Streams::Console);
    try
    {
        state_->reader = std::thread([state = state_.get()] { state->Read(); });
    }
    catch (...)
    {
        state_->Finish();
        throw;
    }
}

bool Process::Running()
{
    if (!state_->child || state_->exitCode)
    {
        return false;
    }
    state_->exitCode = state_->child->ExitCode();
    if (!state_->exitCode)
    {
        return true;
    }
    state_->Finish();
    return false;
}

void Process::Kill()
{
    if (!Running())
    {
        return;
    }
    state_->child->Kill();
    // Never wait on the GUI thread. A following Running/Poll observes completion.
    Running();
}

std::optional<int> Process::ExitCode()
{
    Running();
    return state_->exitCode;
}

std::vector<std::string> Process::TakeLines()
{
    std::lock_guard<std::mutex> const lock(state_->mutex);
    std::vector<std::string> lines(std::make_move_iterator(state_->lines.begin()),
        std::make_move_iterator(state_->lines.end()));
    state_->lines.clear();
    return lines;
}

std::string QuoteCommandLine(std::filesystem::path const& program, std::vector<std::string> const& arguments)
{
    std::string line = QuoteArgument(program.u8string());
    for (std::string const& argument : arguments)
    {
        line += ' ';
        line += QuoteArgument(argument);
    }
    return line;
}

} // namespace ppokit::editor
