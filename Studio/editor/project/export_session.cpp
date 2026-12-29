// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/export_session.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string_view>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace ppokit::editor {
namespace {
namespace fs = std::filesystem;

#ifdef _WIN32
constexpr char TestProgram[] = "check.exe";
#else
constexpr char TestProgram[] = "check";
#endif

// Use only absolute PATH entries, never an implicit search of the current directory.
fs::path LocalCompiler()
{
#ifdef _WIN32
    auto const* path = _wgetenv(L"PATH");
    constexpr wchar_t Separator = L';';
    constexpr char const* Names[] = {"cl.exe", "clang.exe", "gcc.exe", "cc.exe"};
#else
    auto const* path = std::getenv("PATH");
    constexpr char Separator = ':';
    constexpr char const* Names[] = {"cc", "clang", "gcc"};
#endif
    if (!path) return {};
    std::basic_string_view<fs::path::value_type> entries(path);
    while (!entries.empty())
    {
        auto const end = entries.find(Separator);
        fs::path const folder(entries.substr(0, end));
        if (folder.is_absolute())
        {
            for (auto const* name : Names)
            {
                fs::path const program = folder / name;
                std::error_code error;
                if (!fs::is_regular_file(program, error)) continue;
#ifndef _WIN32
                if (::access(program.c_str(), X_OK) != 0) continue;
#endif
                return program;
            }
        }
        if (end == decltype(entries)::npos) break;
        entries.remove_prefix(end + 1);
    }
    return {};
}

// Same volume as the output for exclusive publication, with no second copy of large weights.
fs::path StageIn(fs::path const& folder)
{
#ifdef _WIN32
    std::random_device random;
    for (int attempt = 0; attempt < 16; ++attempt)
    {
        auto const candidate = folder / (".ppokit-export-" + std::to_string(random()));
        if (fs::create_directory(candidate)) return candidate;
    }
#else
    std::string pattern = (folder / ".ppokit-export-XXXXXX").string();
    if (::mkdtemp(pattern.data())) return pattern;
#endif
    throw std::runtime_error("Cannot create a temporary folder in " + folder.u8string());
}

void RequireModelName(std::string const& name)
{
    // This file name also becomes a quoted C include and a compiler input.
    if (name.empty() || name.front() == '-' || name.size() > 100
        || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
        throw std::runtime_error("Use up to 100 letters, digits, underscores or hyphens for the file name. Omit .h.");
    std::string upper = name;
    for (char& ch : upper) if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    if (upper == "CON" || upper == "AUX" || upper == "NUL" || upper == "PRN"
        || (upper.size() == 4 && (upper.substr(0, 3) == "COM" || upper.substr(0, 3) == "LPT")
            && upper[3] >= '0' && upper[3] <= '9'))
        throw std::runtime_error("Choose a portable file name. " + name + " is reserved on Windows.");
}

} // namespace

ExportSession::ExportSession() : compiler_(LocalCompiler()) {}
ExportSession::~ExportSession() { Cancel(); }

void ExportSession::ClearStage()
{
    process_.reset(); // kill the whole process group before discarding its files
    if (stage_.empty()) return;
    std::error_code error;
    fs::remove_all(stage_, error);
    if (error) log_ += "\nRemove the temporary folder manually: " + stage_.u8string() + "\n";
    stage_.clear();
}

void ExportSession::Cancel()
{
    state_ = State::Idle;
    log_.clear();
    ClearStage();
}

void ExportSession::RequireFreeNames() const
{
    for (auto const& name : names_)
    {
        auto const path = destination_ / name;
        if (fs::symlink_status(path).type() != fs::file_type::not_found)
            throw std::runtime_error(path.u8string() + " exists. Choose a new name or another folder.");
    }
}

std::array<std::string, 3> ExportSession::StagedDigests() const
{
    std::array<std::string, 3> digests;
    for (std::size_t i = 0; i < names_.size(); ++i)
    {
        auto const path = stage_ / names_[i];
        if (!fs::is_regular_file(fs::symlink_status(path)))
            throw std::runtime_error("Missing export file: " + names_[i].u8string());
        digests[i] = artifacts::Sha256OfFile(path);
    }
    return digests;
}

void ExportSession::Start(fs::path const& runner, fs::path const& project, ExportRequest request)
{
    Cancel();
    try
    {
        if (runner.empty()) throw std::runtime_error("Install ppokit-run beside Studio to export.");
        RequireModelName(request.name);
        if (request.destination.empty()) throw std::runtime_error("Choose a destination folder.");
        if (request.prefix.empty()) throw std::runtime_error("Enter a C prefix, for example policy.");
        if (request.source == ExportSource::File && request.policy.empty())
            throw std::runtime_error("Choose a policy file.");
        if (request.verify && compiler_.empty()) throw std::runtime_error("No C compiler found on PATH.");
        verify_ = request.verify;
        names_ = {request.name + ".h", request.name + "_test.c", request.name + "_report.md"};
        destination_ = fs::absolute(project / request.destination);
        fs::create_directories(destination_);
        destination_ = fs::canonical(destination_);
        RequireFreeNames();
        stage_ = StageIn(destination_);
        std::vector<std::string> arguments{"export", "--project", fs::absolute(project).u8string(),
            "--output", names_[0].u8string(), "--name", request.prefix};
        if (request.source == ExportSource::File)
            arguments.insert(arguments.end(), {"--policy", request.policy.u8string()});
        else
            arguments.insert(arguments.end(), {"--model", request.source == ExportSource::Best ? "BEST" : "LATEST"});
        state_ = State::Exporting;
        process_ = std::make_unique<Process>();
        process_->Start(runner, arguments, stage_);
    }
    catch (std::exception const& error)
    {
        Cancel();
        log_ += error.what();
    }
}

void ExportSession::Compile()
{
    auto const test = names_[1].u8string();
    std::vector<std::string> arguments{"-std=c99", "-ffp-contract=off", "-fno-builtin", test, "-o", TestProgram, "-lm"};
    if (compiler_.filename() == "cl.exe")
        arguments = {"/nologo", "/std:c11", "/fp:precise", test, "/Fe:check.exe"};
    state_ = State::Compiling;
    process_->Start(compiler_, arguments, stage_);
}

void ExportSession::Poll()
{
    if (!Busy()) return;
    try
    {
        auto const code = process_->ExitCode();
        constexpr std::size_t MaximumLog = 32768;
        for (auto const& line : process_->TakeLines())
        {
            log_ += line + "\n";
            if (log_.size() > MaximumLog) log_.erase(0, log_.size() - MaximumLog);
        }
        if (!code) return;
        if (*code != 0)
            throw std::runtime_error("Failed (exit " + std::to_string(*code) + "): " + process_->CommandLine());
        if (state_ == State::Exporting)
        {
            checkedDigests_ = StagedDigests();
            if (verify_) return Compile();
        }
        else if (state_ == State::Compiling)
        {
            state_ = State::Testing;
            process_->Start(stage_ / TestProgram, {}, stage_);
            return;
        }
        process_.reset();
        checkedLogSize_ = log_.size();
        state_ = State::Ready;
    }
    catch (std::exception const& error)
    {
        log_ += error.what();
        state_ = State::Idle;
        ClearStage();
    }
}

void ExportSession::Save()
{
    if (!Ready()) return;
    // Keep the generator and test output across retries, without stale save errors.
    log_.resize(checkedLogSize_);
    try
    {
        if (StagedDigests() != checkedDigests_)
            throw std::runtime_error("The temporary export changed.");
    }
    catch (std::exception const& error)
    {
        Cancel();
        log_ += std::string(error.what()) + " Check compatibility again before saving.";
        return;
    }
    std::size_t written = 0;
    try
    {
        RequireFreeNames();
        for (auto const& name : names_)
        {
            // Creating a hard link fails even if the name was taken after RequireFreeNames.
            std::error_code error;
            fs::create_hard_link(stage_ / name, destination_ / name, error);
            if (error == std::errc::operation_not_supported || error == std::errc::function_not_supported)
                throw std::runtime_error("Choose a local folder that supports hard links, such as NTFS or ext4.");
            if (error) throw fs::filesystem_error("Cannot save the export", destination_ / name, error);
            ++written;
        }
        state_ = State::Saved;
        ClearStage();
    }
    catch (std::exception const& error)
    {
        for (std::size_t index = 0; index < written; ++index)
        {
            std::error_code ec;
            auto const path = destination_ / names_[index];
            if (fs::equivalent(path, stage_ / names_[index], ec)) fs::remove(path, ec);
            if (ec) log_ += "Check the partially saved file: " + path.u8string() + "\n";
        }
        log_ += std::string(error.what()) + "\n";
    }
}

} // namespace ppokit::editor
