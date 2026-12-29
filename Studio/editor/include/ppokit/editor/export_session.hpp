// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/process.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <string>

namespace ppokit::editor {

enum class ExportSource { Latest, Best, File };

struct ExportRequest final
{
    ExportSource source = ExportSource::Latest;
    std::filesystem::path policy;
    std::filesystem::path destination;
    std::string name = "agent";
    std::string prefix = "policy";
    bool verify = false;
};

/** @brief A checked snapshot. Only Save exposes its three files, and never replaces an existing name. */
class ExportSession final
{
public:
    ExportSession();
    ~ExportSession();
    ExportSession(ExportSession const&) = delete;
    ExportSession& operator=(ExportSession const&) = delete;

    void Start(std::filesystem::path const& runner, std::filesystem::path const& project, ExportRequest request);
    void Poll();
    void Cancel();
    void Save();

    bool Busy() const noexcept { return process_ != nullptr; }
    bool Ready() const noexcept { return state_ == State::Ready; }
    bool Saved() const noexcept { return state_ == State::Saved; }
    std::filesystem::path const& Destination() const noexcept { return destination_; }
    std::filesystem::path const& Compiler() const noexcept { return compiler_; }
    std::string const& Log() const noexcept { return log_; }

private:
    enum class State { Idle, Exporting, Compiling, Testing, Ready, Saved };
    void ClearStage();
    void RequireFreeNames() const;
    std::array<std::string, 3> StagedDigests() const;
    void Compile();

    State state_ = State::Idle;
    std::unique_ptr<Process> process_;
    std::filesystem::path compiler_;
    std::filesystem::path stage_;
    std::filesystem::path destination_;
    std::array<std::filesystem::path, 3> names_;
    std::array<std::string, 3> checkedDigests_;
    std::size_t checkedLogSize_ = 0;
    bool verify_ = false;
    std::string log_;
};

} // namespace ppokit::editor
