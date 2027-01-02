// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/process.hpp"
#include "ppokit/editor/trained_agents.hpp"
#include "ppokit/schema/project.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief Keep ONNX conversions outside the project's run storage, even before its first save.
 *  @param output Final file name, relative to the process working directory or absolute.
 *  @throws std::runtime_error for a reserved destination.
 */
void RequireOnnxDestination(schema::Project const& project, std::filesystem::path const& output);

enum class ExportAction { ExportC99, ExportOnnx, ImportOnnx };
enum class ExportSource { Latest, Best, File };

/** @brief Whether the project has the agent of this role now. A file is for the user to choose: it always may be. */
bool HasAgent(TrainedAgents const& agents, ExportSource source) noexcept;

/**
 * @brief The agent an export starts with: the one chosen while the project has it, else BEST, else LATEST.
 * @param chosen What the user chose, if anything.
 */
ExportSource AgentToExport(TrainedAgents const& agents, std::optional<ExportSource> chosen = std::nullopt) noexcept;

struct ExportRequest final
{
    ExportSource source = ExportSource::Latest;
    std::filesystem::path policy;
    std::filesystem::path destination;
    std::string name = "agent";
    std::string prefix = "policy";
    bool verify = false;
    ExportAction action = ExportAction::ExportC99;
    std::filesystem::path onnx;
};

/** @brief A checked snapshot. Only Save exposes its files, and never replaces an existing name. */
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
    /** @brief Primary output after a successful check. */
    std::filesystem::path OutputFile() const { return destination_ / names_.at(0); }
    std::filesystem::path const& Compiler() const noexcept { return compiler_; }
    std::string const& Log() const noexcept { return log_; }

private:
    enum class State { Idle, Exporting, Compiling, Testing, Ready, Saved };
    std::string Diagnostic(std::string text) const;
    void ClearStage();
    void RequireFreeNames() const;
    std::vector<std::string> StagedDigests() const;
    void Compile();

    State state_ = State::Idle;
    std::unique_ptr<Process> process_;
    std::filesystem::path compiler_;
    std::filesystem::path stage_;
    std::filesystem::path onnxProject_;
    std::filesystem::path destination_;
    std::vector<std::filesystem::path> names_;
    std::vector<std::string> checkedDigests_;
    std::size_t checkedLogSize_ = 0;
    bool verify_ = false;
    std::string log_;
};

} // namespace ppokit::editor
