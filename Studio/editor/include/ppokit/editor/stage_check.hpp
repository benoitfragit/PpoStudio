// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/process.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/schema/project.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::editor {

struct StageScore final
{
    std::size_t passed;
    std::size_t assessed;
    std::optional<int> dropFrom;
    int Percent() const;
};

/** @brief A column becomes visible and persistent only after all passed stages have been played. */
class StageCheck final
{
public:
    explicit StageCheck(schema::Project const& project) : project_(project) {}
    ~StageCheck() { Stop(); }
    void Reload();
    void Start(std::filesystem::path const& runner);
    void Poll();
    void Stop() noexcept;
    bool Running() const noexcept { return child_ != nullptr; }
    std::size_t Total() const noexcept { return stages_.size(); }
    std::size_t Completed() const noexcept { return pending_.size(); }
    std::string const& Error() const noexcept { return error_; }
    std::string const& Suite() const noexcept { return suite_.name; }
    std::size_t Episodes() const noexcept { return suite_.Episodes(); }
    std::vector<std::string> const& Stages() const noexcept { return stages_; }
    std::vector<std::vector<StageScore>> const& History() const noexcept { return history_; }
    std::filesystem::path HistoryPath() const;

private:
    void Launch();
    void ReadHistory(bool append);
    schema::Project const& project_;
    std::vector<std::string> stages_;
    eval::EvaluationSuite suite_;
    std::string suiteSha_, scope_, policySha_, error_;
    std::vector<std::vector<StageScore>> history_;
    std::vector<StageScore> pending_;
    std::filesystem::path runner_, folder_;
    std::unique_ptr<Process> child_;
};

} // namespace ppokit::editor
