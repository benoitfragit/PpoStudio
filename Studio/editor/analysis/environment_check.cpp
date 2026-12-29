// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/environment_check.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::json;
namespace fs = std::filesystem;

EnvironmentReport Failure(std::string advice)
{
    EnvironmentReport report;
    report.findings.push_back({true, "Game", std::move(advice)});
    return report;
}

EnvironmentReport ReadReport(fs::path const& path)
{
    Json data;
    std::ifstream(path) >> data;
    if (data.at("schema") != "ppokit.check/1" || !data.at("findings").is_array())
        throw std::runtime_error("incomplete result");
    EnvironmentReport report;
    data.at("episodes").get_to(report.episodes);
    data.at("steps").get_to(report.steps);
    data.at("insufficient").get_to(report.insufficient);
    for (auto const& issue : data.at("findings"))
        report.findings.push_back({issue.at("problem").get<bool>(), issue.at("signal").get<std::string>(),
            issue.at("advice").get<std::string>()});
    return report;
}

} // namespace

std::string EnvironmentReportText(EnvironmentReport const& report)
{
    Json findings = Json::array();
    for (auto const& issue : report.findings)
        findings.push_back({{"problem", issue.problem}, {"signal", issue.signal}, {"advice", issue.advice}});
    return Json{{"schema", "ppokit.check/1"}, {"episodes", report.episodes}, {"steps", report.steps},
        {"insufficient", report.insufficient}, {"findings", std::move(findings)}}.dump(-1, ' ', false, Json::error_handler_t::replace);
}

EnvironmentCheck::~EnvironmentCheck() { CleanUp(); }

void EnvironmentCheck::Start(fs::path const& runner, fs::path const& project)
{
    if (Running()) return;
    report_.reset();
    try
    {
        fs::path const folder = artifacts::detail::UniqueTemporaryPath(fs::temp_directory_path() / "ppokit", ".check");
        if (!fs::create_directory(folder)) throw std::runtime_error("Cannot create a temporary folder.");
        folder_ = folder;
        child_ = std::make_unique<Process>();
        child_->Start(runner, {"check", "--project", fs::absolute(project).u8string(), "--worker"}, folder_);
        loading_ = true;
        deadline_ = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    }
    catch (std::exception const& error)
    {
        CleanUp();
        report_ = Failure("Could not start the check. Check ppokit-run. " + std::string(error.what()));
    }
}

void EnvironmentCheck::CleanUp() noexcept
{
    child_.reset(); // Process owns the game and its descendants, including on Stop.
    if (folder_.empty()) return;
    std::error_code ignored;
    fs::remove_all(folder_, ignored);
    folder_.clear();
}

void EnvironmentCheck::Stop()
{
    CleanUp();
    report_.reset();
}

void EnvironmentCheck::Poll()
{
    if (!child_) return;
    if (child_->Running())
    {
        auto const now = std::chrono::steady_clock::now();
        std::error_code error;
        if (loading_ && fs::is_directory(folder_ / PlayingMarker, error))
        {
            loading_ = false;
            deadline_ = now + std::chrono::seconds(6);
        }
        if (now < deadline_) return;
        report_ = Failure(loading_ ? "The game took too long to load. Check its startup."
                                   : "The game stopped responding. Check reset and step.");
    }
    else if (child_->ExitCode() != 0)
        report_ = Failure("The game crashed. Check its startup, reset and step.");
    else
    {
        try
        {
            report_ = ReadReport(folder_ / "result.json");
        }
        catch (std::exception const&)
        {
            report_ = Failure("The game returned no complete result. Check its output.");
        }
    }
    CleanUp();
}

} // namespace ppokit::editor
