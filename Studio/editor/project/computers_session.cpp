// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file editor/project/computers_session.cpp
 * @brief Starting `ppokit-run computers ...` and taking its answers (ppokit/editor/computers_session.hpp).
 */
#include "ppokit/editor/computers_session.hpp"

#include "ppokit/editor/program_failure.hpp"
#include "ppokit/runtime/user_folders.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <utility>

namespace ppokit::editor {
namespace {

namespace fs = std::filesystem;

/** @brief Time between two looks at the file of the computers added, which another program may change. */
constexpr std::chrono::seconds ListPeriod{1};
/** @brief What the help of a ppokit-run built with the command says of it. */
constexpr std::string_view OfferedInHelp = "ppokit-run computers ";

/** @brief Why a program ended with a failure, as a sentence: its refusal, else that it stopped. */
std::string FailureText(std::vector<std::string> const& lines)
{
    std::string text = LastRefusal(lines);
    if (text.empty()) return "ppokit-run stopped before it answered. Try again.";
    if (text.front() >= 'a' && text.front() <= 'z') text.front() = static_cast<char>(text.front() - 'a' + 'A');
    if (std::string_view(".!?").find(text.back()) == std::string_view::npos) text += '.';
    return text;
}

/** @brief The computers of the file ppokit-run keeps: only what the studio shows is read, never their codes. */
std::vector<Computer> ListedIn(std::string const& text)
{
    std::vector<Computer> computers;
    nlohmann::json const root = nlohmann::json::parse(text, nullptr, false);
    if (!root.is_object() || root.value("schema", nlohmann::json()) != "ppokit.paired_computers/1") return computers;
    for (nlohmann::json const& entry : root.value("computers", nlohmann::json::array()))
    {
        if (!entry.is_object()) continue;
        auto const text = [&](char const* key) { return entry.contains(key) && entry.at(key).is_string() ? entry.at(key).get<std::string>() : std::string(); };
        Computer computer;
        computer.id = text("id");
        computer.name = text("name");
        computer.added = true;
        computer.enabled = entry.value("enabled", nlohmann::json()) == true;
        if (entry.contains("threads") && entry.at("threads").is_number_unsigned()) computer.threads = entry.at("threads").get<std::size_t>();
        computers.push_back(std::move(computer));
    }
    return computers;
}

} // namespace

ComputersSession::ComputersSession(fs::path listFile) : listFile_(std::move(listFile)) {}

fs::path ComputersSession::DefaultListFile()
{
#if defined(_WIN32)
    wchar_t const* const asked = _wgetenv(L"PPOKIT_COMPUTERS_DIR");
    bool const given = asked != nullptr && asked[0] != L'\0';
#else
    char const* const asked = std::getenv("PPOKIT_COMPUTERS_DIR");
    bool const given = asked != nullptr && asked[0] != '\0';
#endif
    return (given ? fs::path(asked) : runtime::UserConfigurationFolder() / "computers") / "computers.json";
}

void ComputersSession::Start(Process& process, std::vector<std::string> const& arguments)
{
    process.Start(runner_, arguments, runner_.parent_path());
}

void ComputersSession::SetRunner(fs::path const& runner)
{
    if (runner == runner_) return;
    Watch(false);
    CancelRequests();
    StopEstimate();
    support_.Kill();
    runner_ = runner;
    asked_ = false;
    available_ = false;
    missing_ = false;
}

void ComputersSession::Poll()
{
    PollSupport();
    PollWatch();
    PollRequest();
    PollEstimate();
}

void ComputersSession::PollSupport()
{
    if (runner_.empty()) return;
    try
    {
        // A program of before may still be ending: this one is asked once it has.
        if (!asked_ && !support_.Running())
        {
            // The help says it without listening on the network, which would make the firewall ask its question.
            Start(support_, {"--help"});
            asked_ = true;
        }
    }
    catch (std::exception const&)
    {
        asked_ = missing_ = true; // A program that does not start offers nothing; Train says why.
        return;
    }
    if (!asked_ || available_ || missing_ || support_.Running()) return;
    std::vector<std::string> const lines = support_.TakeLines();
    available_ = std::any_of(lines.begin(), lines.end(), [](std::string const& line) { return line.find(OfferedInHelp) != std::string::npos; });
    missing_ = !available_;
}

void ComputersSession::Watch(bool wanted)
{
    if (wanted == watchWanted_) return;
    watchWanted_ = wanted;
    watchStarted_ = false;
    heard_ = false;
    watch_.Kill();
    // What was seen is no longer true: the list, without the states.
    listText_.clear();
    seen_ = {};
    ReadList();
}

void ComputersSession::PollWatch()
{
    if (!watchWanted_) return;
    bool const running = watch_.Running();
    if (!watchStarted_)
    {
        if (running) return; // The one before is still ending.
        watchStarted_ = true;
        try
        {
            Start(watch_, {"computers", "watch", "--json"});
        }
        catch (std::exception const& error)
        {
            seen_.problem = error.what();
        }
        return;
    }
    std::vector<std::string> const lines = watch_.TakeLines();
    for (std::string const& line : lines)
    {
        if (std::optional<ComputersSeen> seen = ParseComputersSeen(line))
        {
            seen_ = std::move(*seen);
            heard_ = true;
        }
    }
    if (!running && watch_.ExitCode() && seen_.problem.empty()) seen_.problem = FailureText(lines);
}

void ComputersSession::ReadList()
{
    listDue_ = std::chrono::steady_clock::now() + ListPeriod;
    FileTexts text = TextsOnDisk({listFile_});
    if (text == listText_) return;
    listText_ = std::move(text);
    seen_.computers = listText_.empty() ? std::vector<Computer>{} : ListedIn(listText_.begin()->second);
}

bool ComputersSession::OthersEnabled(bool now)
{
    if (!heard_ && (now || std::chrono::steady_clock::now() >= listDue_)) ReadList();
    return std::any_of(seen_.computers.begin(), seen_.computers.end(), [](Computer const& computer) { return computer.added && computer.enabled; });
}

void ComputersSession::Request(std::vector<std::string> arguments)
{
    if (arguments.size() == 2 && (arguments[0] == "enable" || arguments[0] == "disable"))
    {
        // The switch follows the click; the program that watches confirms it.
        for (Computer& computer : seen_.computers)
            if (computer.id == arguments[1]) computer.enabled = arguments[0] == "enable";
    }
    requests_.push_back(std::move(arguments));
}

void ComputersSession::CancelRequests()
{
    change_.Kill();
    requests_.clear();
    changing_ = false;
}

std::optional<ComputersAnswer> ComputersSession::TakeAnswer()
{
    if (answers_.empty()) return std::nullopt;
    ComputersAnswer answer = std::move(answers_.front());
    answers_.pop_front();
    return answer;
}

void ComputersSession::PollRequest()
{
    if (requests_.empty() || change_.Running()) return;
    if (!changing_)
    {
        std::vector<std::string> arguments = requests_.front();
        arguments.insert(arguments.begin(), "computers");
        try
        {
            Start(change_, arguments);
            changing_ = true;
        }
        catch (std::exception const& error)
        {
            answers_.push_back({requests_.front(), false, error.what()});
            requests_.pop_front();
        }
        return;
    }
    std::vector<std::string> const lines = change_.TakeLines();
    bool const done = change_.ExitCode() == 0;
    answers_.push_back({requests_.front(), done, !done ? FailureText(lines) : lines.empty() ? std::string() : lines.back()});
    requests_.pop_front();
    changing_ = false;
    // What the file holds now, also for a switch that was refused.
    listText_.clear();
    if (!heard_) ReadList();
    else if (!done)
    {
        for (Computer const& listed : ListedIn(TextsOnDisk({listFile_})[listFile_]))
            for (Computer& computer : seen_.computers)
                if (computer.id == listed.id) computer.enabled = listed.enabled;
    }
}

void ComputersSession::Estimate(fs::path const& project, std::string const& state)
{
    if (estimateAsked_ && state == estimateState_) return;
    estimating_.Kill();
    // The one that was asked before ends first: its answer is about another state.
    if (estimating_.Running()) return;
    estimate_.reset();
    estimateProblem_.clear();
    estimateState_ = state;
    estimateWaits_.clear();
    estimateLines_.clear();
    try
    {
        Start(estimating_, {"computers", "estimate", "--project", project.u8string(), "--json"});
        estimateAsked_ = true;
    }
    catch (std::exception const& error)
    {
        estimateAsked_ = true;
        estimateProblem_ = error.what();
    }
}

void ComputersSession::StopEstimate()
{
    if (!estimating_.Running()) return;
    estimating_.Kill();
    estimateAsked_ = false;
}

void ComputersSession::PollEstimate()
{
    if (!estimateAsked_ || estimate_ || !estimateProblem_.empty()) return;
    bool const running = estimating_.Running();
    for (std::string& line : estimating_.TakeLines())
    {
        estimateWaits_ = AwaitsPermission(line) ? line : std::string();
        estimateLines_.push_back(std::move(line));
    }
    if (running) return;
    estimateWaits_.clear();
    for (std::string const& line : estimateLines_)
        if (std::optional<ComputersEstimate> estimate = ParseComputersEstimate(line)) estimate_ = std::move(estimate);
    if (!estimate_) estimateProblem_ = FailureText(estimateLines_);
}

bool AwaitsPermission(std::string_view line) noexcept
{
    return line.rfind("Waiting on ", 0) == 0 && line.find(" must allow ") != std::string_view::npos;
}

} // namespace ppokit::editor
