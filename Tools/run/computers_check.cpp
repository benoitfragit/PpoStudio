// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "computers_check.hpp"

#include "json_files.hpp"
#include "ppokit_run_tools.hpp"
#include "project_copy.hpp"
#include "stop_request.hpp"
#include "temporary_folder.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/distributed/computer_watch.hpp"
#include "ppokit/editor/process.hpp"
#include "ppokit/runtime/run_log.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ppokit::tools {
namespace {

namespace fs = std::filesystem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Arguments = std::vector<std::string>;

/** @brief A worker announces itself each second. */
constexpr auto LookPatience = 2500ms;
constexpr auto MeetPatience = 20s;
/** @brief The time to reach a cable, or the other computer. */
constexpr auto UnplugPatience = 180s;
constexpr auto ReturnPatience = 90s;
constexpr char SuiteName[] = "two_computers";
/** @brief No evaluation during a training: they are timed apart. */
constexpr char const* NoEvaluation = "1000000000";
constexpr std::uint64_t MostUpdates = 2000;
constexpr std::uint64_t MostSeeds = 200000;

double SecondsSince(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

std::string Fixed(double value, int digits)
{
    std::ostringstream text;
    text << std::fixed << std::setprecision(digits) << value;
    return text.str();
}

std::string Content(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(path.filename().string() + " was not written");
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/** @brief A checkpoint without its first line, which holds its date. */
std::string Weights(fs::path const& path)
{
    std::string text = Content(path);
    return text.erase(0, text.find('\n') + 1);
}

enum class Verdict
{
    Good,
    Problem,
    NotTried,
};

/** @brief What was tried, and what came of it. */
class Report final
{
public:
    Report(fs::path file, std::string title) : file_(std::move(file)), title_(std::move(title)) {}

    /** @brief A text that the report must not hold, and what is written in its place. */
    void Hide(std::string text, std::string instead)
    {
        if (!text.empty()) hidden_.emplace_back(std::move(text), std::move(instead));
    }
    void Detail(std::string const& lines) { details_ += lines + "\n"; }
    void Conclude(Verdict verdict, std::string const& text)
    {
        char const* const word = verdict == Verdict::Good ? "OK         " : verdict == Verdict::Problem ? "PROBLEM    " : "NOT TRIED  ";
        good_ = good_ && verdict != Verdict::Problem;
        std::string const line = word + text;
        std::cout << line << "\n" << std::endl;
        verdicts_ += line + "\n";
        Write();
    }
    bool Good() const noexcept { return good_; }

private:
    void Write() const
    {
        std::string text = title_ + "\n\nVERDICTS\n" + verdicts_ + "\nDETAILS\n" + details_;
        for (auto const& [hidden, instead] : hidden_)
            for (std::size_t at = text.find(hidden); at != std::string::npos; at = text.find(hidden, at + instead.size())) text.replace(at, hidden.size(), instead);
        WriteText(file_, text, "report of the check");
    }

    fs::path file_;
    std::string title_;
    std::string verdicts_;
    std::string details_;
    std::vector<std::pair<std::string, std::string>> hidden_;
    bool good_ = true;
};

struct Outcome final
{
    int exitCode = 0;
    double seconds = 0.0;
    std::vector<std::string> lines;

    bool Says(std::string const& words) const
    {
        return std::any_of(lines.begin(), lines.end(), [&](std::string const& line) { return line.find(words) != std::string::npos; });
    }
};

/** @brief Pong learns with one environment, faster than a network answers: this gives several computers something to share. */
void GiveWork(schema::Project const& pong)
{
    Json training = ReadJson(pong.Training());
    training["ppo"].update({{"environments", 16}, {"rollout_steps", 65536}, {"minibatch", 8192}, {"epochs", 1}});
    WriteJson(pong.Training(), training, "training settings");
}

class Check final
{
public:
    Check(fs::path self, ComputersCheck const& check)
        : self_(std::move(self)), wanted_(check),
          report_(fs::absolute(check.report), "PPOStudio " PPOSTUDIO_VERSION ": this computer with others, " + artifacts::UtcNow())
    {
        report_.Hide(work_.Path().u8string(), "(temporary folder)");
        report_.Hide(fs::absolute(check.project).u8string(), "(project)");
    }

    int Run()
    {
        FindComputers();
        Part("Connection", [this] { Connection(); });
        PackedProject const copy = CopyProject(wanted_.project, work_.Path() / "alone");
        alone_ = copy.loaded;
        if (wanted_.example) GiveWork(alone_);
        std::string const name = fs::canonical(wanted_.project).filename().u8string();
        report_.Detail("Project: " + (wanted_.example ? "the Pong example, with 16 environments and long rollouts" : name));
        Part("What to expect", [this] { Expect(); });
        shared_ = CopyProject(alone_.root, work_.Path() / "shared").loaded;
        Part("Training", [this] { Training(); });
        Part("Evaluation", [this] { Evaluation(); });
        if (refused_.empty())
        {
            Part("Bench", [this] { Bench(); });
            Part("A computer that goes away", [this] { Unplugged(); });
        }
        std::cout << "The report is in " << fs::absolute(wanted_.report).string() << std::endl;
        return report_.Good() ? 0 : 1;
    }

private:
    /** @brief One part: what goes wrong in it is a line of the report, and the next ones are tried. */
    void Part(std::string const& name, std::function<void()> const& work)
    {
        std::cout << "== " << name << std::endl;
        try
        {
            work();
        }
        catch (std::exception const& error)
        {
            if (StopSignals::Requested()) throw;
            report_.Conclude(Verdict::Problem, name + ": " + error.what());
        }
    }

    distributed::ComputersSeen Look()
    {
        distributed::ComputersSeen const seen = distributed::ComputerWatch().Look(LookPatience);
        for (std::string const& address : seen.addresses) report_.Hide(address, "(address)");
        for (distributed::WatchedComputer const& computer : seen.computers) report_.Hide(computer.address, "(address)");
        if (!seen.problem.empty()) throw std::runtime_error(seen.problem);
        return seen;
    }

    static std::vector<distributed::WatchedComputer> Ready(distributed::ComputersSeen const& seen)
    {
        std::vector<distributed::WatchedComputer> ready;
        std::copy_if(seen.computers.begin(), seen.computers.end(), std::back_inserter(ready), [](distributed::WatchedComputer const& computer) {
            return computer.enabled && computer.state == distributed::ComputerState::Ready;
        });
        return ready;
    }

    void FindComputers()
    {
        std::cout << "== Looking for the other computer" << std::endl;
        distributed::ComputersSeen seen = Look();
        if (Ready(seen).empty())
        {
            for (distributed::WatchedComputer const& computer : seen.computers)
                if (!computer.advice.empty()) std::cout << computer.name << ": " << computer.advice << "\n";
            std::cout << "Start ppokit-worker on the other computer, type here the code it shows, then Enter: " << std::flush;
            std::string code;
            if (!std::getline(std::cin, code) || code.empty())
                throw std::runtime_error("no other computer is there. Start ppokit-worker on it, then add it with: ppokit-run computers add CODE");
            distributed::PairedComputers paired;
            std::cout << distributed::AddComputer(paired, code, {}, MeetPatience, Listener()).name << " is added." << std::endl;
            seen = Look();
        }
        computers_ = Ready(seen);
        if (computers_.empty()) throw std::runtime_error("the other computer was added and is not ready. Look at: ppokit-run computers list");
        std::string names;
        report_.Detail("This computer: " + computers_.front().variant + ", " + std::to_string(std::thread::hardware_concurrency()) + " threads");
        for (distributed::WatchedComputer const& computer : computers_)
        {
            names += (names.empty() ? "" : ", ") + computer.name;
            report_.Detail(computer.name + ": " + computer.variant + ", PPOStudio " + computer.version + ", " + std::to_string(computer.offeredThreads) + " threads");
        }
        report_.Conclude(Verdict::Good, "Found: " + names);
    }

    void Connection()
    {
        distributed::PairedComputers paired;
        for (distributed::WatchedComputer const& computer : computers_)
        {
            distributed::ComputerMeasure const measure = distributed::MeasureComputer(paired, computer.id, MeetPatience, Listener());
            report_.Conclude(Verdict::Good, "Connection: " + measure.name + ", " + Fixed(static_cast<double>(measure.latency.count()) / 1000.0, 2)
                + " ms round trip, " + Fixed(measure.sendMebibytesPerSecond, 0) + " MiB/s sent, " + Fixed(measure.receiveMebibytesPerSecond, 0) + " MiB/s received");
        }
    }

    /** @brief The first command that shares: the user of the other computer is asked now, so that no measure counts the answer. */
    void Expect()
    {
        std::cout << "Look at the other computer: click Allow when it asks whether this project may run." << std::endl;
        Outcome const outcome = Program({"computers", "estimate", "--json", "--project", alone_.root.u8string()}, [](std::vector<std::string> const& lines) {
            for (std::string const& line : lines)
                if (line.rfind('{', 0) != 0) std::cout << "  " << line << std::endl;
            return true;
        });
        auto const answer = std::find_if(outcome.lines.begin(), outcome.lines.end(), [](std::string const& line) { return line.rfind('{', 0) == 0; });
        if (outcome.exitCode != 0 || answer == outcome.lines.end()) throw std::runtime_error(WhyFailed(outcome));
        Json const estimate = Json::parse(*answer);
        refused_ = estimate.at("refused").get<std::string>();
        if (!refused_.empty()) return report_.Conclude(Verdict::NotTried, "Shared training of this project: " + refused_);
        if (estimate.at("needs_random_key").get<bool>()) AddRandomKey(alone_);
        for (Json const& computer : estimate.at("computers"))
            if (!computer.at("this").get<bool>() && computer.at("environments").get<std::size_t>() != 0) plays_ = true;
        report_.Conclude(Verdict::Good, "Foreseen: " + estimate.at("sentence").get<std::string>());
    }

    /** @brief The same training alone then shared, long enough to be timed: the evaluation plays the policy it makes. */
    void Training()
    {
        updates_ = 2;
        Outcome alone;
        for (;;)
        {
            alone = Train(alone_, false);
            if (alone.seconds >= wanted_.seconds || updates_ >= MostUpdates) break;
            updates_ = std::min(MostUpdates, Longer(updates_, alone.seconds));
        }
        if (!refused_.empty()) return;
        Outcome const shared = Train(shared_, true);
        Compare("Training, " + std::to_string(updates_) + " updates", alone.seconds, shared.seconds,
            Weights(alone_.LatestCheckpoint()) == Weights(shared_.LatestCheckpoint()) && Weights(alone_.Policy()) == Weights(shared_.Policy()), "checkpoints");
    }

    Outcome Train(schema::Project const& copy, bool shared)
    {
        Arguments arguments{"train", "--project", copy.root.u8string(), "--fresh", "--updates", std::to_string(updates_), "--evaluate-every", NoEvaluation};
        if (shared) arguments.push_back("--computers");
        return Must(arguments, shared);
    }

    void Evaluation()
    {
        fs::path const suite = alone_.Evaluations() / (std::string(SuiteName) + ".json");
        Json document = FirstSuite();
        Json const& seeds = document.at("seeds");
        std::uint64_t const first = seeds.is_array() ? seeds.at(0).get<std::uint64_t>() : seeds.at("first").get<std::uint64_t>();
        std::uint64_t count = seeds.is_array() ? seeds.size() : seeds.at("count").get<std::uint64_t>();
        document["suite"] = SuiteName;
        document.erase("during_training");
        document.erase("best");
        fs::path const written = alone_.Checkpoints() / ("evaluation_" + std::string(SuiteName) + ".json");
        // What the command says of a suite that nobody else can play.
        std::string stays;
        auto const evaluate = [&](bool shared) {
            fs::remove(written);
            Arguments arguments{"eval", "--project", alone_.root.u8string(), "--suite", SuiteName, "--model", "LATEST"};
            if (shared) arguments.push_back("--computers");
            Outcome const outcome = Program(arguments);
            // Exit code 1: the policy, hardly trained, does not pass the suite.
            if (!fs::exists(written)) throw std::runtime_error(WhyFailed(outcome));
            if (shared)
            {
                auto const said = std::find_if(outcome.lines.begin(), outcome.lines.end(),
                    [](std::string const& line) { return line.rfind("This computer alone plays the suite", 0) == 0; });
                if (said != outcome.lines.end()) stays = *said;
                else RequireHelp(outcome);
            }
            return std::make_pair(outcome.seconds, Content(written));
        };
        std::pair<double, std::string> alone;
        for (;;)
        {
            document["seeds"] = Json{{"first", first}, {"count", count}};
            WriteJson(suite, document, "suite of the check");
            alone = evaluate(false);
            if (alone.first >= wanted_.seconds || count >= MostSeeds) break;
            count = std::min(MostSeeds, Longer(count, alone.first));
        }
        // Without a shared training, this is the first time that the other computer is asked: not timed.
        if (!refused_.empty()) (void)evaluate(true);
        auto const shared = evaluate(true);
        std::string const what = "Evaluation, " + std::to_string(count) + " seeds";
        bool const same = alone.second == shared.second;
        if (stays.empty()) Compare(what, alone.first, shared.first, same, "reports");
        else report_.Conclude(same ? Verdict::Good : Verdict::Problem, what + ": " + (same ? "the same " : "OTHER ") + "reports. " + stays);
    }

    /** @brief The first suite of the project whose episodes can be shared, or the first one. */
    Json FirstSuite() const
    {
        std::vector<fs::path> files;
        if (fs::is_directory(alone_.Evaluations()))
            for (fs::directory_entry const& entry : fs::directory_iterator(alone_.Evaluations()))
                if (entry.path().extension() == ".json") files.push_back(entry.path());
        if (files.empty()) throw std::runtime_error("the project has no suite in its folder eval");
        std::sort(files.begin(), files.end());
        std::vector<Json> suites;
        std::transform(files.begin(), files.end(), std::back_inserter(suites), ReadJson);
        auto const shareable = std::find_if(suites.begin(), suites.end(), [](Json const& suite) { return suite.value("environment_scope", "") != "campaign"; });
        return shareable == suites.end() ? suites.front() : *shareable;
    }

    void Bench()
    {
        fs::path const file = work_.Path() / "bench.json";
        std::uint64_t const updates = std::min<std::uint64_t>(updates_, 5);
        Must({"bench", "--computers", "--project", alone_.root.u8string(), "--updates", std::to_string(updates), "--json", file.u8string()}, true);
        std::string best;
        Json const document = ReadJson(file);
        for (Json const& row : document.at("measures"))
        {
            std::string shares;
            for (Json const& computer : row.at("computers"))
                shares += (shares.empty() ? "" : ", ") + computer.at("name").get<std::string>() + " " + std::to_string(computer.at("environments").get<std::size_t>());
            std::string line = "Bench, environments: " + shares + "\n ";
            for (char const* const figure : {"collection", "learning", "network", "waiting", "update"})
                line += " " + std::string(figure) + " " + Fixed(row.at(std::string(figure) + "_seconds").get<double>(), 3) + " s";
            best = Fixed(row.at("speedup").get<double>(), 2);
            report_.Detail(line + ", " + best + "x, " + Fixed(row.at("received_bytes").get<double>() / 1048576.0, 1) + " MiB received per update");
        }
        report_.Conclude(Verdict::Good, "Bench: one update of the training is " + best + "x as fast with every computer");
    }

    /** @brief A training goes on without a computer that is unplugged, and is resumed alone without a missing update. */
    void Unplugged()
    {
        if (!plays_) return report_.Conclude(Verdict::NotTried, "A computer that goes away: the others get no environment of this project, so nothing would be lost");
        std::string const project = shared_.root.u8string();
        std::uint64_t const start = Updates();
        std::uint64_t lost = 0;
        bool asked = false;
        std::string said;
        auto const begun = Clock::now();
        auto looked = begun;
        Program({"train", "--project", project, "--resume", "--updates", "100000000", "--save-every", "1", "--evaluate-every", NoEvaluation, "--computers"},
            [&](std::vector<std::string> const& lines) {
                for (std::string const& line : lines)
                    if (said.empty() && line.find(" no longer helps") != std::string::npos) said = line;
                if (Clock::now() - looked < 500ms) return true;
                looked = Clock::now();
                std::uint64_t const made = Updates();
                if (!said.empty() && lost == 0)
                {
                    lost = made + 1;
                    std::cout << said << std::endl;
                }
                if (!asked && made > start)
                {
                    asked = true;
                    std::cout << ">>> Unplug the network cable of the other computer now, or turn its Wi-Fi off. <<<" << std::endl;
                }
                if (said.empty()) return Clock::now() - begun < UnplugPatience;
                // Two updates without it.
                return made < lost + 1;
            });
        if (said.empty()) return report_.Conclude(Verdict::NotTried, "A computer that goes away: none was unplugged in " + std::to_string(UnplugPatience.count()) + " s");
        report_.Detail("When it was unplugged: " + said);
        std::uint64_t const before = Updates();
        Must({"train", "--project", project, "--resume", "--updates", "1", "--evaluate-every", NoEvaluation}, false);
        std::vector<runtime::UpdateRecord> const made = runtime::LoadRunLog(shared_.Journal()).updates;
        bool whole = made.size() > before - std::min<std::uint64_t>(before, 1);
        for (std::size_t index = 0; index < made.size(); ++index) whole = whole && made[index].update == index + 1;
        report_.Conclude(whole ? Verdict::Good : Verdict::Problem, whole ? "A computer that goes away: the training went on without it, and resumed alone from its last save"
                                                                      : "A computer that goes away: updates are missing in the journal");
        std::cout << ">>> Plug it again. <<<" << std::endl;
        for (auto const waiting = Clock::now(); Clock::now() - waiting < ReturnPatience;)
        {
            RequireNoStop();
            if (Ready(Look()).size() >= computers_.size())
                return report_.Conclude(Verdict::Good, "A computer that comes back: ready again, nothing to type");
        }
        report_.Conclude(Verdict::NotTried, "A computer that comes back: not seen in " + std::to_string(ReturnPatience.count()) + " s");
    }

    std::uint64_t Updates() const
    {
        std::vector<runtime::UpdateRecord> const updates = runtime::LoadRunLog(shared_.Journal()).updates;
        return updates.empty() ? 0 : updates.back().update;
    }

    /** @brief What `count` becomes for a work that took `seconds`, start of the program included, to last long enough. */
    std::uint64_t Longer(std::uint64_t count, double seconds) const
    {
        double const factor = std::min(std::max(1.5 * wanted_.seconds / std::max(seconds, 0.01), 2.0), 20.0);
        return static_cast<std::uint64_t>(std::ceil(static_cast<double>(count) * factor));
    }

    void Compare(std::string const& what, double alone, double shared, bool same, std::string const& files)
    {
        std::string const times = Fixed(alone, 1) + " s alone, " + Fixed(shared, 1) + " s together, " + Fixed(alone / shared, 2) + "x";
        // The C library picks its functions, such as `sin`, by processor: the last bit may then change.
        std::string const found = same ? "the same " + files : "OTHER " + files + " (normal only between two kinds of processor)";
        report_.Conclude(same ? Verdict::Good : Verdict::Problem, what + ": " + found + ", " + times);
    }

    /** @brief Runs ppokit-run until it ends, or until `goesOn`, called about twenty times a second with its new lines, says no. */
    Outcome Program(Arguments const& arguments, std::function<bool(std::vector<std::string> const&)> const& goesOn = {})
    {
        editor::Process process;
        auto const started = Clock::now();
        process.Start(self_, arguments, work_.Path());
        Outcome outcome;
        for (bool running = true; running;)
        {
            running = process.Running();
            std::vector<std::string> const lines = process.TakeLines();
            outcome.lines.insert(outcome.lines.end(), lines.begin(), lines.end());
            if (goesOn && !goesOn(lines)) process.Kill();
            RequireNoStop();
            if (running) std::this_thread::sleep_for(20ms);
        }
        outcome.seconds = SecondsSince(started);
        outcome.exitCode = process.ExitCode().value_or(-1);
        return outcome;
    }

    Outcome Must(Arguments const& arguments, bool shared)
    {
        Outcome outcome = Program(arguments);
        if (outcome.exitCode != 0) throw std::runtime_error(WhyFailed(outcome));
        if (shared) RequireHelp(outcome);
        return outcome;
    }

    void RequireHelp(Outcome const& outcome) const
    {
        for (distributed::WatchedComputer const& computer : computers_)
            if (!outcome.Says(computer.name + " helps with ")) throw std::runtime_error(computer.name + " did not help. " + WhyFailed(outcome));
    }

    /** @brief Its last words. */
    static std::string WhyFailed(Outcome const& outcome)
    {
        std::string text = "exit code " + std::to_string(outcome.exitCode);
        std::size_t const from = outcome.lines.size() - std::min<std::size_t>(outcome.lines.size(), 6);
        for (std::size_t index = from; index < outcome.lines.size(); ++index) text += "\n           " + outcome.lines[index];
        return text;
    }

    static distributed::ProgressListener Listener()
    {
        return {[](std::string const& line) { std::cout << line << std::endl; }, &StopSignals::Requested};
    }

    static void RequireNoStop()
    {
        if (StopSignals::Requested()) throw std::runtime_error("the check was stopped");
    }

    fs::path self_;
    ComputersCheck wanted_;
    TemporaryFolder work_{"check"};
    Report report_;
    std::vector<distributed::WatchedComputer> computers_;
    schema::Project alone_;
    schema::Project shared_;
    /** @brief Why the training of this project is not shared; empty when it is. */
    std::string refused_;
    /** @brief Others get environments of the training. */
    bool plays_ = false;
    std::uint64_t updates_ = 2;
};

} // namespace

int CheckComputers(fs::path const& self, ComputersCheck const& check)
{
    RequireBuilt(schema::LoadProject(check.project));
    StopSignals const signals("Stopping the check (Ctrl+C again to kill)...\n");
    return Check(self, check).Run();
}

void AddRandomKey(schema::Project const& copy)
{
    Json training = std::filesystem::exists(copy.Training()) ? ReadJson(copy.Training()) : Json{{"schema", "ppokit.train/1"}};
    training["random"] = "per_environment";
    WriteJson(copy.Training(), training, "training settings");
}

} // namespace ppokit::tools
