/**
 * @file tools/ppokit_run_tools.cpp
 * @brief `ppokit-run rewards` (the reward analyzer of a run journal) and `ppokit-run sweep`
 *        (several seeds, settings and weight sets trained on copies of a project, then
 *        ranked by an independent evaluation).
 * @details Neither command loads the project's libraries itself: `rewards` reads a journal,
 * `sweep` starts this same program (train, then eval) on generated copies of the project, at
 * most `--parallel` at once. The source project is never written. See
 * docs/stabilization.md.
 */
#include "ppokit_run_tools.hpp"

#include "ppokit/editor/process.hpp"
#include "ppokit/editor/reward_analyzer.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/project.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace ppokit::tools {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

/** @brief The value of option `name` at `index`, moving past it. */
std::string Value(int argc, char** argv, int& index, std::string const& name)
{
    if (index + 1 >= argc)
    {
        throw ToolUsageError(name + " requires a value");
    }
    return argv[++index];
}

std::size_t Count(std::string const& text, std::string const& name, bool zero)
{
    std::size_t used = 0;
    unsigned long long value = 0;
    try
    {
        value = std::stoull(text, &used);
    }
    catch (std::exception const&)
    {
        used = 0;
    }
    if (used != text.size() || text.empty() || text[0] == '-' || (!zero && value == 0))
    {
        throw ToolUsageError(name + " requires a " + (zero ? "non-negative" : "positive") + " integer: '" + text + "'");
    }
    return static_cast<std::size_t>(value);
}

Json ReadJson(fs::path const& path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        throw std::runtime_error("cannot read " + path.string());
    }
    try
    {
        return Json::parse(in);
    }
    catch (Json::parse_error const& error)
    {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

void WriteJson(fs::path const& path, Json const& value)
{
    fs::path const temporary = path.string() + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out << value.dump(2) << '\n';
        if (!out)
        {
            throw std::runtime_error("cannot write " + temporary.string());
        }
    }
    fs::rename(temporary, path);
}

/** @brief This program, to start it again for each run of a sweep. */
fs::path SelfPath(char const* argv0)
{
#if defined(_WIN32)
    std::wstring buffer(32768, L'\0');
    DWORD const length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length != 0 && length < buffer.size())
    {
        buffer.resize(length);
        return fs::path(buffer);
    }
#else
    std::error_code error;
    fs::path const self = fs::read_symlink("/proc/self/exe", error);
    if (!error)
    {
        return self;
    }
#endif
    return fs::absolute(argv0);
}

// ---------------------------------------------------------------------------------------------
// ppokit-run rewards

int Rewards(int argc, char** argv)
{
    fs::path project;
    fs::path journal;
    std::size_t last = 0;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project") project = Value(argc, argv, index, argument);
        else if (argument == "--journal") journal = Value(argc, argv, index, argument);
        else if (argument == "--last") last = Count(Value(argc, argv, index, argument), argument, false);
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (project.empty() == journal.empty())
    {
        throw ToolUsageError("rewards reads --project DIR or --journal FILE");
    }
    if (journal.empty())
    {
        journal = schema::LoadProject(project).Journal();
    }
    runtime::RunLog const log = runtime::LoadRunLog(journal);
    std::cout << editor::FormatRewardAnalysis(editor::AnalyzeRewards(log, last));
    return 0;
}

// ---------------------------------------------------------------------------------------------
// ppokit-run sweep

/** @brief A named set of overrides: training.json "ppo" values, or task.json reward weights. */
struct Variant final
{
    std::string name;
    Json values = Json::object();
};

struct SweepSpec final
{
    fs::path output;
    std::uint64_t updates = 0;
    std::vector<std::uint64_t> seeds;
    std::vector<Variant> settings;
    std::vector<Variant> weights;
    std::string suite;
    std::string rankBy = "success_rate";
    std::size_t threads = 1;
};

bool IsName(std::string const& name)
{
    return !name.empty() && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
            || c == '.';
    });
}

std::vector<Variant> ReadVariants(Json const& root, char const* key, char const* values, fs::path const& source)
{
    std::vector<Variant> variants;
    if (!root.contains(key))
    {
        variants.push_back({"base", Json::object()});
        return variants;
    }
    Json const& list = root.at(key);
    if (!list.is_array() || list.empty())
    {
        throw std::runtime_error(source.string() + ": \"" + key + "\" is a non-empty array");
    }
    for (Json const& item : list)
    {
        if (!item.is_object() || !item.contains("name") || !item.at("name").is_string()
            || !IsName(item.at("name").get<std::string>()))
        {
            throw std::runtime_error(source.string() + ": every entry of \"" + key
                + "\" has a \"name\" made of letters, digits, '_', '-' and '.'");
        }
        Variant variant{item.at("name").get<std::string>(), item.value(values, Json::object())};
        if (!variant.values.is_object())
        {
            throw std::runtime_error(source.string() + ": \"" + key + "\"." + variant.name + "." + values
                + " is an object");
        }
        for (Variant const& other : variants)
        {
            if (other.name == variant.name)
            {
                throw std::runtime_error(source.string() + ": two entries of \"" + key + "\" are named '"
                    + variant.name + "'");
            }
        }
        variants.push_back(std::move(variant));
    }
    return variants;
}

/** @brief `path` made absolute and canonical, without a trailing separator. */
fs::path Canonical(fs::path const& path)
{
    fs::path result = fs::weakly_canonical(fs::absolute(path)).lexically_normal();
    return !result.has_filename() && result.has_parent_path() ? result.parent_path() : result;
}

/** @brief True when `path` is `folder` or lies below it. */
bool Within(fs::path const& path, fs::path const& folder)
{
    fs::path const inner = Canonical(path);
    fs::path const outer = Canonical(folder);
    auto const [end, unused] = std::mismatch(outer.begin(), outer.end(), inner.begin(), inner.end());
    (void)unused;
    return end == outer.end();
}

/** @brief Copies `from` into `to`, recursively, leaving out the folder `skipped` wherever it lies. */
void CopyTree(fs::path const& from, fs::path const& to, fs::path const& skipped)
{
    fs::create_directories(to);
    for (fs::directory_entry const& entry : fs::directory_iterator(from))
    {
        fs::path const target = to / entry.path().filename();
        if (entry.is_directory() && !entry.is_symlink())
        {
            if (Canonical(entry.path()) != skipped)
            {
                CopyTree(entry.path(), target, skipped);
            }
            continue;
        }
        fs::copy(entry.path(), target, fs::copy_options::copy_symlinks);
    }
}

SweepSpec ReadSweep(fs::path const& path, fs::path const& project)
{
    Json const root = ReadJson(path);
    if (!root.is_object() || root.value("schema", "") != "ppokit.sweep/1")
    {
        throw std::runtime_error(path.string() + ": expected \"schema\": \"ppokit.sweep/1\"");
    }
    for (auto const& item : root.items())
    {
        static char const* const known[] = {"schema", "output", "updates", "seeds", "settings", "weights", "suite",
            "rank_by", "threads"};
        if (std::find_if(std::begin(known), std::end(known), [&](char const* key) { return item.key() == key; })
            == std::end(known))
        {
            throw std::runtime_error(path.string() + ": unknown key '" + item.key() + "'");
        }
    }
    SweepSpec spec;
    // Beside the spec unless it says otherwise: the project folder itself is never written.
    fs::path const folder = fs::absolute(path).parent_path();
    spec.output = folder / root.value("output", path.stem().string() + ".sweep");
    if (Within(spec.output, project))
    {
        throw std::runtime_error(path.string() + ": the sweep output " + spec.output.string()
            + " is inside the project; the project is never written: put the spec or its \"output\" outside it");
    }
    if (!root.contains("updates") || !root.at("updates").is_number_unsigned() || root.at("updates").get<std::uint64_t>() == 0)
    {
        throw std::runtime_error(path.string() + ": \"updates\" is the positive budget of every run");
    }
    spec.updates = root.at("updates").get<std::uint64_t>();
    if (!root.contains("seeds") || !root.at("seeds").is_array() || root.at("seeds").empty())
    {
        throw std::runtime_error(path.string() + ": \"seeds\" lists at least one seed");
    }
    for (Json const& seed : root.at("seeds"))
    {
        if (!seed.is_number_unsigned() || seed.get<std::uint64_t>() > std::numeric_limits<std::uint32_t>::max())
        {
            throw std::runtime_error(path.string() + ": a seed is an integer from 0 to 4294967295");
        }
        spec.seeds.push_back(seed.get<std::uint64_t>());
    }
    spec.settings = ReadVariants(root, "settings", "ppo", path);
    spec.weights = ReadVariants(root, "weights", "rewards", path);
    if (!root.contains("suite") || !root.at("suite").is_string())
    {
        throw std::runtime_error(path.string() + ": \"suite\" names the eval/ suite that ranks the runs");
    }
    spec.suite = root.at("suite").get<std::string>();
    spec.rankBy = root.value("rank_by", spec.rankBy);
    if (root.contains("threads"))
    {
        spec.threads = Count(root.at("threads").dump(), "threads", false);
    }
    return spec;
}

/** @brief One training run of the sweep: a settings variant, a weight variant, a seed. */
struct SweepRun final
{
    Variant const* settings = nullptr;
    Variant const* weights = nullptr;
    std::uint64_t seed = 0;
    std::string name;
    fs::path folder;

    fs::path Project() const { return folder / "project"; }
    fs::path Result() const { return folder / "result.json"; }
    fs::path Log() const { return folder / "run.log"; }
};

/**
 * @brief Copies the project into `run.Project()` (its checkpoints left out)
 *        and applies the run's overrides to the copy's training.json and task.json.
 */
void PrepareCopy(fs::path const& project, SweepRun const& run)
{
    schema::Project const source = schema::LoadProject(project);
    fs::path const target = run.Project();
    fs::remove_all(target);
    // The output lies outside the project (ReadSweep): only the checkpoints are left out.
    CopyTree(project, target, Canonical(source.Checkpoints()));
    schema::Project const copy = schema::LoadProject(target);
    Json training = ReadJson(copy.Training());
    Json& ppo = training["ppo"];
    for (auto const& item : run.settings->values.items())
    {
        ppo[item.key()] = item.value();
    }
    ppo["seed"] = run.seed;
    WriteJson(copy.Training(), training);
    if (!run.weights->values.empty())
    {
        Json task = ReadJson(copy.Task());
        for (auto const& item : run.weights->values.items())
        {
            if (!task.contains("rewards") || !task.at("rewards").contains(item.key()) || !item.value().is_number())
            {
                throw std::runtime_error("sweep: weights '" + run.weights->name + "': '" + item.key()
                    + "' is not a reward channel of task.json, or its weight is not a number");
            }
            task["rewards"][item.key()]["weight"] = item.value();
        }
        WriteJson(copy.Task(), task);
    }
}

/** @brief Runs `program arguments` in `folder`, appending its output to `log`; its exit code. */
int RunLogged(fs::path const& program, std::vector<std::string> const& arguments, fs::path const& folder,
    fs::path const& log)
{
    editor::Process process;
    process.Start(program, arguments, folder);
    std::ofstream out(log, std::ios::binary | std::ios::app);
    out << "$ " << process.CommandLine() << '\n';
    while (process.Running())
    {
        for (std::string const& line : process.TakeLines()) out << line << '\n';
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    for (std::string const& line : process.TakeLines()) out << line << '\n';
    return process.ExitCode().value_or(-1);
}

/**
 * @brief Trains one run on its copy for the common budget, then evaluates its last policy on
 *        the suite (seeds disjoint from training: the suite's own), and records the figures.
 */
void Execute(fs::path const& self, fs::path const& project, SweepSpec const& spec, SweepRun const& run)
{
    fs::create_directories(run.folder);
    fs::remove(run.Log());
    PrepareCopy(project, run);
    auto const started = std::chrono::steady_clock::now();
    std::string const copy = run.Project().string();
    int const trained = RunLogged(self,
        {"train", "--project", copy, "--fresh", "--updates", std::to_string(spec.updates), "--threads",
            std::to_string(spec.threads), "--evaluate-every", "1000000000"},
        run.folder, run.Log());
    double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    Json result{{"run", run.name}, {"settings", run.settings->name}, {"weights", run.weights->name},
        {"seed", run.seed}, {"train_exit", trained}, {"train_seconds", seconds}};
    schema::Project const copied = schema::LoadProject(run.Project());
    if (fs::exists(copied.Journal()))
    {
        runtime::RunLog const log = runtime::LoadRunLog(copied.Journal());
        std::uint64_t steps = 0;
        for (runtime::UpdateRecord const& update : log.updates) steps += update.rewards.steps;
        result["updates"] = log.updates.empty() ? 0 : log.updates.back().update;
        result["transitions"] = steps;
        result["transitions_per_second"] = seconds > 0.0 ? static_cast<double>(steps) / seconds : 0.0;
    }
    int const evaluated = trained != 0
        ? -1
        : RunLogged(self, {"eval", "--project", copy, "--suite", spec.suite, "--model", "LATEST"}, run.folder, run.Log());
    result["eval_exit"] = evaluated;
    fs::path const report = copied.Checkpoints() / ("evaluation_" + spec.suite + ".json");
    if (trained == 0 && fs::exists(report))
    {
        Json const evaluation = ReadJson(report);
        result["metrics"] = evaluation.value("metrics", Json::object());
        result["passed"] = evaluation.value("passed", false);
    }
    WriteJson(run.Result(), result);
}

double Median(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    std::size_t const middle = values.size() / 2;
    return values.size() % 2 == 1 ? values[middle] : 0.5 * (values[middle - 1] + values[middle]);
}

/** @brief The figures of each configuration (settings x weights) over its seeds, best first. */
Json Summarize(SweepSpec const& spec, std::vector<SweepRun> const& runs)
{
    Json configurations = Json::array();
    for (Variant const& settings : spec.settings)
    {
        for (Variant const& weights : spec.weights)
        {
            std::vector<double> scores;
            std::vector<double> returns;
            double seconds = 0.0;
            double transitions = 0.0;
            std::size_t passed = 0;
            std::size_t failed = 0;
            Json seeds = Json::array();
            for (SweepRun const& run : runs)
            {
                if (run.settings != &settings || run.weights != &weights || !fs::exists(run.Result())) continue;
                Json const result = ReadJson(run.Result());
                seeds.push_back(run.seed);
                seconds += result.value("train_seconds", 0.0);
                transitions += result.value("transitions", 0.0);
                Json const metrics = result.value("metrics", Json::object());
                if (!metrics.contains(spec.rankBy) || !metrics.at(spec.rankBy).is_number())
                {
                    ++failed;
                    continue;
                }
                scores.push_back(metrics.at(spec.rankBy).get<double>());
                if (metrics.contains("mean_return") && metrics.at("mean_return").is_number())
                    returns.push_back(metrics.at("mean_return").get<double>());
                passed += result.value("passed", false) ? 1 : 0;
            }
            double mean = 0.0;
            for (double const score : scores) mean += score;
            mean = scores.empty() ? 0.0 : mean / static_cast<double>(scores.size());
            double variance = 0.0;
            for (double const score : scores) variance += (score - mean) * (score - mean);
            double const deviation = scores.size() < 2 ? 0.0 : std::sqrt(variance / static_cast<double>(scores.size() - 1));
            double meanReturn = 0.0;
            for (double const value : returns) meanReturn += value;
            meanReturn = returns.empty() ? 0.0 : meanReturn / static_cast<double>(returns.size());
            configurations.push_back(Json{{"settings", settings.name}, {"weights", weights.name}, {"seeds", seeds},
                {"evaluated", scores.size()}, {"failed", failed}, {"mean", mean}, {"median", Median(scores)},
                {"std", deviation},
                {"min", scores.empty() ? 0.0 : *std::min_element(scores.begin(), scores.end())},
                {"max", scores.empty() ? 0.0 : *std::max_element(scores.begin(), scores.end())},
                {"mean_return", meanReturn},
                {"gates_passed", scores.empty() ? 0.0 : static_cast<double>(passed) / static_cast<double>(scores.size())},
                {"transitions", transitions}, {"train_seconds", seconds},
                {"transitions_per_second", seconds > 0.0 ? transitions / seconds : 0.0}});
        }
    }
    std::vector<Json> sorted(configurations.begin(), configurations.end());
    std::stable_sort(sorted.begin(), sorted.end(), [](Json const& left, Json const& right) {
        bool const leftEvaluated = left.at("evaluated").get<std::size_t>() != 0;
        bool const rightEvaluated = right.at("evaluated").get<std::size_t>() != 0;
        if (leftEvaluated != rightEvaluated) return leftEvaluated;
        if (left.at("mean").get<double>() != right.at("mean").get<double>())
            return left.at("mean").get<double>() > right.at("mean").get<double>();
        return left.at("mean_return").get<double>() > right.at("mean_return").get<double>();
    });
    return Json{{"schema", "ppokit.sweep-summary/1"}, {"suite", spec.suite}, {"rank_by", spec.rankBy},
        {"updates", spec.updates}, {"configurations", sorted}};
}

std::string FormatSummary(Json const& summary)
{
    std::ostringstream text;
    text << "Ranked by " << summary.at("rank_by").get<std::string>() << " on suite '"
         << summary.at("suite").get<std::string>() << "' (mean over seeds; no configuration is promoted):\n";
    char line[256];
    std::snprintf(line, sizeof(line), "  %-4s %-20s %-16s %5s %9s %9s %9s %9s %9s %12s\n", "rank", "settings", "weights",
        "seeds", "mean", "median", "std", "min", "max", "steps/s");
    text << line;
    std::size_t rank = 1;
    for (Json const& configuration : summary.at("configurations"))
    {
        std::snprintf(line, sizeof(line), "  %-4zu %-20.20s %-16.16s %5zu %9.4g %9.4g %9.4g %9.4g %9.4g %12.4g\n", rank++,
            configuration.at("settings").get<std::string>().c_str(),
            configuration.at("weights").get<std::string>().c_str(), configuration.at("evaluated").get<std::size_t>(),
            configuration.at("mean").get<double>(), configuration.at("median").get<double>(),
            configuration.at("std").get<double>(), configuration.at("min").get<double>(),
            configuration.at("max").get<double>(), configuration.at("transitions_per_second").get<double>());
        text << line;
    }
    return text.str();
}

int Sweep(int argc, char** argv)
{
    fs::path project;
    fs::path specPath;
    std::size_t parallel = 1;
    bool resume = false;
    for (int index = 2; index < argc; ++index)
    {
        std::string const argument = argv[index];
        if (argument == "--project") project = Value(argc, argv, index, argument);
        else if (argument == "--spec") specPath = Value(argc, argv, index, argument);
        else if (argument == "--parallel") parallel = Count(Value(argc, argv, index, argument), argument, false);
        else if (argument == "--resume") resume = true;
        else throw ToolUsageError("unknown argument '" + argument + "'");
    }
    if (project.empty() || specPath.empty())
    {
        throw ToolUsageError("sweep requires --project DIR and --spec FILE");
    }
    project = fs::absolute(project);
    SweepSpec spec = ReadSweep(specPath, project);
    fs::path const self = SelfPath(argv[0]);
    if (fs::exists(spec.output) && !resume && !fs::is_empty(spec.output))
    {
        throw std::runtime_error("sweep: " + spec.output.string()
            + " already holds runs: --resume completes them, or choose another \"output\"");
    }
    fs::create_directories(spec.output);
    std::vector<SweepRun> runs;
    for (Variant const& settings : spec.settings)
    {
        for (Variant const& weights : spec.weights)
        {
            for (std::uint64_t const seed : spec.seeds)
            {
                SweepRun run;
                run.settings = &settings;
                run.weights = &weights;
                run.seed = seed;
                run.name = settings.name + "__" + weights.name + "__seed" + std::to_string(seed);
                run.folder = spec.output / run.name;
                runs.push_back(std::move(run));
            }
        }
    }
    std::vector<SweepRun const*> pending;
    for (SweepRun const& run : runs)
    {
        // A finished run keeps its result: --resume only runs the others again, from the start.
        if (!fs::exists(run.Result())) pending.push_back(&run);
    }
    std::cout << "Sweep: " << runs.size() << " runs (" << spec.settings.size() << " settings x " << spec.weights.size()
              << " weight sets x " << spec.seeds.size() << " seeds), " << pending.size() << " to run, " << parallel
              << " at once, " << spec.updates << " updates each, into " << spec.output.string() << ".\n";
    std::size_t next = 0;
    std::vector<std::thread> workers;
    std::vector<std::string> failures;
    std::mutex lock;
    for (std::size_t worker = 0; worker < std::min(parallel, pending.size()); ++worker)
    {
        workers.emplace_back([&] {
            for (;;)
            {
                SweepRun const* run = nullptr;
                {
                    std::lock_guard<std::mutex> guard(lock);
                    if (next == pending.size()) return;
                    run = pending[next++];
                    std::cout << "  start " << run->name << std::endl;
                }
                try
                {
                    Execute(self, project, spec, *run);
                    std::lock_guard<std::mutex> guard(lock);
                    std::cout << "  done  " << run->name << std::endl;
                }
                catch (std::exception const& error)
                {
                    std::lock_guard<std::mutex> guard(lock);
                    failures.push_back(run->name + ": " + error.what());
                    std::cout << "  failed " << run->name << ": " << error.what() << std::endl;
                }
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
    Json const summary = Summarize(spec, runs);
    WriteJson(spec.output / "summary.json", summary);
    std::string const text = FormatSummary(summary);
    std::ofstream(spec.output / "summary.txt", std::ios::binary | std::ios::trunc) << text;
    std::cout << text;
    return failures.empty() ? 0 : 1;
}

} // namespace

ToolUsageError::ToolUsageError(std::string const& message) : std::runtime_error(message) {}

bool IsTool(int argc, char** argv)
{
    if (argc < 2) return false;
    std::string const command = argv[1];
    return command == "rewards" || command == "sweep";
}

int RunTool(int argc, char** argv)
{
    std::string const command = argv[1];
    return command == "rewards" ? Rewards(argc, argv) : Sweep(argc, argv);
}

void PrintToolUsage(std::ostream& stream)
{
    stream << "ppokit-run rewards --project DIR | --journal FILE [--last N]\n"
              "ppokit-run sweep --project DIR --spec FILE [--parallel N] [--resume]\n";
}

} // namespace ppokit::tools
