// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/integration/computed_team_tests.cpp
 * @brief A team whose observation and rewards are computed, beside the game that writes the same values: the same
 *        bits for each agent at each state, then the same weights.
 */
#include "ppokit/compute/computed_environment.hpp"
#include "ppokit/schema/signal_catalog.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;
using ppokit::compute::LoadProjectTask;
using ppokit::compute::OpenEnvironment;
using ppokit::compute::ProjectTask;

std::atomic<long> allocations{0};
int failures = 0;
int checks = 0;

void Check(bool condition, std::string const& what)
{
    ++checks;
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

/** @brief `body` must throw a message that holds every word of `words`. */
void CheckRefused(std::function<void()> const& body, std::vector<std::string> const& words, std::string const& what)
{
    try
    {
        body();
    }
    catch (std::exception const& refusal)
    {
        std::string const message = refusal.what();
        for (std::string const& word : words)
            Check(message.find(word) != std::string::npos, what + ": \"" + message + "\" does not say \"" + word + "\"");
        return;
    }
    Check(false, what + ": accepted");
}

std::string ReadFile(fs::path const& file)
{
    std::ostringstream text;
    text << std::ifstream(file, std::ios::binary).rdbuf();
    return text.str();
}

void WriteFile(fs::path const& file, std::string const& text)
{
    std::ofstream(file, std::ios::binary) << text;
}

std::string Replaced(std::string text, std::string const& from, std::string const& to)
{
    // Git may have given the fixtures the line ends of Windows.
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    std::size_t const at = text.find(from);
    Check(at != std::string::npos, "the fixture holds " + from);
    return at == std::string::npos ? text : text.replace(at, from.size(), to);
}

/** @brief A copy of the fixture in its own folder. */
fs::path MakeProject(fs::path const& work, std::string const& name, bool computed, char const* game = PPOKIT_SHOAL_GAME)
{
    fs::path const root = work / name;
    fs::create_directories(root);
    for (char const* file : {"task.json", "network.json", "training.json", "compute.json"})
        fs::copy_file(fs::path(PPOKIT_COMPUTED_TEAM_FIXTURE) / file, root / file);
    WriteFile(root / "project.json", std::string(R"({"schema": "ppokit.project/1", "name": ")") + name + R"(", "libraries": {"environment": ")"
            + fs::path(game).generic_string() + R"(", "network": ")" + fs::path(PPOKIT_GRAPH_NETWORK).generic_string() + "\"}"
            + (computed ? R"(, "compute": "compute.json"})" : "}"));
    return root;
}

struct Outcome final
{
    int code = -1;
    std::string output;
};

Outcome RunOn(char const* command, fs::path const& project, std::string const& more = {})
{
    std::string const line = std::string("\"") + PPOKIT_RUN + "\" " + command + " --project \"" + project.string() + "\" " + more + " 2>&1";
#if defined(_WIN32)
    FILE* const pipe = _popen(("\"" + line + "\"").c_str(), "r");
#else
    FILE* const pipe = popen(line.c_str(), "r");
#endif
    Outcome outcome;
    if (pipe == nullptr) return outcome;
    std::array<char, 512> buffer{};
    while (std::fgets(buffer.data(), static_cast<int>(buffer.size()), pipe) != nullptr) outcome.output += buffer.data();
#if defined(_WIN32)
    outcome.code = _pclose(pipe);
#else
    int const status = pclose(pipe);
    outcome.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    return outcome;
}

/** @brief A checkpoint without its first line, which holds its identity and its date. */
std::string Weights(fs::path const& project)
{
    std::string const text = ReadFile(project / "checkpoints/latest.ppokit");
    return text.substr(std::min(text.find('\n'), text.size()));
}

/** @brief The game of a project, and its buffers. */
struct Game final
{
    explicit Game(fs::path const& root, std::uint64_t seed = 11)
        : project(ppokit::schema::LoadProject(root)), task(LoadProjectTask(project)),
          library(OpenEnvironment(project, task, project.environmentLibrary)), environment(library, project.root, seed),
          agents(library->Info().agentCapacity), size(library->Info().observationSize), channelCount(library->Info().rewardChannels),
          rows(agents * size), available(agents), rewards(agents), channels(agents * channelCount)
    {
    }
    void Reset() { environment.Reset(rows.data(), available.data(), nullptr); }
    ppokit::runtime::StepEnd Step(std::vector<float> const& actions)
    {
        return environment.Step(actions.data(), rows.data(), available.data(), nullptr, rewards.data(), channels.data());
    }
    void BeginStep() { environment.BeginStep(rows.data(), available.data(), nullptr); }

    ppokit::schema::Project project;
    ProjectTask task;
    std::shared_ptr<ppokit::environment::EnvironmentLibrary const> library;
    ppokit::environment::Environment environment;
    std::size_t agents;
    std::size_t size;
    std::size_t channelCount;
    std::vector<float> rows;
    std::vector<std::uint8_t> available;
    std::vector<double> rewards;
    std::vector<double> channels;
};

/** @brief What the agents do: the same whatever the game. */
class Moves final
{
public:
    explicit Moves(std::size_t values) : actions(values) {}
    std::vector<float> const& Next()
    {
        for (float& action : actions) action = static_cast<float>(static_cast<double>(random_()) / 4294967295.0 * 3.0 - 1.5);
        return actions;
    }

private:
    std::mt19937 random_{5};
    std::vector<float> actions;
};

template<typename T>
bool SameBits(std::vector<T> const& a, std::vector<T> const& b)
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

void SameRowsAndRewards(fs::path const& work)
{
    Game native(MakeProject(work, "rows_native", false));
    Game computed(MakeProject(work, "rows_computed", true));
    Check(native.agents == 4 && SemanticHash(native.task.effective) != SemanticHash(computed.task.effective), "a team, and a computation");
    for (Game* game : {&native, &computed}) game->environment.ApplyCurriculumStage("newcomer", "{}");
    Moves moves(native.agents * 2);
    int lost = 0;
    int joined = 0;
    int back = 0;
    int emptied = 0;
    int wrong = 0;
    for (int episode = 0; episode < 200; ++episode)
    {
        if (episode % 3 == 0)
            for (Game* game : {&native, &computed})
                game->environment.ResetEvaluation(70, static_cast<std::uint32_t>(episode), 200, game->rows.data(), game->available.data(), nullptr);
        else
            for (Game* game : {&native, &computed}) game->Reset();
        auto const compare = [&] { wrong += native.available == computed.available && SameBits(native.rows, computed.rows) ? 0 : 1; };
        compare();
        for (;;)
        {
            std::vector<std::uint8_t> const acted = native.available;
            std::vector<float> const& actions = moves.Next();
            auto const end = native.Step(actions);
            wrong += computed.Step(actions) == end ? 0 : 1;
            compare();
            wrong += SameBits(native.rewards, computed.rewards) && SameBits(native.channels, computed.channels) ? 0 : 1;
            for (std::size_t agent = 0; agent < native.agents; ++agent)
            {
                lost += acted[agent] != 0 && native.available[agent] == 0 ? 1 : 0;
                joined += acted[agent] == 0 && native.available[agent] != 0 ? 1 : 0;
            }
            if (ppokit::runtime::EndsEpisode(end))
            {
                emptied += end == ppokit::runtime::StepEnd::Terminated ? 1 : 0;
                break;
            }
            std::vector<std::uint8_t> const left = native.available;
            native.BeginStep();
            computed.BeginStep();
            compare();
            back += left != native.available ? 1 : 0;
        }
    }
    Check(wrong == 0, std::to_string(wrong) + " states of the team are not those of the game, to the bit");
    Check(lost > 50 && joined > 50 && back > 50 && emptied > 0, "agents are lost, join during a step and between two, and a team is emptied: "
            + std::to_string(lost) + ", " + std::to_string(joined) + ", " + std::to_string(back) + ", " + std::to_string(emptied));

    // What an absent agent has is 0, whatever the game left there.
    computed.Reset();
    std::fill(computed.rows.begin(), computed.rows.end(), 7.F);
    computed.Reset();
    Check(computed.available[3] == 0 && std::all_of(computed.rows.end() - static_cast<std::ptrdiff_t>(computed.size), computed.rows.end(),
              [](float value) { return value == 0.F; }), "the row of an absent agent is 0");
}

/** @brief A total the game added in float is accepted, and given again in double. */
void TotalInFloat(fs::path const& work)
{
    fs::path const root = MakeProject(work, "float_total", true);
    Json compute = Json::parse(ReadFile(root / "compute.json"));
    // One reward is left to the game.
    Json& rewards = compute["rewards"];
    rewards["channels"].erase("Effort");
    std::vector<std::string> const unused{"push", "turn", "push2", "turn2", "effort"};
    for (std::string const& node : unused) rewards["nodes"].erase(node);
    Json edges = Json::array();
    for (Json const& edge : rewards["edges"])
        if (std::find(unused.begin(), unused.end(), edge[0].get<std::string>()) == unused.end()) edges.push_back(edge);
    rewards["edges"] = edges;
    WriteFile(root / "compute.json", compute.dump());
    Game game(root);
    game.environment.ApplyCurriculumStage("adds_in_float", "{}");
    Moves moves(game.agents * 2);
    int wrong = 0;
    for (int episode = 0; episode < 50; ++episode)
    {
        game.Reset();
        for (;;)
        {
            auto const end = game.Step(moves.Next());
            for (std::size_t agent = 0; agent < game.agents; ++agent)
            {
                double total = 0.0;
                for (std::size_t channel = 0; channel < game.channelCount; ++channel) total += game.channels[agent * game.channelCount + channel];
                wrong += std::abs(total - game.rewards[agent]) < 1e-12 ? 0 : 1;
            }
            if (ppokit::runtime::EndsEpisode(end)) break;
            game.BeginStep();
        }
    }
    Check(wrong == 0, "the total is the sum of the rewards, even when the game added its own in float");
}

/** @brief What a block remembers belongs to one agent, and to one life of it. */
void Remembers(fs::path const& work)
{
    fs::path const root = MakeProject(work, "ages", true);
    Json compute = Json::parse(ReadFile(root / "compute.json"));
    Json& zone = compute["observation"];
    zone["nodes"]["one"] = {{"type", "clamp"}, {"minimum", 1}, {"maximum", 2}};
    zone["nodes"]["age"] = {{"type", "total"}};
    zone["edges"].push_back({"clock", "one.value"});
    zone["edges"].push_back({"one", "age"});
    zone["groups"]["life"] = {{"fields", {{"age", "age"}}}};
    WriteFile(root / "compute.json", compute.dump());
    Game game(root);
    game.environment.ApplyCurriculumStage("newcomer", "{}");
    Moves moves(game.agents * 2);
    std::vector<int> ages(game.agents);
    int wrong = 0;
    int back = 0;
    auto const compare = [&] {
        for (std::size_t agent = 0; agent < game.agents; ++agent)
            wrong += game.rows[agent * game.size + game.size - 1] == static_cast<float>(ages[agent]) ? 0 : 1;
    };
    for (int episode = 0; episode < 100; ++episode)
    {
        game.Reset();
        for (std::size_t agent = 0; agent < game.agents; ++agent) ages[agent] = game.available[agent];
        compare();
        while (!ppokit::runtime::EndsEpisode(game.Step(moves.Next())))
        {
            for (std::size_t agent = 0; agent < game.agents; ++agent) ages[agent] = game.available[agent] != 0 ? ages[agent] + 1 : 0;
            compare();
            // The same step, observed again: only those that come back change.
            game.BeginStep();
            for (std::size_t agent = 0; agent < game.agents; ++agent)
                if (game.available[agent] != 0 && ages[agent] == 0)
                {
                    ages[agent] = 1;
                    ++back;
                }
            compare();
        }
    }
    Check(wrong == 0 && back > 20, std::to_string(wrong) + " ages are wrong, " + std::to_string(back) + " agents came back");

    zone["nodes"]["old"] = {{"type", "delay"}};
    zone["edges"].push_back({"rocks", "old"});
    WriteFile(root / "compute.json", compute.dump());
    CheckRefused([&] { Game refused(root); }, {"observation.nodes.old", "gather the set first"}, "a delay on a set");
}

void NoAllocation(fs::path const& work)
{
    Game computed(work / "rows_computed");
    Moves moves(computed.agents * 2);
    long added = 0;
    for (int episode = 0; episode < 20; ++episode)
    {
        long const before = allocations.load();
        computed.Reset();
        while (!ppokit::runtime::EndsEpisode(computed.Step(moves.Next()))) computed.BeginStep();
        // The first episodes let the game itself settle.
        if (episode > 1) added += allocations.load() - before;
    }
    Check(added == 0, "a step of a computed team allocates nothing, not " + std::to_string(added));
}

void SameWeights(fs::path const& work)
{
    fs::path const native = MakeProject(work, "learn_native", false);
    fs::path const computed = MakeProject(work, "learn_computed", true);
    for (fs::path const& project : {native, computed})
    {
        Outcome const first = RunOn("train", project, "--updates 3 --threads 1");
        Check(first.code == 0, "the team trains:\n" + first.output);
        Outcome const resumed = RunOn("train", project, "--updates 5 --threads 2");
        Check(resumed.code == 0, "it goes on, on two threads:\n" + resumed.output);
        Outcome const played = RunOn("play", project, "--episodes 2");
        Check(played.code == 0, "it plays:\n" + played.output);
        fs::create_directories(project / "eval");
        WriteFile(project / "eval/smoke.json", R"({"schema": "ppokit.eval/1", "suite": "smoke", "policy": "deterministic", "seeds": [4, 9], "episodes": 2, "gates": {}})");
        Outcome const evaluated = RunOn("eval", project, "--suite smoke");
        Check(evaluated.code == 0, "it is evaluated:\n" + evaluated.output);
    }
    std::string const learned = Weights(native);
    Check(learned.size() > 200 && learned == Weights(computed), "eight updates, one resume: the same weights, optimizer included");
    auto const playedAs = [&](fs::path const& project) {
        std::string const told = RunOn("play", project, "--episodes 3").output;
        std::size_t const at = told.find("episode 1");
        Check(at != std::string::npos, "its episodes are told:\n" + told);
        return told.substr(std::min(at, told.size()));
    };
    std::string const episodes = playedAs(native);
    Check(episodes == playedAs(computed), "and the same episodes, with the same returns:\n" + episodes);

    std::string const from = "--same-inputs --from \"" + (native / "checkpoints/latest.ppokit").string() + "\"";
    fs::path const moved = MakeProject(work, "moved", true);
    Outcome const kept = RunOn("transfer", moved, from);
    Check(kept.code == 0 && kept.output.find("same bits") != std::string::npos && Weights(moved) == learned,
        "a model of the game goes on with the computed observation:\n" + kept.output);
    fs::path const wrong = MakeProject(work, "wrong", true);
    WriteFile(wrong / "compute.json", Replaced(ReadFile(wrong / "compute.json"), "\"b\": 4 }", "\"b\": 4.0000001 }"));
    Outcome const differs = RunOn("transfer", wrong, from);
    Check(differs.code != 0 && differs.output.find("agent ") != std::string::npos && differs.output.find(" differs at state") != std::string::npos
            && differs.output.find(": 'own.") != std::string::npos,
        "another computation is refused, with its value and its agent:\n" + differs.output);
}

/** @brief A game that writes no observation and gives no reward: both are made in compute.json. */
void NothingWritten(fs::path const& work)
{
    fs::path const root = MakeProject(work, "quiet", true, PPOKIT_QUIET_SHOAL_GAME);
    fs::copy_file(fs::path(PPOKIT_COMPUTED_TEAM_FIXTURE) / "quiet/task.json", root / "task.json", fs::copy_options::overwrite_existing);
    Json compute = Json::parse(ReadFile(root / "compute.json"));
    for (Json& group : compute["observation"]["groups"]) group.erase("replaces");
    for (Json& channel : compute["rewards"]["channels"]) channel.erase("replaces");
    WriteFile(root / "compute.json", compute.dump());
    Outcome const learned = RunOn("train", root, "--updates 2");
    Check(learned.code == 0, "a team trains on what compute.json alone makes:\n" + learned.output);

    Game native(work / "rows_native");
    Game quiet(root);
    std::size_t const mask = 3;
    Check(quiet.task.effective.observation.groups[1].isSet && quiet.task.effective.observation.groups[1].capacity == 3
            && quiet.task.effective.observation.groups[1].maskFeature == mask && quiet.task.effective.observation.groups[2].maskFeature == 0U,
        "the networks read the sets of compute.json as those of task.json");
    Moves moves(quiet.agents * 2);
    native.Reset();
    quiet.Reset();
    std::vector<double> const ones(4, 1.0);
    native.environment.SetWeights(ones.data());
    int wrong = 0;
    for (int step = 0; step < 24; ++step)
    {
        std::vector<float> const& actions = moves.Next();
        auto const end = native.Step(actions);
        wrong += quiet.Step(actions) == end && SameBits(native.rows, quiet.rows) && SameBits(native.channels, quiet.channels)
                && SameBits(native.rewards, quiet.rewards) ? 0 : 1;
        if (ppokit::runtime::EndsEpisode(end)) break;
        native.BeginStep();
        quiet.BeginStep();
    }
    Check(wrong == 0, "and has the values of the game that writes them");
}

/** @brief One agent of a team is exported with its computation, sets included. */
void Exports(fs::path const& work)
{
    Outcome const sets = RunOn("export", work / "learn_computed", "--output \"" + (work / "sets.h").string() + "\"");
    Check(sets.code == 0 && ReadFile(work / "sets.h").find("] mates[2].present  (0 or 1)") != std::string::npos, "its sets are exported:\n" + sets.output);
    fs::path const root = MakeProject(work, "export", true);
    Json compute = Json::parse(ReadFile(root / "compute.json"));
    Json& zone = compute["observation"];
    for (char const* group : {"mates", "rocks", "danger"}) zone["groups"][group] = "native";
    Json nodes = Json::object();
    for (char const* node : {"place", "clock", "scaled"}) nodes[node] = zone["nodes"][node];
    zone["nodes"] = nodes;
    zone["edges"] = Json::array({Json::array({"place", "scaled.a"})});
    WriteFile(root / "compute.json", compute.dump());
    Check(RunOn("train", root, "--updates 1").code == 0, "a computation of one group trains");
    Outcome const exported = RunOn("export", root, "--output \"" + (work / "agent.h").string() + "\"");
    std::string const header = ReadFile(work / "agent.h");
    Check(exported.code == 0 && header.find("int policy_observe(const double* signals, float* observation)") != std::string::npos
            && header.find("Write these groups yourself: mates") != std::string::npos,
        "one agent of the team is exported with its computation:\n" + exported.output);
}

void Refusals(fs::path const& work)
{
    fs::path const root = work / "rows_computed";
    struct Case final
    {
        char const* fault;
        std::vector<std::string> words;
    };
    for (Case const& fault : {Case{"forgets_the_team", {"signal 'clock' is described and read, but WriteTeam did not"}},
             Case{"forgets_an_agent", {"signal 'lost' of agent 0", "Write did not"}},
             Case{"mistakes_an_agent_for_the_team", {"signal 'lost' is one of each agent", "Write(agent, out)"}},
             Case{"mistakes_the_team_for_an_agent", {"signal 'clock' of agent 0 is common to the team", "WriteTeam"}},
             Case{"breaks", {"agent 1: observation 'own.x' is not finite", "signal 'place.x' is nan"}},
             Case{"forgets_a_set", {"signal 'rocks' is described and read, but WriteTeam did not"}},
             Case{"crowds", {"signal 'rocks' is described for 5 entities at most"}},
             Case{"shortens", {"signal 'mates' of agent 0 is written with 1 values for an entity", "with 2"}},
             Case{"goes_back", {"signal 'mates' of agent 0 is written at place 0 after a later one"}},
             Case{"breaks_a_rock", {"agent 0: observation 'rocks.dy' of entity 0 is not finite", "signal 'rocks[0].y' is", "nan"}}})
    {
        Game game(root);
        game.Reset();
        game.environment.ApplyCurriculumStage(fault.fault, "{}");
        // A sea may have no rock.
        CheckRefused([&] { for (int episode = 0; episode < 20; ++episode) game.Reset(); }, fault.words, fault.fault);
        game.environment.ApplyCurriculumStage("", "{}");
        game.Reset();
    }
    fs::path const changed = MakeProject(work, "changed", true);
    WriteFile(changed / "compute.json", Replaced(ReadFile(changed / "compute.json"), R"("number", "team": true)", R"("number")"));
    CheckRefused([&] { Game game(changed); }, {"\"team\" of signal 'clock' changed"}, "a signal that became common");
    WriteFile(changed / "compute.json", Replaced(ReadFile(work / "rows_computed/compute.json"), R"("max": 5)", R"("max": 6)"));
    CheckRefused([&] { Game game(changed); }, {"groups.rocks", "5 entities", "'rocks' has 6"}, "another number of places than the game writes");
}

/** @brief `--time`: what a step costs with and without a computation. */
void Time(fs::path const& work)
{
    Game native(MakeProject(work, "time_native", false));
    Game computed(MakeProject(work, "time_computed", true));
    std::array<std::vector<double>, 2> nanoseconds;
    for (int round = 0; round < 41; ++round)
        for (std::size_t side = 0; side < 2; ++side)
        {
            Game& game = side == 0 ? native : computed;
            Moves moves(game.agents * 2);
            int steps = 0;
            auto const start = std::chrono::steady_clock::now();
            for (int episode = 0; episode < 200; ++episode)
            {
                game.environment.ResetEvaluation(3, static_cast<std::uint32_t>(episode), 200, game.rows.data(), game.available.data(), nullptr);
                for (++steps; !ppokit::runtime::EndsEpisode(game.Step(moves.Next())); ++steps) game.BeginStep();
            }
            nanoseconds[side].push_back(std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / steps);
        }
    for (std::size_t side = 0; side < 2; ++side)
    {
        std::sort(nanoseconds[side].begin(), nanoseconds[side].end());
        std::cout << (side == 0 ? "native   " : "computed ") << nanoseconds[side][20] << " ns a step of the team (quartiles " << nanoseconds[side][10]
                  << " to " << nanoseconds[side][30] << ")\n";
    }
}

} // namespace

void* operator new(std::size_t size)
{
    ++allocations;
    if (void* const memory = std::malloc(size == 0 ? 1 : size)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

int main(int count, char** arguments)
{
    std::error_code ignored;
    fs::path const work = fs::temp_directory_path() / "ppokit_computed_team_tests";
    fs::remove_all(work, ignored);
    try
    {
        if (count > 1 && std::string(arguments[1]) == "--time")
        {
            Time(work);
            fs::remove_all(work, ignored);
            return 0;
        }
        SameRowsAndRewards(work);
        TotalInFloat(work);
        Remembers(work);
        NoAllocation(work);
        SameWeights(work);
        NothingWritten(work);
        Exports(work);
        Refusals(work);
    }
    catch (std::exception const& error)
    {
        Check(false, std::string("unexpected: ") + error.what());
    }
    fs::remove_all(work, ignored);
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
