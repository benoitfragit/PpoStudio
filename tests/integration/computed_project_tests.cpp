// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/integration/computed_project_tests.cpp
 * @brief A project whose observation is computed, played and trained: it must learn the same weights as the game
 *        that writes the same values, and its models must stay on their side.
 */
#include "ppokit/compute/computed_environment.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#endif

namespace {

namespace fs = std::filesystem;
using ppokit::compute::LoadProjectTask;
using ppokit::compute::OpenEnvironment;
using ppokit::compute::ProjectTask;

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
fs::path MakeProject(fs::path const& work, std::string const& name, bool computed)
{
    fs::path const root = work / name;
    fs::create_directories(root);
    for (char const* file : {"task.json", "network.json", "training.json", "compute.json"})
        fs::copy_file(fs::path(PPOKIT_COMPUTED_FIXTURE) / file, root / file);
    WriteFile(root / "project.json", std::string(R"({"schema": "ppokit.project/1", "name": ")") + name + R"(", "libraries": {"environment": ")"
            + fs::path(PPOKIT_BEACON_GAME).generic_string() + R"(", "network": ")" + fs::path(PPOKIT_GRAPH_NETWORK).generic_string() + "\"}"
            + (computed ? R"(, "compute": "compute.json"})" : "}"));
    return root;
}

struct Outcome final
{
    int code = -1;
    std::string output;
};

Outcome Launch(std::string const& line)
{
    std::string const command = line + " 2>&1";
#if defined(_WIN32)
    FILE* const pipe = _popen(("\"" + command + "\"").c_str(), "r");
#else
    FILE* const pipe = popen(command.c_str(), "r");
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

Outcome Run(std::string const& arguments)
{
    return Launch(std::string("\"") + PPOKIT_RUN + "\" " + arguments);
}

Outcome RunOn(char const* command, fs::path const& project, std::string const& more = {})
{
    return Run(std::string(command) + " --project \"" + project.string() + "\" " + more);
}

/** @brief A checkpoint without its first line, which holds its identity and its date. */
std::string Weights(fs::path const& file)
{
    std::string const text = ReadFile(file);
    return text.substr(std::min(text.find('\n'), text.size()));
}

std::vector<float> Rows(fs::path const& root)
{
    auto const project = ppokit::schema::LoadProject(root);
    ProjectTask const task = LoadProjectTask(project);
    auto const library = OpenEnvironment(project, task, project.environmentLibrary);
    ppokit::environment::Environment environment(library, project.root, 11);
    std::size_t const size = library->Info().observationSize;
    Check(size == task.effective.observation.size, "the library says the size its rows have");
    std::vector<float> rows;
    std::vector<float> row(size);
    std::uint8_t available = 0;
    double reward = 0.0;
    double channel = 0.0;
    environment.Reset(row.data(), &available, nullptr);
    rows = row;
    for (int step = 0; step < 200; ++step)
    {
        float const action = step % 7 < 4 ? 1.0F : -0.6F;
        auto const end = environment.Step(&action, row.data(), &available, nullptr, &reward, &channel);
        rows.insert(rows.end(), row.begin(), row.end());
        if (ppokit::runtime::EndsEpisode(end)) environment.Reset(row.data(), &available, nullptr);
        else environment.BeginStep(row.data(), &available, nullptr);
        rows.insert(rows.end(), row.begin(), row.end());
    }
    return rows;
}

void SameRowsAndNewGroups(fs::path const& work)
{
    fs::path const native = MakeProject(work, "rows_native", false);
    fs::path const computed = MakeProject(work, "rows_computed", true);
    std::vector<float> const written = Rows(native);
    std::vector<float> const made = Rows(computed);
    Check(written.size() == made.size() && std::memcmp(written.data(), made.data(), written.size() * sizeof(float)) == 0,
        "the computed rows are those of the game, to the bit");

    ProjectTask const before = LoadProjectTask(ppokit::schema::LoadProject(native));
    ProjectTask const after = LoadProjectTask(ppokit::schema::LoadProject(computed));
    Check(!before.compute && !before.effective.computation, "without \"compute\" nothing is computed, though compute.json is there");
    Check(SemanticHash(before.effective) == SemanticHash(before.native), "and the identity is that of task.json");
    Check(after.effective.shapeHash == before.native.shapeHash, "replacing a group keeps the shapes");
    Check(SemanticHash(after.effective) != SemanticHash(after.native), "but not the identity");

    // A group of its own, before the others, and the group of the game left as it is.
    std::string const text = ReadFile(computed / "compute.json");
    WriteFile(computed / "compute.json", Replaced(text, R"("clock": "native",
      "motion": { "replaces": true, "fields": { "gap": "gap", "drift": "drift" } })",
                                             R"("extra": { "fields": { "sway": "drift", "room": "gap" } }, "clock": "native", "motion": "native")"));
    std::vector<float> const wider = Rows(computed);
    bool placed = wider.size() == written.size() / 3 * 5;
    for (std::size_t row = 0; placed && row < written.size() / 3; ++row)
    {
        float const* const from = &written[row * 3];
        float const expected[]{from[2], from[1], from[0], from[1], from[2]};
        placed = std::memcmp(expected, &wider[row * 5], sizeof expected) == 0;
    }
    Check(placed, "the groups follow the order of compute.json, those of the game included");
}

/** @brief A game that writes no observation: the agent sees the computed groups, and nothing works without them. */
/** @brief A model that learned when the game wrote its observation goes on in the project whose game writes none. */
void AModelOfTheFormerGame(fs::path const& work, std::string const& quietProject)
{
    fs::path const before = MakeProject(work, "before", false);
    fs::path const after = MakeProject(work, "after", true);
    WriteFile(after / "project.json", quietProject);
    std::string const allComputed = Replaced(ReadFile(after / "compute.json"), R"("clock": "native",
      "motion": { "replaces": true, "fields")", R"("motion": { "fields")");
    WriteFile(after / "compute.json", allComputed);
    fs::copy_file(fs::path(PPOKIT_COMPUTED_FIXTURE) / "quiet/task.json", after / "task.json", fs::copy_options::overwrite_existing);
    for (fs::path const& project : {before, after})
        WriteFile(project / "network.json", Replaced(ReadFile(project / "network.json"), "observation.clock", "observation.motion"));
    // The former game shows its clock too: another observation, so another agent.
    Check(RunOn("train", before, "--updates 1").code == 0, "the former game trains");
    std::string const from = "--same-inputs --from \"" + (before / "checkpoints/latest.ppokit").string() + "\"";
    Outcome const alone = RunOn("transfer", after, from);
    Check(alone.code != 0 && alone.output.find("--former") != std::string::npos, "it says how to compare:\n" + alone.output);
    Outcome const other = RunOn("transfer", after, from + " --former \"" + before.string() + "\"");
    Check(other.code != 0 && other.output.find("are not those of this project") != std::string::npos, "another observation is refused:\n" + other.output);
    // One block more: another computation of the same bits.
    fs::path const same = MakeProject(work, "same", true);
    for (char const* file : {"project.json", "task.json", "network.json"}) WriteFile(same / file, ReadFile(after / file));
    WriteFile(same / "compute.json", Replaced(Replaced(Replaced(allComputed,
        "\"drift\": { \"type\": \"sin\" }", "\"drift\": { \"type\": \"sin\" }, \"held\": { \"type\": \"clamp\", \"minimum\": -50, \"maximum\": 50 }"),
        "[\"speed\", \"drift\"]", "[\"speed\", \"drift\"], [\"drift\", \"held\"]"), "\"drift\": \"drift\"", "\"drift\": \"held\""));
    Outcome const learned = RunOn("train", same, "--updates 2");
    Check(learned.code == 0, "the former project trains:\n" + learned.output);
    fs::path const model = same / "checkpoints/latest.ppokit";
    std::string const pair = "--same-inputs --from \"" + model.string() + "\" --former \"" + same.string() + "\"";
    Outcome const moved = RunOn("transfer", after, pair);
    Check(moved.code == 0 && moved.output.find("the former game's") != std::string::npos, "both games show the same bits:\n" + moved.output);
    Check(moved.code == 0 && Weights(after / "checkpoints/latest.ppokit") == Weights(model), "the weights are kept to the byte");
    fs::path const wrong = MakeProject(work, "after_wrong", true);
    for (char const* file : {"project.json", "task.json", "network.json"}) WriteFile(wrong / file, ReadFile(after / file));
    WriteFile(wrong / "compute.json", Replaced(allComputed, "\"b\": 3 }", "\"b\": 3.0000001 }"));
    Outcome const differs = RunOn("transfer", wrong, pair);
    Check(differs.code != 0 && differs.output.find("of the observation differs at state") != std::string::npos, "another computation is refused:\n" + differs.output);
    Check(!fs::exists(wrong / "checkpoints/latest.ppokit"), "and leaves no copy of it");
}

void NothingWritten(fs::path const& work)
{
    fs::path const native = MakeProject(work, "loud", false);
    fs::path const quiet = MakeProject(work, "quiet", true);
    fs::copy_file(fs::path(PPOKIT_COMPUTED_FIXTURE) / "quiet/task.json", quiet / "task.json", fs::copy_options::overwrite_existing);
    std::string const project = Replaced(ReadFile(quiet / "project.json"), fs::path(PPOKIT_BEACON_GAME).generic_string(),
        fs::path(PPOKIT_QUIET_BEACON_GAME).generic_string());
    WriteFile(quiet / "project.json", project);
    WriteFile(quiet / "compute.json", Replaced(ReadFile(quiet / "compute.json"), R"("clock": "native",
      "motion": { "replaces": true, "fields")", R"("motion": { "fields")"));
    WriteFile(quiet / "network.json", Replaced(ReadFile(quiet / "network.json"), "observation.clock", "observation.motion"));
    std::vector<float> const written = Rows(native);
    std::vector<float> const made = Rows(quiet);
    bool same = made.size() / 2 == written.size() / 3;
    for (std::size_t row = 0; same && row < made.size() / 2; ++row)
        same = std::memcmp(&written[row * 3 + 1], &made[row * 2], 2 * sizeof(float)) == 0;
    Check(same, "a game that writes nothing gives the same computed values");
    Outcome const learned = RunOn("train", quiet, "--updates 2");
    Check(learned.code == 0, "it trains:\n" + learned.output);
    Outcome const played = RunOn("play", quiet, "--episodes 1");
    Check(played.code == 0, "it plays:\n" + played.output);
    AModelOfTheFormerGame(work, project);
    WriteFile(quiet / "project.json", Replaced(project, R"(, "compute": "compute.json")", ""));
    Outcome const blind = RunOn("train", quiet, "--updates 1");
    Check(blind.code != 0 && blind.output.find("a computation of it") != std::string::npos, "without compute.json it says what is missing:\n" + blind.output);
}

void SameWeights(fs::path const& work)
{
    fs::path const native = MakeProject(work, "learn_native", false);
    fs::path const computed = MakeProject(work, "learn_computed", true);
    for (fs::path const& project : {native, computed})
    {
        Outcome const first = RunOn("train", project, "--updates 3");
        Check(first.code == 0, "it trains:\n" + first.output);
        Outcome const resumed = RunOn("train", project, "--updates 5");
        Check(resumed.code == 0, "it goes on:\n" + resumed.output);
        Outcome const played = RunOn("play", project, "--episodes 2");
        Check(played.code == 0, "it plays:\n" + played.output);
    }
    std::string const learned = Weights(native / "checkpoints/latest.ppokit");
    Check(learned.size() > 200, "the training left weights");
    Check(learned == Weights(computed / "checkpoints/latest.ppokit"), "five updates, one resume: the same weights, optimizer included");

    // ppokit-artifact answers for the project, as train and play do.
    auto const fits = [](fs::path const& model, fs::path const& project) {
        return Launch(std::string("\"") + PPOKIT_ARTIFACT + "\" check \"" + (model / "checkpoints/latest.ppokit").string() + "\" \""
            + (project / "task.json").string() + "\" \"" + (project / "network.json").string() + "\"");
    };
    Outcome const own = fits(computed, computed);
    Check(own.code == 0, "the model of a computed observation fits its project:\n" + own.output);
    Check(fits(native, native).code == 0 && fits(native, computed).code != 0 && fits(computed, native).code != 0, "and no other");

    // Each side refuses the model of the other: the same sizes, but nothing says they mean the same.
    fs::path const stranger = MakeProject(work, "stranger", true);
    fs::create_directories(stranger / "checkpoints");
    fs::copy_file(native / "checkpoints/policy.ppokit", stranger / "checkpoints/policy.ppokit");
    Outcome const refused = RunOn("play", stranger, "--episodes 1");
    Check(refused.code != 0 && refused.output.find("computation") != std::string::npos,
        "a model of the game's own observation is refused, saying why:\n" + refused.output);
    fs::path const back = MakeProject(work, "back", false);
    fs::create_directories(back / "checkpoints");
    fs::copy_file(computed / "checkpoints/policy.ppokit", back / "checkpoints/policy.ppokit");
    Check(RunOn("play", back, "--episodes 1").code != 0, "and the reverse");

    // A model learned on the game's observation goes on with the computed one, once both were seen to be the same.
    fs::path const moved = MakeProject(work, "moved", true);
    std::string const from = " --from \"" + (native / "checkpoints/latest.ppokit").string() + "\"";
    Check(RunOn("transfer", moved, from).code != 0, "a transfer without --same-inputs keeps refusing");
    Outcome const kept = RunOn("transfer", moved, "--same-inputs" + from);
    Check(kept.code == 0 && kept.output.find("same bits") != std::string::npos, "the same inputs are found:\n" + kept.output);
    Check(Weights(moved / "checkpoints/latest.ppokit") == learned, "and the weights are kept to the byte");
    Outcome const further = RunOn("train", moved, "--updates 1");
    Check(further.code == 0, "the training goes on from them:\n" + further.output);

    fs::path const wrong = MakeProject(work, "wrong", true);
    std::string const compute = ReadFile(wrong / "compute.json");
    WriteFile(wrong / "compute.json", Replaced(compute, "\"b\": 3 }", "\"b\": 3.0000001 }"));
    Outcome const differs = RunOn("transfer", wrong, "--same-inputs" + from);
    Check(differs.code != 0 && differs.output.find("motion.gap") != std::string::npos, "another computation is refused, by name:\n" + differs.output);
    Check(!fs::exists(wrong / "checkpoints/latest.ppokit"), "and leaves no copy");
    // The same values everywhere, but for a case this game never meets.
    WriteFile(wrong / "compute.json", Replaced(Replaced(Replaced(compute, "\"drift\": { \"type\": \"sin\" }",
        "\"drift\": { \"type\": \"sin\" }, \"held\": { \"type\": \"clamp\", \"minimum\": -50, \"maximum\": 50 }"),
        "[\"speed\", \"drift\"]", "[\"speed\", \"drift\"], [\"drift\", \"held\"]"), "\"drift\": \"drift\"", "\"drift\": \"held\""));
    Outcome const unseen = RunOn("transfer", wrong, "--same-inputs" + from);
    Check(unseen.code != 0 && unseen.output.find("motion.drift: 'held' never went over its maximum") != std::string::npos,
        "a side that was never played is named and refused:\n" + unseen.output);
    WriteFile(wrong / "compute.json", Replaced(Replaced(Replaced(compute, "\"drift\": { \"type\": \"sin\" }",
        "\"drift\": { \"type\": \"sin\" }, \"fast\": { \"type\": \"greater\", \"b\": 5 }, \"odd\": { \"type\": \"subtract\" }"),
        "[\"speed\", \"drift\"]", "[\"speed\", \"drift\"], [\"speed\", \"fast.a\"], [\"drift\", \"odd.a\"], [\"fast\", \"odd.b\"]"),
        "\"drift\": \"drift\"", "\"drift\": \"odd\""));
    Outcome const compared = RunOn("transfer", wrong, "--same-inputs" + from);
    Check(compared.code != 0 && compared.output.find("motion.drift: 'fast' never met its condition") != std::string::npos,
        "a comparison used as a number has two sides as well:\n" + compared.output);
    Check(fs::is_empty(wrong / "checkpoints") || !fs::exists(wrong / "checkpoints/latest.ppokit.unproven"), "nothing unproven stays");
    Outcome const accepted = RunOn("transfer", wrong, from + " --same-inputs --accept-unseen");
    Check(accepted.code == 0, "unless accepted:\n" + accepted.output);

    Outcome const exported = RunOn("export", computed, "--output \"" + (work / "agent.h").string() + "\"");
    Check(exported.code == 0 && ReadFile(work / "agent.h").find("int policy_observe(const double* signals, float* observation)") != std::string::npos
            && ReadFile(work / "agent.h").find("Write these groups yourself: clock.") != std::string::npos,
        "the export computes the observation, and says which groups it leaves to the program:\n" + exported.output);
}

void Refusals(fs::path const& work)
{
    fs::path const root = MakeProject(work, "refusals", true);
    std::string const project = ReadFile(root / "project.json");
    auto const open = [&root] {
        auto const loaded = ppokit::schema::LoadProject(root);
        ProjectTask const task = LoadProjectTask(loaded);
        (void)OpenEnvironment(loaded, task, loaded.environmentLibrary);
    };
    WriteFile(root / "project.json", Replaced(project, fs::path(PPOKIT_BEACON_GAME).generic_string(), fs::path(PPOKIT_PLAIN_C_GAME).generic_string()));
    CheckRefused(open, {"describes no signals", "compute.json"}, "a game without signals");
    WriteFile(root / "project.json", Replaced(project, "\"compute.json\"", "\"absent.json\""));
    CheckRefused(open, {"absent.json"}, "a file that is not there");
    WriteFile(root / "project.json", project);
    std::string const compute = ReadFile(root / "compute.json");
    WriteFile(root / "compute.json", Replaced(compute, "\"m/s\"", "\"km/h\""));
    CheckRefused(open, {"speed"}, "a signal whose unit changed");
    WriteFile(root / "compute.json", compute);
    open();

    auto loaded = ppokit::schema::LoadProject(root);
    SaveProject(loaded);
    Check(ppokit::schema::LoadProject(root).compute == "compute.json", "\"compute\" survives a save");
}

/** @brief What Studio reads to offer the signals: the text of the library, whether the project computes or not. */
void TellsItsSignals(fs::path const& work)
{
    for (bool const computed : {false, true})
    {
        Outcome const told = RunOn("signals", MakeProject(work, computed ? "signals_computed" : "signals_native", computed));
        Check(told.code == 0 && std::count(told.output.begin(), told.output.end(), '\n') == 1, "one line:\n" + told.output);
        ppokit::schema::SignalCatalog const catalog = ppokit::schema::ParseSignalCatalog(told.output, "signals");
        Check(catalog.signals.size() == 3 && catalog.signals.front().name == "place" && catalog.signals.front().size == 2,
            "the signals of the game are listed:\n" + told.output);
    }
}

} // namespace

int main()
{
    std::error_code ignored;
    fs::path const work = fs::temp_directory_path() / "ppokit_computed_project_tests";
    fs::remove_all(work, ignored);
    try
    {
        SameRowsAndNewGroups(work);
        NothingWritten(work);
        SameWeights(work);
        Refusals(work);
        TellsItsSignals(work);
    }
    catch (std::exception const& error)
    {
        Check(false, std::string("unexpected: ") + error.what());
    }
    fs::remove_all(work, ignored);
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
