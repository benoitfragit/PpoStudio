// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief ppokit-run on a project whose network has a dynamic range block: train, resume, evaluate, export, and the
 *        refusals that leave the trained files as they were.
 */
#include "support.hpp"

namespace run_tests {
namespace {

fs::path MakeSpeedProject(fs::path const& folder)
{
    fs::create_directories(folder / "eval");
    fs::path const fixture(PPOKIT_DYNAMIC_RANGE_PROJECT);
    for (char const* file : {"task.json", "network.json", "training.json"}) fs::copy_file(fixture / file, folder / file);
    WriteJson(folder / "project.json",
        {{"schema", "ppokit.project/1"}, {"name", "speed_range"},
            {"libraries", {{"environment", PPOKIT_SPEED_RANGE_ENVIRONMENT}, {"network", PPOKIT_REACH_NETWORK}}},
            {"program", {{"executable", "ppokit-run"}, {"train", {"train", "--project", "{project}"}},
                            {"evaluate", {"eval", "--project", "{project}"}},
                            {"inference", {"play", "--project", "{project}"}}}}});
    WriteJson(folder / "eval" / "range.json",
        {{"schema", "ppokit.eval/1"}, {"suite", "range"}, {"seeds", {{"first", 101}, {"count", 3}}}, {"episodes", 4},
            {"gates", {{"inside.mean", ">= 0.95"}}}, {"during_training", {{"every_updates", 10}}},
            {"best", Json::array({{{"metric", "inside.mean"}, {"prefer", "higher"}}})}});
    return folder;
}

/** @brief Gives the block of both networks these settings. */
void SetRange(fs::path const& project, Json const& range)
{
    Json network = ReadJson(project / "network.json");
    for (char const* const part : {"actor", "critic"}) network[part]["nodes"]["range"] = range;
    WriteJson(project / "network.json", network);
}

/** @brief The team of team_line_graph, each agent between two limits that move, its actor reading a range. */
fs::path MakeTeam(fs::path const& folder)
{
    fs::path const project = MakeTeamGraphProject(folder, 2);
    fs::copy_file(fs::path(PPOKIT_DYNAMIC_RANGE_PROJECT) / "team_task.json", project / "task.json",
        fs::copy_options::overwrite_existing);
    Json manifest = ReadJson(project / "project.json");
    manifest["libraries"]["environment"] = PPOKIT_TEAM_RANGE_ENVIRONMENT;
    WriteJson(project / "project.json", manifest);
    Json network = ReadJson(project / "network.json");
    Json& actor = network["actor"];
    actor["nodes"]["offset"] = {{"type", "select"}, {"indices", {0}}};
    actor["nodes"]["minimum"] = {{"type", "select"}, {"indices", {2}}};
    actor["nodes"]["maximum"] = {{"type", "select"}, {"indices", {3}}};
    actor["nodes"]["range"] = {{"type", "dynamic_range"}, {"mode", "centered"}};
    actor["edges"] = Json::parse(R"([["line", "offset"], ["line", "minimum"], ["line", "maximum"],
        ["offset", "range.value"], ["minimum", "range.minimum"], ["maximum", "range.maximum"],
        ["range", "embed"], ["embed", "trunk"], ["trunk", "policy"]])");
    WriteJson(project / "network.json", network);
    return project;
}

/** @brief A team with a slot that stays empty and an agent that leaves: both hold zeros, which are no limits. */
void TeamRange(fs::path const& root)
{
    fs::path const project = MakeTeam(root / "team-range");
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 4" + at);
    Outcome const resumed = Run("train --resume --updates 2" + at);
    Check(trained.code == 0 && resumed.code == 0 && Contains(resumed.output, "update 6/6"),
        "a team trains and resumes: " + trained.output + resumed.output);
    Outcome const played = Run("play --episodes 2" + at);
    Check(played.code == 0 && Contains(played.output, "episode 2:"), "a team plays: " + played.output);
    Outcome const measured = Run("bench --updates 1" + at);
    Check(measured.code == 0 && Contains(measured.output, "3 agents: median"),
        "bench measures every slot of a team, the empty ones too: " + measured.output);
}

} // namespace

void DynamicRange(fs::path const& root)
{
    fs::path const project = MakeSpeedProject(root / "speed-range");
    std::string const at = " --project \"" + project.string() + "\"";
    Outcome const trained = Run("train --fresh --updates 30" + at);
    Check(trained.code == 0 && Contains(trained.output, "update 30/30"), "a dynamic range trains: " + trained.output);
    Outcome const evaluated = Run("eval --suite range" + at);
    Check(evaluated.code == 0, "the aircraft learned to stay between limits that move: " + evaluated.output);

    // Two runs: the second one continues the first.
    fs::path const halves = MakeSpeedProject(root / "speed-range-halves");
    std::string const atHalves = " --project \"" + halves.string() + "\"";
    Outcome const first = Run("train --fresh --updates 15" + atHalves);
    Outcome const second = Run("train --resume --updates 15" + atHalves);
    Check(first.code == 0 && second.code == 0 && Contains(second.output, "update 30/30"),
        "its training resumes: " + first.output + second.output);

    fs::path const header = root / "speed-range.h";
    Outcome const exported = Run("export --output \"" + header.string() + "\"" + at);
    Check(exported.code == 0 && Contains(ReadText(header), "double"), "its actor exports to C: " + exported.output);

    // Another mode or another scale is another network: LATEST, BEST and the journal stay as they were.
    Json const original = ReadJson(project / "network.json");
    auto const files = Fingerprint(project / "checkpoints");
    for (Json const& range : {Json{{"type", "dynamic_range"}, {"mode", "margins"}, {"scale", 50}},
             Json{{"type", "dynamic_range"}, {"mode", "centered"}}})
    {
        SetRange(project, range);
        for (char const* const command : {"train --resume --updates 1", "eval --suite range", "play --episodes 1"})
        {
            Outcome const refused = Run(command + at);
            Check(refused.code != 0 && Contains(refused.output, "another network"),
                std::string(command) + " refuses weights of another range: " + refused.output);
        }
        Check(Fingerprint(project / "checkpoints") == files, "the refusal of " + range.dump() + " changes no file");
    }
    WriteJson(project / "network.json", original);

    // A simulator with a fault: the run stops, names the block, and keeps the last good update.
    WriteText(project / "wrong-limits.fixture", "300");
    Outcome const faulty = Run("train --resume --updates 5" + at);
    Check(faulty.code != 0 && Contains(faulty.output, "dynamic range 'range': ")
            && Contains(faulty.output, "the minimum must be below the maximum"),
        "wrong limits stop the run with the name of the block: " + faulty.output);
    fs::remove(project / "wrong-limits.fixture");
    Outcome const corrected = Run("train --resume --updates 1" + at);
    Check(corrected.code == 0, "the corrected simulator resumes from the last good update: " + corrected.output);

    TeamRange(root);
}

} // namespace run_tests
