/**
 * @file xray_shift.cpp
 * @brief Replay a verified decision and change a single observed scalar on the same actor.
 */
#include "xray_shift.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace ppokit::tools {

void RequireShiftHeader(view::XrayHeader const& header)
{
    if (!header.verified || header.recurrent || header.agentCapacity != 1 || !header.update)
    {
        throw std::invalid_argument("X-ray analysis needs a verified, non-recurrent single-agent recording with an update");
    }
}

namespace {

void RequireCategoricalActor(XrayProbeSetup const& setup)
{
    if (!setup.task || !setup.graphs)
    {
        throw std::invalid_argument("X-ray analysis requires a task and its networks");
    }
    auto const& task = *setup.task;
    if (task.maximumAgents != 1 || task.actions.size() != 1 || task.actionSize != 1
        || task.actions.front().head != schema::ActionHead::Categorical || task.actions.front().maskOffset
        || !task.activities.empty())
    {
        throw std::invalid_argument("X-ray analysis requires one agent and one unmasked, always active categorical action");
    }
    for (auto const* network : {&setup.graphs->actor, &setup.graphs->critic})
    {
        for (auto const& block : network->blocks)
        {
            if (block.type == schema::BlockType::Embedding)
            {
                throw std::invalid_argument("X-ray analysis cannot distinguish discrete embedding inputs");
            }
            if (block.type == schema::BlockType::Component)
            {
                throw std::invalid_argument("X-ray analysis does not support component DLL blocks");
            }
        }
    }
}

void RequireCoordinate(schema::TaskSchema const& task, std::size_t coordinate)
{
    for (auto const& group : task.observation.groups)
    {
        if (coordinate >= group.offset && coordinate - group.offset < group.Size() && !group.isSet)
        {
            return;
        }
    }
    throw std::invalid_argument("X-ray shift needs a continuous coordinate in a plain observation group");
}

/** @brief The probe stores the supplied action in Rows(). Only ShadowActions() is the recomputed choice. */
void ReadDecision(XrayProbe const& probe, std::size_t& action, std::vector<double>& probabilities)
{
    auto const& layout = probe.Layout();
    auto const* logits = probe.Rows() + layout.CategoricalLogit();
    double const choice = probe.ShadowActions()[0];
    if (!std::isfinite(choice) || choice < 0 || choice >= layout.categoricalLogits || choice != std::floor(choice)
        || !std::all_of(logits, logits + layout.categoricalLogits, [](float x) { return std::isfinite(x); }))
    {
        throw std::runtime_error("invalid X-ray shadow action or non-finite logits");
    }
    action = static_cast<std::size_t>(choice);
    probabilities = view::CategoricalProbabilities(logits, nullptr, layout.categoricalLogits);
}

std::string FileDigest(std::filesystem::path const& path)
{
    if (!std::filesystem::is_regular_file(path))
        throw std::invalid_argument("X-ray analysis requires a regular file: " + path.string());
    return artifacts::Sha256OfFile(path);
}

XrayProbeSetup CheckedActorSetup(XrayProbeSetup const& setup, view::XrayHeader const& header)
{
    // XrayProbe hashes the file after loading it. Check the same identity before the load, too.
    if (FileDigest(setup.policyFile) != header.policySha256)
    {
        throw std::invalid_argument("X-ray policy SHA-256 mismatch");
    }
    XrayProbeSetup actorOnly = setup;
    actorOnly.trainingFile.clear();
    return actorOnly;
}

void CheckActorHeader(XrayProbe const& probe, view::XrayHeader const& header)
{
    // Compare every serialized field, including ordered groups, names, contract, update and policy hash.
    // The writer verified the recording, and only the recording may have included critic values.
    auto expected = probe.Header();
    expected.verified = true;
    expected.hasValue = header.hasValue;
    if (view::XrayHeaderToJson(expected) != view::XrayHeaderToJson(header))
    {
        throw std::invalid_argument("X-ray header mismatch with the loaded policy, update or task contract");
    }
}

void ReplayDecision(XrayProbe& probe, view::XrayLayout const& layout, std::vector<float> const& row)
{
    auto const* observation = row.data() + view::XrayLayout::Observation;
    auto const* recordedAction = row.data() + layout.Action();
    probe.Decide(observation, nullptr, recordedAction);
    if (!probe.Verified() || std::memcmp(probe.Rows() + layout.CategoricalLogit(), row.data() + layout.CategoricalLogit(),
            layout.categoricalLogits * sizeof(float)) != 0)
    {
        throw std::runtime_error("X-ray reference action or logits mismatch");
    }
}

XrayShiftResult MeasureDecisionShift(XrayProbeSetup const& setup, view::XrayHeader const& header,
    view::XrayRecord const& decision, std::size_t coordinate, float delta, float lower, float upper)
{
    RequireCategoricalActor(setup);
    RequireCoordinate(*setup.task, coordinate);
    if (!std::isfinite(delta) || !std::isfinite(lower) || !std::isfinite(upper) || lower >= upper)
    {
        throw std::invalid_argument("X-ray shift requires a finite delta and increasing finite bounds");
    }
    RequireShiftHeader(header);
    // A snapshot supplied by a caller need not have passed through XrayReader.
    auto const layout = view::XrayLayoutOf(header);
    auto const& row = decision.rows;
    if (row.size() != layout.RecordFloats() || decision.end > PPOKIT_STEP_TRUNCATED)
    {
        throw std::invalid_argument("X-ray record size or step end does not match the recording format");
    }
    if (decision.terminal || row[view::XrayLayout::Available] != 1.F)
    {
        throw std::invalid_argument("X-ray shift cannot use a terminal record or an unavailable agent");
    }
    if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
    {
        throw std::invalid_argument("non-finite X-ray record");
    }
    if (coordinate >= layout.observationSize)
    {
        throw std::invalid_argument("X-ray coordinate outside the recorded observation");
    }
    auto const* observation = row.data() + view::XrayLayout::Observation;
    XrayShiftResult result;
    result.episode = decision.episode;
    result.step = decision.step;
    result.policySha256 = header.policySha256;
    result.before = observation[coordinate];
    result.after = result.before + delta;
    if (!std::isfinite(result.after) || result.before < lower || result.before > upper
        || result.after < lower || result.after > upper || result.after == result.before)
    {
        throw std::invalid_argument("X-ray shift must change the input and keep both values within bounds");
    }

    auto const actorOnly = CheckedActorSetup(setup, header);
    XrayProbe probe(actorOnly);
    CheckActorHeader(probe, header);
    probe.StartEpisode(result.episode);
    ReplayDecision(probe, layout, row);
    auto const* recordedAction = row.data() + layout.Action();
    ReadDecision(probe, result.originalAction, result.originalProbabilities);
    double const reward = 0.0;
    probe.Close(&reward, nullptr, runtime::StepEnd::Running);
    std::vector<float> shifted(observation, observation + layout.observationSize);
    shifted[coordinate] = result.after;
    probe.Decide(shifted.data(), nullptr, recordedAction);
    ReadDecision(probe, result.shiftedAction, result.shiftedProbabilities);
    return result;
}

/** @brief Keep the parsed task and graphs alive while the caller uses the setup. */
template<typename Function>
auto WithProjectActor(schema::Project const& project, std::filesystem::path const& policy, Function inspect)
{
    auto const task = schema::LoadTaskSchema(project.Task());
    // Strip observer-only dependencies before parsing. A component in either network
    // will fail resolution without ever opening the project's native libraries.
    std::ifstream input(project.Network(), std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("cannot read " + project.Network().string());
    }
    nlohmann::ordered_json graph;
    try
    {
        graph = nlohmann::ordered_json::parse(input);
    }
    catch (nlohmann::ordered_json::parse_error const& error)
    {
        throw std::runtime_error(project.Network().string() + ": " + error.what());
    }
    graph.erase("observers");
    graph.erase("components");
    auto const graphs = schema::ParseBlockGraph(graph.dump(), "network.json", task);
    XrayProbeSetup setup;
    setup.task = &task;
    setup.graphs = &graphs;
    setup.policyFile = project.root / policy;
    if (std::filesystem::exists(project.Training()))
    {
        auto const ppo = schema::LoadTrainingPlan(project.Training()).ppo;
        setup.settings = ppo.Settings();
        setup.sequenceLength = ppo.SequenceLength();
    }
    return inspect(setup);
}

} // namespace

XrayShiftResult MeasureXrayShift(XrayProbeSetup const& setup, std::filesystem::path const& file,
    std::size_t record, std::size_t coordinate, float delta, float lower, float upper)
{
    view::XrayReader reader(file);
    RequireShiftHeader(reader.Header());
    view::XrayRecord decision;
    reader.Read(record, decision);
    return MeasureDecisionShift(setup, reader.Header(), decision, coordinate, delta, lower, upper);
}

XrayShiftResult MeasureProjectShift(std::filesystem::path const& projectFolder, std::filesystem::path const& policy,
    view::XrayHeader const& header, view::XrayRecord const& decision, std::size_t coordinate,
    float delta, float lower, float upper)
{
    return MeasureProjectShift(schema::LoadProject(projectFolder), policy, header, decision, coordinate, delta,
        lower, upper);
}

XrayShiftResult MeasureProjectShift(schema::Project const& project, std::filesystem::path const& policy,
    view::XrayHeader const& header, view::XrayRecord const& decision, std::size_t coordinate,
    float delta, float lower, float upper)
{
    return WithProjectActor(project, policy, [&](XrayProbeSetup const& setup) {
        return MeasureDecisionShift(setup, header, decision, coordinate, delta, lower, upper);
    });
}

XrayAudit AuditProjectDecisions(schema::Project const& project, std::filesystem::path const& policy,
    std::filesystem::path const& recording)
{
    auto const file = project.root / recording;
    XrayAudit audit;
    audit.xraySha256 = FileDigest(file);
    view::XrayReader reader(file);
    auto const& header = reader.Header();
    RequireShiftHeader(header);
    audit.policySha256 = header.policySha256;
    audit.taskContract = header.taskContract;
    audit.update = *header.update;
    audit.records = reader.Records();
    WithProjectActor(project, policy, [&](XrayProbeSetup const& setup) {
        RequireCategoricalActor(setup);
        XrayProbe probe(CheckedActorSetup(setup, header));
        CheckActorHeader(probe, header);
        auto const& layout = reader.Layout();
        audit.actionCounts.resize(layout.categoricalLogits);
        view::XrayRecord record;
        std::size_t step = 0;
        std::uint32_t end = PPOKIT_STEP_RUNNING;
        for (std::size_t index = 0; index < audit.records; ++index)
        {
            reader.Read(index, record);
            // RunCampaign records a zero-based prefix. An omitted or reordered episode
            // must not silently change the population being inspected.
            if (record.episode != audit.episodes || record.step != step
                || record.terminal != (end != PPOKIT_STEP_RUNNING) || (record.terminal && record.end != end))
                throw std::runtime_error("invalid X-ray chronology at record " + std::to_string(index));
            if (step == 0) probe.StartEpisode(record.episode);
            auto const& row = record.rows;
            if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("non-finite X-ray record " + std::to_string(index));
            if (record.terminal)
            {
                ++audit.episodes;
                step = 0;
                end = PPOKIT_STEP_RUNNING;
                continue;
            }
            if (row[view::XrayLayout::Available] != 1.F)
                throw std::runtime_error("unavailable agent at X-ray record " + std::to_string(index));
            try
            {
                ReplayDecision(probe, layout, row);
            }
            catch (std::runtime_error const& error)
            {
                throw std::runtime_error("X-ray record " + std::to_string(index) + ": " + error.what());
            }
            double const choice = probe.ShadowActions()[0];
            if (!(choice >= 0 && choice < audit.actionCounts.size() && choice == std::floor(choice)))
                throw std::runtime_error("invalid X-ray action at record " + std::to_string(index));
            ++audit.actionCounts[static_cast<std::size_t>(choice)];
            // The actor is feed-forward. No writer or critic is attached.
            double const reward = 0.0;
            end = record.end;
            auto const outcome = end == PPOKIT_STEP_TERMINATED ? runtime::StepEnd::Terminated
                : end == PPOKIT_STEP_TRUNCATED ? runtime::StepEnd::Truncated : runtime::StepEnd::Running;
            probe.Close(&reward, nullptr, outcome);
            ++step;
        }
        if (step != 0)
            throw std::runtime_error("X-ray cut before the end of episode " + std::to_string(audit.episodes));
        if (!audit.episodes)
            throw std::runtime_error("X-ray audit requires complete episodes with terminal records");
        if (FileDigest(setup.policyFile) != audit.policySha256)
            throw std::runtime_error("X-ray policy changed during audit");
    });
    if (FileDigest(file) != audit.xraySha256)
        throw std::runtime_error("X-ray recording changed during audit");
    return audit;
}

} // namespace ppokit::tools
