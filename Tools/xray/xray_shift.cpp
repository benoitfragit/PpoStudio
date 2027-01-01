// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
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
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>

namespace ppokit::tools {

namespace {

/** @brief Why a recording of a network with memory is refused: its decisions depend on the steps before. */
constexpr char const* MemoryNotReplayed = "X-ray analysis does not replay a network with memory (gru, lstm)";

} // namespace

void RequireShiftHeader(view::XrayHeader const& header)
{
    // Not a fault of the recording: a new one of the same network would be refused too.
    if (header.recurrent) throw XrayUnsupported(MemoryNotReplayed);
    if (!header.verified || header.agentCapacity != 1 || !header.update)
    {
        throw std::invalid_argument("X-ray analysis needs a verified single-agent recording with an update");
    }
}

namespace {

void RequireSupportedActor(XrayProbeSetup const& setup, bool team)
{
    if (!setup.task || !setup.graphs)
    {
        throw XrayUnsupported("X-ray analysis requires a task and its networks");
    }
    auto const& task = *setup.task;
    if (!team && (task.maximumAgents != 1 || task.actions.size() != 1 || task.actionSize != 1
        || task.actions.front().head != schema::ActionHead::Categorical || task.actions.front().maskOffset
        || !task.activities.empty()))
    {
        throw XrayUnsupported("X-ray analysis requires one agent and one unmasked, always active categorical action");
    }
    for (auto const* network : {&setup.graphs->actor, &setup.graphs->critic})
    {
        for (auto const& block : network->blocks)
        {
            if (block.type == schema::BlockType::Embedding)
            {
                throw XrayUnsupported("X-ray analysis cannot distinguish discrete embedding inputs");
            }
            if (block.type == schema::BlockType::Component)
            {
                throw XrayUnsupported("X-ray analysis does not support component DLL blocks");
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
    // The audit can replay a recording even when its training checkpoint is no longer available.
    auto expected = probe.Header();
    expected.verified = true;
    expected.hasValue = header.hasValue;
    // They come from the training.json of the day and enter no decision.
    expected.gamma = header.gamma;
    expected.lambda = header.lambda;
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

/** @brief Pack all slots together so the shadow retains the episode's team membership. */
class TeamReplay final
{
public:
    explicit TeamReplay(view::XrayLayout const& layout)
        : observations_(layout.agents * layout.observationSize), actions_(layout.agents * layout.actionSize),
          available_(layout.agents)
    {
    }

    void Replay(XrayProbe& probe, view::XrayRecord const& record, XrayAudit& audit)
    {
        auto const& layout = probe.Layout();
        Unpack(layout, record);
        probe.Decide(observations_.data(), available_.data(), actions_.data());
        CheckDecisions(probe, record, audit);
        if (audit.criticValuesChecked)
            CheckValues(layout, record, probe.Rows());
    }

    void FinishEpisode(XrayProbe& probe, view::XrayRecord const& record, std::vector<double> const& rewards,
        runtime::StepEnd outcome)
    {
        Unpack(probe.Layout(), record);
        probe.Close(rewards.data(), nullptr, outcome, observations_.data(), available_.data());
        CheckValues(probe.Layout(), record, probe.FinalRows());
    }

private:
    static void CheckValues(view::XrayLayout const& layout, view::XrayRecord const& record, float const* rows)
    {
        for (std::size_t agent = 0; agent < layout.agents; ++agent)
        {
            auto const* expected = rows + agent * layout.RowFloats() + layout.Value();
            if (std::memcmp(record.Row(layout, agent) + layout.Value(), expected, sizeof(float)) != 0)
                throw std::runtime_error("critic value mismatch for agent " + std::to_string(agent));
        }
    }

    void Unpack(view::XrayLayout const& layout, view::XrayRecord const& record)
    {
        for (std::size_t agent = 0; agent < layout.agents; ++agent)
        {
            auto const* row = record.Row(layout, agent);
            float const flag = row[view::XrayLayout::Available];
            if (flag != 0.F && flag != 1.F)
                throw std::runtime_error("invalid availability for agent " + std::to_string(agent));
            available_[agent] = static_cast<std::uint8_t>(flag);
            std::copy_n(row + view::XrayLayout::Observation, layout.observationSize,
                observations_.data() + agent * layout.observationSize);
            std::copy_n(row + layout.Action(), layout.actionSize, actions_.data() + agent * layout.actionSize);
        }
    }

    void CheckDecisions(XrayProbe const& probe, view::XrayRecord const& record, XrayAudit& audit) const
    {
        auto const& layout = probe.Layout();
        for (std::size_t agent = 0; agent < layout.agents; ++agent)
        {
            auto const* row = record.Row(layout, agent);
            auto const* shadow = probe.Rows() + agent * layout.RowFloats();
            // The action in Rows() is the supplied label. Only ShadowActions() is recomputed.
            if (std::memcmp(row + layout.Action(), probe.ShadowActions() + agent * layout.actionSize,
                    layout.actionSize * sizeof(float)) != 0)
                throw std::runtime_error("action mismatch for agent " + std::to_string(agent));
            if (std::memcmp(row + layout.GaussianMean(), shadow + layout.GaussianMean(),
                    (layout.Value() - layout.GaussianMean()) * sizeof(float)) != 0)
                throw std::runtime_error("distribution mismatch for agent " + std::to_string(agent));
            // An unavailable member may still have a centralized critic input.
            if (std::memcmp(row + layout.CriticInput(), shadow + layout.CriticInput(),
                    layout.criticSize * sizeof(float)) != 0)
                throw std::runtime_error("critic input mismatch for agent " + std::to_string(agent));
            audit.agentDecisions[agent] += available_[agent];
            audit.decisions += available_[agent];
        }
    }

    std::vector<float> observations_;
    std::vector<float> actions_;
    std::vector<std::uint8_t> available_;
};

XrayShiftResult MeasureDecisionShift(XrayProbeSetup const& setup, view::XrayHeader const& header,
    view::XrayRecord const& decision, std::size_t coordinate, float delta, float lower, float upper)
{
    RequireSupportedActor(setup, false);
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
    try
    {
        probe.Decide(shifted.data(), nullptr, recordedAction);
    }
    catch (std::invalid_argument const& error)
    {
        // A dynamic range refuses a limit moved past the other one: a bad shift, not a bad recording.
        throw std::invalid_argument("X-ray shift: the networks refuse this decision once input " + std::to_string(coordinate)
            + " goes from " + std::to_string(result.before) + " to " + std::to_string(result.after)
            + ". Choose another shift. " + error.what());
    }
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
        schema::TrainingPlan const plan = schema::LoadTrainingPlan(project.Training());
        setup.settings = plan.Settings();
        setup.sequenceLength = plan.SequenceLength();
        setup.trainsCritic = plan.TrainsCritic();
        setup.imitates = plan.Imitates();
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

namespace {

/** @brief Why this task is outside what a shift supports, in plain words; empty when it is inside. */
std::string UnsupportedTask(schema::TaskSchema const& task)
{
    if (task.maximumAgents != 1) return "This works for a task with one agent only, not for a team yet.";
    if (task.actions.size() != 1 || task.actionSize != 1 || task.actions.front().head != schema::ActionHead::Categorical)
        return "This works only when the agent chooses one action from a list (a single categorical action).";
    if (task.actions.front().maskOffset || !task.activities.empty())
        return "This does not work yet when some actions are forbidden or inactive at times.";
    return {};
}

/** @brief The inputs of the plain groups, before any value was seen. */
std::vector<ShiftInput> PlainInputs(schema::TaskSchema const& task)
{
    std::vector<ShiftInput> inputs;
    std::vector<std::string> groups;
    for (auto const& group : task.observation.groups)
    {
        if (group.isSet) continue;
        for (std::size_t index = 0; index < group.Size(); ++index)
        {
            ShiftInput input;
            input.name = index < group.featureNames.size() ? group.featureNames[index]
                                                           : group.name + "[" + std::to_string(index) + "]";
            input.coordinate = group.offset + index;
            input.lowest = std::numeric_limits<float>::max();
            input.highest = std::numeric_limits<float>::lowest();
            inputs.push_back(std::move(input));
            groups.push_back(group.name);
        }
    }
    std::map<std::string, std::size_t> uses;
    for (auto const& input : inputs) ++uses[input.name];
    for (std::size_t index = 0; index < inputs.size(); ++index)
        if (uses[inputs[index].name] > 1) inputs[index].name = groups[index] + " / " + inputs[index].name;
    return inputs;
}

/** @brief Widens the range of each input with the decisions of the recording. */
void SeeValues(view::XrayReader& reader, std::vector<ShiftInput>& inputs)
{
    view::XrayRecord record;
    for (std::size_t index = 0; index < reader.Records(); ++index)
    {
        reader.Read(index, record);
        if (record.terminal || record.rows[view::XrayLayout::Available] != 1.F) continue;
        for (auto& input : inputs)
        {
            float const value = record.rows[view::XrayLayout::Observation + input.coordinate];
            if (!std::isfinite(value)) throw std::runtime_error("non-finite X-ray record");
            input.lowest = std::min(input.lowest, value);
            input.highest = std::max(input.highest, value);
            input.whole = input.whole && value == std::floor(value);
        }
    }
}

/** @brief Plays the first decision again: what the viewer does later must not fail on a project that changed. */
void RequireSameProject(XrayProbeSetup const& setup, view::XrayReader& reader)
{
    XrayProbe probe(CheckedActorSetup(setup, reader.Header()));
    CheckActorHeader(probe, reader.Header());
    view::XrayRecord record;
    for (std::size_t index = 0; index < reader.Records(); ++index)
    {
        reader.Read(index, record);
        if (record.terminal || record.rows[view::XrayLayout::Available] != 1.F) continue;
        probe.StartEpisode(record.episode);
        ReplayDecision(probe, reader.Layout(), record.rows);
        return;
    }
}

} // namespace

ShiftInputs ReadShiftInputs(schema::Project const& project, std::filesystem::path const& policy,
    std::filesystem::path const& recording)
{
    ShiftInputs result;
    try
    {
        result = WithProjectActor(project, policy, [&](XrayProbeSetup const& setup) {
            ShiftInputs found;
            found.problem = UnsupportedTask(*setup.task);
            if (!found.problem.empty()) return found;
            RequireSupportedActor(setup, false);
            view::XrayReader reader(project.root / recording);
            if (reader.Header().recurrent)
            {
                found.problem = "This does not work yet for a network with a memory (gru).";
                return found;
            }
            RequireShiftHeader(reader.Header());
            if (FileDigest(setup.policyFile) != reader.Header().policySha256)
            {
                found.problem = "The learning history holds another policy for this update since the timeline was built. "
                                "Build timeline again.";
                return found;
            }
            RequireSameProject(setup, reader);
            found.inputs = PlainInputs(*setup.task);
            SeeValues(reader, found.inputs);
            found.inputs.erase(std::remove_if(found.inputs.begin(), found.inputs.end(),
                                   [](ShiftInput const& input) { return !(input.lowest < input.highest); }),
                found.inputs.end());
            if (found.inputs.empty()) found.problem = "No input changes in this recording.";
            return found;
        });
    }
    catch (std::exception const& error)
    {
        result = ShiftInputs{};
        result.problem = std::string("This replay does not match the project as it is now: ") + error.what()
            + ". If the task or the network changed, build the timeline again.";
    }
    return result;
}

XrayAudit AuditProjectDecisions(schema::Project const& project, std::filesystem::path const& policy,
    std::filesystem::path const& recording)
{
    auto const file = project.root / recording;
    XrayAudit audit;
    audit.xraySha256 = FileDigest(file);
    view::XrayReader reader(file);
    auto const& header = reader.Header();
    bool const team = header.agentCapacity > 1;
    if (!team)
        RequireShiftHeader(header);
    else if (header.recurrent)
        throw XrayUnsupported(MemoryNotReplayed);
    else if (!header.verified || !header.update || !header.hasCriticInput)
        throw std::invalid_argument("team audit needs verified decisions with an update and critic inputs");
    audit.policySha256 = header.policySha256;
    audit.taskContract = header.taskContract;
    audit.update = *header.update;
    audit.records = reader.Records();
    WithProjectActor(project, policy, [&](XrayProbeSetup const& setup) {
        RequireSupportedActor(setup, team);
        auto replaySetup = CheckedActorSetup(setup, header);
        if (team && header.hasValue)
            replaySetup.trainingFile = TrainingArtifactFor(project, setup.policyFile);
        XrayProbe probe(replaySetup);
        audit.criticValuesChecked = team && header.hasValue && probe.Header().hasValue;
        CheckActorHeader(probe, header);
        auto const& layout = reader.Layout();
        std::optional<TeamReplay> replay;
        if (team)
        {
            replay.emplace(layout);
            audit.agentDecisions.resize(layout.agents);
        }
        else
            audit.actionCounts.resize(layout.categoricalLogits);
        std::vector<double> const rewards(layout.agents, 0.0);
        view::XrayRecord record;
        std::size_t step = 0;
        std::uint32_t end = PPOKIT_STEP_RUNNING;
        for (std::size_t index = 0; index < audit.records; ++index)
        {
            reader.Read(index, record);
            // PlayCampaign records a zero-based prefix. An omitted or reordered episode
            // must not silently change the population being inspected.
            if (record.episode != audit.episodes || record.step != step
                || record.terminal != (end != PPOKIT_STEP_RUNNING) || (record.terminal && record.end != end))
                throw std::runtime_error("invalid X-ray chronology at record " + std::to_string(index));
            if (step == 0) probe.StartEpisode(record.episode);
            auto const& row = record.rows;
            if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("non-finite X-ray record " + std::to_string(index));
            auto const outcome = record.end == PPOKIT_STEP_TERMINATED ? runtime::StepEnd::Terminated
                : record.end == PPOKIT_STEP_TRUNCATED ? runtime::StepEnd::Truncated : runtime::StepEnd::Running;
            if (!record.terminal && !team && row[view::XrayLayout::Available] != 1.F)
                throw std::runtime_error("unavailable agent at X-ray record " + std::to_string(index));
            try
            {
                if (record.terminal)
                {
                    if (audit.criticValuesChecked)
                        replay->FinishEpisode(probe, record, rewards, outcome);
                    ++audit.episodes;
                    step = 0;
                    end = PPOKIT_STEP_RUNNING;
                    continue;
                }
                if (replay)
                    replay->Replay(probe, record, audit);
                else
                {
                    ReplayDecision(probe, layout, row);
                    double const choice = probe.ShadowActions()[0];
                    if (!(choice >= 0 && choice < audit.actionCounts.size() && choice == std::floor(choice)))
                        throw std::runtime_error("invalid X-ray action");
                    ++audit.actionCounts[static_cast<std::size_t>(choice)];
                    ++audit.decisions;
                }
            }
            catch (std::runtime_error const& error)
            {
                throw std::runtime_error("X-ray record " + std::to_string(index) + ": " + error.what());
            }
            end = record.end;
            // The next record supplies the final observations needed for a truncated bootstrap.
            if (!audit.criticValuesChecked || end == PPOKIT_STEP_RUNNING)
                probe.Close(rewards.data(), nullptr, outcome);
            ++step;
        }
        if (step != 0)
            throw std::runtime_error("X-ray cut before the end of episode " + std::to_string(audit.episodes));
        if (!audit.episodes)
            throw std::runtime_error("X-ray audit requires complete episodes with terminal records");
        if (audit.decisions == 0)
            throw std::runtime_error("X-ray audit found no available decisions");
        if (FileDigest(setup.policyFile) != audit.policySha256)
            throw std::runtime_error("X-ray policy changed during audit");
    });
    if (FileDigest(file) != audit.xraySha256)
        throw std::runtime_error("X-ray recording changed during audit");
    return audit;
}

} // namespace ppokit::tools
