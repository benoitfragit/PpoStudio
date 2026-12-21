/**
 * @file xray_shift.cpp
 * @brief Replay a verified decision and change a single observed scalar on the same actor.
 */
#include "xray_shift.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ppokit::tools {
namespace {

void RequireSupportedShift(XrayProbeSetup const& setup, std::size_t coordinate)
{
    if (!setup.task || !setup.graphs)
    {
        throw std::invalid_argument("X-ray shift requires a task and its networks");
    }
    auto const& task = *setup.task;
    if (task.maximumAgents != 1 || task.actions.size() != 1 || task.actionSize != 1
        || task.actions.front().head != schema::ActionHead::Categorical || task.actions.front().maskOffset
        || !task.activities.empty())
    {
        throw std::invalid_argument("X-ray shift requires one agent and one unmasked, always active categorical action");
    }
    for (auto const* network : {&setup.graphs->actor, &setup.graphs->critic})
    {
        for (auto const& block : network->blocks)
        {
            if (block.type == schema::BlockType::Embedding)
            {
                throw std::invalid_argument("X-ray shift cannot distinguish discrete embedding inputs");
            }
            if (block.type == schema::BlockType::Component)
            {
                throw std::invalid_argument("X-ray shift does not support component DLL blocks");
            }
        }
    }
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

} // namespace

XrayShiftResult MeasureXrayShift(XrayProbeSetup const& setup, std::filesystem::path const& file,
    std::size_t record, std::size_t coordinate, float delta, float lower, float upper)
{
    RequireSupportedShift(setup, coordinate);
    if (!std::isfinite(delta) || !std::isfinite(lower) || !std::isfinite(upper) || lower >= upper)
    {
        throw std::invalid_argument("X-ray shift requires a finite delta and increasing finite bounds");
    }
    view::XrayReader reader(file);
    auto const& header = reader.Header();
    auto const& layout = reader.Layout();
    if (!header.verified || header.recurrent || header.agentCapacity != 1 || !header.update)
    {
        throw std::invalid_argument("X-ray shift needs a verified, non-recurrent single-agent recording with an update");
    }
    view::XrayRecord decision;
    reader.Read(record, decision);
    auto& row = decision.rows;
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
    auto* observation = row.data() + view::XrayLayout::Observation;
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

    // XrayProbe hashes the file after loading it. Check the same identity before the load, too.
    if (artifacts::Sha256OfFile(setup.policyFile) != header.policySha256)
    {
        throw std::invalid_argument("X-ray policy SHA-256 mismatch");
    }
    XrayProbeSetup actorOnly = setup;
    actorOnly.trainingFile.clear();
    XrayProbe probe(actorOnly);
    // Compare every serialized field, including ordered groups, names, contract, update and policy hash.
    // The writer verified the recording, and only the recording may have included critic values.
    auto expected = probe.Header();
    expected.verified = true;
    expected.hasValue = header.hasValue;
    if (view::XrayHeaderToJson(expected) != view::XrayHeaderToJson(header))
    {
        throw std::invalid_argument("X-ray header mismatch with the loaded policy, update or task contract");
    }

    auto const* recordedAction = row.data() + layout.Action();
    probe.StartEpisode(result.episode);
    probe.Decide(observation, nullptr, recordedAction);
    if (!probe.Verified() || std::memcmp(probe.Rows() + layout.CategoricalLogit(), row.data() + layout.CategoricalLogit(),
            layout.categoricalLogits * sizeof(float)) != 0)
    {
        throw std::runtime_error("X-ray reference action or logits mismatch");
    }
    ReadDecision(probe, result.originalAction, result.originalProbabilities);
    double const reward = 0.0;
    probe.Close(&reward, nullptr, runtime::StepEnd::Running);
    observation[coordinate] = result.after;
    probe.Decide(observation, nullptr, recordedAction);
    ReadDecision(probe, result.shiftedAction, result.shiftedProbabilities);
    return result;
}

} // namespace ppokit::tools
