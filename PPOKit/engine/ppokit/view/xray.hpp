// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/view/xray.hpp
 * @brief Decision X-ray files (`ppokit.xray/1`): what a policy saw, the distribution it had,
 *        the action it took, the critic's value and the rewards, step by step.
 * @details ppokit-run records one X-ray beside a replay (ppokit/view/replay.hpp): record i of
 * the X-ray is the decision made in the state replay frame i shows. The file is written by the
 * host-side shadow of the policy (tools/xray_probe.hpp) and read by ppokit-viewer's X-ray
 * panel, which therefore loads no network.
 *
 * File format (numbers in the byte order of the machine, like the replays):
 *
 * @verbatim
 * "PPKX"  version:u16  reserved:u16  headerBytes:u32  header JSON (headerBytes bytes, space padded)
 * per record: episode:u32  step:u32  end:u32  agents:u32, then `agents` rows of f32:
 *   available, obs[O], action[A], gaussMean[G], gaussLogStd[G], bernoulliLogit[B], catLogits[C],
 *   value, reward, channels[R], criticInput[K]
 * @endverbatim
 *
 * `action` is what the policy gives, on the scale of gaussMean: before "clip" and before "tanh" (task.json "map").
 *
 * Every record has the same size (agents is the header's agent_capacity), so record i is read
 * with one seek. An episode of n steps holds n decision records (steps 0 .. n-1) followed by
 * one terminal record (step n, XrayTerminalRow set in `end`): the state the episode ended in,
 * with no decision. `end` of a decision record tells how its step ended (PpokitStepEnd).
 *
 * Header keys: schema, task_contract, policy_sha256, update, has_value, verified, gamma,
 * lambda, agent_capacity, observation.groups, action, heads, reward_channels,
 * critic_input.groups, and the limits of version 1 as flags: recurrent, has_critic_input.
 *
 * The return-to-go and the GAE advantage are not stored: ReturnsToGo and Advantages compute
 * them from the rewards and values with ppokit/core/gae.hpp, as the learners do.
 *
 * Header-only; needs nlohmann_json for the header.
 */
#pragma once

#include "ppokit/abi/step_end.h"
#include "ppokit/core/gae.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ppokit::view {

inline constexpr char XrayMagic[4] = {'P', 'P', 'K', 'X'};
inline constexpr std::uint16_t XrayVersion = 1;
inline constexpr char XraySchema[] = "ppokit.xray/1";
/** @brief Bit of a record's `end` set on the terminal record of an episode. */
inline constexpr std::uint32_t XrayTerminalRow = 0x100U;
/** @brief Bytes before the header JSON: magic, version, reserved, headerBytes. */
inline constexpr std::size_t XrayPreambleBytes = 12;
/** @brief Bytes of a record before its rows: episode, step, end, agents. */
inline constexpr std::size_t XrayRecordPrefixBytes = 16;
/** @brief A header or a row beyond these sizes means a damaged file. */
inline constexpr std::uint32_t XrayLargestHeader = 1U << 24;
inline constexpr std::size_t XrayLargestRow = std::size_t{1} << 24;
inline constexpr std::uint32_t XrayLargestTeam = 1U << 16;

/** @brief Extension of the X-ray recorded beside a replay. */
inline constexpr char XrayExtension[] = ".xray";

/**
 * @brief The X-ray file that goes with a replay file: same folder and name, extension ".xray".
 * @param replay Path of the replay (e.g. replays/smoke.ppkr).
 * @return The sidecar path (replays/smoke.xray); ppokit-run writes it, ppokit-viewer looks for it.
 */
inline std::filesystem::path XrayPathFor(std::filesystem::path replay)
{
    return replay.replace_extension(XrayExtension);
}

/** @brief One group of an observation or critic input row (schema::ObservationGroup). */
struct XrayGroup final
{
    std::string name;
    /** @brief Offset of the group in the row. */
    std::size_t offset = 0;
    /** @brief Values per element. */
    std::size_t features = 0;
    /** @brief Elements (above one for a set of entities). */
    std::size_t capacity = 1;
    /** @brief Names of the features of an element; empty for an anonymous vector. */
    std::vector<std::string> featureNames;

    /** @brief Values of the group: capacity x features. */
    std::size_t Size() const noexcept { return capacity * features; }
};

/** @brief One categorical decision of the action (heads::CategoricalComponent). */
struct XrayCategorical final
{
    /** @brief Index of the component in the action vector. */
    std::size_t axis = 0;
    /** @brief Number of categories, at least 2. */
    std::size_t categories = 0;
    /** @brief Index in the observation of the first allowed-category flag, when the state masks categories. */
    std::optional<std::size_t> maskOffset;
};

/** @brief Which action component each head output produces (heads::ActionHeads). */
struct XrayHeads final
{
    std::vector<std::size_t> gaussianAxes;
    std::vector<std::size_t> bernoulliAxes;
    std::vector<XrayCategorical> categorical;
};

/** @brief The header of an X-ray file. */
struct XrayHeader final
{
    /** @brief task.json "contract" (empty when the task declares none). */
    std::string taskContract;
    /** @brief SHA-256 of the policy file the decisions come from. */
    std::string policySha256;
    /** @brief Update of the policy, when its file tells. */
    std::optional<std::uint64_t> update;
    /** @brief True when the `value` of the rows is the critic's (a matching training artifact was found). */
    bool hasValue = false;
    /**
     * @brief True when every recorded action was, bit for bit, the deterministic action of the
     *        shadow model: the recorded distributions are those the policy really had.
     */
    bool verified = false;
    double gamma = 0.99;
    double lambda = 0.95;
    /** @brief Agent rows of every record. */
    std::uint32_t agentCapacity = 1;
    std::vector<XrayGroup> observationGroups;
    /** @brief Name of each action component, in action order. */
    std::vector<std::string> action;
    XrayHeads heads;
    std::vector<std::string> rewardChannels;
    /** @brief Groups of the centralized critic input; empty when the critic reads the observation. */
    std::vector<XrayGroup> criticGroups;
    /** @brief Version 1 limit: the networks have a memory (gru); see tools/xray_probe.hpp. */
    bool recurrent = false;
    /** @brief False when the criticInput values of the rows were not computed (they are zero). */
    bool hasCriticInput = false;
};

/** @brief Total size of contiguous groups. */
inline std::size_t XrayGroupsSize(std::vector<XrayGroup> const& groups) noexcept
{
    std::size_t size = 0;
    for (XrayGroup const& group : groups)
    {
        size += group.Size();
    }
    return size;
}

/** @brief Where each field of an agent row is, in floats, for one header. */
struct XrayLayout final
{
    std::size_t observationSize = 0;
    std::size_t actionSize = 0;
    std::size_t gaussianSize = 0;
    std::size_t bernoulliSize = 0;
    std::size_t categoricalLogits = 0;
    std::size_t rewardChannels = 0;
    std::size_t criticSize = 0;
    std::size_t agents = 1;

    static constexpr std::size_t Available = 0;
    static constexpr std::size_t Observation = 1;
    std::size_t Action() const noexcept { return Observation + observationSize; }
    std::size_t GaussianMean() const noexcept { return Action() + actionSize; }
    std::size_t GaussianLogStd() const noexcept { return GaussianMean() + gaussianSize; }
    std::size_t BernoulliLogit() const noexcept { return GaussianLogStd() + gaussianSize; }
    std::size_t CategoricalLogit() const noexcept { return BernoulliLogit() + bernoulliSize; }
    std::size_t Value() const noexcept { return CategoricalLogit() + categoricalLogits; }
    std::size_t Reward() const noexcept { return Value() + 1; }
    std::size_t Channels() const noexcept { return Reward() + 1; }
    std::size_t CriticInput() const noexcept { return Channels() + rewardChannels; }
    /** @brief Floats of one agent row. */
    std::size_t RowFloats() const noexcept { return CriticInput() + criticSize; }
    /** @brief Floats of the rows of one record. */
    std::size_t RecordFloats() const noexcept { return agents * RowFloats(); }
    /** @brief Bytes of one record in the file. */
    std::size_t RecordBytes() const noexcept { return XrayRecordPrefixBytes + RecordFloats() * sizeof(float); }

    /** @brief First categorical logit, among the categorical logits, of each categorical component. */
    static std::vector<std::size_t> LogitOffsets(XrayHeads const& heads)
    {
        std::vector<std::size_t> offsets;
        std::size_t next = 0;
        for (XrayCategorical const& component : heads.categorical)
        {
            offsets.push_back(next);
            next += component.categories;
        }
        return offsets;
    }
};

/** @brief A header that no X-ray file can have; the message names the faulty key. */
class XrayError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

namespace xray_detail {

/**
 * @brief Whether a group's capacity x features is at most XrayLargestRow, tested without
 *        computing the product, which a hostile header could make wrap around.
 */
inline bool GroupFits(XrayGroup const& group) noexcept
{
    return group.features != 0 && group.features <= XrayLargestRow
        && group.capacity <= XrayLargestRow / group.features;
}

/** @brief Groups one after the other from offset 0, each with at least one value. */
inline void RequireContiguous(std::vector<XrayGroup> const& groups, std::string const& key)
{
    std::size_t next = 0;
    for (XrayGroup const& group : groups)
    {
        if (group.name.empty() || group.features == 0 || group.capacity == 0 || group.offset != next
            || !GroupFits(group))
        {
            throw XrayError("X-ray header: " + key + ".groups: group '" + group.name
                + "' is empty or does not follow the previous one");
        }
        if (!group.featureNames.empty() && group.featureNames.size() != group.features)
        {
            throw XrayError("X-ray header: " + key + ".groups: group '" + group.name + "' names "
                + std::to_string(group.featureNames.size()) + " features of " + std::to_string(group.features));
        }
        next += group.Size();
    }
    if (next > XrayLargestRow)
    {
        throw XrayError("X-ray header: " + key + ".groups: too many values");
    }
}

/** @brief Marks action component `axis` as produced by a head. */
inline void CoverAxis(std::vector<bool>& covered, std::size_t axis)
{
    if (axis >= covered.size() || covered[axis])
    {
        throw XrayError("X-ray header: heads: action component " + std::to_string(axis)
            + " is out of range or produced twice");
    }
    covered[axis] = true;
}

/** @brief Every action component is produced by exactly one head. */
inline void RequireHeads(XrayHeader const& header)
{
    std::vector<bool> covered(header.action.size(), false);
    for (std::size_t const axis : header.heads.gaussianAxes)
    {
        CoverAxis(covered, axis);
    }
    for (std::size_t const axis : header.heads.bernoulliAxes)
    {
        CoverAxis(covered, axis);
    }
    std::size_t const observationSize = XrayGroupsSize(header.observationGroups);
    for (XrayCategorical const& component : header.heads.categorical)
    {
        CoverAxis(covered, component.axis);
        if (component.categories < 2 || component.categories > XrayLargestRow)
        {
            throw XrayError("X-ray header: heads.categorical: component " + std::to_string(component.axis)
                + " needs at least two categories");
        }
        if (component.maskOffset
            && (*component.maskOffset > observationSize
                || component.categories > observationSize - *component.maskOffset))
        {
            throw XrayError("X-ray header: heads.categorical: the mask of component "
                + std::to_string(component.axis) + " ends past the observation");
        }
    }
    if (header.action.empty() || std::find(covered.begin(), covered.end(), false) != covered.end())
    {
        throw XrayError("X-ray header: heads: some action components have no head");
    }
}

inline nlohmann::json GroupsToJson(std::vector<XrayGroup> const& groups)
{
    nlohmann::json list = nlohmann::json::array();
    for (XrayGroup const& group : groups)
    {
        list.push_back({{"name", group.name}, {"offset", group.offset}, {"features", group.features},
            {"capacity", group.capacity}, {"feature_names", group.featureNames}});
    }
    return list;
}

/** @brief Member `key` of `object`, required. */
inline nlohmann::json const& Member(nlohmann::json const& object, char const* key, std::string const& where)
{
    if (!object.is_object() || !object.contains(key))
    {
        throw XrayError("X-ray header: " + where + key + ": missing");
    }
    return object.at(key);
}

inline std::size_t SizeOf(nlohmann::json const& object, char const* key, std::string const& where)
{
    nlohmann::json const& value = Member(object, key, where);
    if (!value.is_number_unsigned())
    {
        throw XrayError("X-ray header: " + where + key + ": a non-negative integer is expected");
    }
    return value.get<std::size_t>();
}

inline bool FlagOf(nlohmann::json const& object, char const* key)
{
    nlohmann::json const& value = Member(object, key, "");
    if (!value.is_boolean())
    {
        throw XrayError(std::string("X-ray header: ") + key + ": true or false is expected");
    }
    return value.get<bool>();
}

inline std::string TextOf(nlohmann::json const& object, char const* key, std::string const& where)
{
    nlohmann::json const& value = Member(object, key, where);
    if (!value.is_string())
    {
        throw XrayError("X-ray header: " + where + key + ": a string is expected");
    }
    return value.get<std::string>();
}

/** @brief A discount in [0, 1]. */
inline double DiscountOf(nlohmann::json const& object, char const* key)
{
    nlohmann::json const& value = Member(object, key, "");
    if (!value.is_number() || !(value.get<double>() >= 0.0) || !(value.get<double>() <= 1.0))
    {
        throw XrayError(std::string("X-ray header: ") + key + ": a number in [0, 1] is expected");
    }
    return value.get<double>();
}

inline std::vector<std::string> NamesOf(nlohmann::json const& object, char const* key, std::string const& where)
{
    nlohmann::json const& value = Member(object, key, where);
    if (!value.is_array())
    {
        throw XrayError("X-ray header: " + where + key + ": a list of names is expected");
    }
    std::vector<std::string> names;
    for (nlohmann::json const& name : value)
    {
        if (!name.is_string())
        {
            throw XrayError("X-ray header: " + where + key + ": a list of names is expected");
        }
        names.push_back(name.get<std::string>());
    }
    return names;
}

inline std::vector<std::size_t> AxesOf(nlohmann::json const& object, char const* key)
{
    nlohmann::json const& value = Member(object, key, "heads.");
    if (!value.is_array())
    {
        throw XrayError(std::string("X-ray header: heads.") + key + ": a list of action indices is expected");
    }
    std::vector<std::size_t> axes;
    for (nlohmann::json const& axis : value)
    {
        if (!axis.is_number_unsigned())
        {
            throw XrayError(std::string("X-ray header: heads.") + key + ": a list of action indices is expected");
        }
        axes.push_back(axis.get<std::size_t>());
    }
    return axes;
}

inline std::vector<XrayGroup> GroupsOf(nlohmann::json const& object, char const* key)
{
    std::string const where = std::string(key) + ".";
    nlohmann::json const& list = Member(Member(object, key, ""), "groups", where);
    if (!list.is_array())
    {
        throw XrayError("X-ray header: " + where + "groups: a list of groups is expected");
    }
    std::vector<XrayGroup> groups;
    for (nlohmann::json const& entry : list)
    {
        std::string const inGroup = where + "groups[" + std::to_string(groups.size()) + "].";
        XrayGroup group;
        group.name = TextOf(entry, "name", inGroup);
        group.offset = SizeOf(entry, "offset", inGroup);
        group.features = SizeOf(entry, "features", inGroup);
        group.capacity = SizeOf(entry, "capacity", inGroup);
        group.featureNames = NamesOf(entry, "feature_names", inGroup);
        groups.push_back(std::move(group));
    }
    RequireContiguous(groups, key);
    return groups;
}

inline XrayHeads HeadsOf(nlohmann::json const& object)
{
    nlohmann::json const& section = Member(object, "heads", "");
    XrayHeads heads;
    heads.gaussianAxes = AxesOf(section, "gaussian_axes");
    heads.bernoulliAxes = AxesOf(section, "bernoulli_axes");
    nlohmann::json const& categorical = Member(section, "categorical", "heads.");
    if (!categorical.is_array())
    {
        throw XrayError("X-ray header: heads.categorical: a list of components is expected");
    }
    for (nlohmann::json const& entry : categorical)
    {
        XrayCategorical component;
        component.axis = SizeOf(entry, "axis", "heads.categorical.");
        component.categories = SizeOf(entry, "categories", "heads.categorical.");
        if (entry.contains("mask_offset"))
        {
            component.maskOffset = SizeOf(entry, "mask_offset", "heads.categorical.");
        }
        heads.categorical.push_back(component);
    }
    return heads;
}

} // namespace xray_detail

/**
 * @brief Checks that a header describes rows a file can hold.
 * @throws XrayError naming the faulty key.
 */
inline void ValidateXrayHeader(XrayHeader const& header)
{
    if (header.agentCapacity == 0 || header.agentCapacity > XrayLargestTeam)
    {
        throw XrayError("X-ray header: agent_capacity: between 1 and " + std::to_string(XrayLargestTeam));
    }
    if (!(header.gamma >= 0.0) || !(header.gamma <= 1.0) || !(header.lambda >= 0.0) || !(header.lambda <= 1.0))
    {
        throw XrayError("X-ray header: gamma and lambda are in [0, 1]");
    }
    xray_detail::RequireContiguous(header.observationGroups, "observation");
    xray_detail::RequireContiguous(header.criticGroups, "critic_input");
    if (header.observationGroups.empty())
    {
        throw XrayError("X-ray header: observation.groups: at least one group");
    }
    xray_detail::RequireHeads(header);
}

/**
 * @brief The row layout of a header.
 * @throws XrayError as ValidateXrayHeader, or for rows beyond XrayLargestRow floats.
 */
inline XrayLayout XrayLayoutOf(XrayHeader const& header)
{
    ValidateXrayHeader(header);
    XrayLayout layout;
    layout.observationSize = XrayGroupsSize(header.observationGroups);
    layout.actionSize = header.action.size();
    layout.gaussianSize = header.heads.gaussianAxes.size();
    layout.bernoulliSize = header.heads.bernoulliAxes.size();
    for (XrayCategorical const& component : header.heads.categorical)
    {
        layout.categoricalLogits += component.categories;
    }
    layout.rewardChannels = header.rewardChannels.size();
    layout.criticSize = XrayGroupsSize(header.criticGroups);
    layout.agents = header.agentCapacity;
    if (layout.RowFloats() > XrayLargestRow)
    {
        throw XrayError("X-ray header: a row of " + std::to_string(layout.RowFloats()) + " values is too large");
    }
    return layout;
}

/** @brief The header as the JSON text of the file (one line, no padding). */
inline std::string XrayHeaderToJson(XrayHeader const& header)
{
    nlohmann::json categorical = nlohmann::json::array();
    for (XrayCategorical const& component : header.heads.categorical)
    {
        nlohmann::json entry = {{"axis", component.axis}, {"categories", component.categories}};
        if (component.maskOffset)
        {
            entry["mask_offset"] = *component.maskOffset;
        }
        categorical.push_back(std::move(entry));
    }
    nlohmann::json json;
    json["schema"] = XraySchema;
    json["task_contract"] = header.taskContract;
    json["policy_sha256"] = header.policySha256;
    json["update"] = header.update ? nlohmann::json(*header.update) : nlohmann::json(nullptr);
    json["has_value"] = header.hasValue;
    json["verified"] = header.verified;
    json["gamma"] = header.gamma;
    json["lambda"] = header.lambda;
    json["agent_capacity"] = header.agentCapacity;
    json["observation"] = {{"groups", xray_detail::GroupsToJson(header.observationGroups)}};
    json["action"] = header.action;
    json["heads"] = {{"gaussian_axes", header.heads.gaussianAxes}, {"bernoulli_axes", header.heads.bernoulliAxes},
        {"categorical", std::move(categorical)}};
    json["reward_channels"] = header.rewardChannels;
    json["critic_input"] = {{"groups", xray_detail::GroupsToJson(header.criticGroups)}};
    json["recurrent"] = header.recurrent;
    json["has_critic_input"] = header.hasCriticInput;
    return json.dump();
}

/**
 * @brief Parses and validates the header JSON of a file.
 * @throws XrayError for text that is not JSON, another schema, a missing or mistyped key, or
 *         groups and heads that describe no row.
 */
inline XrayHeader ParseXrayHeader(std::string const& text)
{
    nlohmann::json const json = nlohmann::json::parse(text, nullptr, false);
    if (json.is_discarded() || !json.is_object())
    {
        throw XrayError("X-ray header: not a JSON object");
    }
    std::string const schema = xray_detail::TextOf(json, "schema", "");
    if (schema != XraySchema)
    {
        throw XrayError("X-ray header: schema '" + schema + "' is not " + XraySchema);
    }
    XrayHeader header;
    header.taskContract = xray_detail::TextOf(json, "task_contract", "");
    header.policySha256 = xray_detail::TextOf(json, "policy_sha256", "");
    if (!xray_detail::Member(json, "update", "").is_null())
    {
        header.update = xray_detail::SizeOf(json, "update", "");
    }
    header.hasValue = xray_detail::FlagOf(json, "has_value");
    header.verified = xray_detail::FlagOf(json, "verified");
    header.gamma = xray_detail::DiscountOf(json, "gamma");
    header.lambda = xray_detail::DiscountOf(json, "lambda");
    std::size_t const capacity = xray_detail::SizeOf(json, "agent_capacity", "");
    if (capacity == 0 || capacity > XrayLargestTeam)
    {
        throw XrayError("X-ray header: agent_capacity: between 1 and " + std::to_string(XrayLargestTeam));
    }
    header.agentCapacity = static_cast<std::uint32_t>(capacity);
    header.observationGroups = xray_detail::GroupsOf(json, "observation");
    header.action = xray_detail::NamesOf(json, "action", "");
    header.heads = xray_detail::HeadsOf(json);
    header.rewardChannels = xray_detail::NamesOf(json, "reward_channels", "");
    header.criticGroups = xray_detail::GroupsOf(json, "critic_input");
    header.recurrent = xray_detail::FlagOf(json, "recurrent");
    header.hasCriticInput = xray_detail::FlagOf(json, "has_critic_input");
    ValidateXrayHeader(header);
    return header;
}

/** @brief Writes the records of played steps to an X-ray file. */
class XrayWriter final
{
public:
    /**
     * @param file File to write; its folder must exist.
     * @param header Description of the rows; its `verified` is written false until Finish.
     * @throws XrayError for a header that describes no row; std::runtime_error when the file
     *         cannot be created.
     */
    XrayWriter(std::filesystem::path const& file, XrayHeader header)
        : header_(std::move(header)), layout_(XrayLayoutOf(header_)),
          stream_(file, std::ios::binary | std::ios::trunc)
    {
        if (!stream_)
        {
            throw std::runtime_error("cannot create the X-ray file " + file.string());
        }
        header_.verified = false;
        // "false" is the longer spelling: the header written by Finish fits in the same bytes.
        std::string const text = XrayHeaderToJson(header_);
        headerBytes_ = static_cast<std::uint32_t>(text.size());
        stream_.write(XrayMagic, sizeof(XrayMagic));
        WriteValue(XrayVersion);
        WriteValue(std::uint16_t{0});
        WriteValue(headerBytes_);
        stream_.write(text.data(), static_cast<std::streamsize>(text.size()));
    }

    XrayLayout const& Layout() const noexcept { return layout_; }
    XrayHeader const& Header() const noexcept { return header_; }

    /**
     * @brief Appends one record.
     * @param episode, step Episode and step of the record.
     * @param end How the step of a decision record ended (PpokitStepEnd); of a terminal
     *        record, how its episode ended.
     * @param terminal True for the terminal record of an episode (no decision).
     * @param rows Layout().RecordFloats() values: one row per agent of the header's capacity.
     * @return False when the file can no longer be written.
     */
    bool Write(std::uint32_t episode, std::uint32_t step, std::uint32_t end, bool terminal, float const* rows)
    {
        WriteValue(episode);
        WriteValue(step);
        WriteValue(terminal ? (end | XrayTerminalRow) : end);
        WriteValue(header_.agentCapacity);
        stream_.write(reinterpret_cast<char const*>(rows),
            static_cast<std::streamsize>(layout_.RecordFloats() * sizeof(float)));
        ++records_;
        return static_cast<bool>(stream_);
    }

    /**
     * @brief Writes the final `verified` flag into the header and flushes the file.
     * @param verified Whether every recorded action was the shadow model's, bit for bit.
     * @return False when the file could not be written.
     */
    bool Finish(bool verified)
    {
        header_.verified = verified;
        std::string text = XrayHeaderToJson(header_);
        if (text.size() > headerBytes_)
        {
            return false;
        }
        text.resize(headerBytes_, ' ');
        stream_.seekp(static_cast<std::streamoff>(XrayPreambleBytes));
        stream_.write(text.data(), static_cast<std::streamsize>(text.size()));
        stream_.seekp(0, std::ios::end);
        stream_.flush();
        return static_cast<bool>(stream_);
    }

    /** @brief Records written so far. */
    std::uint64_t Records() const noexcept { return records_; }

private:
    template<typename Value>
    void WriteValue(Value value)
    {
        stream_.write(reinterpret_cast<char const*>(&value), sizeof(value));
    }

    XrayHeader header_;
    XrayLayout layout_;
    std::ofstream stream_;
    std::uint32_t headerBytes_ = 0;
    std::uint64_t records_ = 0;
};

/** @brief One record: where it comes from and the rows of its agents. */
struct XrayRecord final
{
    std::uint32_t episode = 0;
    std::uint32_t step = 0;
    /** @brief PpokitStepEnd of the step (decision record) or of the episode (terminal record). */
    std::uint32_t end = PPOKIT_STEP_RUNNING;
    /** @brief True for the terminal record of an episode: a state, no decision. */
    bool terminal = false;
    /** @brief XrayLayout::RecordFloats values. */
    std::vector<float> rows;

    /** @brief The row of `agent`; the fields are at the offsets of `layout`. */
    float const* Row(XrayLayout const& layout, std::size_t agent) const noexcept
    {
        return rows.data() + agent * layout.RowFloats();
    }
};

/**
 * @brief An open X-ray file: its validated header, and any record in one seek.
 * @details The constructor checks the preamble, the header and that the file holds a whole
 * number of records; Read checks the record it returns.
 */
class XrayReader final
{
public:
    /**
     * @throws std::runtime_error when the file is missing, is not an X-ray of this version,
     *         has a damaged header, or is cut in the middle of a record. The message names
     *         the file and what is wrong.
     */
    explicit XrayReader(std::filesystem::path const& file) : name_(file.string()), stream_(file, std::ios::binary)
    {
        if (!stream_)
        {
            throw std::runtime_error("cannot open the X-ray file " + name_);
        }
        std::error_code failure;
        std::uintmax_t const size = std::filesystem::file_size(file, failure);
        if (failure)
        {
            throw std::runtime_error("cannot read the size of the X-ray file " + name_);
        }
        std::uint32_t const headerBytes = ReadPreamble(size);
        std::string text(headerBytes, '\0');
        stream_.read(text.data(), static_cast<std::streamsize>(headerBytes));
        if (!stream_)
        {
            throw std::runtime_error(name_ + ": X-ray cut in its header");
        }
        try
        {
            header_ = ParseXrayHeader(text);
            layout_ = XrayLayoutOf(header_);
        }
        catch (XrayError const& error)
        {
            throw std::runtime_error(name_ + ": " + error.what());
        }
        firstRecord_ = XrayPreambleBytes + headerBytes;
        std::uintmax_t const payload = size - firstRecord_;
        records_ = static_cast<std::size_t>(payload / layout_.RecordBytes());
        if (payload % layout_.RecordBytes() != 0)
        {
            throw std::runtime_error(name_ + ": X-ray cut in record " + std::to_string(records_) + " ("
                + std::to_string(payload % layout_.RecordBytes()) + " bytes of "
                + std::to_string(layout_.RecordBytes()) + ")");
        }
    }

    XrayHeader const& Header() const noexcept { return header_; }
    XrayLayout const& Layout() const noexcept { return layout_; }
    /** @brief Records of the file. */
    std::size_t Records() const noexcept { return records_; }

    /**
     * @brief Reads record `index` with one seek.
     * @throws std::out_of_range past the last record; std::runtime_error for a record that
     *         cannot be read or whose prefix is not one of this file (agents, end).
     */
    void Read(std::size_t index, XrayRecord& record)
    {
        if (index >= records_)
        {
            throw std::out_of_range(name_ + ": X-ray record " + std::to_string(index) + " of "
                + std::to_string(records_));
        }
        stream_.clear();
        stream_.seekg(static_cast<std::streamoff>(firstRecord_ + index * layout_.RecordBytes()));
        std::uint32_t prefix[4] = {};
        stream_.read(reinterpret_cast<char*>(prefix), sizeof(prefix));
        record.rows.resize(layout_.RecordFloats());
        stream_.read(reinterpret_cast<char*>(record.rows.data()),
            static_cast<std::streamsize>(record.rows.size() * sizeof(float)));
        if (!stream_)
        {
            throw std::runtime_error(name_ + ": X-ray record " + std::to_string(index) + " cannot be read");
        }
        std::uint32_t const end = prefix[2] & ~XrayTerminalRow;
        if (prefix[3] != header_.agentCapacity || end > PPOKIT_STEP_TRUNCATED)
        {
            throw std::runtime_error(name_ + ": damaged X-ray (record " + std::to_string(index) + ")");
        }
        record.episode = prefix[0];
        record.step = prefix[1];
        record.end = end;
        record.terminal = (prefix[2] & XrayTerminalRow) != 0;
    }

private:
    /** @brief Magic, version and reserved word; returns the size of the header JSON. */
    std::uint32_t ReadPreamble(std::uintmax_t fileSize)
    {
        char magic[4] = {};
        std::uint16_t version = 0;
        std::uint16_t reserved = 0;
        std::uint32_t headerBytes = 0;
        stream_.read(magic, sizeof(magic));
        stream_.read(reinterpret_cast<char*>(&version), sizeof(version));
        stream_.read(reinterpret_cast<char*>(&reserved), sizeof(reserved));
        stream_.read(reinterpret_cast<char*>(&headerBytes), sizeof(headerBytes));
        if (!stream_ || !std::equal(magic, magic + sizeof(magic), XrayMagic))
        {
            throw std::runtime_error(name_ + " is not a PPOKit X-ray file");
        }
        if (version != XrayVersion || reserved != 0)
        {
            throw std::runtime_error(name_ + " is an X-ray of version " + std::to_string(version)
                + ", this program reads version " + std::to_string(XrayVersion));
        }
        if (headerBytes == 0 || headerBytes > XrayLargestHeader || headerBytes > fileSize - XrayPreambleBytes)
        {
            throw std::runtime_error(name_ + ": X-ray cut in its header");
        }
        return headerBytes;
    }

    std::string name_;
    std::ifstream stream_;
    XrayHeader header_;
    XrayLayout layout_;
    std::size_t firstRecord_ = 0;
    std::size_t records_ = 0;
};

/** @brief The records of one episode of an X-ray, in file order. */
struct XrayEpisode final
{
    std::uint32_t episode = 0;
    /** @brief Index of its first record (step 0). */
    std::size_t first = 0;
    /** @brief Its records: the decisions, then the terminal record. */
    std::size_t count = 0;

    /** @brief Decisions of the episode (its steps). */
    std::size_t Steps() const noexcept { return count - 1; }
};

/** @brief A whole X-ray file in memory. */
struct Xray final
{
    XrayHeader header;
    XrayLayout layout;
    std::vector<XrayRecord> records;
    std::vector<XrayEpisode> episodes;
};

/**
 * @brief Reads a whole X-ray file and checks the order of its records.
 * @throws std::runtime_error as XrayReader, and when an episode does not start at step 0,
 *         skips a step or has no terminal record (a file cut between two records).
 */
inline Xray ReadXray(std::filesystem::path const& file)
{
    XrayReader reader(file);
    Xray xray;
    xray.header = reader.Header();
    xray.layout = reader.Layout();
    xray.records.resize(reader.Records());
    bool open = false;
    for (std::size_t index = 0; index < xray.records.size(); ++index)
    {
        XrayRecord& record = xray.records[index];
        reader.Read(index, record);
        if (!open)
        {
            xray.episodes.push_back({record.episode, index, 0});
        }
        XrayEpisode& episode = xray.episodes.back();
        bool const follows = record.episode == episode.episode && record.step == episode.count;
        if (!follows || (record.terminal && record.step == 0))
        {
            throw std::runtime_error(file.string() + ": damaged X-ray (record " + std::to_string(index)
                + " is not the next step of its episode)");
        }
        ++episode.count;
        open = !record.terminal;
    }
    if (open)
    {
        throw std::runtime_error(file.string() + ": X-ray cut before the end of episode "
            + std::to_string(xray.episodes.back().episode));
    }
    return xray;
}

/** @brief The rewards and values of one agent over one episode, for the curves. */
struct XraySeries final
{
    /** @brief Reward of each step. */
    std::vector<double> rewards;
    /** @brief V(s) of the state of each step. */
    std::vector<double> values;
    /** @brief V of the state the episode ended in; used only when it was truncated. */
    double finalValue = 0.0;
    /** @brief True when the episode really ended (no future value), false when it was cut. */
    bool terminated = true;
};

/**
 * @brief The series of agent row `agent` over an episode of a file.
 * @throws std::out_of_range for an episode or an agent the file does not have.
 */
inline XraySeries XraySeriesOf(Xray const& xray, std::size_t episode, std::size_t agent)
{
    if (episode >= xray.episodes.size() || agent >= xray.layout.agents)
    {
        throw std::out_of_range("X-ray: episode " + std::to_string(episode) + " or agent " + std::to_string(agent)
            + " is not in the file");
    }
    XrayEpisode const& span = xray.episodes[episode];
    XraySeries series;
    for (std::size_t step = 0; step < span.Steps(); ++step)
    {
        float const* const row = xray.records[span.first + step].Row(xray.layout, agent);
        series.rewards.push_back(static_cast<double>(row[xray.layout.Reward()]));
        series.values.push_back(static_cast<double>(row[xray.layout.Value()]));
    }
    XrayRecord const& last = xray.records[span.first + span.Steps()];
    series.finalValue = static_cast<double>(last.Row(xray.layout, agent)[xray.layout.Value()]);
    series.terminated = last.end != PPOKIT_STEP_TRUNCATED;
    return series;
}

/**
 * @brief Discounted return actually obtained from each step on: G_t = r_t + gamma G_{t+1}.
 * @details After the last step G is 0 for an episode that really ended, and the critic's
 * `finalValue` for a truncated one (its future is the critic's estimate, as in the GAE).
 * @param series Rewards of the episode, its final value and how it ended.
 * @param gamma Discount factor, in [0, 1].
 * @return One value per step.
 */
inline std::vector<double> ReturnsToGo(XraySeries const& series, double gamma)
{
    std::vector<double> returns(series.rewards.size(), 0.0);
    double following = series.terminated ? 0.0 : series.finalValue;
    for (std::size_t step = returns.size(); step-- > 0;)
    {
        following = series.rewards[step] + gamma * following;
        returns[step] = following;
    }
    return returns;
}

/**
 * @brief GAE advantage of each step (ppokit/core/gae.hpp), as a learner computes it over the
 *        episode: the last step is terminated or truncated, the others continue.
 * @param series Rewards and values of the episode, and how it ended.
 * @param gamma Discount factor, in [0, 1].
 * @param lambda GAE bias/variance trade-off, in [0, 1].
 * @return One value per step.
 * @throws std::invalid_argument when the series has not one value per reward.
 */
inline std::vector<double> Advantages(XraySeries const& series, double gamma, double lambda)
{
    if (series.values.size() != series.rewards.size())
    {
        throw std::invalid_argument("X-ray: a series needs one value per reward");
    }
    std::size_t const steps = series.rewards.size();
    std::vector<double> advantages(steps, 0.0);
    double following = 0.0;
    for (std::size_t step = steps; step-- > 0;)
    {
        bool const last = step + 1 == steps;
        double const nextValue = last ? series.finalValue : series.values[step + 1];
        following = core::GaeStep(series.rewards[step], series.values[step], nextValue, following, gamma, lambda,
            last && series.terminated, last && !series.terminated);
        advantages[step] = following;
    }
    return advantages;
}

/**
 * @brief Probabilities of the categories of one categorical component from its logits.
 * @param logits `categories` raw logits.
 * @param mask Allowed-category flags (> 0.5: allowed), or null when every category is.
 * @param categories Number of categories.
 * @return `categories` probabilities summing to 1; a forbidden category has 0. All zeros
 *         when the mask allows no category.
 */
inline std::vector<double> CategoricalProbabilities(float const* logits, float const* mask, std::size_t categories)
{
    constexpr float AllowedAbove = 0.5F;
    std::vector<double> probabilities(categories, 0.0);
    double largest = 0.0;
    bool any = false;
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (mask == nullptr || mask[category] > AllowedAbove)
        {
            largest = any ? std::max(largest, static_cast<double>(logits[category])) : logits[category];
            any = true;
        }
    }
    double sum = 0.0;
    for (std::size_t category = 0; category < categories; ++category)
    {
        if (mask == nullptr || mask[category] > AllowedAbove)
        {
            probabilities[category] = std::exp(static_cast<double>(logits[category]) - largest);
            sum += probabilities[category];
        }
    }
    for (double& probability : probabilities)
    {
        probability = any ? probability / sum : 0.0;
    }
    return probabilities;
}

} // namespace ppokit::view
