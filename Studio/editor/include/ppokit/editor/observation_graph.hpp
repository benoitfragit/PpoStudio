// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/observation_graph.hpp
 * @brief compute.json as a drawing: the signals of the game, the blocks that compute, and the observation groups.
 * @details It is a NetworkDocument like the networks (Network::Observation of GraphDocument). The groups of the
 * observation are nodes too, named as the inputs of the networks read them ("observation.flight"), which no block of
 * the file can be called. A group computed here has one input port per value; a group of the game has none.
 * The rewards are drawn the same way (Network::Rewards): each is a node ("reward.near") with one port, its points; and
 * the actions too (Network::Actions): each continuous one is a node ("command.push") whose port is what the game receives.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ppokit::editor {

/** @brief The type of a group whose values are computed: parameters "fields" (names) and "replaces". */
inline constexpr char const* ComputedGroupType = "group";
/** @brief The type of a group that the game writes. */
inline constexpr char const* GameGroupType = "game";
/** @brief The port of a new group that takes one more value, or every value of a vector. */
inline constexpr char const* MorePort = "+";
/** @brief What a set says of each place beside its columns: 1 where there is an entity. */
inline constexpr char const* PresentColumn = "present";
/** @brief The type of a reward computed here: its parameters are those of compute.json, but "from", its wire. */
inline constexpr char const* ComputedRewardType = "reward";
/** @brief The type of a reward that the game gives. */
inline constexpr char const* GameRewardType = "game_reward";
/** @brief The port of a computed reward. */
inline constexpr char const* PointsPort = "points";
/** @brief The type of an action that the game receives as computed here. */
inline constexpr char const* ComputedCommandType = "command";
/** @brief The type of an action that the game receives as the policy decides it. */
inline constexpr char const* GameCommandType = "game_command";
/** @brief The port of a computed action. */
inline constexpr char const* CommandPort = "value";

/** @brief Palette entry of a computation. */
struct ComputeInfo final
{
    schema::ComputeType type;
    char const* category;
    char const* title;
    char const* help;
    nlohmann::ordered_json defaults;
};

/** @brief Every computation but the input, which is offered as the signals of the game, in palette order. */
std::vector<ComputeInfo> const& ComputeCatalog();
/** @brief Palette entry of a type name, or null. */
ComputeInfo const* FindComputation(std::string_view typeName);

/** @brief Whether the drawing is one of compute.json: made of signals and computations. */
constexpr bool IsComputation(Network network) noexcept
{
    return network == Network::Observation || network == Network::Rewards || network == Network::Actions;
}

/** @brief Whether a node is where a computation ends: a group of the observation, a reward or an action. */
bool IsGroup(EditorNode const& node) noexcept;
bool IsReward(EditorNode const& node) noexcept;
bool IsCommand(EditorNode const& node) noexcept;
/** @brief "observation.flight" as "flight", "reward.near" as "near", "command.push" as "push"; any other name unchanged. */
std::string GroupName(std::string const& node);
/** @brief "flight" as "observation.flight". */
std::string GroupNode(std::string const& group);
/** @brief "near" as "reward.near". */
std::string RewardNode(std::string const& reward);
/** @brief "push" as "command.push". */
std::string CommandNode(std::string const& action);
/** @brief The name of `node` once renamed `name`: a group and a reward keep what comes before the dot. */
std::string NodeCalled(EditorNode const& node, std::string const& name);
/** @brief The names of the values of a computed group, in order. */
std::vector<std::string> FieldsOf(EditorNode const& group);
/** @brief Whether the game writes this group, or gives this reward, too. */
bool Replaces(EditorNode const& group);

/** @brief A group and every node its values come from, the nearest to the signals first, in the order of its values. */
std::vector<std::string> NodesBehind(NetworkDocument const& drawing, std::string const& group);

/** @brief The input ports drawn for a node: with a free one at the end where one more value can be wired. */
std::vector<std::string> ObservationPorts(NetworkDocument const& drawing, EditorNode const& node);

/**
 * @brief Reads compute.json as drawn, valid or not; without one, the groups of the game.
 * @param text compute.json, or empty. @param game The groups the game writes, in order.
 * @throws schema::SchemaError for unreadable JSON or another schema.
 */
NetworkDocument ReadObservation(std::string_view text, std::vector<std::string> const& game);

/** @brief compute.json; "signals" is the description of the game it keeps. */
nlohmann::ordered_json WriteObservation(NetworkDocument const& drawing, nlohmann::ordered_json const& signals);

/**
 * @brief Whether the networks read something else than what the game writes: a value computed, or another order.
 * @param game The groups the game writes, in order.
 */
bool ChangesObservation(NetworkDocument const& drawing, std::vector<std::string> const& game);

/** @brief Adds the groups the game writes now and removes those it no longer writes. */
void FollowGame(NetworkDocument& drawing, std::vector<std::string> const& game);

/** @brief The same as ReadObservation for the rewards: those of the game that are not computed are there too. */
NetworkDocument ReadRewards(std::string_view text, std::vector<std::string> const& game);
/** @brief The "rewards" of compute.json. */
nlohmann::ordered_json WriteRewards(NetworkDocument const& drawing);
/** @brief Whether something is drawn beside the rewards of the game. */
bool ChangesRewards(NetworkDocument const& drawing);
/** @brief Shows every reward the game gives now, and no other, but those computed here. */
void FollowRewards(NetworkDocument& drawing, std::vector<std::string> const& game);

/** @brief The same as ReadObservation for the actions: those the game receives as they are decided are there too. */
NetworkDocument ReadActions(std::string_view text, std::vector<std::string> const& game);
/** @brief The "actions" of compute.json. */
nlohmann::ordered_json WriteActions(NetworkDocument const& drawing);
/** @brief Whether something is drawn beside the actions of the game. */
bool ChangesActions(NetworkDocument const& drawing);
/** @brief Shows each of these actions, and no other. */
void FollowActions(NetworkDocument& drawing, std::vector<std::string> const& game);

/**
 * @brief The values each node gives, by name: "airspeed", or empty for a value without a name. A node whose values
 *        cannot be known yet (a port that reads nothing, a cycle) is absent.
 * @param inputs GraphDocument::InputsOf: "signal." may be left out there.
 */
std::map<std::string, std::vector<std::string>> ObservationValues(
    NetworkDocument const& drawing, schema::SignalCatalog const& inputs);
/** @brief The nodes that give a set of entities, with its places: the values of ObservationValues are those of each entity. */
std::map<std::string, std::size_t> ObservationSets(NetworkDocument const& drawing, schema::SignalCatalog const& inputs);
/** @brief What a select keeps, by number or by name, among the values it receives; nothing for a list to repair. */
std::optional<std::vector<std::size_t>> KeptValues(EditorNode const& node, std::vector<std::string> const& received);
/** @brief What an input reads, in the catalog of its drawing: "signal.speed", "previous.push"; null when there is no such thing. */
schema::SignalSpec const* InputRead(schema::SignalCatalog const& inputs, std::string_view from);

/** @brief What a block without a wire on `port` reads there: "60", or "60, 480"; empty when nothing is written. */
std::string ConstantText(EditorNode const& node, std::string const& port);
/** @brief The same on a block, in a few characters: "0.349066", or "8 numbers". */
std::string ShortConstantText(EditorNode const& node, std::string const& port);
/** @brief Reads "60" or "60, 480"; nothing when it is not a list of numbers. */
std::optional<nlohmann::ordered_json> ParseConstants(std::string const& text);

/**
 * @brief Names compute.json in project.json when it names none; the rest of the file keeps its text.
 * @throws std::runtime_error when project.json cannot be read or written.
 */
void DeclareCompute(std::filesystem::path const& manifest, std::string const& file);

} // namespace ppokit::editor
