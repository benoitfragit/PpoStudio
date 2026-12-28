// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/graph_document.hpp
 * @brief Editable block graph behind the network editor: nodes, positions, wires, undo,
 *        and live validation with the same parser as training.
 * @details The document holds what the user draws, valid or not: an unknown block type, an
 * unwired port or a missing parameter are kept and reported, never refused. Validate runs
 * ppokit::schema::ParseBlockGraph on the document, so the editor accepts exactly the graphs
 * that train, and turns the first error into a node and a port to highlight.
 *
 * Node positions are not part of graph.json: they live in a sidecar layout file
 * (`ppokit.graph-layout/1`) so that a graph diff shows only network changes.
 *
 * The document does not depend on ImGui; the imnodes view draws it and calls its operations.
 */
#pragma once

#include "ppokit/graph/graph.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/compute_schema.hpp"

#include <cstddef>
#include <filesystem>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace ppokit::editor {

/** @brief The networks of a graph file, and its observers (Visualiseur blocks). */
enum class Network : std::uint8_t
{
    Actor,
    Critic,
    /** @brief Input nodes reading the signals of a step, wired to observer components. */
    Observers,
    /** @brief What the networks see, computed from the signals of the game: compute.json (observation_graph.hpp). */
    Observation,
    /** @brief The rewards, computed from the same signals: compute.json too. */
    Rewards,
    /** @brief What the game receives, computed from the actions the policy decides: compute.json too. */
    Actions,
};

/** @brief Every section of a graph file, in display order. */
inline constexpr Network AllNetworks[] = {Network::Actor, Network::Critic, Network::Observers};

/** @brief "actor", "critic", "observers", "observation", "rewards" or "actions". */
char const* NetworkName(Network network) noexcept;

/** @brief Position of a node on the canvas, in canvas units. */
struct Position final
{
    float x = 0.F;
    float y = 0.F;
};

/** @brief One block as drawn: its type name is kept even when unknown. */
struct EditorNode final
{
    std::string name;
    std::string type;
    /** @brief Block parameters, every key of the node except "type". */
    nlohmann::ordered_json parameters = nlohmann::ordered_json::object();
    Position position;
};

/** @brief One wire from the output of `source` to an input port of `target`. */
struct EditorEdge final
{
    std::string source;
    std::string target;
    /** @brief Input port of the target; empty for the single port "in". */
    std::string port;
    /** @brief In a group of the observation: which value of a vector the port takes, from 0. */
    std::optional<std::size_t> value = std::nullopt;
    /** @brief The same for a set of entities, by its name: "x", or PresentColumn. Empty for another source. */
    std::string column = {};
};

/** @brief Nodes (in file order) and wires of one network. */
struct NetworkDocument final
{
    std::vector<EditorNode> nodes;
    std::vector<EditorEdge> edges;
};

/** @brief Result of a live validation, located for highlighting. */
struct Validation final
{
    bool valid = false;
    /** @brief Full message, e.g. "network.json: actor.nodes.attend.query: expects vector[8]...". */
    std::string message;
    /** @brief Message without its location, for a tooltip on the faulty node. */
    std::string detail;
    std::optional<Network> network;
    /** @brief Faulty node, empty when the error is not on a node. */
    std::string node;
    /** @brief Faulty port or parameter of the node ("query", "width"...), possibly empty. */
    std::string field;
    /** @brief Faulty wire (index in NetworkDocument::edges), if the error is on a wire. */
    std::optional<std::size_t> edge;
    /** @brief The error is in the "team_critic" section; `field` is then the key at fault, if one is. */
    bool teamCritic = false;
    /** @brief Inferred output shape of every node, when the graph is valid. */
    std::map<std::string, graph::Shape> actorShapes;
    std::map<std::string, graph::Shape> criticShapes;
    /**
     * @brief How to read the output vector of the nodes that lay it out, when the graph is
     *        valid: "8 filters x 36 positions" for a conv1d block, "8 filters x 4 rows x 36
     *        columns" for a conv2d block; for a gru block, the memory it keeps.
     */
    std::map<std::string, std::string> actorLayouts;
    std::map<std::string, std::string> criticLayouts;
    /** @brief The names of the values each node of the observation gives, where they are known, valid or not. */
    std::map<std::string, std::vector<std::string>> observationValues;
    /** @brief The same for the rewards. */
    std::map<std::string, std::vector<std::string>> rewardValues;
    /** @brief The same for the actions. */
    std::map<std::string, std::vector<std::string>> actionValues;
    /** @brief The nodes of these three drawings that give a set, with its places: their values are those of each entity. */
    std::map<std::string, std::size_t> observationSets;
    std::map<std::string, std::size_t> rewardSets;
    std::map<std::string, std::size_t> actionSets;
    std::map<std::string, std::size_t> const& SetsOf(Network drawing) const noexcept
    {
        return drawing == Network::Rewards ? rewardSets : drawing == Network::Actions ? actionSets : observationSets;
    }
    /** @brief Those of one drawing of compute.json. */
    std::map<std::string, std::vector<std::string>> const& ValuesOf(Network drawing) const noexcept
    {
        return drawing == Network::Rewards ? rewardValues : drawing == Network::Actions ? actionValues : observationValues;
    }
    /** @brief What the networks read when compute.json computes it and is valid. */
    std::optional<schema::TaskSchema> computedTask;
};

/** @brief Palette entry of the editor: a block type, its default parameters and its help. */
struct BlockInfo final
{
    schema::BlockType type;
    /** @brief Family the editor lists the block under, e.g. "Dense", "Memory", "Convolution". */
    char const* category;
    /** @brief Short title shown on the node, e.g. "Masked attention". */
    char const* title;
    /** @brief Tooltip: what the block computes and when to use it. */
    char const* help;
    /** @brief Parameters given to a new block. */
    nlohmann::ordered_json defaults;
};

/** @brief Every block type of ppokit.graph/2, in palette order. */
std::vector<BlockInfo> const& BlockCatalog();

/** @brief Palette entry of a type, or null for an unknown type name. */
BlockInfo const* FindBlock(std::string_view typeName);

/**
 * @brief Input groups a node of `network` may read, e.g. "observation.own".
 * @details The actor reads observation groups only; the critic also reads critic groups and,
 * for SAC, the continuous actions; the observers also read world groups, the actions and the reward channels.
 */
std::vector<std::string> InputChoices(schema::TaskSchema const& task, Network network);

/**
 * @brief One action group of task.json in plain words, for a reader who does not know the
 *        distributions: "controls: continuous (elevator, aileron), from -1 to 1",
 *        "gear: on/off (gear)" or "mode: one choice among 3 (mode)".
 */
std::string DescribeActionGroup(schema::ActionGroup const& group);

/**
 * @brief The actions a head block produces: one DescribeActionGroup line per action group
 *        of its family (Gaussian, Bernoulli or categorical head).
 * @return Empty for a block that is not an actor head, or a head whose family the task does not use.
 */
std::vector<std::string> HeadActionLines(schema::TaskSchema const& task, schema::BlockType head);

/** @brief A component library of the document: what it provides, or why it cannot be opened. */
struct ComponentLibrary final
{
    /** @brief As written in "components" (a name or a path, relative to graph.json). */
    std::string reference;
    std::vector<component::ComponentRef> components;
    /** @brief Empty when the library opened. */
    std::string error;
};

/** @brief "component:<name>@<version>", the type of a component node. */
std::string ComponentType(component::ComponentRef const& component);

/**
 * @brief Refuses the graph of a team without its "team_critic" section, as the common team learner does.
 * @throws schema::SchemaError located at "team_critic".
 */
void RequireTeamCritic(schema::BlockGraphSchema const& graphs, schema::TaskSchema const& task);

/** @brief Editable actor and critic, with an undo history. */
class GraphDocument final
{
public:
    /** @brief Empty actor and critic. */
    GraphDocument() = default;

    /**
     * @brief Opens a graph file and, optionally, its layout.
     * @param graphText Content of graph.json; must be JSON with "schema": "ppokit.graph/2",
     *        everything else may be incomplete or invalid.
     * @param layoutText Content of the layout sidecar, or empty: nodes without a position
     *        are placed by depth, left to right.
     * @throws schema::SchemaError for unreadable JSON or another schema version.
     */
    static GraphDocument Open(std::string_view graphText, std::string_view layoutText = {});

    /** @brief graph.json text (ppokit.graph/2), nodes in document order. */
    std::string GraphJson() const;
    /** @brief Layout sidecar text (ppokit.graph-layout/1). */
    std::string LayoutJson() const;

    NetworkDocument const& At(Network network) const noexcept;

    /**
     * @brief Opens what the project computes from the signals of the game, beside its networks.
     * @param taskText task.json: what the game writes. @param game The same, read.
     * @param computeText compute.json, or empty when the project computes nothing yet.
     * @param layoutText The layout file of the networks, which holds these positions too.
     * @throws schema::SchemaError for unreadable JSON or another schema version.
     */
    void OpenObservation(std::string taskText, schema::TaskSchema const& game, std::string_view computeText,
        std::string_view layoutText = {});
    /** @brief Whether OpenObservation was called: the document shows what the networks see. */
    bool HasObservation() const noexcept { return !taskText_.empty(); }
    /** @brief Takes a task.json read again: its groups are followed, what is computed stays. */
    void FollowTask(std::string taskText, schema::TaskSchema const& game);
    /**
     * @brief compute.json; empty while the networks read what the game writes and there is no such file.
     * @param withSignals False to leave out the description of the game, which is not a change of the user.
     */
    std::string ObservationJson(bool withSignals = true) const;
    /** @brief compute.json was written: from now on ObservationJson always says what it must hold, after an undo too. */
    void KeepObservationFile();
    /** @brief A signal that is read has another unit, size or names than in compute.json: the file must be written again. */
    bool SignalsChanged() const;
    /** @brief Whether a node is a group of the game, computed here or not: its name and its place are those of task.json. */
    bool OwnedByGame(EditorNode const& node) const;
    /** @brief The signals the game describes: the copy of compute.json until the library says it (SetSignals). */
    schema::SignalCatalog const& Signals() const noexcept { return signals_; }
    /**
     * @brief What the inputs of a drawing of compute.json can read: "after.speed" in the rewards, and in the others the
     *        name of a signal alone, or "previous.push", "action.push" and "episode.start".
     */
    schema::SignalCatalog const& InputsOf(Network network) const noexcept
    {
        return network == Network::Rewards ? rewardInputs_ : network == Network::Actions ? actionInputs_ : observationInputs_;
    }
    /** @brief Whether the rewards are shown: the game describes signals, or something is drawn there already. */
    bool OffersRewards() const;
    /** @brief Whether the actions are shown: one of them at least is continuous. */
    bool OffersActions() const;
    /** @brief Why nothing can be computed here; empty when it can. */
    std::string ComputationRefusal() const;
    /** @brief What the library describes now. @throws schema::SchemaError; the former description is then kept. */
    void SetSignals(std::string const& description);
    /** @brief What an input writes in "from" to read one of InputsOf(network). */
    std::string InputSource(std::string const& signal, Network network) const;
    /** @brief Adds an input that reads one of InputsOf(network), named after it; returns its name. */
    std::string AddSignal(std::string const& signal, Position position, Network network = Network::Observation);
    /** @brief Adds a computation with its default settings; returns its name. */
    std::string AddComputation(schema::ComputeType type, Position position, Network network = Network::Observation);
    /** @brief Adds an empty group at the end of the observation; returns the name of its node. */
    std::string AddGroup(Position position);
    /**
     * @brief Computes a group the game writes, or gives it back to the game (its wires go).
     */
    void ComputeGroup(std::string const& node, bool computed, schema::TaskSchema const& game);
    /** @brief Adds a reward of weight 1 after the others; returns the name of its node. @throws std::invalid_argument for a game without signals. */
    std::string AddReward(Position position);
    /**
     * @brief Computes a reward the game gives, or leaves it to the game (its wire goes). Its label and its weight
     *        stay those of task.json.
     */
    void ComputeReward(std::string const& node, bool computed);
    /** @brief Computes what the game receives for an action, or sends it as the policy decides it (its wire goes). */
    void ComputeCommand(std::string const& node, bool computed);
    /**
     * @brief The weight of a reward was changed in compute.json by another page: it is no change of this drawing,
     *        and no undo brings the former one back.
     */
    void TakeRewardWeight(std::string const& reward, double weight);
    /** @brief Moves a group one place earlier or later in the observation. */
    void MoveGroup(std::string const& node, bool later);
    /** @brief Renames a value of a group with its wire. @throws std::invalid_argument for a name taken or not an identifier. */
    void RenameField(std::string const& node, std::string const& field, std::string const& newName);
    void RemoveField(std::string const& node, std::string const& field);
    /** @brief A value of a group reads another column of the set it is wired to, or PresentColumn. */
    void ChooseColumn(std::string const& node, std::string const& field, std::string const& column);
    /** @brief Moves a value of a group to another place. */
    void MoveField(std::string const& node, std::size_t from, std::size_t to);

    /**
     * @brief Adds a block with its default parameters and a free name such as "dense_2".
     * @return The name of the new node.
     */
    std::string AddNode(Network network, schema::BlockType type, Position position);
    /** @brief Removes a node and every wire touching it. */
    void RemoveNode(Network network, std::string const& name);
    /**
     * @brief Renames a node and its wires.
     * @throws std::invalid_argument for a name that is not an identifier or already used.
     */
    void RenameNode(Network network, std::string const& name, std::string const& newName);
    /** @brief Sets one parameter (e.g. "width", "from"); a null value removes it. */
    void SetParameter(Network network, std::string const& name, std::string const& key,
        nlohmann::ordered_json const& value);
    /**
     * @brief Sets several parameters as one undo step; a null value removes its key.
     *
     * Turning off the "keys" of a masked attention also removes the wire on its keys port.
     * @param changes Object of key to value, e.g. {"log_std": "state", "log_std_min": -20}.
     */
    void SetParameters(Network network, std::string const& name, nlohmann::ordered_json const& changes);
    /**
     * @brief Wires `source` to `target.port`, replacing the wire already on that port.
     * @details In the observation, a wire takes the place of a constant, and a vector dropped on a group fills one
     *          port per value, from this one on; MorePort adds the values it brings.
     * @param port Input port; empty for the single port "in".
     * @throws std::invalid_argument for a vector with more values than the group has ports left, or dropped on a reward.
     */
    void Connect(Network network, std::string const& source, std::string const& target, std::string const& port);
    /**
     * @brief Puts a block with an input and an output on a wire. In the observation, on every wire that goes from
     *        the same block to the same group: a vector stays whole.
     * @param port Input port of `node`.
     */
    void InsertOnWire(Network network, std::size_t edge, std::string const& node, std::string const& port);
    /** @brief Removes the wire on `target.port`, if any. */
    void Disconnect(Network network, std::string const& target, std::string const& port);
    /** @brief First free numbered port (in1, in2...) of a concatenation, for a new wire. */
    std::string NextNumberedPort(Network network, std::string const& target) const;

    /** @brief Moves a node; a drag is recorded as one undo step by BeginMove and EndMove. */
    void MoveNode(Network network, std::string const& name, Position position);
    /** @brief Remembers the positions at the start of a drag. */
    void BeginMove();
    /** @brief Records the drag as one undo step if a node moved since BeginMove. */
    void EndMove();

    /**
     * @brief Runs several operations as one undo step (inserting a block on a wire, removing
     *        a selection). Groups do not nest.
     * @param operations Callable that applies the operations.
     * @throws Whatever `operations` throws; the document is then left as it was before the call.
     */
    template<typename Operations>
    void Grouped(Operations&& operations)
    {
        BeginGroup();
        try
        {
            operations();
        }
        catch (...)
        {
            CancelGroup();
            throw;
        }
        EndGroup();
    }

    bool CanUndo() const noexcept { return !undo_.empty(); }
    bool CanRedo() const noexcept { return !redo_.empty(); }
    void Undo();
    void Redo();

    /** @brief Parses the document as training would, against `task`. */
    Validation Validate(schema::TaskSchema const& task) const;

    /** @brief Folder of graph.json, where component libraries are looked up. */
    void SetDirectory(std::filesystem::path directory) { directory_ = std::move(directory); }
    std::filesystem::path const& Directory() const noexcept { return directory_; }
    /** @brief Library references of "components", in file order. */
    std::vector<std::string> const& ComponentReferences() const noexcept { return components_; }
    /** @brief The "team_critic" section of a team (MAPPO) graph, as written; null when absent. */
    nlohmann::ordered_json const& TeamCritic() const noexcept { return teamCritic_; }
    /**
     * @brief Sets keys of the "team_critic" section as one undo step; a null value removes its key.
     * @param changes Object of key to value, e.g. {"features": "embed"}; null removes the section. A
     *        section is made when there is none, its keys in the order the parser reads them.
     */
    void SetTeamCritic(nlohmann::ordered_json const& changes);
    /**
     * @brief The actor blocks the section may name (schema::TeamCriticBlocks).
     * @throws schema::SchemaError when the actor is not valid.
     */
    std::vector<schema::TeamCriticBlock> TeamCriticBlocks(schema::TaskSchema const& task) const;
    /**
     * @brief Says that the common team learner trains this graph: Validate then asks for the
     *        "team_critic" section of a team. A program with its own trainer has no need for it.
     */
    void SetTeamCriticRequired(bool required) noexcept { teamCriticRequired_ = required; }
    /** @brief Opens every library of the document (each DLL is loaded once per process). */
    std::vector<ComponentLibrary> ComponentLibraries() const;
    /** @brief Adds a library reference (undoable); a reference already listed is ignored. */
    void AddComponentLibrary(std::string const& reference);
    void RemoveComponentLibrary(std::string const& reference);
    /** @brief Adds a node of a component with its default configuration; returns its name. */
    std::string AddComponentNode(Network network, component::ComponentRef const& component, Position position);

private:
    struct Snapshot final
    {
        NetworkDocument actor;
        NetworkDocument critic;
        NetworkDocument observers;
        std::vector<std::string> components;
        nlohmann::ordered_json teamCritic;
        NetworkDocument observation;
        std::vector<std::string> gameGroups;
        NetworkDocument rewards;
        NetworkDocument actions;
    };

    NetworkDocument& Mutable(Network network) noexcept;
    EditorNode& RequireNode(Network network, std::string const& name);
    /** @brief Saves the current state for Undo and forgets the redo history; inside a group, the group did it. */
    void Record();
    /** @brief Opens a group: remembers the state its operations start from. */
    void BeginGroup();
    /** @brief Closes the group: one undo step when its operations changed the document. */
    void EndGroup();
    /** @brief Closes the group and puts the document back as it was when the group opened. */
    void CancelGroup();
    /** @brief Pushes a state on the undo history (bounded) and forgets the redo history. */
    void PushUndo(Snapshot snapshot);
    Snapshot Current() const;
    void Restore(Snapshot const& snapshot);
    void PlaceUnpositioned(Network network, std::vector<bool> const& positioned);
    /** @brief Gives the nodes of a section their saved positions, and a place to the others. */
    void Place(Network network, nlohmann::ordered_json const& layout);
    /** @brief Follows gameGroups_ in a drawing made when they were `former`. */
    void FollowGroups(std::vector<std::string> const& former);
    /** @brief Shows the rewards the game gives now beside those computed here, and the actions it receives now. */
    void FollowRewardsAndActions();
    /** @brief Finds again what each drawing can read. */
    void FindInputs();
    /** @brief A document that holds `snapshot`, to compare what it would save. */
    GraphDocument Holding(Snapshot const& snapshot) const;
    /** @brief The wires of one gesture: every value of a vector goes to its own port of a group. */
    void ConnectObservation(std::string const& source, std::string const& target, std::string const& port);
    /** @brief The wires of a set dropped on a group: its columns, and who is there in a new group. */
    void ConnectSet(std::string const& source, EditorNode& group, std::string const& port, std::vector<std::string> const& columns);
    /** @brief The value of a group that says which entities are there; nothing in a group of values of the agent. */
    std::optional<std::string> PresenceOf(std::string const& group) const;
    /** @brief The names of the values of every group but `group`: one name is one value of the observation. */
    std::set<std::string> ValuesBeside(std::string const& group) const;
    /** @brief A computed group, or std::invalid_argument. */
    EditorNode& RequireComputed(std::string const& node);

    NetworkDocument actor_;
    NetworkDocument critic_;
    NetworkDocument observers_;
    std::vector<std::string> components_;
    /** @brief The "team_critic" section, kept as written (null when absent); follows actor renames. */
    nlohmann::ordered_json teamCritic_;
    bool teamCriticRequired_ = false;
    /** @brief graph.json "initialization", kept as written (absent: uniform). */
    nlohmann::ordered_json initialization_;
    NetworkDocument observation_;
    /** @brief task.json, for the groups of the observation; empty without OpenObservation. */
    std::string taskText_;
    /** @brief The groups of the game, in its order: what the networks read when nothing is computed. */
    std::vector<std::string> gameGroups_;
    NetworkDocument rewards_;
    /** @brief The rewards the game gives, in its order. */
    std::vector<std::string> gameRewards_;
    NetworkDocument actions_;
    /** @brief The continuous actions of the game, in its order. */
    std::vector<std::string> gameActions_;
    /** @brief What the game writes, for the actions the inputs read. */
    schema::TaskSchema game_;
    schema::SignalCatalog observationInputs_;
    schema::SignalCatalog rewardInputs_;
    schema::SignalCatalog actionInputs_;
    /** @brief The names of the values the game writes in these groups. */
    std::map<std::string, std::vector<std::string>> gameValues_;
    /** @brief compute.json exists: it is written even when it no longer computes anything. */
    bool computeFile_ = false;
    schema::SignalCatalog signals_;
    /** @brief The signals as compute.json describes them. */
    schema::SignalCatalog writtenSignals_;
    nlohmann::ordered_json signalText_;
    std::filesystem::path directory_;
    std::vector<Snapshot> undo_;
    std::vector<Snapshot> redo_;
    std::optional<Snapshot> moveStart_;
    /** @brief State at the opening of the group of operations in progress (Grouped). */
    std::optional<Snapshot> groupStart_;
};

} // namespace ppokit::editor
