// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/graph_editor_view.hpp
 * @brief ImGui + imnodes view of a block graph: a toolbar, the canvas, one panel on its right
 *        (the blocks to add, or the settings of a block) and a status line.
 * @details The view draws an editor::GraphDocument and turns user gestures into document
 * operations; it owns no network logic. Validation runs after every change with the same
 * parser as training, so the status line says exactly whether the graph will train.
 *
 * Gestures:
 * - "Team critic", beside the critic of a team, opens what this critic sees (team_critic_panel.hpp).
 * - "+ Add block" opens and closes the Blocks panel; a block is dragged from it onto the
 *   canvas, or onto a wire to be inserted between the two blocks the wire joins.
 * - Dragging from a pin to another pin wires (the dashed "+" pin of a concatenation adds a
 *   port); meanwhile the pins the wire can reach are lit and the others dimmed.
 * - A click selects a block or a wire. Delete, the Remove button, or a right-click on a block
 *   then Remove, removes the selection; a block goes with its wires. Ctrl+click detaches a wire.
 * - A double-click on a block opens its settings in the panel, in place of the Blocks. Back
 *   returns to what the panel showed before, page by page; Escape does the same; x closes it.
 * - Ctrl+Z / Ctrl+Y undo and redo every change; Ctrl+S saves.
 *
 * It needs a current ImGui context and imnodes context, nothing else: the studio window
 * uses raylib, the tests run it headless.
 */
#pragma once

#include "media_panel.hpp"
#include "observation_panel.hpp"
#include "policy_picker.hpp"
#include "select_panel.hpp"
#include "team_critic_panel.hpp"

#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

struct ImNodesEditorContext;

namespace ppokit::studio {

/** @brief Files edited by the view. */
struct GraphFiles final
{
    std::filesystem::path graph;
    /** @brief Layout sidecar; LayoutPathFor(graph) by default. */
    std::filesystem::path layout;
    /** @brief compute.json, written once the observation is computed; empty for a drawing without an observation. */
    std::filesystem::path compute;
    /** @brief project.json, where Save names compute.json. */
    std::filesystem::path project;
};

/** @brief "graph_blocks.json" -> "graph_blocks.layout.json". */
std::filesystem::path LayoutPathFor(std::filesystem::path const& graph);

/**
 * @brief Opens a network file and its layout; a missing network gives an empty document.
 *        Component libraries are found relative to the network file's folder.
 * @throws std::runtime_error when a file exists but cannot be read.
 */
editor::GraphDocument OpenGraphDocument(std::filesystem::path const& graph, std::filesystem::path const& layout);

class GraphEditorView final
{
public:
    /**
     * @param task Task the graph must fit (inputs and heads): what the game writes, when the document holds the observation.
     * @param document Graph to edit.
     * @param files Where Save writes; an empty graph path disables saving.
     */
    GraphEditorView(schema::TaskSchema task, editor::GraphDocument document, GraphFiles files);
    ~GraphEditorView();
    GraphEditorView(GraphEditorView const&) = delete;
    GraphEditorView& operator=(GraphEditorView const&) = delete;

    /** @brief Draws the whole editor in the current ImGui window and applies the user's edits. */
    void Draw();

    /**
     * @brief Writes graph.json and its layout atomically; returns false and reports on failure.
     * @details A graph.json changed by another program is not overwritten: the message says so.
     *          The Save of the page (its button, Ctrl+S) replaces it when it is pressed again.
     */
    bool Save();

    /** @brief The network or its layout differs from what was last saved (or opened). */
    bool Dirty() const noexcept { return dirty_; }
    /** @brief Whether another program changed or removed the network file since it was opened or saved here. */
    bool ChangedOnDisk() const { return ReadFiles() != onDisk_; }
    /**
     * @brief Looks whether the file changed while the page has changes to save: the page then offers
     *        to take the file, unless it was removed. Called now and then, not at every frame: it reads the file.
     */
    void WatchFile() { theirs_ = dirty_ && std::filesystem::exists(files_.graph) && ChangedOnDisk(); }
    /** @brief The file was removed under a saved page: the drawing stays, to be saved again. */
    void KeepWithoutFile();
    /** @brief Whether the network, or the compute.json that was read with it, is not there any more. */
    bool FileMissing() const;
    /** @brief Whether the only thing to save is the file removed by another program. */
    bool FileRemoved() const noexcept { return fileRemoved_; }
    /** @brief What the page says under its status, until its next change or save. */
    void ShowMessage(std::string message) { message_ = std::move(message); }
    /** @brief True once after the user chose the file over the drawing: the caller opens the file. */
    bool TakeFileRequest() noexcept { return std::exchange(fileAsked_, false); }
    /**
     * @brief What changed since the last save, oldest first, in plain words ("added GRU",
     *        "connected gru_1 to mlp_1"). Empty when nothing is to save.
     */
    std::vector<std::string> const& UnsavedChanges() const noexcept { return changes_; }
    /** @brief UnsavedChanges on one line, a change repeated in a row said once ("added GRU, changed mlp_1"). */
    std::string UnsavedChangesText() const;
    /** @brief The files the next Save changes ("network.json", "compute.json and network.json"). */
    std::string FilesToSave() const;

    /** @brief Shows the actor, the critic or the observers; the panel leaves the settings of the other network. */
    void ShowNetwork(editor::Network network);

    /**
     * @brief The project's components/ folder: its libraries are offered in the Blocks panel,
     *        and "Add a DLL..." copies a chosen library there.
     */
    void SetComponentFolder(std::filesystem::path folder);

    /**
     * @brief Shows the network without letting it change (a network compiled into its program).
     * @param reason Shown under the graph, e.g. "FlightControl3D compiles this network".
     */
    void SetReadOnly(std::string reason) { readOnlyReason_ = std::move(reason); }
    /** @brief Temporarily allows or blocks graph changes while a run owns the configuration. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief The network cannot be changed here, permanently or during an active run. */
    bool ReadOnly() const noexcept { return !readOnlyReason_.empty() || !editingAllowed_; }

    /** @brief Zoom of the network shown (1 = 100 %). */
    float Zoom() const noexcept;
    /**
     * @brief Scales the canvas by `factor` (clamped to 30 %..250 %) around `pivot`, a point of
     *        the canvas in pixels that stays in place. Positions are saved at 100 %.
     */
    void ZoomCanvas(float factor, ImVec2 pivot);
    /**
     * @brief Zooms and pans so that the whole network fits the canvas (at most 100 %).
     * @details Needs one drawn frame to know the node sizes; before that, the fit is done
     *          at the next frame. Each network is fitted once when it is first shown.
     */
    void FitCanvas();
    /**
     * @brief Applies a change made outside the canvas (a repair offered by another page), as a gesture here
     *        would: the page is then unsaved and Ctrl+Z undoes it. Ignored when the network is read only.
     * @param what The change in plain words, listed among the unsaved changes.
     */
    void Change(std::string const& what, std::function<void(editor::GraphDocument&)> const& change);
    /** @brief Takes the task read again from its file; the drawing and its history stay. */
    void SetTask(schema::TaskSchema task, std::string taskText = {});
    /** @brief Takes the signals the game describes now. @throws schema::SchemaError. */
    void SetSignals(std::string const& description);
    /** @brief The values written on the nodes of the observation, by name; none when empty. */
    void SetValues(std::map<std::string, std::vector<double>> values) { values_ = std::move(values); }
    /** @brief The settings of a node of the observation, for headless input tests. */
    ObservationPanel const& ObservationSettings() const noexcept { return observationPanel_; }
    editor::GraphDocument const& Document() const noexcept { return document_; }
    editor::Validation const& LastValidation() const noexcept { return validation_; }
    /** @brief Validates the network again: a library it names may have been built since. */
    void Revalidate();
    /**
     * @brief What keeps the network from training, as a sentence ("Block gru_1, in: input port
     *        is not wired."); empty when it validates.
     */
    std::string ValidationText() const;
    /**
     * @brief What "Show" beside that sentence does: the network of the faulty block, fitted to
     *        the canvas, with the block selected; its settings open when the problem names one of them.
     */
    void ShowProblem();
    /** @brief Shows one group of the observation, one reward or one action, with the blocks that compute it; all of them for an empty name. */
    void ShowGroup(std::string group);
    /** @brief The node of the group shown; empty when all are. */
    std::string const& ShownGroup() const noexcept { return shownGroups_[static_cast<std::size_t>(network_)]; }
    /** @brief The weight of a reward of compute.json was just saved by another page: the drawing takes it as saved. */
    void TakeRewardWeight(std::string const& reward, double weight);
    void SelectNetwork(editor::Network network) { ShowNetwork(network); }
    /** @brief Selects a block alone, as a click on it would. */
    void SelectNode(std::string name);
    /** @brief Selects a wire alone, as a click on it would. */
    void SelectWire(std::size_t edge);
    /** @brief Removes the selected blocks, with their wires, and the selected wires: one undo step. */
    void RemoveSelection();

    /** @brief What the panel on the right of the canvas shows. */
    enum class Panel
    {
        None,
        Blocks,
        Settings,
        /** @brief What the critic of a team sees (the "team_critic" section). */
        Team,
    };
    Panel ShownPanel() const noexcept;
    /** @brief The block whose settings the panel shows; empty unless ShownPanel is Settings. */
    std::string SettingsNode() const;
    /** @brief Opens the Blocks panel, or closes the panel when it shows the Blocks: the "+ Add block" button. */
    void ToggleBlocksPanel();
    /** @brief Shows the critic and what it sees of the team, or closes the panel when it shows it: the "Team critic" button. */
    void ToggleTeamPanel();
    /** @brief The fields of the Team critic panel, for headless input tests. */
    TeamCriticPanel const& TeamPanel() const noexcept { return teamPanel_; }
    /** @brief The choice by name of the Select block shown, for headless input tests. */
    SelectPanel& SelectionPanel() noexcept { return selectPanel_; }
    /** @brief Shows the settings of a block in the panel, as a double-click on it would. */
    void OpenSettings(std::string name);
    /**
     * @brief Label of the Back button: "Blocks", or the name of the block whose settings the
     *        panel showed before. Empty when the panel has nothing to go back to.
     */
    std::string BackLabel() const;
    /**
     * @brief Returns to what the panel showed before; blocks removed meanwhile are skipped.
     *        With nothing before, the panel closes.
     */
    void PanelBack();
    /** @brief Closes the panel and forgets what it showed. */
    void ClosePanel();

    /** @brief Text typed in the search field of the Blocks panel. */
    void SetBlockSearch(std::string const& text);
    /** @brief Folds or unfolds a family of the Blocks panel, as a click on its title would. */
    void SetCategoryCollapsed(std::string const& category, bool collapsed);
    /** @brief One family of the Blocks panel: its title, whether it is folded, and its blocks after the search. */
    struct OfferedCategory final
    {
        std::string title;
        bool collapsed = false;
        std::vector<std::string> blocks;
    };
    /** @brief What the Blocks panel lists for the network shown, family by family; families without match are left out. */
    std::vector<OfferedCategory> OfferedBlocks() const;
    /**
     * @brief Adds the block `title` of the Blocks panel at `canvasPoint`, as dropping it there
     *        would. On a wire, a block with an input and an output is inserted between the two
     *        blocks the wire joins; the whole is one undo step.
     * @param canvasPoint Point of the canvas, in pixels from its top left corner.
     * @return Name of the new block. Empty on refusal, or while a frozen policy waits for the model picker.
     */
    std::string DropBlock(std::string const& title, ImVec2 canvasPoint);

    /** @brief Middle of the title of a block in the last Draw, in screen pixels, for headless input tests. */
    ImVec2 NodeCenter(std::string const& name) const;
    /** @brief The pins of a block in the last Draw, in screen pixels; zero when not drawn. */
    ImVec2 OutputCenter(std::string const& name) const;
    ImVec2 InputCenter(std::string const& name, std::string const& port) const;
    /** @brief Middle of a wire in the last Draw, in pixels from the top left corner of the canvas. */
    ImVec2 WireMiddle(std::size_t edge) const;
    /** @brief Middle of the block `title` of the Blocks panel in the last Draw, in screen pixels; zero when not drawn. */
    ImVec2 OfferCenter(std::string const& title) const;
    /** @brief Top left corner of the canvas in the last Draw, in screen pixels. */
    ImVec2 CanvasOrigin() const noexcept { return canvasOrigin_; }
    /** @brief Middles of the buttons of the last Draw, in screen pixels, for headless input tests. */
    struct Hotspots final
    {
        ImVec2 addBlock{};
        ImVec2 remove{};
        ImVec2 save{};
        ImVec2 back{};
        ImVec2 close{};
        ImVec2 useFile{};
        ImVec2 teamCritic{};
        ImVec2 groupChoice{};
        PolicyPicker::Hotspots policy{};
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief imnodes identifiers of the nodes and pins drawn this frame. */
    struct PinMap final
    {
        struct Input final
        {
            std::size_t node = 0;
            std::string port;
            /** @brief Where the pin is drawn, in screen pixels. */
            ImVec2 position{};
        };
        std::vector<Input> inputs;
        /** @brief Output pin of each node, in screen pixels; meaningless for a node without one. */
        std::vector<ImVec2> outputs;
        /** @brief Middle of the title of each node, in screen pixels. */
        std::vector<ImVec2> titles;
    };

    /** @brief One block the Blocks panel can add: a built-in type, or a component of a library. */
    struct BlockOffer final
    {
        std::string category;
        std::string title;
        std::string help;
        std::optional<schema::BlockType> type;
        /** @brief Component of a library; null for a built-in type. */
        component::ComponentRef const* component = nullptr;
        /** @brief In the observation: a signal of the game, a computation, or neither for a new group. */
        bool signal = false;
        std::optional<schema::ComputeType> computation;
        /** @brief Whether the block takes an input and gives an output: the pins of its drawing. */
        bool input = false;
        bool output = false;
    };

    /** @brief One page of the panel: the Blocks, the settings of a block, or the team critic. */
    struct PanelPage final
    {
        Panel kind = Panel::Blocks;
        editor::Network network = editor::Network::Actor;
        std::string node;
    };

    /** @brief Actor, Critic, Observers; then the zoom and the file name. */
    void DrawNetworkTabs();
    /** @brief "+ Add block", Remove, Undo, Redo, and Save at the right end. */
    void DrawToolbar();
    /** @brief Save, with an amber dot while changes are not saved, and its shortcut. */
    void DrawSaveButton();
    /** @brief Name, output shape, settings and removal of a block. */
    void DrawNodeEditing(editor::EditorNode const& node);
    /** @brief Zoom out, zoom percentage (back to 100 %), zoom in, fit. */
    void DrawZoomControls();
    void DrawCanvas();
    /** @brief Double-click on a block: its settings. Right-click: its menu (Settings, Remove). */
    void HandleNodeClicks();

    void DrawNode(std::size_t index);
    /** @brief Color of a pin while a wire is dragged: lit when the wire can end there, dimmed otherwise. */
    ImU32 PinColor(int pin, std::size_t node) const;

    /** @brief The panel on the right: its header (Back, title, close), then the Blocks or the settings. */
    void DrawPanel();
    /** @brief Search field and the families of blocks, in a list that scrolls. */
    void DrawBlocksPage();
    /** @brief Title of a family, with its chevron and its count; a click folds or unfolds it. */
    void DrawCategoryTitle(OfferedCategory const& category);
    /** @brief One block of the panel: a small block with its pins and its name; dragged onto the canvas. */
    void DrawMiniBlock(BlockOffer const& offer, std::size_t index);
    /** @brief The settings of the block of the page shown. */
    void DrawSettingsPage(PanelPage const& page);
    /** @brief What the critic of a team sees, and the choices of its fields. */
    void DrawTeamPage();
    /** @brief The page the panel shows, after the pages of removed blocks are dropped; null when closed. */
    PanelPage const* CurrentPage();
    /** @brief Whether the block of a settings page still exists. */
    bool PageExists(PanelPage const& page) const;
    /** @brief Every block the panel can add to the network shown. */
    std::vector<BlockOffer> Offers() const;
    /** @brief The signals, the computations and, but for the actions, a new group or reward; nothing when the game describes no signal. */
    std::vector<BlockOffer> ObservationOffers() const;
    /** @brief The choice of the group, of the reward or of the action shown, in the toolbar. */
    void DrawGroupChoice();
    /** @brief Finds the nodes that only serve other groups than the one shown. */
    void FindShown();
    /** @brief Whether the node at `index` is drawn. */
    bool Shown(std::size_t index) const { return index >= hidden_.size() || !hidden_[index]; }
    /** @brief The settings of a node of the observation, under its name. */
    void DrawObservationSettings(editor::EditorNode const& node);
    /** @brief Import first, then add a complete policy block with one undo step. */
    void DrawPolicyDrop();
    /** @brief The files of the page, as they are on disk. */
    editor::FileTexts ReadFiles() const;
    /** @brief The wire drawn under a point of the screen, if any. */
    std::optional<std::size_t> WireAt(ImVec2 screenPoint) const;
    /**
     * @brief Where a wire starts and ends on screen, from the pins of the last frame.
     * @return False when the wire is not drawn (missing block or port, no frame drawn yet).
     */
    bool WireEnds(std::size_t edge, ImVec2& start, ImVec2& end) const;
    /** @brief Adds the block of an offer to the network shown; returns its name. */
    std::string AddOffered(BlockOffer const& offer, editor::Position position);
    /** @brief Hands to imnodes the selection asked through SelectNode or SelectWire. */
    void ApplySelectionRequests();
    /** @brief The node `name` of the network shown, or null. */
    editor::EditorNode const* FindNode(std::string const& name) const;
    void DrawParameters(editor::EditorNode const& node);
    /** @brief What a Select block keeps: by name when task.json names its input, by number otherwise. */
    void DrawSelection(editor::EditorNode const& node);
    /** @brief Activation of a layer (dense, mlp, entity encoder, convolution). */
    void DrawActivation(editor::EditorNode const& node);
    /** @brief Step buttons of a whole-number field (click, Ctrl + click) and the largest value it applies. */
    struct CountRange final
    {
        int step;
        int fastStep;
        int maximum;
    };
    /**
     * @brief A whole-number setting, at least 1, with its step buttons. What is typed is held
     *        and applied when the field is left (Enter, Tab, a click elsewhere, another node
     *        selected); a step button applies when it is released. Escape gives up.
     * @param node Node shown in the inspector.
     * @param label Name of the field, also used in messages.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Value shown when the parameter is absent from the node.
     * @param range Steps of the buttons and largest value applied.
     * @param help Text of the help mark after the field.
     */
    void DrawWholeNumber(editor::EditorNode const& node, char const* label, char const* key, int fallback,
        CountRange const& range, char const* help);
    /**
     * @brief A size of a convolution: a whole-number setting from 1 to 4096 (DrawWholeNumber).
     * @param node Node shown in the inspector.
     * @param label Name of the field, also used in messages.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Value shown when the parameter is absent from the node.
     * @param help Text of the help mark after the field.
     */
    void DrawCount(editor::EditorNode const& node, char const* label, char const* key, int fallback, char const* help);
    /**
     * @brief A bound of the state log-std of a Gaussian head, held and applied as the other
     *        number fields (Enter, Tab, a click elsewhere, another node selected; Escape gives up).
     * @param node Gaussian head shown in the inspector.
     * @param label Name of the field.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Bound shown when the parameter is absent from the node.
     */
    void DrawLogStdBound(editor::EditorNode const& node, char const* label, char const* key, float fallback);
    /**
     * @brief The value being typed in the number field `key` of `node`.
     * @return Null when that field is not being edited: it then shows the value of the node.
     */
    nlohmann::ordered_json const* HeldNumber(editor::EditorNode const& node, char const* key) const;
    /**
     * @brief Opens the identifier scope of a number field of `node`: the same field of another
     *        node, selected while this one is typed in, is another widget and does not take
     *        over the text being edited. Closed by EndNumberField.
     */
    void BeginNumberField(editor::EditorNode const& node);
    /**
     * @brief Holds a value just typed, or stepped, in the number field `key` of `node`: it is
     *        applied when the field is left, not before.
     * @param shown Value of the node, as graph.json holds it.
     * @param value Value typed, as graph.json would hold it.
     * @param refusal Why the value cannot be applied (shown in the status bar); empty when it can.
     */
    void HoldNumber(editor::EditorNode const& node, char const* key, nlohmann::ordered_json shown,
        nlohmann::ordered_json value, std::string refusal);
    /** @brief Applies the held number when the field just drawn was left, and closes its identifier scope. */
    void EndNumberField();
    /**
     * @brief Applies the number held by a number field, if any, as one document change; a
     *        value that cannot be applied is reported in the status bar instead.
     */
    void CommitPendingNumber();
    /**
     * @brief Channels, filters, kernel, stride and padding of a convolution.
     * @param grid True for a Conv 2D: also the height and width of its input grid.
     */
    void DrawConvolution(editor::EditorNode const& node, bool grid);
    /** @brief The settings of the blocks of ppokit/graph/blocks_extra.hpp (layer_norm, add...). */
    void DrawExtraParameters(editor::EditorNode const& node, schema::BlockType type);
    /** @brief Historical entity-mask semantics used by Airspace encoders, pools and attention. */
    void DrawMaskParameters(editor::EditorNode const& node, schema::BlockType type);
    /** @brief "Separate keys" of a masked attention: adds or removes its keys port. */
    void DrawAttentionKeys(editor::EditorNode const& node);
    /** @brief Log-std of a Gaussian head: a learned parameter, or a clamped dense layer (state). */
    /** @brief Lists, in plain words, the actions of task.json a head node produces. */
    void DrawHeadActions(schema::BlockType head);
    void DrawLogStd(editor::EditorNode const& node);
    /** @brief Actor block whose parameters a critic layer shares (joint optimizer). */
    void DrawShare(editor::EditorNode const& node);
    void DrawStatus();
    void HandleShortcuts();
    void HandleWiring();
    void HandleDeletion();
    /** @brief Whether a block or a wire is selected on the canvas. */
    bool HasSelection() const;
    /** @brief Undoes or redoes one change, and keeps the list of unsaved changes in step. */
    void UndoChange();
    void RedoChange();
    void TrackDrags();

    /**
     * @brief Records the extent of the nodes just drawn, for FitCanvas.
     * @param settled False while positions just pushed to imnodes settle: the extent is then unknown.
     */
    void MeasureNodes(bool settled);
    /** @brief Applies a fit that waits for node sizes. */
    void ApplyPendingFit();

    /** @brief Applies a document change: revalidates and marks the canvas for repositioning. */
    void Changed();
    /** @brief Compares the document with what was last saved; a document back to it has nothing unsaved. */
    void RefreshDirty();
    /**
     * @brief Wraps a document operation of the user: on success it is noted in the list of
     *        unsaved changes; std::invalid_argument is reported in the status line instead.
     * @param description The change in plain words ("added GRU").
     * @return True when the operation was applied.
     */
    template<typename Operation>
    bool Apply(std::string description, Operation&& operation);

    std::vector<std::string> InputPortsOf(editor::EditorNode const& node) const;
    /** @brief The component of a "component:<name>@<version>" node, or null when no library provides it. */
    component::ComponentRef const* FindComponent(std::string const& type) const;
    /** @brief Reopens the libraries when the document's list changed (not every frame). */
    void RefreshLibraries();
    /** @brief Under the Custom family: the libraries the graph uses, those of the project, and how to add one. */
    void DrawLibraries();
    /** @brief Libraries of the components folder not used by the graph yet, with a "Use" button. */
    void DrawProjectLibraries();
    /** @brief Reads the components folder again. */
    void ScanComponentFolder();
    /** @brief Copies `library` into the components folder (unless it is there) and uses it. */
    void UseLibrary(std::filesystem::path const& library);
    void DrawComponentParameters(editor::EditorNode const& node);

    /** @brief What the game writes: what the document computes the observation from. */
    schema::TaskSchema game_;
    std::map<std::string, std::vector<double>> values_;
    /** @brief What the networks read: game_ when nothing is computed. */
    schema::TaskSchema task_;
    editor::GraphDocument document_;
    GraphFiles files_;
    struct PolicyDrop final
    {
        editor::Position position;
        std::optional<std::size_t> wire;
        PolicyPicker picker;
    };
    std::optional<PolicyDrop> policyDrop_;
    /** @brief The file changed and the page has changes to save (WatchFile). */
    bool theirs_ = false;
    bool fileAsked_ = false;
    bool fileRemoved_ = false;
    editor::Validation validation_;
    /** @brief Each drawing has its own canvas. */
    static constexpr std::size_t NetworkCount = 6;
    editor::Network network_ = editor::Network::Actor;
    std::array<ImNodesEditorContext*, NetworkCount> contexts_{};
    /** @brief Positions must be pushed to imnodes (after open, add, undo...). */
    std::array<bool, NetworkCount> positionsStale_{true, true, true, true, true, true};
    /** @brief Canvas zoom of each network (1 = 100 %). */
    std::array<float, NetworkCount> zoom_{1.F, 1.F, 1.F, 1.F, 1.F, 1.F};
    /** @brief Extent of the drawn nodes, in canvas units at 100 %, from the last frame. */
    struct Extent final
    {
        ImVec2 minimum{};
        ImVec2 maximum{};
        bool known = false;
    };
    std::array<Extent, NetworkCount> extents_{};
    /** @brief A fit waits for the node sizes of the next frame. */
    std::array<bool, NetworkCount> fitPending_{true, true, true, true, true, true};
    /** @brief Frames drawn since positions were last pushed to imnodes. */
    std::array<int, NetworkCount> settledFrames_{};
    /** @brief Size and top left corner of the canvas in pixels, from the last frame. */
    ImVec2 canvasSize_{};
    ImVec2 canvasOrigin_{};
    /** @brief components/ of the project, and the libraries found there. */
    std::filesystem::path componentFolder_;
    std::vector<std::filesystem::path> componentFiles_;
    std::string componentError_;
    PinMap pins_;
    bool dragging_ = false;
    /** @brief Layout when the left button went down on the canvas, to detect real moves. */
    std::string layoutAtDragStart_;

    /** @brief Block whose right-click menu is open. */
    std::string menuNode_;
    /** @brief The wire being dragged: the pin it starts from and the block of that pin. */
    struct Wiring final
    {
        int pin = 0;
        std::size_t node = 0;
    };
    std::optional<Wiring> wiring_;
    /** @brief A block or a wire to select on the canvas at the next frame (SelectNode, SelectWire). */
    std::optional<std::string> nodeSelectRequest_;
    std::optional<std::size_t> wireSelectRequest_;
    /** @brief Pages of the panel: the last one is shown, the ones before are where Back returns. */
    std::vector<PanelPage> pages_;
    TeamCriticPanel teamPanel_;
    ObservationPanel observationPanel_;
    MediaPanel mediaPanel_;
    /** @brief The group, the reward or the action shown alone in each drawing; empty for all. */
    std::array<std::string, NetworkCount> shownGroups_;
    /** @brief One value per node of the network shown when some are hidden; empty otherwise. */
    std::vector<bool> hidden_;
    SelectPanel selectPanel_;
    /** @brief The choices of the Team critic panel, read when it is drawn after a change. */
    std::optional<editor::TeamCriticForm> teamForm_;
    /** @brief Search text, folded families and scroll of the Blocks page: kept while the settings are shown. */
    std::array<char, 64> blockSearch_{};
    std::set<std::string> collapsedCategories_{"Custom"};
    float blocksScroll_ = 0.F;
    bool restoreBlocksScroll_ = false;
    Hotspots hotspots_;
    /** @brief Middle of each block drawn by the Blocks panel in the last frame, by title. */
    std::vector<std::pair<std::string, ImVec2>> offerCenters_;
    /** @brief Changes since the last save, and those undone that Redo would bring back. */
    std::vector<std::string> changes_;
    std::vector<std::string> undoneChanges_;
    /** @brief The network and its layout as last saved (or opened). */
    std::string savedGraph_;
    std::string savedLayout_;
    std::string savedObservation_;
    /** @brief The Save of the page: a second one replaces the file another program changed, as its message says. */
    void SaveFromPage();
    /** @brief Writes compute.json and names it in project.json; writes nothing while the game writes every group. */
    void SaveObservation();
    /** @brief The file another program changed. */
    std::string ChangedFile() const;

    /** @brief The network file as opened or saved last. */
    editor::FileTexts onDisk_;
    /** @brief The file of another program the Save of the page has just refused to overwrite. */
    std::optional<editor::FileTexts> refused_;
    std::array<char, 64> renameBuffer_{};
    /** @brief Long enough for the numbers of thousands of values: a shorter one cut the list it shows. */
    std::array<char, 32768> indicesBuffer_{};
    /** @brief A number typed in the inspector and not applied yet: its field is still being edited. */
    struct PendingNumber final
    {
        editor::Network network = editor::Network::Actor;
        std::string node;
        /** @brief Parameter of graph.json the field edits. */
        std::string key;
        /** @brief Value the field showed before the edit, and the value typed, as graph.json holds them. */
        nlohmann::ordered_json shown;
        nlohmann::ordered_json value;
        /** @brief Why the value typed cannot be applied; empty when it can. */
        std::string refusal;
    };
    std::optional<PendingNumber> pendingNumber_;
    std::string message_;
    /** @brief Why the network cannot be changed; empty when it can. */
    std::string readOnlyReason_;
    bool editingAllowed_ = true;
    bool dirty_ = false;
    std::vector<editor::ComponentLibrary> libraries_;
    std::vector<std::string> librariesFor_;
    std::array<char, 256> libraryBuffer_{};
};

} // namespace ppokit::studio
