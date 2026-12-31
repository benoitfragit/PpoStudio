// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page of a network: its header, one line of tools, the canvas, one panel on its right (the blocks to add,
 *        the settings of a block or what the critic of a team sees) and the line that says whether it trains.
 * @details The view draws an editor::GraphDocument and turns user gestures into document operations; it owns no
 * network logic. Validation runs after every change with the same parser as training, so the line under the canvas
 * says exactly whether the graph will train.
 *
 * Its parts have their own files and change the document only through GraphEdits: graph_canvas.hpp (the gestures of
 * the mouse), graph_tool_line.hpp, blocks_panel.hpp, block_settings.hpp, team_critic_panel.hpp and
 * graph_state_line.hpp. What is left here is the document, its files, its history and the pages of the panel:
 * - "Add block" opens and closes the Blocks; a double-click on a block opens its settings in their place.
 * - Back returns to what the panel showed before, page by page; Escape does the same; the cross closes it.
 * - Ctrl+Z / Ctrl+Y undo and redo every change; Ctrl+S saves.
 *
 * It needs a current ImGui context and imnodes context, nothing else: the studio window
 * uses raylib, the tests run it headless.
 */
#pragma once

#include "block_settings.hpp"
#include "blocks_panel.hpp"
#include "graph_blocks.hpp"
#include "graph_canvas.hpp"
#include "graph_tool_line.hpp"
#include "team_critic_panel.hpp"

#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

/** @brief Files edited by the view. */
struct GraphFiles final
{
    std::filesystem::path graph;
    /** @brief Layout sidecar; LayoutPathFor(graph) by default. */
    std::filesystem::path layout;
};

/** @brief "graph_blocks.json" -> "graph_blocks.layout.json". */
std::filesystem::path LayoutPathFor(std::filesystem::path const& graph);

/**
 * @brief Opens a network file and its layout; a missing network gives an empty document.
 *        Component libraries are found relative to the network file's folder.
 * @throws std::runtime_error when a file exists but cannot be read.
 */
editor::GraphDocument OpenGraphDocument(std::filesystem::path const& graph, std::filesystem::path const& layout);

class GraphEditorView final : private GraphEdits
{
public:
    /**
     * @param task Task the graph must fit (inputs and heads).
     * @param document Graph to edit.
     * @param files Where Save writes; an empty graph path disables saving.
     */
    GraphEditorView(schema::TaskSchema task, editor::GraphDocument document, GraphFiles files);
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
    bool ChangedOnDisk() const { return editor::TextsOnDisk({files_.graph}) != onDisk_; }
    /**
     * @brief Looks whether the file changed while the page has changes to save: the page then offers
     *        to take the file, unless it was removed. Called now and then, not at every frame: it reads the file.
     */
    void WatchFile() { theirs_ = dirty_ && std::filesystem::exists(files_.graph) && ChangedOnDisk(); }
    /** @brief The file was removed under a saved page: the drawing stays, to be saved again. */
    void KeepWithoutFile();
    /** @brief Whether the only thing to save is the file removed by another program. */
    bool FileRemoved() const noexcept { return fileRemoved_; }
    /** @brief What the page says under its status, until its next change or save. */
    void ShowMessage(std::string message)
    {
        message_ = std::move(message);
        refusal_ = false;
    }
    /** @brief True once after the user chose the file over the drawing: the caller opens the file. */
    bool TakeFileRequest() noexcept { return std::exchange(fileAsked_, false); }
    /**
     * @brief What changed since the last save, oldest first, in plain words ("added GRU",
     *        "connected gru_1 to mlp_1"). Empty when nothing is to save.
     */
    std::vector<std::string> const& UnsavedChanges() const noexcept { return changes_; }
    /** @brief UnsavedChanges on one line, a change repeated in a row said once ("added GRU, changed mlp_1"). */
    std::string UnsavedChangesText() const;

    /** @brief Shows the actor, the critic or the observers; the panel leaves the settings of the other network. */
    void ShowNetwork(editor::Network network);

    /** @brief The project's components/ folder, for the libraries of the Blocks panel. */
    void SetComponentFolder(std::filesystem::path folder) { blocks_.SetComponentFolder(std::move(folder)); }

    /**
     * @brief Shows the network without letting it change (a network compiled into its program).
     * @param reason Shown under the graph, e.g. "my_game compiles this network".
     */
    void SetReadOnly(std::string reason) { readOnlyReason_ = std::move(reason); }
    /** @brief Temporarily allows or blocks graph changes while a run owns the configuration. */
    void SetEditingAllowed(bool allowed) noexcept { editingAllowed_ = allowed; }
    /** @brief The network cannot be changed here, permanently or during an active run. */
    bool ReadOnly() const noexcept override { return !readOnlyReason_.empty() || !editingAllowed_; }
    std::string Locked() const override;

    /** @brief Zoom of the network shown (1 = 100 %). */
    float Zoom() const noexcept { return canvas_.Zoom(); }
    /** @brief GraphCanvas::ZoomAbout. */
    void ZoomCanvas(float factor, ImVec2 pivot) { canvas_.ZoomAbout(factor, pivot); }
    /** @brief GraphCanvas::Fit: the whole network in view. */
    void FitCanvas() { canvas_.Fit(); }
    /**
     * @brief Applies a change made outside the canvas (a repair offered by another page), as a gesture here
     *        would: the page is then unsaved and Ctrl+Z undoes it. Ignored when the network is read only.
     * @param what The change in plain words, listed among the unsaved changes.
     */
    void Change(std::string const& what, std::function<void(editor::GraphDocument&)> const& change);
    /** @brief Takes the task read again from its file; the drawing and its history stay. */
    void SetTask(schema::TaskSchema task);
    editor::GraphDocument const& Document() const noexcept override { return document_; }
    editor::Validation const& LastValidation() const noexcept override { return validation_; }
    /** @brief Validates the network again: a library it names may have been built since. */
    void Revalidate()
    {
        validation_ = document_.Validate(task_);
        teamForm_.reset();
    }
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
    void SelectNetwork(editor::Network network) { ShowNetwork(network); }
    /** @brief Selects a block alone, as a click on it would. */
    void SelectNode(std::string name) { canvas_.SelectNode(std::move(name)); }
    /** @brief Selects a wire alone, as a click on it would. */
    void SelectWire(std::size_t edge) { canvas_.SelectWire(edge); }
    /** @brief Removes the selected blocks, with their wires, and the selected wires: one undo step. */
    void RemoveSelection() { canvas_.RemoveSelection(); }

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
    SelectPanel& SelectionPanel() noexcept { return settings_.Selection(); }
    /** @brief Shows the settings of a block in the panel, as a double-click on it would. */
    void OpenSettings(std::string name) override;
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

    /** @brief The Blocks panel: its search, its families and what it offers, for headless input tests. */
    BlocksPanel& Blocks() noexcept { return blocks_; }
    /**
     * @brief Adds the block `title` of the Blocks panel at `canvasPoint`, as dropping it there
     *        would. On a wire, a block with an input and an output is inserted between the two
     *        blocks the wire joins; the whole is one undo step.
     * @param canvasPoint Point of the canvas, in pixels from its top left corner.
     * @return Name of the new block; empty when the panel offers no such block or the network is read only.
     */
    std::string DropBlock(std::string const& title, ImVec2 canvasPoint);

    /** @brief Middle of the title of a block in the last Draw, in screen pixels, for headless input tests. */
    ImVec2 NodeCenter(std::string const& name) const { return canvas_.NodeCenter(name); }
    /** @brief Middle of a wire in the last Draw, in pixels from the top left corner of the canvas. */
    ImVec2 WireMiddle(std::size_t edge) const { return canvas_.WireMiddle(edge); }
    /** @brief Top left corner of the canvas in the last Draw, in screen pixels. */
    ImVec2 CanvasOrigin() const noexcept { return canvas_.Origin(); }
    /** @brief Middles of the buttons of the last Draw, in screen pixels, for headless input tests. */
    struct Hotspots final
    {
        ImVec2 addBlock{};
        ImVec2 remove{};
        ImVec2 save{};
        ImVec2 back{};
        ImVec2 close{};
        ImVec2 removeBlock{};
        ImVec2 useFile{};
        ImVec2 teamCritic{};
        ImVec2 library{};
    };
    Hotspots const& LastHotspots() const noexcept { return hotspots_; }

private:
    /** @brief One page of the panel: the Blocks, the settings of a block, or the team critic. */
    struct PanelPage final
    {
        Panel kind = Panel::Blocks;
        editor::Network network = editor::Network::Actor;
        std::string node;
    };

    /** @brief Title of a page of the panel, and what its "?" says. */
    struct PanelTitle final
    {
        std::string name;
        std::string help;
    };
    /** @brief What was clicked in the header of the panel. */
    enum class PanelClick
    {
        None,
        Back,
        Close,
        /** @brief Remove the block whose settings are shown. */
        Remove,
    };

    /** @brief The header of the page: Save while there is something to save, and the file in the menu. */
    void DrawHeader();
    /** @brief The line of tools, and what a click on it does. */
    void DrawTools();
    void UseTool(GraphTool tool);
    /** @brief The line under the canvas: whether the network trains, and the last message. */
    void DrawState(float width);
    /** @brief The panel on the right: its header, then the Blocks, the settings of a block or the team critic. */
    void DrawPanel();
    PanelClick DrawPanelHeader(PanelPage const& page);
    PanelTitle TitleOf(PanelPage const& page) const;
    /** @brief A click on a block of the list: it is added in the middle of the canvas, over no other one. */
    void AddInTheMiddle(std::string const& title);
    /** @brief What the critic of a team sees, and the choices of its fields. */
    void DrawTeamPage();
    /** @brief The page the panel shows, after the pages of removed blocks are dropped; null when closed. */
    PanelPage const* CurrentPage();
    /** @brief Whether the block of a settings page still exists. */
    bool PageExists(PanelPage const& page) const;
    /** @brief The node `name` of the network shown, or null. */
    editor::EditorNode const* FindNode(std::string const& name) const
    {
        return studio::FindNode(document_, network_, name);
    }
    void HandleShortcuts();
    /** @brief Undoes or redoes one change, and keeps the list of unsaved changes in step. */
    void UndoChange();
    void RedoChange();
    /** @brief Undo or Redo of the document; the block it renames stays the one shown and selected. */
    void StepHistory(void (editor::GraphDocument::*step)());
    /** @brief The panel and the selection know a block by its name: they follow it under another one. */
    void FollowRename(editor::Network network, std::string const& from, std::string const& to);
    /** @brief Applies a document change: revalidates and marks the canvas for repositioning. */
    void Changed();
    schema::TaskSchema const& Task() const noexcept override { return task_; }
    editor::Network ShownNetwork() const noexcept override { return network_; }
    std::vector<editor::ComponentLibrary> const& Libraries() const noexcept override { return libraries_; }
    void Rename(std::string const& from, std::string const& to) override;
    void BeginMove() override;
    void MoveNode(std::string const& name, editor::Position position) override;
    void EndMove() override;
    /** @brief Says under the graph why something was not done. */
    void Refuse(std::string why) override
    {
        message_ = std::move(why);
        refusal_ = true;
        refusedAt_ = ImGui::GetFrameCount();
    }
    /** @brief Compares the document with what was last saved; a document back to it has nothing unsaved. */
    void RefreshDirty();
    /**
     * @brief Applies a change of the user: on success it is noted in the list of unsaved changes;
     *        std::invalid_argument is reported in the status line instead.
     */
    bool Apply(std::string description, GraphChange const& change) override;

    /** @brief An input of a block that waits for a wire. */
    struct InputToWire final
    {
        std::string node;
        std::string port;
    };
    /** @brief The input left free before a wired one (in1 free, in2 wired) when that is what the validation refuses. */
    std::optional<InputToWire> FreeInput() const;
    /** @brief Whether the problem is a library of the network that is not there. */
    bool LibraryMissing() const;
    /** @brief The block the problem is about; empty when it is about none. */
    std::string ProblemBlock() const;
    component::ComponentRef const* FindComponent(std::string const& type) const override;
    /** @brief Reopens the libraries when the document's list changed (not every frame). */
    void RefreshLibraries();

    schema::TaskSchema task_;
    editor::GraphDocument document_;
    GraphFiles files_;
    /** @brief The file changed and the page has changes to save (WatchFile). */
    bool theirs_ = false;
    bool fileAsked_ = false;
    bool fileRemoved_ = false;
    editor::Validation validation_;
    editor::Network network_ = editor::Network::Actor;
    /** @brief Layout at the start of a drag, to know whether a block really moved. */
    std::string layoutAtDragStart_;

    /** @brief Pages of the panel: the last one is shown, the ones before are where Back returns. */
    std::vector<PanelPage> pages_;
    GraphCanvas canvas_{*this};
    BlocksPanel blocks_{*this};
    BlockSettings settings_{*this};
    TeamCriticPanel teamPanel_;
    /** @brief The choices of the Team critic panel, read when it is drawn after a change. */
    std::optional<editor::TeamCriticForm> teamForm_;
    Hotspots hotspots_;
    /** @brief Changes since the last save, and those undone that Redo would bring back. */
    std::vector<std::string> changes_;
    std::vector<std::string> undoneChanges_;
    /** @brief The network and its layout as last saved (or opened). */
    std::string savedGraph_;
    std::string savedLayout_;
    /** @brief The Save of the page: a second one replaces the file another program changed, as its message says. */
    void SaveFromPage();

    /** @brief The network file as opened or saved last. */
    editor::FileTexts onDisk_;
    /** @brief The file of another program the Save of the page has just refused to overwrite. */
    std::optional<editor::FileTexts> refused_;
    std::string message_;
    /** @brief message_ says why something was not done: it is drawn in the amber of what is to fix. */
    bool refusal_ = false;
    /** @brief The frame of the last refusal. */
    int refusedAt_ = -1;
    /** @brief The frame of the last press of the mouse: what it made a field refuse is not saved by its release. */
    int pressedAt_ = 0;
    /** @brief A menu was open at the last frame. */
    bool menuOpen_ = false;
    /** @brief Why the network cannot be changed; empty when it can. */
    std::string readOnlyReason_;
    bool editingAllowed_ = true;
    bool dirty_ = false;
    std::vector<editor::ComponentLibrary> libraries_;
    std::vector<std::string> librariesFor_;
};

} // namespace ppokit::studio
