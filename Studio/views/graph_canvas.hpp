// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The canvas of a network: its blocks and its wires, drawn with imnodes, and what the mouse does to them.
 * @details Gestures:
 * - Dragging from a pin to another pin wires (the last pin of a concatenation is free: it adds a port); meanwhile
 *   the pins the wire can reach are lit and the others dimmed. Ctrl+click detaches a wire.
 * - A click selects a block or a wire; Delete, or a right-click on a block then Remove, removes the selection; a
 *   block goes with its wires.
 * - A double-click on a block opens its settings. The wheel zooms about the pointer; the middle button, or Shift and
 *   a drag, moves the canvas.
 *
 * Needs a current ImGui context and imnodes context.
 */
#pragma once

#include "graph_blocks.hpp"
#include "graph_edits.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

struct ImNodesEditorContext;

namespace ppokit::studio {

/** @brief Factor of one notch of the wheel, and of one press on a zoom button. */
inline constexpr float CanvasZoomStep = 1.12F;

class GraphCanvas final
{
public:
    explicit GraphCanvas(GraphEdits& edits);
    ~GraphCanvas();
    GraphCanvas(GraphCanvas const&) = delete;
    GraphCanvas& operator=(GraphCanvas const&) = delete;

    /** @brief Draws the network shown in the room left of the current window, and applies the gestures. */
    void Draw();

    /** @brief Zoom of the network shown (1 = 100 %). */
    float Zoom() const noexcept;
    /**
     * @brief Scales the canvas by `factor` (clamped to 30 %..250 %) around `pivot`, a point of
     *        the canvas in pixels that stays in place. Positions are saved at 100 %.
     */
    void ZoomAbout(float factor, ImVec2 pivot);
    /** @brief The same about the middle of the canvas. */
    void ZoomAboutMiddle(float factor);
    /**
     * @brief Zooms and pans so that the whole network fits the canvas (at most 100 %).
     * @details Needs one drawn frame to know the node sizes; before that, the fit is done
     *          at the next frame. Each network is fitted once when it is first shown, at a zoom
     *          that can be read: a large one is then not shown whole.
     */
    void Fit();

    /** @brief Whether a block or a wire is selected. */
    bool HasSelection() const;
    /** @brief Selects a block alone, as a click on it would. */
    void SelectNode(std::string name);
    /** @brief Selects a wire alone, as a click on it would. */
    void SelectWire(std::size_t edge);
    /** @brief Forgets a selection asked and not drawn yet. */
    void ForgetRequests();
    /** @brief Removes the selected blocks, with their wires, and the selected wires: one undo step. */
    void RemoveSelection();
    /** @brief Whether a wire is being dragged from a pin. */
    bool DraggingWire() const noexcept { return wiring_.has_value(); }

    /** @brief The document changed: the blocks go to their places, and what was selected and still exists stays so. */
    void DocumentChanged();
    /** @brief The selection knows a block by its name: it follows it under another one. */
    void FollowRename(editor::Network network, std::string const& from, std::string const& to);

    /** @brief Where a point of the canvas, in pixels from its top left corner, is on the graph. */
    editor::Position GraphPosition(ImVec2 canvasPoint) const;
    /** @brief The wire drawn under a point of the canvas, in pixels from its top left corner, if any. */
    std::optional<std::size_t> WireAt(ImVec2 canvasPoint) const;
    /** @brief Middle of a wire in the last Draw, in pixels from the top left corner of the canvas. */
    ImVec2 WireMiddle(std::size_t edge) const;
    /** @brief Middle of the title of a block in the last Draw, in screen pixels; zero when not drawn. */
    ImVec2 NodeCenter(std::string const& name) const;
    /** @brief Keeps a block in view at the next Draw: a panel that opens beside the canvas makes it narrower. */
    void Reveal(std::string name) { toReveal_ = std::move(name); }
    /** @brief Middle of the canvas in the last Draw, in pixels from its top left corner. */
    ImVec2 Middle() const noexcept;
    /** @brief Top left corner of the canvas in the last Draw, in screen pixels. */
    ImVec2 Origin() const noexcept { return origin_; }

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

    void DrawNode(std::size_t index);
    /** @brief Color of a pin while a wire is dragged: lit when the wire can end there, dimmed otherwise. */
    ImU32 PinColor(int pin, std::size_t node) const;
    /** @brief Double-click on a block: its settings. Right-click: its menu (Settings, Remove). */
    void HandleNodeClicks();
    void TrackDrags();
    void HandleWiring();
    void HandleDeletion();
    /** @brief The node `name` of the network shown, or null. */
    editor::EditorNode const* FindNode(std::string const& name) const
    {
        return studio::FindNode(edits_.Document(), edits_.ShownNetwork(), name);
    }
    /** @brief The rank of a wire of the network shown, if it still has it. */
    std::optional<std::size_t> FindWire(editor::EditorEdge const& wire) const;
    /**
     * @brief Where a wire starts and ends on screen, from the pins of the last frame.
     * @return False when the wire is not drawn (missing block or port, no frame drawn yet).
     */
    bool WireEnds(std::size_t edge, ImVec2& start, ImVec2& end) const;
    /** @brief Hands to imnodes the selection asked through SelectNode or SelectWire. */
    void ApplySelectionRequests();
    /** @brief After a change, selects again on the canvas what was selected before it and still exists. */
    void RestoreSelection();
    /** @brief Notes what is selected on the canvas just drawn. */
    void RememberSelection();
    /**
     * @brief Records the extent of the nodes just drawn, for Fit.
     * @param settled False while positions just pushed to imnodes settle: the extent is then unknown.
     */
    void MeasureNodes(bool settled);
    /** @brief Applies a fit that waits for node sizes. */
    void ApplyPendingFit();
    /** @brief Slides the canvas to the left by what the block to reveal needs, and by nothing when it is in view. */
    void RevealNode();

    GraphEdits& edits_;
    std::array<ImNodesEditorContext*, NetworkCount> contexts_{};
    /** @brief Positions must be pushed to imnodes (after open, add, undo...). */
    std::array<bool, NetworkCount> positionsStale_{true, true, true};
    /** @brief Zoom of each network (1 = 100 %). */
    std::array<float, NetworkCount> zoom_{1.F, 1.F, 1.F};
    /** @brief Extent of the drawn nodes, in canvas units at 100 %, from the last frame. */
    struct Extent final
    {
        ImVec2 minimum{};
        ImVec2 maximum{};
        bool known = false;
    };
    std::array<Extent, NetworkCount> extents_{};
    /** @brief A fit waits for the node sizes of the next frame. */
    std::array<bool, NetworkCount> fitPending_{true, true, true};
    /** @brief The pending fit was asked for (Fit): it shows the whole network. Else the network is being opened. */
    std::array<bool, NetworkCount> fitAsked_{};
    /** @brief Frames drawn since positions were last pushed to imnodes. */
    std::array<int, NetworkCount> settledFrames_{};
    /** @brief Size and top left corner of the canvas in pixels, from the last frame. */
    ImVec2 size_{};
    ImVec2 origin_{};
    PinMap pins_;
    bool dragging_ = false;
    /** @brief Block whose right-click menu is open. */
    std::string menuNode_;
    /** @brief The block Reveal keeps in view at the next Draw; empty for none. */
    std::string toReveal_;
    /** @brief The block of a double-click whose button is still down: its settings open when it is up. */
    std::string toOpen_;
    /** @brief The wire being dragged: the pin it starts from and the block of that pin. */
    struct Wiring final
    {
        int pin = 0;
        std::size_t node = 0;
    };
    std::optional<Wiring> wiring_;
    /** @brief What is selected on each canvas. imnodes knows blocks and wires by their rank only, which a change moves. */
    struct Selection final
    {
        std::vector<std::string> nodes;
        std::vector<editor::EditorEdge> wires;
    };
    std::array<Selection, NetworkCount> selected_{};
    std::array<bool, NetworkCount> selectionStale_{};
    /** @brief A block or a wire to select on the canvas at the next frame (SelectNode, SelectWire). */
    std::optional<std::string> nodeSelectRequest_;
    std::optional<std::size_t> wireSelectRequest_;
};

} // namespace ppokit::studio
