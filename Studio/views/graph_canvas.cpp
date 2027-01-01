// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing and gestures of the canvas of a network (documented in the header).
 *
 * imnodes identifies nodes and pins by integers. They are rebuilt every frame from the
 * document: node i has id i + 1, its output pin OutputPinBase + i, and the k-th input pin
 * drawn this frame InputPinBase + k (PinMap tells which node and port it is). Wire j of
 * the current network has id j. Nothing else is stored, so the view cannot drift from
 * the document after an undo.
 */
#include "graph_canvas.hpp"

#include "graph_blocks.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>
#include <imnodes.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::Network;

constexpr int InputPinBase = 100000;
constexpr int OutputPinBase = 200000;
/** @brief Distance to a wire under which a point is on it, in pixels. */
constexpr float WireReach = 9.F;
/** @brief Segments used to follow the curve of a wire when looking for the one under a point. */
constexpr int WireSegments = 24;
/** @brief Opacity of the pins a dragged wire cannot end on. */
constexpr float DimmedPin = 0.25F;
/** @brief Identifier of the right-click menu of a block. */
constexpr char NodeMenu[] = "block-menu";
/** @brief Arrow of a wire in the list of changes ("a → b"). */
constexpr char Arrow[] = " \xE2\x86\x92 ";
constexpr float NodeTextWidth = 190.F;
constexpr float OutputIndent = 40.F;
/** @brief Zoom range of the canvas. */
constexpr float MinimumZoom = 0.3F;
constexpr float MaximumZoom = 2.5F;
/** @brief A network opens at this zoom or larger, whatever its size: its text can be read. */
constexpr float SmallestOpeningZoom = 0.7F;
/** @brief Free border around the network when it is fitted to the canvas, in pixels. */
constexpr float FitMargin = 30.F;
/** @brief Frames after a position change before node sizes are trusted (ImGui sizes new items late). */
constexpr int SettlingFrames = 2;
/** @brief Title bar of a block the validation points at: a dark amber, readable under light text. */
constexpr ImU32 FaultColor = IM_COL32(122, 96, 48, 255);
constexpr ImU32 FaultHoveredColor = IM_COL32(134, 106, 54, 255);
/** @brief A block is dragged by whole pixels: less is the rounding of its place at a zoom, not a move. In pixels. */
constexpr float SmallestMove = 0.5F;
/** @brief Share of the canvas the small map of the whole network takes. */
constexpr float MiniMapShare = 0.15F;

/** @brief imnodes sizes scaled with the zoom, so that nodes, pins and grid grow with the text. */
constexpr std::array<ImNodesStyleVar, 9> ZoomedNodeSizes{ImNodesStyleVar_GridSpacing,
    ImNodesStyleVar_NodeCornerRounding, ImNodesStyleVar_NodeBorderThickness, ImNodesStyleVar_LinkThickness,
    ImNodesStyleVar_PinCircleRadius, ImNodesStyleVar_PinQuadSideLength, ImNodesStyleVar_PinTriangleSideLength,
    ImNodesStyleVar_PinHoverRadius, ImNodesStyleVar_PinOffset};

/** @brief Value of a scalar imnodes size in the current style. */
float NodeSize(ImNodesStyle const& style, ImNodesStyleVar variable) noexcept
{
    switch (variable)
    {
    case ImNodesStyleVar_GridSpacing:
        return style.GridSpacing;
    case ImNodesStyleVar_NodeCornerRounding:
        return style.NodeCornerRounding;
    case ImNodesStyleVar_NodeBorderThickness:
        return style.NodeBorderThickness;
    case ImNodesStyleVar_LinkThickness:
        return style.LinkThickness;
    case ImNodesStyleVar_PinCircleRadius:
        return style.PinCircleRadius;
    case ImNodesStyleVar_PinQuadSideLength:
        return style.PinQuadSideLength;
    case ImNodesStyleVar_PinTriangleSideLength:
        return style.PinTriangleSideLength;
    case ImNodesStyleVar_PinHoverRadius:
        return style.PinHoverRadius;
    case ImNodesStyleVar_PinOffset:
        return style.PinOffset;
    default:
        break;
    }
    return 0.F;
}

/** @brief Blocks selected on the current canvas, by the identifiers they were drawn with, in the order of the selection. */
std::vector<int> SelectedNodeIds()
{
    std::vector<int> ids(static_cast<std::size_t>(ImNodes::NumSelectedNodes()));
    if (!ids.empty())
    {
        ImNodes::GetSelectedNodes(ids.data());
    }
    return ids;
}

/** @brief The same for the wires. */
std::vector<int> SelectedWireIds()
{
    std::vector<int> ids(static_cast<std::size_t>(ImNodes::NumSelectedLinks()));
    if (!ids.empty())
    {
        ImNodes::GetSelectedLinks(ids.data());
    }
    return ids;
}

/**
 * @brief Whether the pointer is over the canvas just drawn. ImNodes::IsEditorHovered cannot tell:
 *        after EndNodeEditor it looks at the window around the canvas, which imnodes draws in a child.
 */
bool CanvasHovered()
{
    return ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows | ImGuiHoveredFlags_AllowWhenBlockedByActiveItem
        | ImGuiHoveredFlags_NoPopupHierarchy);
}

/** @brief Pushes the imnodes sizes and the font size of `zoom`; PopZoom undoes it. */
void PushZoom(float zoom)
{
    ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * zoom);
    ImNodesStyle const& style = ImNodes::GetStyle();
    for (ImNodesStyleVar const variable : ZoomedNodeSizes)
    {
        ImNodes::PushStyleVar(variable, NodeSize(style, variable) * zoom);
    }
    ImNodes::PushStyleVar(ImNodesStyleVar_NodePadding,
        ImVec2(style.NodePadding.x * zoom, style.NodePadding.y * zoom));
}

void PopZoom()
{
    ImNodes::PopStyleVar(static_cast<int>(ZoomedNodeSizes.size()) + 1);
    ImGui::PopFont();
}

/** @brief Distance from `point` to the segment from `start` to `end`. */
float DistanceToSegment(ImVec2 point, ImVec2 start, ImVec2 end) noexcept
{
    ImVec2 const along(end.x - start.x, end.y - start.y);
    float const lengthSquared = along.x * along.x + along.y * along.y;
    float position = 0.F;
    if (lengthSquared > 0.F)
    {
        position = std::clamp(((point.x - start.x) * along.x + (point.y - start.y) * along.y) / lengthSquared, 0.F, 1.F);
    }
    float const x = start.x + along.x * position - point.x;
    float const y = start.y + along.y * position - point.y;
    return std::sqrt(x * x + y * y);
}

/**
 * @brief Distance from `point` to the wire drawn from `start` to `end`. imnodes draws a wire
 *        as a cubic curve whose control points are a quarter of its length away, horizontally.
 */
float DistanceToWire(ImVec2 point, ImVec2 start, ImVec2 end) noexcept
{
    float const length = std::sqrt((end.x - start.x) * (end.x - start.x) + (end.y - start.y) * (end.y - start.y));
    ImVec2 const first(start.x + 0.25F * length, start.y);
    ImVec2 const second(end.x - 0.25F * length, end.y);
    float nearest = std::numeric_limits<float>::max();
    ImVec2 previous = start;
    for (int step = 1; step <= WireSegments; ++step)
    {
        float const t = static_cast<float>(step) / static_cast<float>(WireSegments);
        float const u = 1.F - t;
        ImVec2 const current(u * u * u * start.x + 3.F * u * u * t * first.x + 3.F * u * t * t * second.x + t * t * t * end.x,
            u * u * u * start.y + 3.F * u * u * t * first.y + 3.F * u * t * t * second.y + t * t * t * end.y);
        nearest = std::min(nearest, DistanceToSegment(point, previous, current));
        previous = current;
    }
    return nearest;
}

/** @brief Whether the last validation knows the output of `node` as a set (a select reads what it gives). */
bool GivesASet(editor::Validation const& validation, Network network, std::string const& node)
{
    auto const& shapes = network == Network::Critic ? validation.criticShapes : validation.actorShapes;
    auto const shape = shapes.find(node);
    return network != Network::Observers && shape != shapes.end() && shape->second.kind == graph::SignalKind::Set;
}

/** @brief A component port declared [capacity, n]. */
bool IsComponentSetPort(component::ComponentRef const* component, std::string const& port) noexcept
{
    if (component == nullptr)
    {
        return false;
    }
    for (component::PortSpec const& spec : component->manifest->ports)
    {
        if (spec.name == port)
        {
            return spec.shape.size() == 2;
        }
    }
    return false;
}

/** @brief Ports that receive a set: drawn as squares, in another colour. */
bool IsSetPort(schema::BlockType type, std::string const& port) noexcept
{
    switch (type)
    {
    case schema::BlockType::EntityEncoder:
    case schema::BlockType::MaskedPool:
    case schema::BlockType::ConcatSets:
    case schema::BlockType::SetAttention: // block of blocks_extra.hpp
        return true;
    case schema::BlockType::MaskedAttention:
        return port == "set";
    default:
        break;
    }
    return false;
}

} // namespace

GraphCanvas::GraphCanvas(GraphEdits& edits) : edits_(edits)
{
    for (ImNodesEditorContext*& context : contexts_)
    {
        context = ImNodes::EditorContextCreate();
    }
    // Ctrl+click on a wire detaches it (then it is removed, see HandleWiring).
    ImNodes::GetIO().LinkDetachWithModifierClick.Modifier = &ImGui::GetIO().KeyCtrl;
    // Shift and a drag move the canvas as the middle button does: a touchpad has none.
    ImNodes::GetIO().EmulateThreeButtonMouse.Modifier = &ImGui::GetIO().KeyShift;
}

GraphCanvas::~GraphCanvas()
{
    for (ImNodesEditorContext* context : contexts_)
    {
        ImNodes::EditorContextFree(context);
    }
}

void GraphCanvas::Draw()
{
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    float const zoom = zoom_[networkIndex];
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    origin_ = origin;
    size_ = ImGui::GetContentRegionAvail();
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    PushZoom(zoom);
    ImNodes::BeginNodeEditor();
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    if (positionsStale_[networkIndex])
    {
        settledFrames_[networkIndex] = 0;
        // The document keeps positions at 100 %; imnodes draws them at the zoom.
        for (std::size_t index = 0; index < network.nodes.size(); ++index)
        {
            editor::Position const position = network.nodes[index].position;
            ImNodes::SetNodeGridSpacePos(static_cast<int>(index) + 1, ImVec2(position.x * zoom, position.y * zoom));
        }
        positionsStale_[networkIndex] = false;
    }
    pins_.inputs.clear();
    pins_.outputs.assign(network.nodes.size(), ImVec2());
    pins_.titles.assign(network.nodes.size(), ImVec2());
    for (std::size_t index = 0; index < network.nodes.size(); ++index)
    {
        DrawNode(index);
    }
    for (std::size_t edge = 0; edge < network.edges.size(); ++edge)
    {
        editor::EditorEdge const& wire = network.edges[edge];
        auto const source = std::find_if(network.nodes.begin(), network.nodes.end(),
            [&wire](editor::EditorNode const& node) { return node.name == wire.source; });
        std::string const port = wire.port.empty() ? "in" : wire.port;
        auto const target = std::find_if(pins_.inputs.begin(), pins_.inputs.end(), [&](PinMap::Input const& pin) {
            return network.nodes[pin.node].name == wire.target && pin.port == port;
        });
        if (source == network.nodes.end() || target == pins_.inputs.end())
        {
            continue; // A wire to a missing node or port: reported by the validation, not drawable.
        }
        bool const faulty = edits_.LastValidation().network == edits_.ShownNetwork() && edits_.LastValidation().edge == edge;
        if (faulty)
        {
            ImNodes::PushColorStyle(ImNodesCol_Link, ImGui::GetColorU32(FaultText()));
        }
        ImNodes::Link(static_cast<int>(edge),
            OutputPinBase + static_cast<int>(source - network.nodes.begin()),
            InputPinBase + static_cast<int>(target - pins_.inputs.begin()));
        if (faulty)
        {
            ImNodes::PopColorStyle();
        }
    }
    ImNodes::MiniMap(MiniMapShare, ImNodesMiniMapLocation_BottomRight);
    ImNodes::EndNodeEditor();
    // The canvas is a child window of imnodes: the wheel over it zooms and must not scroll the page.
    ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
    PopZoom();
    ++settledFrames_[networkIndex];
    MeasureNodes(settledFrames_[networkIndex] > SettlingFrames);
    ApplyPendingFit();
    RevealNode();

    float const wheel = ImGui::GetIO().MouseWheel;
    if (CanvasHovered() && wheel != 0.F)
    {
        ImVec2 const mouse = ImGui::GetMousePos();
        ZoomAbout(std::pow(CanvasZoomStep, wheel), ImVec2(mouse.x - origin.x, mouse.y - origin.y));
    }
    RestoreSelection();
    ApplySelectionRequests();
    RememberSelection();
    HandleNodeClicks();
    if (!edits_.ReadOnly())
    {
        TrackDrags();
        HandleWiring();
        HandleDeletion();
    }
}

void GraphCanvas::DrawNode(std::size_t index)
{
    editor::EditorNode const& node = edits_.Document().At(edits_.ShownNetwork()).nodes[index];
    editor::BlockInfo const* const info = editor::FindBlock(node.type);
    bool const faulty = edits_.LastValidation().network == edits_.ShownNetwork() && edits_.LastValidation().node == node.name;
    if (faulty)
    {
        ImNodes::PushColorStyle(ImNodesCol_TitleBar, FaultColor);
        ImNodes::PushColorStyle(ImNodesCol_TitleBarHovered, FaultHoveredColor);
        ImNodes::PushColorStyle(ImNodesCol_TitleBarSelected, FaultHoveredColor);
    }
    ImNodes::SetNodeDraggable(static_cast<int>(index) + 1, !edits_.ReadOnly());
    ImNodes::BeginNode(static_cast<int>(index) + 1);
    ImNodes::BeginNodeTitleBar();
    ImGui::TextUnformatted(node.name.c_str());
    component::ComponentRef const* const component = info == nullptr ? edits_.FindComponent(node.type) : nullptr;
    // Muted text cannot be read on the amber of a fault.
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(faulty ? ImGuiCol_Text : ImGuiCol_TextDisabled));
    if (info != nullptr)
    {
        ImGui::TextUnformatted(info->title);
    }
    else if (component != nullptr)
    {
        ImGui::Text("component %s", component->Id().c_str());
    }
    else
    {
        ImGui::Text("unknown: %s", node.type.c_str());
    }
    ImGui::PopStyleColor();
    ImNodes::EndNodeTitleBar();
    pins_.titles[index] = ItemCenter();

    std::size_t const firstInput = pins_.inputs.size();
    for (std::string const& port : InputPortsOf(edits_, node))
    {
        int const pin = InputPinBase + static_cast<int>(pins_.inputs.size());
        pins_.inputs.push_back({index, port, ImVec2()});
        // A set of entities is told by the shape of its pin (a square), not by a color.
        bool const set = info == nullptr ? IsComponentSetPort(component, port)
            : info->type == schema::BlockType::Select ? GivesASet(edits_.LastValidation(), edits_.ShownNetwork(), node.name)
                                                      : IsSetPort(info->type, port);
        ImNodes::PushColorStyle(ImNodesCol_Pin, PinColor(pin, index));
        ImNodes::BeginInputAttribute(pin, set ? ImNodesPinShape_QuadFilled : ImNodesPinShape_CircleFilled);
        bool const faultyPort = faulty && edits_.LastValidation().field == port;
        std::string const label = PortLabel(node, port);
        if (faultyPort)
        {
            ImGui::TextColored(FaultText(), "%s", label.c_str());
        }
        else
        {
            ImGui::TextUnformatted(label.c_str());
        }
        ImNodes::EndInputAttribute();
        ImNodes::PopColorStyle();
        pins_.inputs.back().position.y = ItemCenter().y;
    }

    if (info != nullptr && info->type == schema::BlockType::Input)
    {
        std::string const from = node.parameters.value("from", "");
        ImGui::TextDisabled("%s", from.empty() ? "(choose a group)" : from.c_str());
    }
    if (IsDynamicRange(node))
    {
        ImGui::TextDisabled("%s", RangeModeLabel(node).c_str());
    }
    std::string const layout = LayoutText(edits_.LastValidation(), edits_.ShownNetwork(), node.name);
    if (!layout.empty())
    {
        ImGui::TextDisabled("%s", layout.c_str());
    }
    if (HasOutputPin(edits_.ShownNetwork(), info))
    {
        std::string const shape = OutputText(edits_.LastValidation(), edits_.ShownNetwork(), node);
        ImNodes::PushColorStyle(ImNodesCol_Pin, PinColor(OutputPinBase + static_cast<int>(index), index));
        ImNodes::BeginOutputAttribute(OutputPinBase + static_cast<int>(index));
        ImGui::Indent(OutputIndent * Zoom());
        ImGui::TextUnformatted(shape.empty() ? "out" : shape.c_str());
        ImGui::Unindent(OutputIndent * Zoom());
        ImNodes::EndOutputAttribute();
        ImNodes::PopColorStyle();
        pins_.outputs[index].y = ItemCenter().y;
    }
    else
    {
        std::string const shape = ShapeText(edits_.LastValidation(), edits_.ShownNetwork(), node.name);
        ImGui::TextDisabled("-> %s", shape.empty() ? "output" : shape.c_str());
    }
    if (faulty)
    {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + NodeTextWidth * Zoom());
        ImGui::TextColored(FaultText(), "%s", edits_.LastValidation().detail.c_str());
        ImGui::PopTextWrapPos();
    }
    ImNodes::EndNode();
    if (faulty)
    {
        ImNodes::PopColorStyle();
        ImNodes::PopColorStyle();
        ImNodes::PopColorStyle();
    }
    // imnodes draws the input pins on the left edge of the block and its output pin on the right edge.
    ImVec2 const corner = ImNodes::GetNodeScreenSpacePos(static_cast<int>(index) + 1);
    for (std::size_t input = firstInput; input < pins_.inputs.size(); ++input)
    {
        pins_.inputs[input].position.x = corner.x;
    }
    pins_.outputs[index].x = corner.x + ImNodes::GetNodeDimensions(static_cast<int>(index) + 1).x;
}

ImU32 GraphCanvas::PinColor(int pin, std::size_t node) const
{
    ImU32 const usual = ImGui::GetColorU32(PrimaryAccent);
    if (!wiring_ || pin == wiring_->pin)
    {
        return usual;
    }
    // A wire joins an output to an input of another block.
    bool const fromOutput = wiring_->pin >= OutputPinBase;
    bool const isOutput = pin >= OutputPinBase;
    bool const reachable = fromOutput != isOutput && node != wiring_->node;
    return reachable ? ImGui::GetColorU32(ImGuiCol_Text)
                     : ImGui::GetColorU32(ImVec4(PrimaryAccent.x, PrimaryAccent.y, PrimaryAccent.z, DimmedPin));
}

void GraphCanvas::HandleNodeClicks()
{
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    int hoveredNode = 0;
    if (ImNodes::IsNodeHovered(&hoveredNode) && static_cast<std::size_t>(hoveredNode - 1) < network.nodes.size())
    {
        std::string const name = network.nodes[static_cast<std::size_t>(hoveredNode - 1)].name;
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) toOpen_ = name;
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right))
        {
            menuNode_ = name;
            ImGui::OpenPopup(NodeMenu);
        }
    }
    // Once the button is up: the panel makes the canvas narrower, and a block still held would be dragged along with it.
    if (!toOpen_.empty() && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) edits_.OpenSettings(std::exchange(toOpen_, std::string()));
    if (!ImGui::BeginPopup(NodeMenu))
    {
        return;
    }
    if (ImGui::MenuItem("Settings"))
    {
        edits_.OpenSettings(menuNode_);
    }
    ImGui::BeginDisabled(edits_.ReadOnly());
    if (ImGui::MenuItem("Remove", "Del") || (!edits_.ReadOnly() && ImGui::IsKeyPressed(ImGuiKey_Delete, false)))
    {
        SelectNode(menuNode_);
        RemoveSelection();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndDisabled();
    ItemTooltip(edits_.Locked().c_str());
    ImGui::EndPopup();
}

void GraphCanvas::TrackDrags()
{
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && CanvasHovered())
    {
        edits_.BeginMove();
        dragging_ = true;
    }
    // imnodes owns the positions while the user drags; mirror them into the document, at 100 %.
    // After a zoom or a document change, imnodes still holds the old positions until the next
    // frame pushes them: mirroring them now would move every node.
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    float const zoom = zoom_[networkIndex];
    for (std::size_t index = 0; index < network.nodes.size() && !positionsStale_[networkIndex]; ++index)
    {
        ImVec2 const position = ImNodes::GetNodeGridSpacePos(static_cast<int>(index) + 1);
        editor::Position const stored = network.nodes[index].position;
        if (std::abs(position.x - stored.x * zoom) >= SmallestMove || std::abs(position.y - stored.y * zoom) >= SmallestMove)
        {
            edits_.MoveNode(network.nodes[index].name, {position.x / zoom, position.y / zoom});
        }
    }
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && dragging_)
    {
        edits_.EndMove();
        dragging_ = false;
    }
}

void GraphCanvas::HandleWiring()
{
    int start = 0;
    int end = 0;
    if (ImNodes::IsLinkCreated(&start, &end))
    {
        int const output = start >= OutputPinBase ? start : end;
        int const input = start >= OutputPinBase ? end : start;
        std::size_t const pin = static_cast<std::size_t>(input - InputPinBase);
        std::size_t const source = static_cast<std::size_t>(output - OutputPinBase);
        editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
        if (input >= InputPinBase && input < OutputPinBase && pin < pins_.inputs.size() && source < network.nodes.size())
        {
            std::string const sourceName = network.nodes[source].name;
            std::string const targetName = network.nodes[pins_.inputs[pin].node].name;
            std::string const port = StoredPort(pins_.inputs[pin].port);
            edits_.Apply("connected " + sourceName + Arrow + targetName,
                [&](editor::GraphDocument& graph) { graph.Connect(edits_.ShownNetwork(), sourceName, targetName, port); });
        }
    }
    int link = 0;
    if (ImNodes::IsLinkDestroyed(&link))
    {
        editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
        if (static_cast<std::size_t>(link) < network.edges.size())
        {
            editor::EditorEdge const wire = network.edges[static_cast<std::size_t>(link)];
            edits_.Apply("disconnected " + wire.source + Arrow + wire.target,
                [&](editor::GraphDocument& graph) { graph.Disconnect(edits_.ShownNetwork(), wire.target, wire.port); });
        }
    }
    // The pin a wire is dragged from, while the button is held: the other pins show whether it can end on them.
    int started = 0;
    if (ImNodes::IsLinkStarted(&started))
    {
        bool const fromOutput = started >= OutputPinBase;
        std::size_t const pin = static_cast<std::size_t>(started - (fromOutput ? OutputPinBase : InputPinBase));
        if (fromOutput || pin < pins_.inputs.size())
        {
            wiring_ = Wiring{started, fromOutput ? pin : pins_.inputs[pin].node};
        }
    }
    if (wiring_ && !ImGui::IsMouseDown(ImGuiMouseButton_Left))
    {
        wiring_.reset();
    }
}

void GraphCanvas::HandleDeletion()
{
    // Wherever the last click was: a block dropped from the panel is selected and the panel still has the focus.
    // A menu or a question open over the page keeps the key.
    bool const typing = ImGui::GetIO().WantTextInput;
    bool const focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows | ImGuiFocusedFlags_NoPopupHierarchy);
    if (typing || !focused || !ImGui::IsKeyPressed(ImGuiKey_Delete))
    {
        return;
    }
    RemoveSelection();
}

void GraphCanvas::RestoreSelection()
{
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    if (!std::exchange(selectionStale_[networkIndex], false))
    {
        return;
    }
    // The change may have moved the ranks by which imnodes knows blocks and wires. In the order they were
    // selected: a drag that has begun keeps the distances between them in that order.
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    Selection const& kept = selected_[networkIndex];
    std::vector<int> nodes;
    for (std::string const& name : kept.nodes)
    {
        editor::EditorNode const* const node = FindNode(name);
        if (node != nullptr)
        {
            nodes.push_back(static_cast<int>(node - network.nodes.data()) + 1);
        }
    }
    std::vector<int> wires;
    for (editor::EditorEdge const& wire : kept.wires)
    {
        std::optional<std::size_t> const edge = FindWire(wire);
        ImVec2 start;
        ImVec2 end;
        if (edge && WireEnds(*edge, start, end))
        {
            wires.push_back(static_cast<int>(*edge));
        }
    }
    if (nodes == SelectedNodeIds() && wires == SelectedWireIds())
    {
        return;
    }
    ImNodes::ClearNodeSelection();
    ImNodes::ClearLinkSelection();
    std::for_each(nodes.begin(), nodes.end(), [](int id) { ImNodes::SelectNode(id); });
    std::for_each(wires.begin(), wires.end(), [](int id) { ImNodes::SelectLink(id); });
}

void GraphCanvas::RememberSelection()
{
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    Selection& kept = selected_[NetworkIndex(edits_.ShownNetwork())];
    kept.nodes.clear();
    kept.wires.clear();
    for (int const id : SelectedNodeIds())
    {
        if (static_cast<std::size_t>(id - 1) < network.nodes.size())
        {
            kept.nodes.push_back(network.nodes[static_cast<std::size_t>(id - 1)].name);
        }
    }
    for (int const id : SelectedWireIds())
    {
        if (static_cast<std::size_t>(id) < network.edges.size())
        {
            kept.wires.push_back(network.edges[static_cast<std::size_t>(id)]);
        }
    }
}

void GraphCanvas::ApplySelectionRequests()
{
    // imnodes knows a block or a wire once it has drawn it: a selection asked before waits for this frame.
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    if (nodeSelectRequest_)
    {
        auto const node = std::find_if(network.nodes.begin(), network.nodes.end(),
            [this](editor::EditorNode const& candidate) { return candidate.name == *nodeSelectRequest_; });
        if (node != network.nodes.end())
        {
            ImNodes::ClearNodeSelection();
            ImNodes::ClearLinkSelection();
            ImNodes::SelectNode(static_cast<int>(node - network.nodes.begin()) + 1);
        }
        nodeSelectRequest_.reset();
    }
    if (wireSelectRequest_)
    {
        ImVec2 start;
        ImVec2 end;
        if (WireEnds(*wireSelectRequest_, start, end))
        {
            ImNodes::ClearNodeSelection();
            ImNodes::ClearLinkSelection();
            ImNodes::SelectLink(static_cast<int>(*wireSelectRequest_));
        }
        wireSelectRequest_.reset();
    }
}

std::optional<std::size_t> GraphCanvas::FindWire(editor::EditorEdge const& wire) const
{
    std::vector<editor::EditorEdge> const& edges = edits_.Document().At(edits_.ShownNetwork()).edges;
    auto const found = std::find_if(edges.begin(), edges.end(), [&wire](editor::EditorEdge const& edge) {
        return edge.source == wire.source && edge.target == wire.target && edge.port == wire.port;
    });
    return found == edges.end() ? std::nullopt : std::optional<std::size_t>(found - edges.begin());
}

bool GraphCanvas::HasSelection() const
{
    if (nodeSelectRequest_ || wireSelectRequest_)
    {
        return true;
    }
    Selection const& selected = selected_[NetworkIndex(edits_.ShownNetwork())];
    return !selected.nodes.empty() || !selected.wires.empty();
}

void GraphCanvas::SelectNode(std::string name)
{
    nodeSelectRequest_ = std::move(name);
    wireSelectRequest_.reset();
}

void GraphCanvas::SelectWire(std::size_t edge)
{
    nodeSelectRequest_.reset();
    wireSelectRequest_ = edge;
}

void GraphCanvas::RemoveSelection()
{
    if (edits_.ReadOnly())
    {
        return;
    }
    ImNodes::EditorContextSet(contexts_[NetworkIndex(edits_.ShownNetwork())]);
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    std::vector<editor::EditorEdge> wires;
    std::vector<std::string> names;
    if (nodeSelectRequest_ || wireSelectRequest_)
    {
        // A selection asked through this class and not drawn yet is the selection: it replaces the one of the canvas.
        if (nodeSelectRequest_ && FindNode(*nodeSelectRequest_) != nullptr)
        {
            names.push_back(*nodeSelectRequest_);
        }
        if (wireSelectRequest_ && *wireSelectRequest_ < network.edges.size())
        {
            wires.push_back(network.edges[*wireSelectRequest_]);
        }
    }
    else
    {
        // By name: the document may have changed since the canvas was drawn.
        Selection const& selected = selected_[NetworkIndex(edits_.ShownNetwork())];
        std::copy_if(selected.wires.begin(), selected.wires.end(), std::back_inserter(wires),
            [this](editor::EditorEdge const& wire) { return FindWire(wire).has_value(); });
        std::copy_if(selected.nodes.begin(), selected.nodes.end(), std::back_inserter(names),
            [this](std::string const& name) { return FindNode(name) != nullptr; });
    }
    ImNodes::ClearLinkSelection();
    ImNodes::ClearNodeSelection();
    selected_[NetworkIndex(edits_.ShownNetwork())] = {};
    nodeSelectRequest_.reset();
    wireSelectRequest_.reset();
    if (wires.empty() && names.empty())
    {
        return;
    }
    std::string description;
    if (names.size() == 1 && wires.empty())
    {
        description = "removed " + names.front();
    }
    else if (names.empty() && wires.size() == 1)
    {
        description = "disconnected " + wires.front().source + Arrow + wires.front().target;
    }
    else
    {
        description = "removed " + editor::CountText(names.size(), "block") + " and " + editor::CountText(wires.size(), "wire");
    }
    // A block goes with its wires (RemoveNode); the whole selection is one undo step.
    edits_.Apply(std::move(description), [&](editor::GraphDocument& graph) {
        graph.Grouped([&]() {
            for (editor::EditorEdge const& wire : wires)
            {
                graph.Disconnect(edits_.ShownNetwork(), wire.target, wire.port);
            }
            for (std::string const& name : names)
            {
                graph.RemoveNode(edits_.ShownNetwork(), name);
            }
        });
    });
}

bool GraphCanvas::WireEnds(std::size_t edge, ImVec2& start, ImVec2& end) const
{
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    if (edge >= network.edges.size())
    {
        return false;
    }
    editor::EditorEdge const& wire = network.edges[edge];
    std::string const port = wire.port.empty() ? "in" : wire.port;
    auto const source = std::find_if(network.nodes.begin(), network.nodes.end(),
        [&wire](editor::EditorNode const& node) { return node.name == wire.source; });
    auto const target = std::find_if(pins_.inputs.begin(), pins_.inputs.end(), [&](PinMap::Input const& pin) {
        return pin.node < network.nodes.size() && network.nodes[pin.node].name == wire.target && pin.port == port;
    });
    std::size_t const sourceIndex = static_cast<std::size_t>(source - network.nodes.begin());
    if (source == network.nodes.end() || target == pins_.inputs.end() || sourceIndex >= pins_.outputs.size())
    {
        return false; // Not drawn: a wire to a missing block or port, or a frame not drawn yet.
    }
    start = pins_.outputs[sourceIndex];
    end = target->position;
    return true;
}

std::optional<std::size_t> GraphCanvas::WireAt(ImVec2 canvasPoint) const
{
    ImVec2 const screenPoint(origin_.x + canvasPoint.x, origin_.y + canvasPoint.y);
    std::optional<std::size_t> nearest;
    float nearestDistance = WireReach;
    for (std::size_t edge = 0; edge < edits_.Document().At(edits_.ShownNetwork()).edges.size(); ++edge)
    {
        ImVec2 start;
        ImVec2 end;
        if (!WireEnds(edge, start, end))
        {
            continue;
        }
        float const distance = DistanceToWire(screenPoint, start, end);
        if (distance <= nearestDistance)
        {
            nearestDistance = distance;
            nearest = edge;
        }
    }
    return nearest;
}

ImVec2 GraphCanvas::WireMiddle(std::size_t edge) const
{
    ImVec2 start;
    ImVec2 end;
    if (!WireEnds(edge, start, end))
    {
        return ImVec2();
    }
    // The curve of a wire is symmetric: its middle is the middle of its ends.
    return ImVec2((start.x + end.x) * 0.5F - origin_.x, (start.y + end.y) * 0.5F - origin_.y);
}

ImVec2 GraphCanvas::NodeCenter(std::string const& name) const
{
    editor::NetworkDocument const& network = edits_.Document().At(edits_.ShownNetwork());
    for (std::size_t index = 0; index < network.nodes.size() && index < pins_.titles.size(); ++index)
    {
        if (network.nodes[index].name == name)
        {
            return pins_.titles[index];
        }
    }
    return ImVec2();
}

void GraphCanvas::ZoomAbout(float factor, ImVec2 pivot)
{
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    float const before = zoom_[networkIndex];
    float const after = std::clamp(before * factor, MinimumZoom, MaximumZoom);
    if (after == before)
    {
        return;
    }
    // Keep the point under `pivot` (canvas coordinates) in place while the scale changes.
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    ImVec2 const panning = ImNodes::EditorContextGetPanning();
    float const ratio = after / before;
    ImNodes::EditorContextResetPanning(
        ImVec2(pivot.x - (pivot.x - panning.x) * ratio, pivot.y - (pivot.y - panning.y) * ratio));
    zoom_[networkIndex] = after;
    positionsStale_[networkIndex] = true;
}

void GraphCanvas::MeasureNodes(bool settled)
{
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    if (!settled)
    {
        // Nodes just moved or created are not measured right for a couple of frames.
        extents_[networkIndex].known = false;
        return;
    }
    float const zoom = zoom_[networkIndex];
    std::size_t const count = edits_.Document().At(edits_.ShownNetwork()).nodes.size();
    Extent extent;
    for (std::size_t index = 0; index < count; ++index)
    {
        int const id = static_cast<int>(index) + 1;
        ImVec2 const position = ImNodes::GetNodeGridSpacePos(id);
        ImVec2 const size = ImNodes::GetNodeDimensions(id);
        ImVec2 const minimum(position.x / zoom, position.y / zoom);
        ImVec2 const maximum((position.x + size.x) / zoom, (position.y + size.y) / zoom);
        if (!extent.known)
        {
            extent = {minimum, maximum, true};
            continue;
        }
        extent.minimum = ImVec2(std::min(extent.minimum.x, minimum.x), std::min(extent.minimum.y, minimum.y));
        extent.maximum = ImVec2(std::max(extent.maximum.x, maximum.x), std::max(extent.maximum.y, maximum.y));
    }
    extents_[networkIndex] = extent;
}

void GraphCanvas::Fit()
{
    fitPending_[NetworkIndex(edits_.ShownNetwork())] = true;
    fitAsked_[NetworkIndex(edits_.ShownNetwork())] = true;
}

/**
 * @brief Picks the largest zoom (up to 100 %) that shows every node, then pans the network to the top left.
 *        When the network is opened the zoom stays readable, even if that leaves its end out of view.
 * @details Runs after a frame, once imnodes knows the node sizes of the network shown.
 */
void GraphCanvas::ApplyPendingFit()
{
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    Extent const& extent = extents_[networkIndex];
    if (!fitPending_[networkIndex])
    {
        return;
    }
    if (edits_.Document().At(edits_.ShownNetwork()).nodes.empty())
    {
        fitPending_[networkIndex] = false; // Nothing to fit.
        return;
    }
    if (!extent.known || size_.x <= 2.F * FitMargin
        || size_.y <= 2.F * FitMargin)
    {
        return;
    }
    fitPending_[networkIndex] = false;
    float const width = std::max(extent.maximum.x - extent.minimum.x, 1.F);
    float const height = std::max(extent.maximum.y - extent.minimum.y, 1.F);
    float const fitted = std::min((size_.x - 2.F * FitMargin) / width, (size_.y - 2.F * FitMargin) / height);
    float const zoom = std::clamp(fitted, std::exchange(fitAsked_[networkIndex], false) ? MinimumZoom : SmallestOpeningZoom, 1.F);
    zoom_[networkIndex] = zoom;
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    ImNodes::EditorContextResetPanning(
        ImVec2(FitMargin - extent.minimum.x * zoom, FitMargin - extent.minimum.y * zoom));
    positionsStale_[networkIndex] = true;
}

void GraphCanvas::RevealNode()
{
    if (toReveal_.empty()) return;
    std::vector<editor::EditorNode> const& nodes = edits_.Document().At(edits_.ShownNetwork()).nodes;
    std::string const name = std::exchange(toReveal_, std::string());
    auto const node = std::find_if(nodes.begin(), nodes.end(), [&name](editor::EditorNode const& candidate) { return candidate.name == name; });
    if (node == nodes.end()) return;
    int const id = static_cast<int>(node - nodes.begin()) + 1;
    float const left = ImNodes::GetNodeScreenSpacePos(id).x - origin_.x;
    float const hidden = left + ImNodes::GetNodeDimensions(id).x + FitMargin - size_.x;
    // Its start stays in view when the canvas is narrower than the block.
    float const shift = std::min(hidden, left - FitMargin);
    if (shift <= 0.F) return;
    ImVec2 const panning = ImNodes::EditorContextGetPanning();
    ImNodes::EditorContextResetPanning(ImVec2(panning.x - shift, panning.y));
}

float GraphCanvas::Zoom() const noexcept
{
    return zoom_[NetworkIndex(edits_.ShownNetwork())];
}

void GraphCanvas::ZoomAboutMiddle(float factor)
{
    ZoomAbout(factor, Middle());
}

ImVec2 GraphCanvas::Middle() const noexcept
{
    return ImVec2(size_.x * 0.5F, size_.y * 0.5F);
}

editor::Position GraphCanvas::GraphPosition(ImVec2 canvasPoint) const
{
    int const networkIndex = NetworkIndex(edits_.ShownNetwork());
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    ImVec2 const panning = ImNodes::EditorContextGetPanning();
    float const zoom = zoom_[networkIndex];
    return {(canvasPoint.x - panning.x) / zoom, (canvasPoint.y - panning.y) / zoom};
}

void GraphCanvas::DocumentChanged()
{
    positionsStale_ = {true, true, true};
    selectionStale_ = {true, true, true};
}

void GraphCanvas::ForgetRequests()
{
    nodeSelectRequest_.reset();
    wireSelectRequest_.reset();
}

void GraphCanvas::FollowRename(Network network, std::string const& from, std::string const& to)
{
    Selection& selected = selected_[NetworkIndex(network)];
    std::replace(selected.nodes.begin(), selected.nodes.end(), from, to);
    for (editor::EditorEdge& wire : selected.wires)
    {
        if (wire.source == from) wire.source = to;
        if (wire.target == from) wire.target = to;
    }
}

} // namespace ppokit::studio
