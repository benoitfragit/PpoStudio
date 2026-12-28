// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/graph_editor_view.cpp
 * @brief Drawing and gesture handling of the block graph editor (ImGui + imnodes).
 *
 * imnodes identifies nodes and pins by integers. They are rebuilt every frame from the
 * document: node i has id i + 1, its output pin OutputPinBase + i, and the k-th input pin
 * drawn this frame InputPinBase + k (PinMap tells which node and port it is). Wire j of
 * the current network has id j. Nothing else is stored, so the view cannot drift from
 * the document after an undo.
 */
#include "graph_editor_view.hpp"

#include "episode_values_panel.hpp"
#include "file_dialogs.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/compute/frozen_policy.hpp"
#include "ppokit/editor/observation_graph.hpp"

#include <imgui.h>
#include <imnodes.h>

#include <algorithm>
#include <fstream>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::Network;

constexpr int InputPinBase = 100000;
constexpr int OutputPinBase = 200000;
/** @brief Width of the panel on the right of the canvas, in pixels at the studio font size. */
constexpr float PanelWidth = 280.F;
/** @brief Lines of text kept under the canvas: the status, the last message, the gestures. */
constexpr float StatusLines = 3.5F;
/** @brief Height of a block of the Blocks panel, and radius of its pins, in text lines. */
constexpr float MiniBlockLines = 2.F;
constexpr float MiniPinInLines = 0.2F;
/** @brief Shortest move of a block that counts, in pixels. */
constexpr float SmallestMove = 0.01F;
/** @brief Distance to a wire under which a point is on it, in pixels. */
constexpr float WireReach = 9.F;
/** @brief Segments used to follow the curve of a wire when looking for the one under a point. */
constexpr int WireSegments = 24;
/** @brief Opacity of the pins a dragged wire cannot end on. */
constexpr float DimmedPin = 0.25F;
/** @brief Drag-and-drop payload of a block of the panel: its position in the blocks offered. */
constexpr char BlockPayload[] = "PPOKIT_BLOCK";
/** @brief Identifier of the right-click menu of a block. */
constexpr char NodeMenu[] = "block-menu";
/** @brief Room kept right of a field of the panel for the name of its setting, in font sizes. */
constexpr float SettingNameInEms = 6.5F;
/** @brief Family of the blocks that come from component libraries. */
constexpr char CustomCategory[] = "Custom";
/** @brief The family of the signals of the game, first in the panel of the observation. */
constexpr char SignalCategory[] = "Signals";
/** @brief Width of the choice of a group of the observation, in font sizes. */
constexpr float GroupChoiceInEms = 11.F;
/** @brief Beyond, the observation opens on its first group: the whole would be too small to read. */
constexpr std::size_t ReadableNodes = 30;
/** @brief Arrow of a wire in the list of changes ("a → b"). */
constexpr char Arrow[] = " \xE2\x86\x92 ";
constexpr float NodeTextWidth = 190.F;
constexpr float OutputIndent = 40.F;
/** @brief Zoom range of the canvas and factor of one mouse-wheel notch. */
constexpr float MinimumZoom = 0.3F;
constexpr float MaximumZoom = 2.5F;
constexpr float ZoomStep = 1.12F;

/** @brief Free border around the network when it is fitted to the canvas, in pixels. */
constexpr float FitMargin = 30.F;
/** @brief Frames after a position change before node sizes are trusted (ImGui sizes new items late). */
constexpr int SettlingFrames = 2;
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
/** @brief Longest index accepted in a select block (guards the integer conversion). */
constexpr std::size_t MaximumIndexDigits = 6;
/** @brief Sizes a count field applies: a typing mistake cannot ask for gigabytes of weights. */
constexpr int MinimumCount = 1;
constexpr int MaximumCount = 4096;
/** @brief Largest value of the count fields that have no bound of their own (layers and width of a layer). */
constexpr int UnboundedCount = std::numeric_limits<int>::max();
/** @brief Steps of the - / + buttons of the count fields (click, Ctrl + click). */
constexpr int SizeStep = 1;
constexpr int SizeFastStep = 4;
constexpr int LayerStep = 1;
constexpr int WidthStep = 8;
constexpr int WidthFastStep = 32;
/** @brief How the real-number fields show their value. */
constexpr char const* MaskFillFormat = "%.10g";
constexpr char const* LogStdFormat = "%.3f";
/** @brief Text of the epsilon of a layer normalization, e.g. 1.0e-05. */
constexpr char const* EpsilonFormat = "%.1e";
/** @brief Longest text of a number shown by a field (a float written with "%.3f" has at most 43 characters). */
constexpr std::size_t NumberTextSize = 64;

/** @brief Title bar of a block the validation points at: a dark amber, readable under light text. */
constexpr ImU32 FaultColor = IM_COL32(122, 96, 48, 255);
constexpr ImU32 FaultHoveredColor = IM_COL32(146, 116, 60, 255);

/** @brief Text of a fault, in the amber of "to fix". */
ImVec4 FaultText() noexcept
{
    return HealthColor(editor::Health::Watch);
}

/** @brief Middle of the item just drawn, in screen pixels. */
ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/** @brief One sentence under a setting of the panel: what it does. */
void Explain(char const* text)
{
    ImGui::PushStyleColor(ImGuiCol_Text, FaintText);
    ImGui::TextWrapped("%s", text);
    ImGui::PopStyleColor();
}

/** @brief Whether `text` contains `part`, whatever the case of the letters. */
bool ContainsIgnoringCase(std::string const& text, std::string const& part)
{
    auto const sameLetter = [](char first, char second) {
        return std::tolower(static_cast<unsigned char>(first)) == std::tolower(static_cast<unsigned char>(second));
    };
    return std::search(text.begin(), text.end(), part.begin(), part.end(), sameLetter) != text.end();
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

char const* const Activations[] = {"tanh", "relu", "identity", "elu", "leaky_relu", "gelu", "sigmoid"};
char const* const PoolModes[] = {"mean", "max"};
char const* const ConvPaddings[] = {"none", "zero", "circular"};
char const* const GridPaddings[] = {"none", "zero", "circular_width"};
char const* const LogStdModes[] = {"parameter", "state"};

/** @brief A boolean parameter such as "keys"; false when absent or not a boolean. */
bool FlagParameter(editor::EditorNode const& node, char const* key)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_boolean() && found->get<bool>();
}

/** @brief A number parameter such as "log_std_min"; `fallback` when absent or not a number. */
float NumberParameter(editor::EditorNode const& node, char const* key, float fallback)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_number() ? found->get<float>() : fallback;
}

/** @brief A whole-number parameter such as "kernel"; `fallback` when absent or not an integer. */
int CountParameter(editor::EditorNode const& node, char const* key, int fallback)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_number_integer() ? found->get<int>() : fallback;
}

/** @brief Why a count typed in the field `label` cannot be applied, or nothing when it can. */
std::string CountRefusal(char const* label, int count, int maximum)
{
    if (count < MinimumCount)
    {
        return std::string(label) + ": at least " + std::to_string(MinimumCount);
    }
    if (count > maximum)
    {
        return std::string(label) + ": at most " + std::to_string(maximum);
    }
    return {};
}

/**
 * @brief Whether two values read the same in a field of printf format `format`. Typing back
 *        what a field shows is not an edit: Escape does it, and the field may show fewer
 *        digits than the node holds.
 */
bool ShowsTheSame(char const* format, double first, double second)
{
    std::array<char, NumberTextSize> firstText{};
    std::array<char, NumberTextSize> secondText{};
    std::snprintf(firstText.data(), firstText.size(), format, first);
    std::snprintf(secondText.data(), secondText.size(), format, second);
    return std::strcmp(firstText.data(), secondText.data()) == 0;
}

/** @brief A text parameter such as "share"; `fallback` when absent or not a string. */
std::string TextParameter(editor::EditorNode const& node, char const* key, char const* fallback)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_string() ? found->get<std::string>() : std::string(fallback);
}
/** @brief Default clamp of a state-dependent log-std, as the schema documents it. */
constexpr float DefaultLogStdMinimum = -20.F;
constexpr float DefaultLogStdMaximum = 2.F;

int NetworkIndex(Network network) noexcept
{
    return static_cast<int>(network);
}

/** @brief True when the palette offers `type` in `network`: observers only take input nodes. */
bool OffersBlock(Network network, schema::BlockType type) noexcept
{
    return network != Network::Observers || type == schema::BlockType::Input;
}

/** @brief True when the palette offers a component in `network`: observers in observers only. */
bool OffersComponent(Network network, component::ComponentRef const& component) noexcept
{
    return component.manifest->capabilities.observer == (network == Network::Observers);
}

/** @brief The family of an input of a drawing of compute.json: when it is read. */
char const* MomentCategory(std::string const& input)
{
    static std::map<std::string, char const*> const categories{{"after", "After the step"}, {"before", "Before the step"},
        {"action", "Decided by the policy"}, {"command", "Received by the game"}, {"previous", "Received at the step before"},
        {"episode", "Start of the episode"}, {"end", "End of the episode"}};
    std::size_t const dot = input.find('.');
    auto const found = categories.find(dot == std::string::npos ? std::string() : input.substr(0, dot));
    return found == categories.end() ? SignalCategory : found->second;
}

bool IsHead(schema::BlockType type) noexcept
{
    return type == schema::BlockType::GaussianHead || type == schema::BlockType::BernoulliHead
        || type == schema::BlockType::CategoricalHead || type == schema::BlockType::Value;
}

/**
 * @brief Whether a node draws an output pin: heads and observer components have none; in
 *        the observers canvas only input nodes feed others.
 */
bool HasOutputPin(Network network, editor::EditorNode const& node, editor::BlockInfo const* info) noexcept
{
    if (editor::IsComputation(network))
    {
        return !editor::IsGroup(node);
    }
    if (network == Network::Observers)
    {
        return info != nullptr && info->type == schema::BlockType::Input;
    }
    return info == nullptr || !IsHead(info->type);
}

/** @brief One line on what a component does with gradients, for its palette tooltip. */
char const* ComponentRole(component::Capabilities const& capabilities) noexcept
{
    if (capabilities.observer)
    {
        return "Observer: only watches the signals wired to it (for example to show the world).";
    }
    if (capabilities.trainable)
    {
        return "Trainable: PPOKit's optimizer updates its parameters.";
    }
    if (capabilities.differentiable)
    {
        return "Differentiable, no parameters.";
    }
    return "No gradient: place it before every trainable block.";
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

/** @brief Port as stored in a wire: the single port "in" is written without a name. */
std::string StoredPort(std::string const& port)
{
    return port == "in" ? std::string() : port;
}

std::string ShapeText(editor::Validation const& validation, Network network, std::string const& node)
{
    if (network == Network::Observers)
    {
        return {};
    }
    if (editor::IsComputation(network))
    {
        auto const& known = validation.ValuesOf(network);
        auto const values = known.find(node);
        if (values == known.end()) return {};
        std::string const count = std::to_string(values->second.size()) + (values->second.size() == 1 ? " value" : " values");
        auto const set = validation.SetsOf(network).find(node);
        return set == validation.SetsOf(network).end() ? count : std::to_string(set->second) + " x " + count;
    }
    auto const& shapes = network == Network::Actor ? validation.actorShapes : validation.criticShapes;
    auto const shape = shapes.find(node);
    return shape == shapes.end() ? std::string() : graph::Describe(shape->second);
}

/** @brief Whether the last validation knows the output of `node` as a set (a select reads what it gives). */
bool GivesASet(editor::Validation const& validation, Network network, std::string const& node)
{
    if (editor::IsComputation(network)) return validation.SetsOf(network).count(node) != 0;
    auto const& shapes = network == Network::Critic ? validation.criticShapes : validation.actorShapes;
    auto const shape = shapes.find(node);
    return network != Network::Observers && shape != shapes.end() && shape->second.kind == graph::SignalKind::Set;
}

/** @brief How to read the output of a node that lays it out ("8 filters x 36 positions"), or nothing. */
std::string LayoutText(editor::Validation const& validation, Network network, std::string const& node)
{
    if (network == Network::Observers || editor::IsComputation(network))
    {
        return {};
    }
    auto const& layouts = network == Network::Actor ? validation.actorLayouts : validation.criticLayouts;
    auto const layout = layouts.find(node);
    return layout == layouts.end() ? std::string() : layout->second;
}

/** @brief Parses "0, 1, 3" into indices; nullopt when a token is not a non-negative integer. */
std::optional<nlohmann::ordered_json> ParseIndices(char const* text)
{
    nlohmann::ordered_json indices = nlohmann::ordered_json::array();
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ','))
    {
        token.erase(0, token.find_first_not_of(" \t"));
        token.erase(token.find_last_not_of(" \t") + 1);
        if (token.empty() || token.size() > MaximumIndexDigits
            || token.find_first_not_of("0123456789") != std::string::npos)
        {
            return std::nullopt;
        }
        indices.push_back(std::stoul(token));
    }
    if (indices.empty())
    {
        return std::nullopt;
    }
    return indices;
}

std::string FormatIndices(nlohmann::ordered_json const& indices)
{
    std::string text;
    if (!indices.is_array())
    {
        return text;
    }
    for (auto const& index : indices)
    {
        text += (text.empty() ? "" : ", ") + index.dump();
    }
    return text;
}

template<std::size_t Size>
void CopyToBuffer(std::array<char, Size>& buffer, std::string const& text)
{
    std::snprintf(buffer.data(), buffer.size(), "%s", text.c_str());
}

} // namespace

namespace {

std::string ReadWholeFile(std::filesystem::path const& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        throw std::runtime_error("cannot open " + path.string());
    }
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

} // namespace

editor::GraphDocument OpenGraphDocument(std::filesystem::path const& graph, std::filesystem::path const& layout)
{
    std::string const graphText = std::filesystem::exists(graph) ? ReadWholeFile(graph)
                                                                 : std::string(R"({ "schema": "ppokit.graph/2" })");
    std::string const layoutText = std::filesystem::exists(layout) ? ReadWholeFile(layout) : std::string();
    editor::GraphDocument document = editor::GraphDocument::Open(graphText, layoutText);
    document.SetDirectory(std::filesystem::absolute(graph).parent_path());
    return document;
}

std::filesystem::path LayoutPathFor(std::filesystem::path const& graph)
{
    std::filesystem::path layout = graph;
    layout.replace_extension(".layout.json");
    return layout;
}

GraphEditorView::GraphEditorView(schema::TaskSchema task, editor::GraphDocument document, GraphFiles files)
    : game_(std::move(task)), task_(game_), document_(std::move(document)), files_(std::move(files))
{
    if (files_.layout.empty() && !files_.graph.empty())
    {
        files_.layout = LayoutPathFor(files_.graph);
    }
    if (document_.Directory().empty() && !files_.project.empty())
        document_.SetDirectory(std::filesystem::absolute(files_.project).parent_path());
    for (ImNodesEditorContext*& context : contexts_)
    {
        context = ImNodes::EditorContextCreate();
    }
    // Ctrl+click on a wire detaches it (then it is removed, see HandleWiring).
    ImNodes::GetIO().LinkDetachWithModifierClick.Modifier = &ImGui::GetIO().KeyCtrl;
    Revalidate();
    // The document as opened is the saved one: nothing is to save until it changes.
    savedGraph_ = document_.GraphJson();
    savedLayout_ = document_.LayoutJson();
    savedObservation_ = document_.ObservationJson(false);
    for (Network const network : {Network::Observation, Network::Rewards, Network::Actions})
    {
        auto const& computed = document_.At(network).nodes;
        auto const group = std::find_if(computed.begin(), computed.end(),
            [](editor::EditorNode const& node) {
                return node.type == editor::ComputedGroupType || node.type == editor::ComputedRewardType
                    || node.type == editor::ComputedCommandType;
            });
        if (computed.size() > ReadableNodes && group != computed.end()) shownGroups_[static_cast<std::size_t>(network)] = group->name;
    }
    onDisk_ = ReadFiles();
}

GraphEditorView::~GraphEditorView()
{
    for (ImNodesEditorContext* context : contexts_)
    {
        ImNodes::EditorContextFree(context);
    }
}

void GraphEditorView::Draw()
{
    RefreshLibraries();
    if (!policyDrop_) HandleShortcuts();
    DrawNetworkTabs();
    DrawToolbar();
    float const statusHeight = ImGui::GetTextLineHeightWithSpacing() * StatusLines;
    float const bodyHeight = std::max(100.F, ImGui::GetContentRegionAvail().y - statusHeight);
    bool const panel = CurrentPage() != nullptr;
    float const panelWidth = panel ? PanelWidth * ImGui::GetFontSize() / StudioFontSize + ImGui::GetStyle().ItemSpacing.x : 0.F;
    float const canvasWidth = std::max(100.F, ImGui::GetContentRegionAvail().x - panelWidth);
    ImGui::BeginChild("canvas", ImVec2(canvasWidth, bodyHeight), ImGuiChildFlags_None);
    DrawCanvas();
    ImGui::EndChild();
    // A block dragged from the panel is dropped on the canvas, or on one of its wires.
    if (!ReadOnly() && ImGui::BeginDragDropTarget())
    {
        if (ImGuiPayload const* const payload = ImGui::AcceptDragDropPayload(BlockPayload))
        {
            std::size_t const index = *static_cast<std::size_t const*>(payload->Data);
            std::vector<BlockOffer> const offers = Offers();
            if (index < offers.size())
            {
                ImVec2 const mouse = ImGui::GetMousePos();
                DropBlock(offers[index].title, ImVec2(mouse.x - canvasOrigin_.x, mouse.y - canvasOrigin_.y));
            }
        }
        ImGui::EndDragDropTarget();
    }
    if (panel)
    {
        ImGui::SameLine();
        BeginPanel("block-panel", ImVec2(0.F, bodyHeight));
        DrawPanel();
        EndPanel();
    }
    DrawStatus();
    if (policyDrop_) DrawPolicyDrop();
}

void GraphEditorView::DrawNetworkTabs()
{
    if (document_.HasObservation())
    {
        if (ToggleChip("Observation", network_ == Network::Observation, "What the networks see, from the signals of the game."))
        {
            ShowNetwork(Network::Observation);
        }
        ImGui::SameLine();
    }
    if (document_.OffersRewards())
    {
        if (ToggleChip("Rewards", network_ == Network::Rewards, "The points the agent learns from."))
        {
            ShowNetwork(Network::Rewards);
        }
        ImGui::SameLine();
    }
    else if (network_ == Network::Rewards)
    {
        ShowNetwork(Network::Observation); // Undone: nothing is left to show there.
    }
    if (document_.OffersActions())
    {
        if (ToggleChip("Actions", network_ == Network::Actions, "What the game receives, from what the policy decides: a filter, a limit, a mix."))
        {
            ShowNetwork(Network::Actions);
        }
        ImGui::SameLine();
    }
    else if (network_ == Network::Actions)
    {
        ShowNetwork(Network::Observation); // Undone, or the actions of the game changed.
    }
    if (ToggleChip("Actor", network_ == Network::Actor, "Policy network: reads the observation, ends in the action heads."))
    {
        ShowNetwork(Network::Actor);
    }
    ImGui::SameLine();
    if (ToggleChip("Critic", network_ == Network::Critic,
            "Value network: may also read the centralized critic input, ends in one value."))
    {
        ShowNetwork(Network::Critic);
    }
    ImGui::SameLine();
    if (ToggleChip("Observers", network_ == Network::Observers,
            "The visualiser that shows the game. It never changes the networks."))
    {
        ShowNetwork(Network::Observers);
    }
    ImGui::SameLine(0.F, ImGui::GetFontSize());
    DrawZoomControls();
    ImGui::SameLine(0.F, ImGui::GetFontSize());
    ImGui::AlignTextToFramePadding();
    std::filesystem::path const& file = editor::IsComputation(network_) ? files_.compute : files_.graph;
    ImGui::TextColored(MutedText, "%s", file.empty() ? "(unsaved graph)" : file.filename().string().c_str());
}

void GraphEditorView::DrawToolbar()
{
    bool const editable = !ReadOnly();
    ImGui::BeginDisabled(!editable);
    // Outlined in the accent while the Blocks panel it opens is shown.
    ImGui::PushStyleColor(ImGuiCol_Border, ShownPanel() == Panel::Blocks ? PrimaryAccent : FrameOutline);
    if (ImGui::Button("+ Add block"))
    {
        ToggleBlocksPanel();
    }
    ImGui::PopStyleColor();
    ImGui::EndDisabled();
    hotspots_.addBlock = ItemCenter();
    ItemTooltip("Show or hide the blocks to add. Drag one onto the graph, or onto a wire to insert it there.");
    ImGui::SameLine();
    ImGui::BeginDisabled(!editable || !HasSelection());
    if (ImGui::Button("Remove"))
    {
        RemoveSelection();
    }
    ImGui::EndDisabled();
    hotspots_.remove = ItemCenter();
    ItemTooltip("Remove the selected block and its connections (Del).");
    if (network_ == Network::Critic && (editor::IsTeamTask(task_) || !document_.TeamCritic().is_null()))
    {
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Border, ShownPanel() == Panel::Team ? PrimaryAccent : FrameOutline);
        if (ImGui::Button("Team critic")) ToggleTeamPanel();
        ImGui::PopStyleColor();
        hotspots_.teamCritic = ItemCenter();
        ItemTooltip("What this critic sees of the whole team.");
    }
    if (editor::IsComputation(network_))
    {
        ImGui::SameLine(0.F, ImGui::GetFontSize());
        DrawGroupChoice();
    }
    ImGui::SameLine(0.F, ImGui::GetFontSize());
    if (IconButton("undo", StudioIcon::Undo, "Undo (Ctrl+Z)", editable && document_.CanUndo()))
    {
        UndoChange();
    }
    ImGui::SameLine();
    if (IconButton("redo", StudioIcon::Redo, "Redo (Ctrl+Y)", editable && document_.CanRedo()))
    {
        RedoChange();
    }
    ImGui::SameLine();
    DrawSaveButton();
}

void GraphEditorView::DrawSaveButton()
{
    constexpr char Label[] = "Save";
    constexpr char Shortcut[] = "Ctrl+S";
    ImGuiStyle const& style = ImGui::GetStyle();
    float const dot = ImGui::GetFontSize() * 0.4F;
    float const gap = style.ItemInnerSpacing.x;
    // The dot keeps its place whether it is drawn or not: the button does not move when the network changes.
    float const width = style.FramePadding.x * 2.F + dot + gap + ImGui::CalcTextSize(Label).x + gap * 2.F
        + ImGui::CalcTextSize(Shortcut).x;
    float const available = ImGui::GetContentRegionAvail().x;
    if (available > width)
    {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + available - width);
    }
    bool const enabled = !ReadOnly() && !files_.graph.empty() && dirty_;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::BeginDisabled(!enabled);
    bool const pressed = ImGui::Button("##save", ImVec2(width, 0.F));
    ImGui::EndDisabled();
    hotspots_.save = ItemCenter();
    ItemTooltip(!dirty_ ? "Save the network and its layout (Ctrl+S). Nothing to save."
            : validation_.valid ? "Save the network and its layout (Ctrl+S). There are unsaved changes."
                                : "Save as a draft (Ctrl+S): this network cannot train until its problem is fixed.");
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    float x = corner.x + style.FramePadding.x;
    float const textY = corner.y + style.FramePadding.y;
    if (dirty_)
    {
        drawList.AddCircleFilled(ImVec2(x + dot * 0.5F, corner.y + ImGui::GetFrameHeight() * 0.5F), dot * 0.5F,
            ImGui::GetColorU32(HealthColor(editor::Health::Watch)));
    }
    x += dot + gap;
    drawList.AddText(ImVec2(x, textY), ImGui::GetColorU32(enabled ? ImGuiCol_Text : ImGuiCol_TextDisabled), Label);
    x += ImGui::CalcTextSize(Label).x + gap * 2.F;
    drawList.AddText(ImVec2(x, textY), ImGui::GetColorU32(FaintText), Shortcut);
    if (pressed)
    {
        SaveFromPage();
    }
}

void GraphEditorView::DrawZoomControls()
{
    if (IconButton("zoom-out", StudioIcon::ZoomOut, "Zoom out (mouse wheel down over the canvas)."))
    {
        ZoomCanvas(1.F / ZoomStep, ImVec2(0.F, 0.F));
    }
    ImGui::SameLine();
    char zoomLabel[16];
    std::snprintf(zoomLabel, sizeof zoomLabel, "%.0f %%", 100.F * Zoom());
    if (ImGui::Button(zoomLabel, ImVec2(ImGui::GetFontSize() * 4.F, 0.F)))
    {
        ZoomCanvas(1.F / Zoom(), ImVec2(0.F, 0.F));
    }
    ItemTooltip("Back to 100 %.");
    ImGui::SameLine();
    if (IconButton("zoom-in", StudioIcon::ZoomIn,
            "Zoom in (mouse wheel up over the canvas). Drag the background with the middle button to move."))
    {
        ZoomCanvas(ZoomStep, ImVec2(0.F, 0.F));
    }
    ImGui::SameLine();
    if (IconButton("fit", StudioIcon::Fit, "Show the whole network."))
    {
        FitCanvas();
    }
}

void GraphEditorView::DrawCanvas()
{
    int const networkIndex = NetworkIndex(network_);
    float const zoom = zoom_[networkIndex];
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    canvasOrigin_ = origin;
    canvasSize_ = ImGui::GetContentRegionAvail();
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    PushZoom(zoom);
    ImNodes::BeginNodeEditor();
    editor::NetworkDocument const& network = document_.At(network_);
    FindShown();
    if (positionsStale_[networkIndex])
    {
        settledFrames_[networkIndex] = 0;
        // The document keeps positions at 100 %; imnodes draws them at the zoom.
        for (std::size_t index = 0; index < network.nodes.size(); ++index)
        {
            editor::Position const position = network.nodes[index].position;
            if (Shown(index)) ImNodes::SetNodeGridSpacePos(static_cast<int>(index) + 1, ImVec2(position.x * zoom, position.y * zoom));
        }
        positionsStale_[networkIndex] = false;
    }
    pins_.inputs.clear();
    pins_.outputs.assign(network.nodes.size(), ImVec2());
    pins_.titles.assign(network.nodes.size(), ImVec2());
    for (std::size_t index = 0; index < network.nodes.size(); ++index)
    {
        if (Shown(index)) DrawNode(index);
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
        if (source == network.nodes.end() || target == pins_.inputs.end()
            || !Shown(static_cast<std::size_t>(source - network.nodes.begin())))
        {
            continue; // A wire to a missing node or port: reported by the validation, not drawable.
        }
        bool const faulty = validation_.network == network_ && validation_.edge == edge;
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
    ImNodes::MiniMap(0.15F, ImNodesMiniMapLocation_BottomRight);
    ImNodes::EndNodeEditor();
    // The canvas is a child window of imnodes: the wheel over it zooms and must not scroll the page.
    ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
    PopZoom();
    ++settledFrames_[networkIndex];
    MeasureNodes(settledFrames_[networkIndex] > SettlingFrames);
    ApplyPendingFit();

    float const wheel = ImGui::GetIO().MouseWheel;
    if (CanvasHovered() && wheel != 0.F)
    {
        ImVec2 const mouse = ImGui::GetMousePos();
        ZoomCanvas(std::pow(ZoomStep, wheel), ImVec2(mouse.x - origin.x, mouse.y - origin.y));
    }
    ApplySelectionRequests();
    HandleNodeClicks();
    if (!ReadOnly())
    {
        TrackDrags();
        HandleWiring();
        HandleDeletion();
    }
}

void GraphEditorView::FindShown()
{
    hidden_.clear();
    editor::NetworkDocument const& drawing = document_.At(network_);
    if (!editor::IsComputation(network_) || ShownGroup().empty()) return;
    if (FindNode(ShownGroup()) == nullptr)
    {
        // Renamed, removed or undone: everything is shown again.
        ShowGroup({});
        return;
    }
    std::set<std::string> elsewhere;
    for (editor::EditorNode const& node : drawing.nodes)
    {
        if (!editor::IsGroup(node) || node.name == ShownGroup()) continue;
        for (std::string& name : editor::NodesBehind(drawing, node.name)) elsewhere.insert(std::move(name));
    }
    // What feeds no group yet is being built: it stays in view.
    for (std::string const& name : editor::NodesBehind(drawing, ShownGroup())) elsewhere.erase(name);
    for (editor::EditorNode const& node : drawing.nodes) hidden_.push_back(elsewhere.count(node.name) != 0);
}

void GraphEditorView::ShowGroup(std::string group)
{
    if (group == ShownGroup() || !editor::IsComputation(network_)) return;
    int const index = NetworkIndex(network_);
    shownGroups_[static_cast<std::size_t>(index)] = std::move(group);
    positionsStale_[index] = true;
    fitPending_[index] = true;
    extents_[index].known = false;
    ImNodes::EditorContextSet(contexts_[index]);
    ImNodes::ClearNodeSelection();
    ImNodes::ClearLinkSelection();
}

void GraphEditorView::DrawGroupChoice()
{
    bool const rewards = network_ == Network::Rewards;
    bool const actions = network_ == Network::Actions;
    char const* const all = rewards ? "All rewards" : actions ? "All actions" : "All groups";
    std::string const shown = ShownGroup();
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * GroupChoiceInEms);
    if (ImGui::BeginCombo("##group", shown.empty() ? all : editor::GroupName(shown).c_str()))
    {
        if (ImGui::Selectable(all, shown.empty())) ShowGroup({});
        for (editor::EditorNode const& node : document_.At(network_).nodes)
        {
            if (editor::IsGroup(node) && ImGui::Selectable(editor::GroupName(node.name).c_str(), node.name == shown)) ShowGroup(node.name);
        }
        ImGui::EndCombo();
    }
    hotspots_.groupChoice = ItemCenter();
    ItemTooltip(rewards ? "Show one reward, with the blocks that compute it."
            : actions   ? "Show one action, with the blocks that compute it."
                        : "Show one group of the observation, with the blocks that compute it.");
}

void GraphEditorView::ApplySelectionRequests()
{
    // imnodes knows a block or a wire once it has drawn it: a selection asked before waits for this frame.
    editor::NetworkDocument const& network = document_.At(network_);
    if (nodeSelectRequest_)
    {
        auto const node = std::find_if(network.nodes.begin(), network.nodes.end(),
            [this](editor::EditorNode const& candidate) { return candidate.name == *nodeSelectRequest_; });
        if (node != network.nodes.end() && Shown(static_cast<std::size_t>(node - network.nodes.begin())))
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

void GraphEditorView::HandleNodeClicks()
{
    editor::NetworkDocument const& network = document_.At(network_);
    int hoveredNode = 0;
    if (ImNodes::IsNodeHovered(&hoveredNode) && static_cast<std::size_t>(hoveredNode - 1) < network.nodes.size())
    {
        std::string const name = network.nodes[static_cast<std::size_t>(hoveredNode - 1)].name;
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left))
        {
            OpenSettings(name);
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right))
        {
            menuNode_ = name;
            ImGui::OpenPopup(NodeMenu);
        }
    }
    if (!ImGui::BeginPopup(NodeMenu))
    {
        return;
    }
    if (ImGui::MenuItem("Settings"))
    {
        OpenSettings(menuNode_);
    }
    ImGui::BeginDisabled(ReadOnly());
    if (ImGui::MenuItem("Remove", "Del"))
    {
        SelectNode(menuNode_);
        RemoveSelection();
    }
    ImGui::EndDisabled();
    ImGui::EndPopup();
}

bool GraphEditorView::WireEnds(std::size_t edge, ImVec2& start, ImVec2& end) const
{
    editor::NetworkDocument const& network = document_.At(network_);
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
    if (source == network.nodes.end() || target == pins_.inputs.end() || sourceIndex >= pins_.outputs.size()
        || !Shown(sourceIndex))
    {
        return false; // Not drawn: a wire to a missing block or port, or a frame not drawn yet.
    }
    start = pins_.outputs[sourceIndex];
    end = target->position;
    return true;
}

std::optional<std::size_t> GraphEditorView::WireAt(ImVec2 screenPoint) const
{
    std::optional<std::size_t> nearest;
    float nearestDistance = WireReach;
    for (std::size_t edge = 0; edge < document_.At(network_).edges.size(); ++edge)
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

ImVec2 GraphEditorView::WireMiddle(std::size_t edge) const
{
    ImVec2 start;
    ImVec2 end;
    if (!WireEnds(edge, start, end))
    {
        return ImVec2();
    }
    // The curve of a wire is symmetric: its middle is the middle of its ends.
    return ImVec2((start.x + end.x) * 0.5F - canvasOrigin_.x, (start.y + end.y) * 0.5F - canvasOrigin_.y);
}

ImVec2 GraphEditorView::NodeCenter(std::string const& name) const
{
    editor::NetworkDocument const& network = document_.At(network_);
    for (std::size_t index = 0; index < network.nodes.size() && index < pins_.titles.size(); ++index)
    {
        if (network.nodes[index].name == name)
        {
            return pins_.titles[index];
        }
    }
    return ImVec2();
}

ImVec2 GraphEditorView::OutputCenter(std::string const& name) const
{
    editor::NetworkDocument const& network = document_.At(network_);
    for (std::size_t index = 0; index < network.nodes.size() && index < pins_.outputs.size(); ++index)
    {
        if (network.nodes[index].name == name) return pins_.outputs[index];
    }
    return ImVec2();
}

ImVec2 GraphEditorView::InputCenter(std::string const& name, std::string const& port) const
{
    editor::NetworkDocument const& network = document_.At(network_);
    for (PinMap::Input const& input : pins_.inputs)
    {
        if (input.port == port && input.node < network.nodes.size() && network.nodes[input.node].name == name) return input.position;
    }
    return ImVec2();
}

ImVec2 GraphEditorView::OfferCenter(std::string const& title) const
{
    for (auto const& [offered, center] : offerCenters_)
    {
        if (offered == title)
        {
            return center;
        }
    }
    return ImVec2();
}

editor::EditorNode const* GraphEditorView::FindNode(std::string const& name) const
{
    for (editor::EditorNode const& node : document_.At(network_).nodes)
    {
        if (node.name == name)
        {
            return &node;
        }
    }
    return nullptr;
}

ImU32 GraphEditorView::PinColor(int pin, std::size_t node) const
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

void GraphEditorView::ZoomCanvas(float factor, ImVec2 pivot)
{
    int const networkIndex = NetworkIndex(network_);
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

void GraphEditorView::MeasureNodes(bool settled)
{
    int const networkIndex = NetworkIndex(network_);
    if (!settled)
    {
        // Nodes just moved or created are not measured right for a couple of frames.
        extents_[networkIndex].known = false;
        return;
    }
    float const zoom = zoom_[networkIndex];
    std::size_t const count = document_.At(network_).nodes.size();
    Extent extent;
    for (std::size_t index = 0; index < count; ++index)
    {
        if (!Shown(index)) continue;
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

void GraphEditorView::FitCanvas()
{
    fitPending_[NetworkIndex(network_)] = true;
}

/**
 * @brief Picks the largest zoom (up to 100 %) that shows every node, then pans the network to the top left.
 * @details Runs after a frame, once imnodes knows the node sizes of the network shown.
 */
void GraphEditorView::ApplyPendingFit()
{
    int const networkIndex = NetworkIndex(network_);
    Extent const& extent = extents_[networkIndex];
    if (!fitPending_[networkIndex])
    {
        return;
    }
    if (document_.At(network_).nodes.empty())
    {
        fitPending_[networkIndex] = false; // Nothing to fit.
        return;
    }
    if (!extent.known || canvasSize_.x <= 2.F * FitMargin
        || canvasSize_.y <= 2.F * FitMargin)
    {
        return;
    }
    fitPending_[networkIndex] = false;
    float const width = std::max(extent.maximum.x - extent.minimum.x, 1.F);
    float const height = std::max(extent.maximum.y - extent.minimum.y, 1.F);
    float const fitted = std::min((canvasSize_.x - 2.F * FitMargin) / width, (canvasSize_.y - 2.F * FitMargin) / height);
    float const zoom = std::clamp(fitted, MinimumZoom, 1.F);
    zoom_[networkIndex] = zoom;
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    ImNodes::EditorContextResetPanning(
        ImVec2(FitMargin - extent.minimum.x * zoom, FitMargin - extent.minimum.y * zoom));
    positionsStale_[networkIndex] = true;
}

float GraphEditorView::Zoom() const noexcept
{
    return zoom_[NetworkIndex(network_)];
}

void GraphEditorView::DrawNode(std::size_t index)
{
    editor::EditorNode const& node = document_.At(network_).nodes[index];
    bool const observation = editor::IsComputation(network_);
    editor::BlockInfo const* const info = observation ? nullptr : editor::FindBlock(node.type);
    bool const faulty = validation_.network == network_ && validation_.node == node.name;
    if (faulty)
    {
        ImNodes::PushColorStyle(ImNodesCol_TitleBar, FaultColor);
        ImNodes::PushColorStyle(ImNodesCol_TitleBarHovered, FaultHoveredColor);
        ImNodes::PushColorStyle(ImNodesCol_TitleBarSelected, FaultHoveredColor);
    }
    ImNodes::SetNodeDraggable(static_cast<int>(index) + 1, !ReadOnly());
    ImNodes::BeginNode(static_cast<int>(index) + 1);
    ImNodes::BeginNodeTitleBar();
    ImGui::TextUnformatted(observation ? editor::GroupName(node.name).c_str() : node.name.c_str());
    component::ComponentRef const* const component = info == nullptr && !observation ? FindComponent(node.type) : nullptr;
    if (observation)
    {
        ImGui::TextDisabled("%s", ObservationTitle(node).c_str());
    }
    else if (info != nullptr)
    {
        ImGui::TextDisabled("%s", info->title);
    }
    else if (component != nullptr)
    {
        ImGui::TextDisabled("component %s", component->Id().c_str());
    }
    else
    {
        ImGui::TextDisabled("unknown: %s", node.type.c_str());
    }
    ImNodes::EndNodeTitleBar();
    pins_.titles[index] = ItemCenter();

    std::size_t const firstInput = pins_.inputs.size();
    for (std::string const& port : InputPortsOf(node))
    {
        int const pin = InputPinBase + static_cast<int>(pins_.inputs.size());
        pins_.inputs.push_back({index, port, ImVec2()});
        // A set of entities is told by the shape of its pin (a square), not by a color.
        bool const set = info == nullptr ? IsComponentSetPort(component, port)
            : info->type == schema::BlockType::Select ? GivesASet(validation_, network_, node.name)
                                                      : IsSetPort(info->type, port);
        ImNodes::PushColorStyle(ImNodesCol_Pin, PinColor(pin, index));
        ImNodes::BeginInputAttribute(pin, set ? ImNodesPinShape_QuadFilled : ImNodesPinShape_CircleFilled);
        bool const faultyPort = faulty && validation_.field == port;
        // A constant is read on the block, where a wire would bring a value.
        std::string const constant = observation ? editor::ShortConstantText(node, port) : std::string();
        std::string const label = constant.empty() ? port : port + " = " + constant;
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
    if (observation)
    {
        std::string const note = ObservationNote(node, game_);
        if (!note.empty()) ImGui::TextDisabled("%s", note.c_str());
        auto const values = values_.find(node.name);
        if (values != values_.end()) ImGui::TextColored(PrimaryAccent, "%s", ShortValues(values->second).c_str());
    }
    std::string const layout = LayoutText(validation_, network_, node.name);
    if (!layout.empty())
    {
        ImGui::TextDisabled("%s", layout.c_str());
    }
    if (HasOutputPin(network_, node, info))
    {
        std::string const shape = ShapeText(validation_, network_, node.name);
        ImNodes::PushColorStyle(ImNodesCol_Pin, PinColor(OutputPinBase + static_cast<int>(index), index));
        ImNodes::BeginOutputAttribute(OutputPinBase + static_cast<int>(index));
        ImGui::Indent(OutputIndent * Zoom());
        ImGui::TextUnformatted(shape.empty() ? "out" : shape.c_str());
        ImGui::Unindent(OutputIndent * Zoom());
        ImNodes::EndOutputAttribute();
        ImNodes::PopColorStyle();
        pins_.outputs[index].y = ItemCenter().y;
    }
    else if (!observation)
    {
        std::string const shape = ShapeText(validation_, network_, node.name);
        ImGui::TextDisabled("-> %s", shape.empty() ? "output" : shape.c_str());
    }
    if (faulty)
    {
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + NodeTextWidth * Zoom());
        ImGui::TextColored(FaultText(), "%s", validation_.detail.c_str());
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

void GraphEditorView::TrackDrags()
{
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left) && CanvasHovered())
    {
        document_.BeginMove();
        layoutAtDragStart_ = document_.LayoutJson();
        dragging_ = true;
    }
    // imnodes owns the positions while the user drags; mirror them into the document, at 100 %.
    // After a zoom or a document change, imnodes still holds the old positions until the next
    // frame pushes them: mirroring them now would move every node.
    int const networkIndex = NetworkIndex(network_);
    editor::NetworkDocument const& network = document_.At(network_);
    float const zoom = zoom_[networkIndex];
    for (std::size_t index = 0; index < network.nodes.size() && !positionsStale_[networkIndex]; ++index)
    {
        if (!Shown(index)) continue;
        ImVec2 const position = ImNodes::GetNodeGridSpacePos(static_cast<int>(index) + 1);
        editor::Position const stored = network.nodes[index].position;
        // A click alone moves a block by a rounding of its position: that is no move.
        if (std::abs(position.x - stored.x * zoom) > SmallestMove || std::abs(position.y - stored.y * zoom) > SmallestMove)
        {
            document_.MoveNode(network_, network.nodes[index].name, {position.x / zoom, position.y / zoom});
        }
    }
    if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) && dragging_)
    {
        bool const moved = document_.LayoutJson() != layoutAtDragStart_;
        document_.EndMove();
        dragging_ = false;
        if (moved)
        {
            changes_.emplace_back("moved blocks");
            undoneChanges_.clear();
            fileRemoved_ = false;
            RefreshDirty();
        }
    }
}

void GraphEditorView::HandleWiring()
{
    int start = 0;
    int end = 0;
    if (ImNodes::IsLinkCreated(&start, &end))
    {
        int const output = start >= OutputPinBase ? start : end;
        int const input = start >= OutputPinBase ? end : start;
        std::size_t const pin = static_cast<std::size_t>(input - InputPinBase);
        std::size_t const source = static_cast<std::size_t>(output - OutputPinBase);
        editor::NetworkDocument const& network = document_.At(network_);
        if (input >= InputPinBase && input < OutputPinBase && pin < pins_.inputs.size() && source < network.nodes.size())
        {
            std::string const sourceName = network.nodes[source].name;
            auto const& target = network.nodes[pins_.inputs[pin].node];
            std::string const targetName = target.name;
            // "in" may be the name of a policy's observation group.
            bool const policy = network_ == Network::Observation && target.type == schema::ComputeTypeName(schema::ComputeType::Policy);
            std::string const port = policy ? pins_.inputs[pin].port : StoredPort(pins_.inputs[pin].port);
            Apply("connected " + sourceName + Arrow + targetName,
                [&]() { document_.Connect(network_, sourceName, targetName, port); });
        }
    }
    int link = 0;
    if (ImNodes::IsLinkDestroyed(&link))
    {
        editor::NetworkDocument const& network = document_.At(network_);
        if (static_cast<std::size_t>(link) < network.edges.size())
        {
            editor::EditorEdge const wire = network.edges[static_cast<std::size_t>(link)];
            Apply("disconnected " + wire.source + Arrow + wire.target,
                [&]() { document_.Disconnect(network_, wire.target, wire.port); });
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

void GraphEditorView::HandleDeletion()
{
    bool const typing = ImGui::GetIO().WantTextInput;
    if (typing || !ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows) || !ImGui::IsKeyPressed(ImGuiKey_Delete))
    {
        return;
    }
    RemoveSelection();
}

bool GraphEditorView::HasSelection() const
{
    if (nodeSelectRequest_ || wireSelectRequest_)
    {
        return true;
    }
    ImNodes::EditorContextSet(contexts_[NetworkIndex(network_)]);
    return ImNodes::NumSelectedNodes() + ImNodes::NumSelectedLinks() > 0;
}

void GraphEditorView::SelectNode(std::string name)
{
    nodeSelectRequest_ = std::move(name);
    wireSelectRequest_.reset();
}

void GraphEditorView::SelectWire(std::size_t edge)
{
    nodeSelectRequest_.reset();
    wireSelectRequest_ = edge;
}

void GraphEditorView::RemoveSelection()
{
    if (ReadOnly())
    {
        return;
    }
    ImNodes::EditorContextSet(contexts_[NetworkIndex(network_)]);
    editor::NetworkDocument const& network = document_.At(network_);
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
        std::vector<int> links(static_cast<std::size_t>(ImNodes::NumSelectedLinks()));
        if (!links.empty())
        {
            ImNodes::GetSelectedLinks(links.data());
        }
        for (int const link : links)
        {
            if (static_cast<std::size_t>(link) < network.edges.size())
            {
                wires.push_back(network.edges[static_cast<std::size_t>(link)]);
            }
        }
        std::vector<int> nodes(static_cast<std::size_t>(ImNodes::NumSelectedNodes()));
        if (!nodes.empty())
        {
            ImNodes::GetSelectedNodes(nodes.data());
        }
        for (int const node : nodes)
        {
            if (static_cast<std::size_t>(node - 1) < network.nodes.size())
            {
                names.push_back(network.nodes[static_cast<std::size_t>(node - 1)].name);
            }
        }
    }
    ImNodes::ClearLinkSelection();
    ImNodes::ClearNodeSelection();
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
        description = "removed " + std::to_string(names.size()) + " block" + (names.size() == 1 ? "" : "s") + " and "
            + std::to_string(wires.size()) + " wire" + (wires.size() == 1 ? "" : "s");
    }
    // A block goes with its wires (RemoveNode); the whole selection is one undo step.
    Apply(std::move(description), [&]() {
        document_.Grouped([&]() {
            for (editor::EditorEdge const& wire : wires)
            {
                document_.Disconnect(network_, wire.target, wire.port);
            }
            for (std::string const& name : names)
            {
                document_.RemoveNode(network_, name);
            }
        });
    });
}

GraphEditorView::Panel GraphEditorView::ShownPanel() const noexcept
{
    return pages_.empty() ? Panel::None : pages_.back().kind;
}

std::string GraphEditorView::SettingsNode() const
{
    return ShownPanel() == Panel::Settings ? pages_.back().node : std::string();
}

void GraphEditorView::ShowNetwork(editor::Network network)
{
    if (network == network_)
    {
        return;
    }
    CommitPendingNumber();
    network_ = network;
    nodeSelectRequest_.reset();
    wireSelectRequest_.reset();
    // What is shown belongs to the network left: the panel returns to the Blocks, or closes.
    pages_.erase(std::remove_if(pages_.begin(), pages_.end(),
                     [](PanelPage const& page) { return page.kind != Panel::Blocks; }),
        pages_.end());
    restoreBlocksScroll_ = !pages_.empty();
}

void GraphEditorView::ToggleBlocksPanel()
{
    if (ShownPanel() == Panel::Blocks)
    {
        ClosePanel();
        return;
    }
    CommitPendingNumber();
    pages_.assign(1, PanelPage{Panel::Blocks, network_, {}});
    restoreBlocksScroll_ = true;
}

void GraphEditorView::ToggleTeamPanel()
{
    if (ShownPanel() == Panel::Team)
    {
        PanelBack();
        return;
    }
    ShowNetwork(Network::Critic);
    CommitPendingNumber();
    pages_.push_back(PanelPage{Panel::Team, Network::Critic, {}});
}

void GraphEditorView::OpenSettings(std::string name)
{
    if (FindNode(name) == nullptr)
    {
        return;
    }
    if (ShownPanel() == Panel::Settings && pages_.back().node == name)
    {
        return;
    }
    // Leaving the settings of another block applies the number being typed there.
    CommitPendingNumber();
    pages_.push_back(PanelPage{Panel::Settings, network_, std::move(name)});
}

bool GraphEditorView::PageExists(PanelPage const& page) const
{
    if (page.kind != Panel::Settings)
    {
        return true;
    }
    std::vector<editor::EditorNode> const& nodes = document_.At(page.network).nodes;
    return std::any_of(nodes.begin(), nodes.end(),
        [&page](editor::EditorNode const& node) { return node.name == page.node; });
}

std::string GraphEditorView::BackLabel() const
{
    // Back returns to the nearest earlier page whose block still exists.
    for (std::size_t index = pages_.size(); index-- > 1;)
    {
        PanelPage const& page = pages_[index - 1];
        if (PageExists(page))
        {
            return page.kind == Panel::Settings ? editor::GroupName(page.node) : (page.kind == Panel::Team ? "Team critic" : "Blocks");
        }
    }
    return {};
}

void GraphEditorView::PanelBack()
{
    if (pages_.empty())
    {
        return;
    }
    CommitPendingNumber();
    pages_.pop_back();
    while (!pages_.empty() && !PageExists(pages_.back()))
    {
        pages_.pop_back();
    }
    restoreBlocksScroll_ = ShownPanel() == Panel::Blocks;
}

void GraphEditorView::ClosePanel()
{
    CommitPendingNumber();
    pages_.clear();
}

GraphEditorView::PanelPage const* GraphEditorView::CurrentPage()
{
    // The block of the page shown may have been removed (Delete, undo): the panel goes back by itself.
    if (!pages_.empty() && !PageExists(pages_.back()))
    {
        PanelBack();
    }
    return pages_.empty() ? nullptr : &pages_.back();
}

void GraphEditorView::SetBlockSearch(std::string const& text)
{
    CopyToBuffer(blockSearch_, text);
}

void GraphEditorView::SetCategoryCollapsed(std::string const& category, bool collapsed)
{
    if (collapsed)
    {
        collapsedCategories_.insert(category);
    }
    else
    {
        collapsedCategories_.erase(category);
    }
}

std::vector<GraphEditorView::BlockOffer> GraphEditorView::Offers() const
{
    if (editor::IsComputation(network_))
    {
        return ObservationOffers();
    }
    std::vector<BlockOffer> offers;
    for (editor::BlockInfo const& info : editor::BlockCatalog())
    {
        if (!OffersBlock(network_, info.type))
        {
            continue;
        }
        BlockOffer offer;
        offer.category = info.category;
        offer.title = info.title;
        offer.help = info.help;
        offer.type = info.type;
        offer.input = info.type != schema::BlockType::Input;
        offer.output = HasOutputPin(network_, {}, &info);
        offers.push_back(std::move(offer));
    }
    for (editor::ComponentLibrary const& library : libraries_)
    {
        for (component::ComponentRef const& component : library.components)
        {
            if (!OffersComponent(network_, component))
            {
                continue;
            }
            std::size_t const inputs = schema::ComponentInputPorts(*component.manifest).size();
            BlockOffer offer;
            offer.category = CustomCategory;
            offer.title = component.Id();
            offer.help = "Inputs: " + std::to_string(inputs) + ", settings: "
                + std::to_string(component.manifest->config.size()) + ". "
                + ComponentRole(component.manifest->capabilities);
            offer.component = &component;
            offer.input = inputs != 0;
            offer.output = !component.manifest->capabilities.observer;
            offers.push_back(std::move(offer));
        }
    }
    return offers;
}

std::vector<GraphEditorView::BlockOffer> GraphEditorView::ObservationOffers() const
{
    std::vector<BlockOffer> offers;
    if (!document_.ComputationRefusal().empty()) return offers;
    bool const rewards = network_ == Network::Rewards;
    for (schema::SignalSpec const& signal : document_.InputsOf(network_).signals)
    {
        if (signal.kind == schema::SignalKind::Category) continue;
        BlockOffer offer;
        offer.category = MomentCategory(signal.name);
        offer.title = signal.name;
        offer.help = SignalText(signal);
        offer.signal = true;
        offer.output = true;
        offers.push_back(std::move(offer));
    }
    for (editor::ComputeInfo const& info : editor::ComputeCatalog())
    {
        // A reward has "before" and "after" instead.
        if (rewards && schema::Remembers(info.type)) continue;
        if (info.type == schema::ComputeType::Policy && (network_ != Network::Observation || game_.maximumAgents > 1)) continue;
        BlockOffer offer;
        offer.category = info.category;
        offer.title = info.title;
        offer.help = info.help;
        offer.computation = info.type;
        offer.input = true;
        offer.output = true;
        offers.push_back(std::move(offer));
    }
    // The game says which actions it has.
    if (network_ == Network::Actions) return offers;
    BlockOffer group;
    group.category = rewards ? "Rewards" : "Observation";
    group.title = rewards ? "New reward" : "New group";
    group.help = rewards ? "Points given at each step, multiplied by a weight." : "Values the networks can read together. Drop a wire on its + to add them.";
    group.input = true;
    // First in the rewards, whose list of signals is twice as long.
    offers.insert(rewards ? offers.begin() : offers.end(), std::move(group));
    return offers;
}

std::vector<GraphEditorView::OfferedCategory> GraphEditorView::OfferedBlocks() const
{
    std::string const search = blockSearch_.data();
    std::vector<OfferedCategory> categories;
    for (BlockOffer const& offer : Offers())
    {
        if (!search.empty() && !ContainsIgnoringCase(offer.title, search) && !ContainsIgnoringCase(offer.category, search))
        {
            continue;
        }
        auto category = std::find_if(categories.begin(), categories.end(),
            [&offer](OfferedCategory const& candidate) { return candidate.title == offer.category; });
        if (category == categories.end())
        {
            categories.push_back({offer.category, false, {}});
            category = categories.end() - 1;
        }
        category->blocks.push_back(offer.title);
    }
    bool const hasCustom = std::any_of(categories.begin(), categories.end(),
        [](OfferedCategory const& category) { return category.title == CustomCategory; });
    if (search.empty() && !hasCustom && !editor::IsComputation(network_))
    {
        // Listed even when empty: it is where a component library is added.
        categories.push_back({CustomCategory, false, {}});
    }
    for (OfferedCategory& category : categories)
    {
        // A search shows its matches wherever they are.
        category.collapsed = search.empty() && collapsedCategories_.count(category.title) != 0;
    }
    return categories;
}

std::string GraphEditorView::AddOffered(BlockOffer const& offer, editor::Position position)
{
    if (editor::IsComputation(network_))
    {
        if (offer.signal) return document_.AddSignal(offer.title, position, network_);
        if (offer.computation) return document_.AddComputation(*offer.computation, position, network_);
        return network_ == Network::Rewards ? document_.AddReward(position) : document_.AddGroup(position);
    }
    if (offer.component != nullptr)
    {
        return document_.AddComponentNode(network_, *offer.component, position);
    }
    return document_.AddNode(network_, *offer.type, position);
}

std::string GraphEditorView::DropBlock(std::string const& title, ImVec2 canvasPoint)
{
    if (ReadOnly())
    {
        return {};
    }
    std::vector<BlockOffer> const offers = Offers();
    auto const offer = std::find_if(offers.begin(), offers.end(),
        [&title](BlockOffer const& candidate) { return candidate.title == title; });
    if (offer == offers.end())
    {
        return {};
    }
    int const networkIndex = NetworkIndex(network_);
    ImNodes::EditorContextSet(contexts_[networkIndex]);
    ImVec2 const panning = ImNodes::EditorContextGetPanning();
    float const zoom = zoom_[networkIndex];
    editor::Position const position{(canvasPoint.x - panning.x) / zoom, (canvasPoint.y - panning.y) / zoom};
    // Only a block with an input and an output can sit between two others.
    std::optional<std::size_t> wire;
    if (offer->input && offer->output)
    {
        wire = WireAt(ImVec2(canvasOrigin_.x + canvasPoint.x, canvasOrigin_.y + canvasPoint.y));
    }
    if (offer->computation == schema::ComputeType::Policy)
    {
        policyDrop_ = PolicyDrop{position, wire, {}};
        return {};
    }
    std::string added;
    bool applied = false;
    if (!wire)
    {
        applied = Apply("added " + offer->title, [&]() { added = AddOffered(*offer, position); });
    }
    else
    {
        editor::EditorEdge const joined = document_.At(network_).edges[*wire];
        applied = Apply("inserted " + offer->title + " between " + joined.source + " and " + joined.target, [&]() {
            document_.Grouped([&]() {
                added = AddOffered(*offer, position);
                std::vector<std::string> const ports = InputPortsOf(*FindNode(added));
                document_.InsertOnWire(network_, *wire, added, StoredPort(ports.front()));
            });
        });
    }
    if (!applied)
    {
        return {};
    }
    SelectNode(added);
    return added;
}

void GraphEditorView::DrawPolicyDrop()
{
    auto& drop = *policyDrop_;
    nlohmann::ordered_json node;
    if (ReadOnly() || network_ != Network::Observation || game_.maximumAgents > 1)
    {
        policyDrop_.reset();
        return;
    }
    if (!drop.picker.Draw(document_.Directory(), node, hotspots_.policy)) return;
    if (!node.is_null())
    {
        node.erase("type");
        std::string added;
        bool const applied = Apply("added frozen policy", [&] {
            document_.Grouped([&] {
                added = document_.AddComputation(schema::ComputeType::Policy, drop.position);
                document_.SetParameters(network_, added, node);
                // Insert only if a single port takes the whole wire and the policy preserves its width.
                if (!drop.wire || node.at("inputs").size() != 1) return;
                auto const& edges = document_.At(network_).edges;
                if (*drop.wire >= edges.size()) return;
                auto const input = node.at("inputs").begin();
                auto const width = input->is_array() ? input->size() : input->get<std::size_t>();
                auto const source = validation_.observationValues.find(edges[*drop.wire].source);
                if (source != validation_.observationValues.end() && source->second.size() == width && node.at("outputs").size() == width)
                    document_.InsertOnWire(network_, *drop.wire, added, input.key());
            });
        });
        if (applied)
        {
            SelectNode(added);
            OpenSettings(added);
        }
    }
    policyDrop_.reset();
}

void GraphEditorView::DrawPanel()
{
    // A copy: the buttons of the header change the pages.
    PanelPage const page = pages_.back();
    std::string const back = BackLabel();
    bool goBack = false;
    if (!back.empty())
    {
        std::string const label = "\xE2\x86\x90 " + back + "###back";
        goBack = ImGui::Button(label.c_str());
        hotspots_.back = ItemCenter();
        ItemTooltip("Back to what this panel showed before (Esc).");
        ImGui::SameLine();
    }
    std::string title = page.kind == Panel::Team ? "Team critic" : "Blocks";
    if (page.kind == Panel::Settings)
    {
        editor::EditorNode const* const node = FindNode(page.node);
        bool const observation = editor::IsComputation(network_);
        editor::BlockInfo const* const info = node != nullptr && !observation ? editor::FindBlock(node->type) : nullptr;
        title = observation && node != nullptr ? ObservationTitle(*node) : info != nullptr ? info->title : (node != nullptr ? node->type : page.node);
    }
    ImGui::AlignTextToFramePadding();
    TitleText(title.c_str());
    ImGui::SameLine();
    float const closeWidth = ImGui::GetFrameHeight();
    float const available = ImGui::GetContentRegionAvail().x;
    if (available > closeWidth)
    {
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + available - closeWidth);
    }
    bool const close = ImGui::Button("\xC3\x97###close", ImVec2(closeWidth, 0.F));
    hotspots_.close = ItemCenter();
    ItemTooltip("Close this panel.");
    ImGui::Separator();
    if (page.kind == Panel::Blocks)
    {
        // Leaving the settings applies the number being typed there.
        CommitPendingNumber();
        DrawBlocksPage();
    }
    else if (page.kind == Panel::Team)
    {
        DrawTeamPage();
    }
    else
    {
        DrawSettingsPage(page);
    }
    if (goBack)
    {
        PanelBack();
    }
    else if (close)
    {
        ClosePanel();
    }
}

void GraphEditorView::DrawBlocksPage()
{
    ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
    ImGui::InputTextWithHint("##search", "Search blocks\xE2\x80\xA6", blockSearch_.data(), blockSearch_.size());
    std::vector<BlockOffer> const offers = Offers();
    offerCenters_.clear();
    ImGui::BeginChild("blocks-list", ImVec2(0.F, 0.F), ImGuiChildFlags_None);
    if (restoreBlocksScroll_)
    {
        ImGui::SetScrollY(blocksScroll_);
        restoreBlocksScroll_ = false;
    }
    else
    {
        blocksScroll_ = ImGui::GetScrollY();
    }
    if (offers.empty() && editor::IsComputation(network_)) MutedWrapped(document_.ComputationRefusal().c_str());
    for (OfferedCategory const& category : OfferedBlocks())
    {
        DrawCategoryTitle(category);
        if (category.collapsed)
        {
            continue;
        }
        for (std::string const& title : category.blocks)
        {
            auto const offer = std::find_if(offers.begin(), offers.end(),
                [&title](BlockOffer const& candidate) { return candidate.title == title; });
            DrawMiniBlock(*offer, static_cast<std::size_t>(offer - offers.begin()));
        }
        if (category.title == CustomCategory)
        {
            DrawLibraries();
        }
    }
    ImGui::EndChild();
}

void GraphEditorView::DrawCategoryTitle(OfferedCategory const& category)
{
    std::string const count = std::to_string(category.blocks.size());
    float const lineStart = ImGui::GetCursorPosX();
    float const available = ImGui::GetContentRegionAvail().x;
    ImGui::SetNextItemOpen(!category.collapsed, ImGuiCond_Always);
    std::string const label = category.title + "###family-" + category.title;
    bool const open = ImGui::TreeNodeEx(label.c_str(),
        ImGuiTreeNodeFlags_NoTreePushOnOpen | ImGuiTreeNodeFlags_SpanAvailWidth);
    if (ImGui::IsItemToggledOpen())
    {
        SetCategoryCollapsed(category.title, !open);
    }
    ImGui::SameLine(lineStart + available - ImGui::CalcTextSize(count.c_str()).x);
    ImGui::TextColored(FaintText, "%s", count.c_str());
}

void GraphEditorView::DrawMiniBlock(BlockOffer const& offer, std::size_t index)
{
    float const line = ImGui::GetTextLineHeight();
    float const height = line * MiniBlockLines;
    float const pin = line * MiniPinInLines;
    // The pins stick out of the block: room is left for them on both sides.
    float const width = std::max(line, ImGui::GetContentRegionAvail().x - pin * 2.F);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pin);
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::PushID(static_cast<int>(index));
    ImGui::InvisibleButton("block", ImVec2(width, height));
    offerCenters_.emplace_back(offer.title, ItemCenter());
    bool const hovered = ImGui::IsItemHovered();
    std::string const help = offer.help + "\n\nDrag it onto the graph, or onto a wire to insert it there.";
    ItemTooltip(help.c_str());
    if (ImGui::BeginDragDropSource())
    {
        ImGui::SetDragDropPayload(BlockPayload, &index, sizeof index);
        ImGui::TextUnformatted(offer.title.c_str());
        ImGui::EndDragDropSource();
    }
    ImGui::PopID();

    // The block as on the graph: its name inside, its input pin on the left, its output pin on the right.
    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    ImVec2 const bottomRight(corner.x + width, corner.y + height);
    float const rounding = ImGui::GetStyle().FrameRounding;
    drawList.AddRectFilled(corner, bottomRight, ImGui::GetColorU32(RaisedSurface), rounding);
    drawList.AddRect(corner, bottomRight, ImGui::GetColorU32(hovered ? PrimaryAccent : FrameOutline), rounding);
    ImVec2 const textSize = ImGui::CalcTextSize(offer.title.c_str());
    drawList.AddText(ImVec2(corner.x + (width - textSize.x) * 0.5F, corner.y + (height - textSize.y) * 0.5F),
        ImGui::GetColorU32(ImGuiCol_Text), offer.title.c_str());
    ImU32 const pinColor = ImGui::GetColorU32(PrimaryAccent);
    if (offer.input)
    {
        drawList.AddCircleFilled(ImVec2(corner.x, corner.y + height * 0.5F), pin, pinColor);
    }
    if (offer.output)
    {
        drawList.AddCircleFilled(ImVec2(bottomRight.x, corner.y + height * 0.5F), pin, pinColor);
    }
}

void GraphEditorView::DrawTeamPage()
{
    if (!teamForm_)
    {
        teamForm_ = editor::ReadTeamCriticForm(document_, task_);
    }
    ImGui::BeginDisabled(ReadOnly());
    std::optional<nlohmann::ordered_json> const changes = teamPanel_.Draw(*teamForm_);
    ImGui::EndDisabled();
    if (changes)
    {
        Apply("changed the team critic", [&]() { document_.SetTeamCritic(*changes); });
    }
}

void GraphEditorView::DrawSettingsPage(PanelPage const& page)
{
    // Showing another block leaves the number field being typed: its value is applied, as when the field is left.
    if (pendingNumber_ && (pendingNumber_->network != page.network || pendingNumber_->node != page.node))
    {
        CommitPendingNumber();
    }
    editor::EditorNode const* const node = FindNode(page.node);
    if (node == nullptr)
    {
        return;
    }
    editor::BlockInfo const* const info = editor::IsComputation(network_) ? nullptr : editor::FindBlock(node->type);
    if (editor::IsComputation(network_))
    {
        std::string const help = ObservationHelp(*node, document_.InputsOf(network_));
        if (!help.empty()) MutedWrapped(help.c_str());
    }
    else if (info != nullptr)
    {
        MutedWrapped(info->help);
    }
    else if (FindComponent(node->type) != nullptr)
    {
        MutedWrapped("A black-box block of a component library. Its ports and settings come from its manifest.");
    }
    ImGui::Spacing();
    // The name of a setting follows its field: room is kept for it in the panel.
    ImGui::PushItemWidth(std::max(ImGui::GetFontSize() * 4.F, ImGui::GetContentRegionAvail().x - ImGui::GetFontSize() * SettingNameInEms));
    // Read only: the settings are shown, not editable.
    ImGui::BeginDisabled(ReadOnly());
    DrawNodeEditing(*node);
    ImGui::EndDisabled();
    ImGui::PopItemWidth();
}

void GraphEditorView::DrawNodeEditing(editor::EditorNode const& node)
{
    bool const observation = editor::IsComputation(network_);
    std::string const shown = observation ? editor::GroupName(node.name) : node.name;
    if (std::string(renameBuffer_.data()) != shown && !ImGui::IsAnyItemActive())
    {
        CopyToBuffer(renameBuffer_, shown);
    }
    // The groups of the game have the names of task.json.
    bool const named = observation && editor::IsGroup(node) && (document_.OwnedByGame(node) || (!editor::IsReward(node) && editor::Replaces(node)));
    ImGui::BeginDisabled(named);
    bool const rename = ImGui::InputText("Name", renameBuffer_.data(), renameBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::EndDisabled();
    if (rename)
    {
        std::string const oldName = node.name;
        std::string const newName = renameBuffer_.data();
        std::string const nodeName = observation ? editor::NodeCalled(node, newName) : newName;
        if (Apply("renamed " + shown + " to " + newName, [&]() { document_.RenameNode(network_, oldName, newName); }))
        {
            // The panel follows the block under its new name.
            for (PanelPage& page : pages_)
            {
                if (page.kind == Panel::Settings && page.network == network_ && page.node == oldName)
                {
                    page.node = nodeName;
                }
            }
        }
        return;
    }
    if (observation)
    {
        DrawObservationSettings(node);
        return;
    }
    Explain("Identifier used in network.json and in error messages. Press Enter to rename.");
    std::string const shape = ShapeText(validation_, network_, node.name);
    ImGui::Text("Output: %s", shape.empty() ? "(graph not valid yet)" : shape.c_str());
    std::string const layout = LayoutText(validation_, network_, node.name);
    bool const cell = node.type == schema::BlockTypeName(schema::BlockType::Lstm); // block of blocks_extra.hpp
    bool const memory = node.type == schema::BlockTypeName(schema::BlockType::Gru) || cell;
    if (!layout.empty() && cell)
    {
        ImGui::Text("State: %s", layout.c_str());
        Explain("This block remembers: its memory is its output and a cell of the same size, which the next step "
                 "of the same episode starts from. Only the output is sent to the next blocks. The memory starts "
                 "from zeros at every episode, in training and when the policy plays. The training setting "
                 "sequence_length sets how many consecutive steps it learns through.");
    }
    if (!layout.empty() && memory && !cell)
    {
        ImGui::Text("State: %s", layout.c_str());
        Explain("This block remembers: its output is its memory, which the next step of the same episode "
                 "starts from. The memory starts from zeros at every episode, in training and when the policy "
                 "plays. The training setting sequence_length sets how many consecutive steps it learns through.");
    }
    bool const pooled = node.type == schema::BlockTypeName(schema::BlockType::Pool2d);
    if (!layout.empty() && pooled)
    {
        ImGui::Text("Layout: %s", layout.c_str());
        Explain("How to read the output vector: the channels one after the other, each one row after row. A "
                 "Conv 2D or a Pool 2D wired after this block takes these channels, rows and columns as its "
                 "Channels, Height and Width.");
    }
    if (!layout.empty() && !memory && !pooled)
    {
        ImGui::Text("Layout: %s", layout.c_str());
        Explain("How to read the output vector: the filters one after the other, each with one value per "
                 "position (row after row for a Conv 2D). A convolution wired after this block takes as many "
                 "channels as there are filters here.");
    }
    ImGui::Spacing();
    DrawParameters(node);
    if (auto const* group = editor::MediaGroup(task_, network_, node))
    {
        ImGui::Spacing();
        auto const insert = [&](editor::MediaInput const& settings) {
            // Insertion and rollback can both invalidate the reference to the input.
            std::string const input = node.name;
            std::string output;
            if (!Apply("inserted blocks after " + input, [&] {
                    output = editor::InsertMediaInput(document_, network_, input, game_, settings, 20.F * ImGui::GetFontSize());
                }))
                return std::exchange(message_, std::string{});
            SelectNode(output);
            ClosePanel();
            FitCanvas();
            return std::string{};
        };
        if (mediaPanel_.Draw(*group, network_, insert)) return;
    }
    ImGui::Spacing();
    if (ImGui::Button("Remove block"))
    {
        SelectNode(node.name);
        RemoveSelection();
    }
    ItemTooltip("Remove this block and its connections.");
}

void GraphEditorView::DrawObservationSettings(editor::EditorNode const& node)
{
    if (!document_.OwnedByGame(node)) Explain("Press Enter to rename.");
    // A copy: an edit changes the nodes of the document.
    editor::EditorNode const drawn = node;
    ImGui::Spacing();
    std::optional<ObservationPanel::Edit> const edit = observationPanel_.Draw(document_, validation_, game_, drawn, network_);
    if (edit)
    {
        Apply(edit->description, [&]() { edit->change(document_); });
        return;
    }
    if (document_.OwnedByGame(drawn)) return;
    ImGui::Spacing();
    if (ImGui::Button(editor::IsReward(drawn) ? "Remove reward" : editor::IsGroup(drawn) ? "Remove group" : "Remove block"))
    {
        SelectNode(drawn.name);
        RemoveSelection();
    }
}

void GraphEditorView::DrawParameters(editor::EditorNode const& node)
{
    editor::BlockInfo const* const info = editor::FindBlock(node.type);
    if (info == nullptr && node.type.rfind("component:", 0) == 0)
    {
        DrawComponentParameters(node);
        return;
    }
    if (info == nullptr)
    {
        ImGui::TextColored(FaultText(), "Unknown block type: remove this node.");
        return;
    }
    std::string const name = node.name;
    auto const setParameter = [&](char const* key, nlohmann::ordered_json const& value) {
        Apply("changed " + name, [&]() { document_.SetParameter(network_, name, key, value); });
    };
    bool const hasWidth = info->type == schema::BlockType::Dense || info->type == schema::BlockType::Mlp
        || info->type == schema::BlockType::EntityEncoder;
    if (info->type == schema::BlockType::Input)
    {
        std::string const from = node.parameters.value("from", "");
        if (ImGui::BeginCombo("Group", from.empty() ? "(choose)" : from.c_str()))
        {
            for (std::string const& choice : editor::InputChoices(task_, network_))
            {
                if (ImGui::Selectable(choice.c_str(), choice == from))
                {
                    setParameter("from", choice);
                }
            }
            ImGui::EndCombo();
        }
        Explain("Group of task.json read by this input. A set group gives a masked set of entities.");
        if (network_ == Network::Critic && from.rfind("action", 0) == 0) Explain("The action judged: SAC only.");
    }
    if (info->type == schema::BlockType::Mlp)
    {
        DrawWholeNumber(node, "Layers", "layers", 0, {LayerStep, LayerStep, UnboundedCount},
            "Number of dense layers in the stack.");
    }
    if (hasWidth)
    {
        DrawWholeNumber(node, "Width", "width", 0, {WidthStep, WidthFastStep, UnboundedCount},
            "Number of outputs of each layer (per entity for an encoder).");
        DrawActivation(node);
    }
    if (info->type == schema::BlockType::Conv1d || info->type == schema::BlockType::Conv2d)
    {
        DrawConvolution(node, info->type == schema::BlockType::Conv2d);
        DrawActivation(node);
    }
    if (info->type == schema::BlockType::Gru)
    {
        DrawCount(node, "Width", "width", 0,
            "Required. Size of the memory, which is also the output of the block: 16 to 64 is usual. A larger "
            "memory holds more of the past and costs more at every step (about width x (width + inputs) x 3 "
            "weights).");
    }
    DrawExtraParameters(node, info->type); // the blocks of ppokit/graph/blocks_extra.hpp
    DrawMaskParameters(node, info->type);
    if (info->type == schema::BlockType::MaskedPool)
    {
        std::string const mode = node.parameters.value("mode", "mean");
        if (ImGui::BeginCombo("Mode", mode.c_str()))
        {
            for (char const* choice : PoolModes)
            {
                if (ImGui::Selectable(choice, mode == choice))
                {
                    nlohmann::ordered_json changes{{"mode", choice}};
                    if (std::string_view(choice) != "max")
                    {
                        changes["mask_fill"] = nullptr;
                    }
                    Apply("changed " + name, [&]() { document_.SetParameters(network_, name, changes); });
                }
            }
            ImGui::EndCombo();
        }
        Explain("mean: average situation. max: the most extreme entity on each feature.");
    }
    if (info->type == schema::BlockType::Select)
    {
        DrawSelection(node);
    }
    if (info->type == schema::BlockType::MaskedAttention)
    {
        DrawAttentionKeys(node);
    }
    DrawHeadActions(info->type);
    if (info->type == schema::BlockType::GaussianHead)
    {
        DrawLogStd(node);
    }
    if (network_ == Network::Critic && hasWidth)
    {
        DrawShare(node);
    }
}

void GraphEditorView::DrawSelection(editor::EditorNode const& node)
{
    std::string const name = node.name;
    auto const setIndices = [&](nlohmann::ordered_json const& indices) {
        Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "indices", indices); });
    };
    std::vector<editor::FeatureName> const names = editor::InputFeatureNames(document_, task_, network_, name);
    std::optional<std::vector<std::size_t>> const kept = editor::SelectedIndices(node);
    if (!names.empty() && kept)
    {
        std::optional<std::vector<std::size_t>> const chosen = selectPanel_.Draw(name, names, *kept);
        if (chosen) setIndices(*chosen);
        return;
    }
    // Nothing names the values: they are chosen by number.
    std::string const current = FormatIndices(node.parameters.value("indices", nlohmann::ordered_json::array()));
    if (std::string(indicesBuffer_.data()) != current && !ImGui::IsAnyItemActive())
    {
        CopyToBuffer(indicesBuffer_, current);
    }
    if (ImGui::InputText("Indices", indicesBuffer_.data(), indicesBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue))
    {
        std::optional<nlohmann::ordered_json> const indices = ParseIndices(indicesBuffer_.data());
        if (indices)
        {
            setIndices(*indices);
        }
        else
        {
            message_ = "Indices: write non-negative integers separated by commas, e.g. 0, 3, 4";
        }
    }
    Explain("Values kept from the input, in output order, e.g. 0, 3, 4. Of a set: columns. Press Enter to apply.");
}

void GraphEditorView::DrawActivation(editor::EditorNode const& node)
{
    std::string const name = node.name;
    std::string const activation = node.parameters.value("activation", "tanh");
    if (ImGui::BeginCombo("Activation", activation.c_str()))
    {
        for (char const* choice : Activations)
        {
            if (ImGui::Selectable(choice, activation == choice))
            {
                Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "activation", choice); });
            }
        }
        ImGui::EndCombo();
    }
    Explain("tanh: bounded, smooth; the usual choice for control. relu: zero below zero, unbounded above; cheap, but "
            "a unit that always receives negative values stops learning. leaky_relu: relu that keeps a small "
            "slope (0.01) below zero, so no unit dies. elu: relu that bends smoothly towards -1 below zero. gelu: "
            "a smooth relu, common in attention networks. sigmoid: between 0 and 1, for a gate or a proportion; "
            "it saturates, so avoid stacking it. identity: linear, no activation.");
}

void GraphEditorView::DrawExtraParameters(editor::EditorNode const& node, schema::BlockType type)
{
    if (type == schema::BlockType::LayerNorm)
    {
        float const shown = NumberParameter(node, "epsilon", graph::DefaultLayerNormEpsilon);
        nlohmann::ordered_json const* const held = HeldNumber(node, "epsilon");
        float epsilon = held != nullptr ? held->get<float>() : shown;
        BeginNumberField(node);
        if (ImGui::InputFloat("Epsilon", &epsilon, 0.F, 0.F, EpsilonFormat))
        {
            bool const positive = std::isfinite(epsilon) && epsilon > 0.F;
            HoldNumber(node, "epsilon", shown, ShowsTheSame(EpsilonFormat, epsilon, shown) ? shown : epsilon,
                positive ? std::string() : std::string("Epsilon: a positive number, e.g. 1e-5"));
        }
        EndNumberField();
        Explain("Small number added to the variance before the division, so that a constant input does not "
                "divide by zero. Default 1e-5; there is rarely a reason to change it.");
    }
    if (type == schema::BlockType::Embedding)
    {
        DrawCount(node, "Categories", "categories", 0,
            "Required. How many categories each feature of the input can take: the input holds whole numbers "
            "from 0 to Categories - 1. Count the largest of the features; a category that never comes costs "
            "nothing but its unused vector.");
        DrawCount(node, "Width", "width", 0,
            "Required. Size of the learned vector of a category: 4 to 16 is usual, less than the number of "
            "categories. The output has features x Width values.");
    }
    if (type == schema::BlockType::SetAttention)
    {
        std::string const name = node.name;
        bool residual = FlagParameter(node, "residual");
        if (ImGui::Checkbox("Residual", &residual))
        {
            nlohmann::ordered_json const value = residual ? nlohmann::ordered_json(true) : nlohmann::ordered_json();
            Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "residual", value); });
        }
        Explain("On: the output of an entity is the entity plus what it took from the others, so the block "
                "learns a correction and a new one barely changes the set. Off: the output is only what was "
                "taken from the entities. A block added from the palette starts with it on; a network.json that "
                "does not write residual means off.");
    }
    if (type == schema::BlockType::Lstm)
    {
        DrawCount(node, "Width", "width", 0,
            "Required. Size of the output and of the cell: 16 to 64 is usual. A larger memory holds more of the "
            "past and costs more at every step (about width x (width + inputs) x 4 weights, a third more than a "
            "GRU).");
    }
    if (type == schema::BlockType::Pool2d)
    {
        std::string const name = node.name;
        std::string const mode = TextParameter(node, "mode", "max");
        if (ImGui::BeginCombo("Mode", mode.c_str()))
        {
            for (char const* choice : PoolModes)
            {
                if (ImGui::Selectable(choice, mode == choice))
                {
                    Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "mode", choice); });
                }
            }
            ImGui::EndCombo();
        }
        Explain("max: the strongest value of each window (is the pattern there?). mean: their average (smoother).");
        DrawCount(node, "Channels", "channels", 1,
            "Grids in the input vector, one after the other: the Filters of the Conv 2D wired before. Default 1.");
        DrawCount(node, "Height", "height", 0,
            "Rows of each grid of the input: the rows of the output of the Conv 2D before (its Layout). Required: "
            "Channels x Height x Width must be the width of the input vector.");
        DrawCount(node, "Width", "width", 0,
            "Columns of each grid of the input: the columns of the output of the Conv 2D before. Required.");
        DrawCount(node, "Kernel", "kernel", 0,
            "Side of the square window an output reads. Required; 2 is usual. At most the height and the width "
            "of a grid.");
        DrawCount(node, "Stride", "stride", CountParameter(node, "kernel", 1),
            "Rows and columns between two windows. Equal to Kernel (the default), the windows are side by side "
            "and the grid is divided by it; smaller, they overlap.");
    }
    if (type == schema::BlockType::Add)
    {
        ImGui::TextWrapped("Sums its inputs, which must have the same width. A free port appears for each new wire.");
    }
}

void GraphEditorView::DrawWholeNumber(editor::EditorNode const& node, char const* label, char const* key, int fallback,
    CountRange const& range, char const* help)
{
    int const shown = CountParameter(node, key, fallback);
    nlohmann::ordered_json const* const held = HeldNumber(node, key);
    int count = held != nullptr ? held->get<int>() : shown;
    BeginNumberField(node);
    // InputInt returns true when a digit is typed or a step button fires: the value is held, not applied yet.
    if (ImGui::InputInt(label, &count, range.step, range.fastStep))
    {
        HoldNumber(node, key, shown, count, CountRefusal(label, count, range.maximum));
    }
    EndNumberField();
    Explain(help);
}

void GraphEditorView::DrawCount(editor::EditorNode const& node, char const* label, char const* key, int fallback,
    char const* help)
{
    DrawWholeNumber(node, label, key, fallback, {SizeStep, SizeFastStep, MaximumCount}, help);
}

void GraphEditorView::DrawLogStdBound(editor::EditorNode const& node, char const* label, char const* key,
    float fallback)
{
    float const shown = NumberParameter(node, key, fallback);
    nlohmann::ordered_json const* const held = HeldNumber(node, key);
    float bound = held != nullptr ? held->get<float>() : shown;
    BeginNumberField(node);
    if (ImGui::InputFloat(label, &bound, 0.F, 0.F, LogStdFormat))
    {
        // The text the field already shows (Escape puts it back) keeps the bound as the node holds it.
        HoldNumber(node, key, shown, ShowsTheSame(LogStdFormat, bound, shown) ? shown : bound, {});
    }
    EndNumberField();
}

nlohmann::ordered_json const* GraphEditorView::HeldNumber(editor::EditorNode const& node, char const* key) const
{
    bool const held = pendingNumber_ && pendingNumber_->network == network_ && pendingNumber_->node == node.name
        && pendingNumber_->key == key;
    return held ? &pendingNumber_->value : nullptr;
}

void GraphEditorView::BeginNumberField(editor::EditorNode const& node)
{
    ImGui::PushID(NetworkIndex(network_));
    ImGui::PushID(node.name.c_str());
}

void GraphEditorView::HoldNumber(editor::EditorNode const& node, char const* key, nlohmann::ordered_json shown,
    nlohmann::ordered_json value, std::string refusal)
{
    pendingNumber_ = PendingNumber{network_, node.name, key, std::move(shown), std::move(value), std::move(refusal)};
}

void GraphEditorView::EndNumberField()
{
    // The field was left (Enter, Tab, a click elsewhere) or a step button was released: one change, one undo step.
    // Dear ImGui reports it here; its number inputs do not accept "Enter returns true".
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        CommitPendingNumber();
    }
    ImGui::PopID();
    ImGui::PopID();
}

void GraphEditorView::CommitPendingNumber()
{
    if (!pendingNumber_)
    {
        return;
    }
    PendingNumber const pending = *pendingNumber_;
    pendingNumber_.reset();
    editor::NetworkDocument const& network = document_.At(pending.network);
    bool const exists = std::any_of(network.nodes.begin(), network.nodes.end(),
        [&pending](editor::EditorNode const& candidate) { return candidate.name == pending.node; });
    if (!exists || pending.value == pending.shown)
    {
        return; // The node was removed meanwhile, or the value typed is the one it had (e.g. after Escape).
    }
    if (!pending.refusal.empty())
    {
        message_ = pending.refusal;
        return;
    }
    Apply("changed " + pending.node,
        [&]() { document_.SetParameter(pending.network, pending.node, pending.key, pending.value); });
}

void GraphEditorView::DrawConvolution(editor::EditorNode const& node, bool grid)
{
    DrawCount(node, "Channels", "channels", 1,
        "Channels of the input vector, laid one after the other and all of the same size: 1 for the ranges of a "
        "lidar, or the number of filters of the convolution wired before. The input width must be a multiple of "
        "it. Default 1.");
    if (grid)
    {
        DrawCount(node, "Height", "height", 0,
            "Rows of each channel of the input, e.g. the elevation layers of a lidar. Required: Channels x Height "
            "x Width must be the width of the input vector.");
        DrawCount(node, "Width", "width", 0,
            "Columns of each channel of the input, e.g. the azimuth rays of a lidar. Required. Each channel is "
            "laid row after row.");
    }
    DrawCount(node, "Filters", "filters", 0,
        "Number of local patterns the block detects; each filter gives one line (one grid for a Conv 2D) of the "
        "output. Required; 8 is a usual start.");
    DrawCount(node, "Kernel", "kernel", 0,
        grid ? "Rows and columns a filter reads at once (a square). Required; 3 is usual. At most the height and "
               "the width of a channel."
             : "Positions a filter reads at once. Required; 3 or 5 are usual. At most the length of a channel.");
    DrawCount(node, "Stride", "stride", 1,
        "Positions between two outputs: 1 gives one output per position, 2 halves the output (on both axes for a "
        "Conv 2D). Default 1.");
    std::string const name = node.name;
    std::string const padding = TextParameter(node, "padding", "none");
    char const* const* const choices = grid ? GridPaddings : ConvPaddings;
    std::size_t const choiceCount = grid ? std::size(GridPaddings) : std::size(ConvPaddings);
    if (ImGui::BeginCombo("Padding", padding.c_str()))
    {
        for (std::size_t index = 0; index < choiceCount; ++index)
        {
            char const* const choice = choices[index];
            if (ImGui::Selectable(choice, padding == choice))
            {
                Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "padding", choice); });
            }
        }
        ImGui::EndCombo();
    }
    Explain(grid ? "What a filter reads beyond the four sides. none: nothing, the output loses kernel - 1 rows and "
                    "columns. zero: zeros, the size is kept at stride 1. circular_width: the first and last "
                    "columns are joined (a lidar covering 360 degrees) and zeros stand above and below; the size "
                    "is kept at stride 1. A block added from the palette starts with zero; a network.json that does "
                    "not write padding means none."
                  : "What a filter reads beyond the two ends. none: nothing, the output is kernel - 1 positions "
                    "shorter. zero: zeros, the length is kept at stride 1. circular: the other end, for a ring "
                    "such as a lidar covering 360 degrees; the length is kept at stride 1. A block added from the "
                    "palette starts with zero; a network.json that does not write padding means none.");
}

void GraphEditorView::DrawMaskParameters(editor::EditorNode const& node, schema::BlockType type)
{
    std::string const name = node.name;
    if (type == schema::BlockType::EntityEncoder)
    {
        bool encodeAbsent = FlagParameter(node, "encode_absent");
        if (ImGui::Checkbox("Encode absent entities", &encodeAbsent))
        {
            nlohmann::ordered_json const value = encodeAbsent ? nlohmann::ordered_json(true)
                                                               : nlohmann::ordered_json();
            Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "encode_absent", value); });
        }
        Explain("When enabled, padded entities pass through the encoder before their mask is applied. "
                   "Keep this enabled for the historical RLMission graph.");
        return;
    }
    bool const supportsFill = type == schema::BlockType::MaskedAttention
        || (type == schema::BlockType::MaskedPool && node.parameters.value("mode", "mean") == "max");
    if (!supportsFill)
    {
        return;
    }
    bool custom = node.parameters.contains("mask_fill");
    if (ImGui::Checkbox("Custom mask fill", &custom))
    {
        nlohmann::ordered_json const value = custom ? nlohmann::ordered_json(-1.0e9)
                                                     : nlohmann::ordered_json();
        Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "mask_fill", value); });
    }
    Explain("Finite value substituted for an absent entity before max pooling or attention. "
               "RLMission historically uses -1e9; changing it changes the network contract.");
    if (custom)
    {
        double const shown = node.parameters.value("mask_fill", -1.0e9);
        nlohmann::ordered_json const* const held = HeldNumber(node, "mask_fill");
        double fill = held != nullptr ? held->get<double>() : shown;
        BeginNumberField(node);
        if (ImGui::InputDouble("Mask fill", &fill, 0.0, 0.0, MaskFillFormat))
        {
            // The text the field already shows (Escape puts it back) keeps the fill as the node holds it.
            HoldNumber(node, "mask_fill", shown, ShowsTheSame(MaskFillFormat, fill, shown) ? shown : fill,
                std::isfinite(fill) ? std::string() : std::string("Mask fill must be finite."));
        }
        EndNumberField();
    }
}

void GraphEditorView::DrawAttentionKeys(editor::EditorNode const& node)
{
    std::string const name = node.name;
    bool keys = FlagParameter(node, "keys");
    if (ImGui::Checkbox("Separate keys", &keys))
    {
        nlohmann::ordered_json const value = keys ? nlohmann::ordered_json(true) : nlohmann::ordered_json();
        Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "keys", value); });
    }
    Explain("Adds a keys port (a set of the same shape as set): the scores compare the query with the keys, "
               "the output averages the set. Off: the set is its own keys.");
}

void GraphEditorView::DrawHeadActions(schema::BlockType head)
{
    std::vector<std::string> const lines = editor::HeadActionLines(task_, head);
    if (lines.empty())
    {
        return;
    }
    ImGui::SeparatorText("Actions produced");
    for (std::string const& line : lines)
    {
        ImGui::BulletText("%s", line.c_str());
    }
    Explain("The environment declares its actions and their kind in task.json: continuous (Gaussian head), "
               "on/off (Bernoulli head) or one choice among several (categorical head). This head gives the "
               "outputs those actions need; its size follows the task.");
}

void GraphEditorView::DrawLogStd(editor::EditorNode const& node)
{
    std::string const name = node.name;
    std::string const mode = TextParameter(node, "log_std", "parameter");
    if (ImGui::BeginCombo("Log-std", mode.c_str()))
    {
        for (char const* choice : LogStdModes)
        {
            if (ImGui::Selectable(choice, mode == choice) && mode != choice)
            {
                bool const state = std::string(choice) == "state";
                nlohmann::ordered_json changes;
                changes["log_std"] = state ? nlohmann::ordered_json("state") : nlohmann::ordered_json();
                changes["log_std_min"] = state ? nlohmann::ordered_json(DefaultLogStdMinimum) : nlohmann::ordered_json();
                changes["log_std_max"] = state ? nlohmann::ordered_json(DefaultLogStdMaximum) : nlohmann::ordered_json();
                Apply("changed " + name, [&]() { document_.SetParameters(network_, name, changes); });
            }
        }
        ImGui::EndCombo();
    }
    Explain("parameter: one learned log-std per action, independent of the state (initial value in training). "
               "state: a dense layer of the head input gives the log-std, clamped to [min, max].");
    if (mode != "state")
    {
        return;
    }
    DrawLogStdBound(node, "Log-std min", "log_std_min", DefaultLogStdMinimum);
    DrawLogStdBound(node, "Log-std max", "log_std_max", DefaultLogStdMaximum);
    Explain("Clamp of the log-std; no gradient flows outside it. Min must be below max. Press Enter to apply.");
}

void GraphEditorView::DrawShare(editor::EditorNode const& node)
{
    std::string const name = node.name;
    std::string const share = TextParameter(node, "share", "");
    if (ImGui::BeginCombo("Share", share.empty() ? "(own parameters)" : share.c_str()))
    {
        if (ImGui::Selectable("(own parameters)", share.empty()) && !share.empty())
        {
            Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "share", nlohmann::ordered_json()); });
        }
        for (editor::EditorNode const& candidate : document_.At(Network::Actor).nodes)
        {
            if (candidate.type != node.type)
            {
                continue;
            }
            std::string const choice = candidate.name;
            if (ImGui::Selectable(choice.c_str(), choice == share) && choice != share)
            {
                Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "share", choice); });
            }
        }
        ImGui::EndCombo();
    }
    Explain("Uses the parameters of an actor layer of the same type, sizes, activation and inputs. Actor and "
               "critic then train with one optimizer: critic learning rate = actor learning rate, value loss "
               "weighted by value_coefficient.");
}

std::string GraphEditorView::ValidationText() const
{
    if (validation_.valid)
    {
        return {};
    }
    if (validation_.teamCritic && !validation_.field.empty())
    {
        return "Team critic, " + validation_.field + ": " + validation_.detail + ".";
    }
    if (!validation_.network || validation_.node.empty() || validation_.detail.empty())
    {
        // Not about one block of the drawing: the message of the validation says where.
        return validation_.message;
    }
    // The block is named; its network too when it is not the one shown.
    std::string text = "Block " + validation_.node;
    if (editor::IsComputation(*validation_.network))
    {
        bool const rewards = *validation_.network == Network::Rewards;
        bool const actions = *validation_.network == Network::Actions;
        bool const end = validation_.node.find('.') != std::string::npos;
        std::string kind = !end ? "block " : rewards ? "reward " : actions ? "action " : "group ";
        if (*validation_.network != network_) kind = (rewards ? "Rewards, " : actions ? "Actions, " : "Observation, ") + kind;
        else kind.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(kind.front())));
        text = kind + editor::GroupName(validation_.node);
    }
    else if (*validation_.network != network_)
    {
        text = *validation_.network == Network::Critic ? "Critic, block " + validation_.node
            : (*validation_.network == Network::Actor ? "Actor, block " + validation_.node
                                                      : "Observers, block " + validation_.node);
    }
    if (!validation_.field.empty())
    {
        text += ", " + validation_.field;
    }
    return text + ": " + validation_.detail + ".";
}

void GraphEditorView::DrawStatus()
{
    std::string unsaved;
    if (dirty_)
    {
        std::size_t const count = std::max<std::size_t>(1, changes_.size());
        unsaved = std::to_string(count) + (count == 1 ? " unsaved change." : " unsaved changes.");
    }
    if (validation_.valid && dirty_)
    {
        StatusLine(editor::Health::Watch, unsaved.c_str(), "The network trains as drawn. Train saves it first.");
    }
    else if (validation_.valid)
    {
        StatusLine(editor::Health::Good, "Ready to train.", "The network trains as drawn.");
    }
    else
    {
        std::string const problem = ValidationText();
        StatusLine(editor::Health::Watch, problem.c_str(), unsaved.empty() ? nullptr : unsaved.c_str());
        if (validation_.teamCritic || (validation_.network && !validation_.node.empty()))
        {
            ImGui::SameLine();
            if (ImGui::TextLink("Show"))
            {
                ShowProblem();
            }
        }
    }
    if (ReadOnly())
    {
        std::string const reason =
            readOnlyReason_.empty() ? std::string("Read only while a program runs.") : "Read only. " + readOnlyReason_;
        MutedWrapped(reason.c_str());
    }
    if (theirs_ && dirty_ && !ReadOnly())
    {
        // A refused Save says the first half already, on the line below.
        if (message_.find("changed on disk") == std::string::npos)
        {
            MutedWrapped((files_.graph.filename().string() + " changed on disk.").c_str());
            ImGui::SameLine();
        }
        if (ImGui::TextLink("Open the file and lose this drawing")) fileAsked_ = true;
        hotspots_.useFile = ItemCenter();
    }
    if (!message_.empty())
    {
        ImGui::TextDisabled("%s", message_.c_str());
    }
}

void GraphEditorView::HandleShortcuts()
{
    if (ImGui::GetIO().WantTextInput)
    {
        return; // Ctrl+Z and Escape in a text field edit the text, not the graph.
    }
    bool const menuOpen = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !pages_.empty() && !wiring_ && !menuOpen)
    {
        PanelBack();
    }
    if (ReadOnly())
    {
        return;
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z))
    {
        UndoChange();
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y))
    {
        RedoChange();
    }
    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S) && !files_.graph.empty())
    {
        SaveFromPage();
    }
}

void GraphEditorView::ShowProblem()
{
    if (validation_.teamCritic)
    {
        if (ShownPanel() != Panel::Team) ToggleTeamPanel();
        return;
    }
    if (validation_.valid || !validation_.network || validation_.node.empty())
    {
        return;
    }
    // The block among the others: what it should be wired to is in view too.
    ShowNetwork(*validation_.network);
    if (editor::IsComputation(network_)) ShowGroup({});
    SelectNode(validation_.node);
    FitCanvas();
    auto const& nodes = document_.At(network_).nodes;
    auto const node = std::find_if(nodes.begin(), nodes.end(),
        [this](editor::EditorNode const& candidate) { return candidate.name == validation_.node; });
    if (node == nodes.end() || validation_.field.empty())
    {
        return;
    }
    // A setting that is named opens the settings; a pin or a wire is on the canvas.
    std::vector<std::string> const ports = InputPortsOf(*node);
    if (std::find(ports.begin(), ports.end(), validation_.field) == ports.end())
    {
        OpenSettings(validation_.node);
    }
}

void GraphEditorView::UndoChange()
{
    if (!document_.CanUndo())
    {
        return;
    }
    document_.Undo();
    message_.clear();
    if (changes_.empty())
    {
        // Undoing past the last save is itself a change to save.
        changes_.emplace_back("undid a saved change");
    }
    else
    {
        undoneChanges_.push_back(std::move(changes_.back()));
        changes_.pop_back();
    }
    Changed();
}

void GraphEditorView::RedoChange()
{
    if (!document_.CanRedo())
    {
        return;
    }
    document_.Redo();
    message_.clear();
    if (undoneChanges_.empty())
    {
        changes_.emplace_back("redid a change");
    }
    else
    {
        changes_.push_back(std::move(undoneChanges_.back()));
        undoneChanges_.pop_back();
    }
    Changed();
}

std::string GraphEditorView::UnsavedChangesText() const
{
    std::string text;
    for (std::size_t index = 0; index < changes_.size(); ++index)
    {
        if (index != 0 && changes_[index] == changes_[index - 1])
        {
            continue;
        }
        text += (text.empty() ? "" : ", ") + changes_[index];
    }
    return text;
}

std::string GraphEditorView::FilesToSave() const
{
    std::string const graph = files_.graph.filename().string();
    std::string const observation = document_.ObservationJson(false);
    if (observation.empty() || (observation == savedObservation_ && !document_.SignalsChanged())) return graph;
    std::string const compute = files_.compute.filename().string();
    return document_.GraphJson() == savedGraph_ ? compute : compute + " and " + graph;
}

void GraphEditorView::SaveFromPage()
{
    if (ReadOnly() || !ChangedOnDisk())
    {
        // Another refusal, or none: a later Save has to say first that the file changed.
        refused_.reset();
        Save();
        return;
    }
    editor::FileTexts theirs = ReadFiles();
    if (refused_ == theirs)
    {
        // Said, and asked again: the network of the page replaces the one of the file.
        onDisk_ = std::move(theirs);
        refused_.reset();
        savedGraph_.clear();
        savedLayout_.clear();
        savedObservation_.clear();
        Save();
        return;
    }
    Save();
    refused_ = std::move(theirs);
}

bool GraphEditorView::Save()
{
    if (ReadOnly())
    {
        message_ = "Save refused: stop the active run before changing network.json.";
        return false;
    }
    if (ChangedOnDisk())
    {
        message_ = "Not saved: " + ChangedFile() + " changed on disk. Save again to replace it.";
        return false;
    }
    try
    {
        // A pinned file may have changed since validation. Check even drafts with a port still open.
        for (auto const& block : document_.At(Network::Observation).nodes)
        {
            if (block.type != schema::ComputeTypeName(schema::ComputeType::Policy)) continue;
            auto node = block.parameters;
            node["type"] = block.type;
            compute::VerifyPolicyNode(document_.Directory(), node);
        }
        std::string const graph = document_.GraphJson();
        std::string const layout = document_.LayoutJson();
        std::string const written = FilesToSave();
        // A file whose content did not change keeps the text its author gave it.
        auto const write = [](std::filesystem::path const& file, std::string const& text, std::string const& saved, char const* what) {
            if (text == saved && std::filesystem::exists(file)) return;
            artifacts::WriteFileAtomically(file, [&text](std::ostream& out) { out << text; }, artifacts::AtomicWriteOptions{}, what);
        };
        // Commit the graphical sidecar first. If the semantic graph write fails, training
        // still sees its previous compatible graph; a newer layout is harmless.
        write(files_.layout, layout, savedLayout_, "PPOKit studio layout");
        SaveObservation();
        write(files_.graph, graph, savedGraph_, "PPOKit studio graph");
        savedGraph_ = graph;
        savedLayout_ = layout;
        savedObservation_ = document_.ObservationJson(false);
        onDisk_ = ReadFiles();
        dirty_ = false;
        theirs_ = false;
        fileRemoved_ = false;
        changes_.clear();
        undoneChanges_.clear();
        message_ = "Saved " + written
            + (validation_.valid ? "" : " as a draft: it cannot train until its problem is fixed.");
        return true;
    }
    catch (std::exception const& error)
    {
        message_ = std::string("Save failed: ") + error.what();
        return false;
    }
}

void GraphEditorView::SaveObservation()
{
    std::string const observation = document_.ObservationJson();
    if (observation.empty()) return;
    bool const existed = std::filesystem::exists(files_.compute);
    if (!existed || document_.SignalsChanged() || document_.ObservationJson(false) != savedObservation_)
    {
        artifacts::WriteFileAtomically(files_.compute, [&observation](std::ostream& out) { out << observation; },
            artifacts::AtomicWriteOptions{}, "PPOKit studio observation");
    }
    try
    {
        editor::DeclareCompute(files_.project, files_.compute.filename().string());
    }
    catch (...)
    {
        // A file that nothing names would be left behind, and the next page would not read it.
        std::error_code ignored;
        if (!existed) std::filesystem::remove(files_.compute, ignored);
        throw;
    }
    onDisk_ = ReadFiles();
    document_.KeepObservationFile();
    savedObservation_ = document_.ObservationJson(false);
}

std::string GraphEditorView::ChangedFile() const
{
    editor::FileTexts const now = ReadFiles();
    auto const same = [&](std::filesystem::path const& file) {
        auto const then = onDisk_.find(file);
        auto const found = now.find(file);
        return then == onDisk_.end() ? found == now.end() : found != now.end() && found->second == then->second;
    };
    return (same(files_.graph) ? files_.compute : files_.graph).filename().string();
}

bool GraphEditorView::FileMissing() const
{
    return !std::filesystem::exists(files_.graph)
        || (!files_.compute.empty() && onDisk_.count(files_.compute) != 0 && !std::filesystem::exists(files_.compute));
}

void GraphEditorView::KeepWithoutFile()
{
    std::string removed = files_.compute.filename().string();
    if (!std::filesystem::exists(files_.graph))
    {
        removed = files_.graph.filename().string();
        savedGraph_.clear();
    }
    else savedObservation_.clear();
    onDisk_ = ReadFiles();
    changes_ = {removed + " was removed"};
    RefreshDirty();
    fileRemoved_ = true;
    message_ = removed + " was removed: the drawing is kept. Save writes it again.";
}

void GraphEditorView::Change(std::string const& what, std::function<void(editor::GraphDocument&)> const& change)
{
    if (!ReadOnly()) (void)Apply(what, [&]() { change(document_); });
}

void GraphEditorView::SetTask(schema::TaskSchema task, std::string taskText)
{
    game_ = std::move(task);
    if (document_.HasObservation())
    {
        document_.FollowTask(std::move(taskText), game_);
        positionsStale_[NetworkIndex(Network::Observation)] = true;
        positionsStale_[NetworkIndex(Network::Rewards)] = true;
        positionsStale_[NetworkIndex(Network::Actions)] = true;
    }
    Revalidate();
}

void GraphEditorView::TakeRewardWeight(std::string const& reward, double weight)
{
    document_.TakeRewardWeight(reward, weight);
    nlohmann::ordered_json saved = nlohmann::ordered_json::parse(savedObservation_, nullptr, false);
    if (saved.is_object() && saved.contains("rewards") && saved.at("rewards").at("channels").contains(reward))
    {
        saved.at("rewards").at("channels").at(reward)["weight"] = weight;
        savedObservation_ = saved.dump(2) + "\n";
    }
    onDisk_ = ReadFiles();
    Revalidate();
    RefreshDirty();
}

void GraphEditorView::SetSignals(std::string const& description)
{
    document_.SetSignals(description);
    Revalidate();
    if (!document_.SignalsChanged() || dirty_) return;
    dirty_ = true;
    changes_ = {"the game changed its signals"};
}

void GraphEditorView::Revalidate()
{
    validation_ = document_.Validate(game_);
    // While a computation is not finished, the networks are drawn on the last one that was.
    if (validation_.computedTask) task_ = *validation_.computedTask;
    else if (document_.ObservationJson(false).empty()) task_ = game_;
    teamForm_.reset();
}

editor::FileTexts GraphEditorView::ReadFiles() const
{
    std::vector<std::filesystem::path> files{files_.graph};
    if (!files_.compute.empty()) files.push_back(files_.compute);
    return editor::TextsOnDisk(files);
}

void GraphEditorView::Changed()
{
    fileRemoved_ = false;
    Revalidate();
    positionsStale_.fill(true);
    RefreshDirty();
}

void GraphEditorView::RefreshDirty()
{
    dirty_ = document_.GraphJson() != savedGraph_ || document_.LayoutJson() != savedLayout_
        || document_.ObservationJson(false) != savedObservation_ || document_.SignalsChanged();
    if (!dirty_)
    {
        // Back to what was saved: nothing is left to save, whatever the path taken.
        changes_.clear();
    }
}

template<typename Operation>
bool GraphEditorView::Apply(std::string description, Operation&& operation)
{
    try
    {
        operation();
    }
    catch (std::invalid_argument const& error)
    {
        message_ = error.what();
        return false;
    }
    message_.clear();
    changes_.push_back(std::move(description));
    undoneChanges_.clear();
    Changed();
    return true;
}

std::vector<std::string> GraphEditorView::InputPortsOf(editor::EditorNode const& node) const
{
    if (editor::IsComputation(network_))
    {
        return editor::ObservationPorts(document_.At(network_), node);
    }
    std::optional<schema::BlockType> const type = schema::BlockTypeFromName(node.type);
    if (!type)
    {
        component::ComponentRef const* const component = FindComponent(node.type);
        return component != nullptr ? schema::ComponentInputPorts(*component->manifest) : std::vector<std::string>{};
    }
    if (!schema::HasNumberedPorts(*type))
    {
        bool const separateKeys = FlagParameter(node, "keys");
        return schema::BlockInputPorts(*type, 0, separateKeys);
    }
    // Every wired port (even with gaps, which the validation reports), then one free port
    // so that a new input can be dropped on it.
    std::vector<std::pair<std::size_t, std::string>> wired;
    for (editor::EditorEdge const& edge : document_.At(network_).edges)
    {
        bool const numbered = edge.target == node.name && edge.port.size() > 2 && edge.port.rfind("in", 0) == 0
            && edge.port.find_first_not_of("0123456789", 2) == std::string::npos && edge.port.size() <= 8;
        if (numbered)
        {
            wired.emplace_back(std::stoul(edge.port.substr(2)), edge.port);
        }
    }
    std::sort(wired.begin(), wired.end());
    std::vector<std::string> ports;
    for (auto const& [number, port] : wired)
    {
        ports.push_back(port);
    }
    ports.push_back(document_.NextNumberedPort(network_, node.name));
    return ports;
}

component::ComponentRef const* GraphEditorView::FindComponent(std::string const& type) const
{
    for (editor::ComponentLibrary const& library : libraries_)
    {
        for (component::ComponentRef const& candidate : library.components)
        {
            if (editor::ComponentType(candidate) == type)
            {
                return &candidate;
            }
        }
    }
    return nullptr;
}

void GraphEditorView::RefreshLibraries()
{
    if (document_.ComponentReferences() == librariesFor_)
    {
        return;
    }
    librariesFor_ = document_.ComponentReferences();
    libraries_ = document_.ComponentLibraries();
}

void GraphEditorView::DrawLibraries()
{
    std::string removed;
    for (editor::ComponentLibrary const& library : libraries_)
    {
        ImGui::PushID(library.reference.c_str());
        ImGui::TextDisabled("%s", library.reference.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("x"))
        {
            removed = library.reference;
        }
        ImGui::SetItemTooltip("Remove this library from network.json (its nodes stay, and are reported)");
        if (!library.error.empty())
        {
            ImGui::PushTextWrapPos(0.F);
            ImGui::TextColored(FaultText(), "%s", library.error.c_str());
            ImGui::PopTextWrapPos();
        }
        ImGui::PopID();
    }
    if (!removed.empty())
    {
        Apply("removed library " + removed, [&]() { document_.RemoveComponentLibrary(removed); });
    }
    DrawProjectLibraries();
    if (NativeDialogsAvailable() && !componentFolder_.empty())
    {
        if (ImGui::Button("Add a DLL..."))
        {
            if (std::optional<std::filesystem::path> const library = PickComponentLibrary(componentFolder_))
            {
                UseLibrary(*library);
            }
        }
        ItemTooltip("Choose a component library: it is copied into the project's components/ folder, and its blocks "
                    "appear above, ready to drag onto the graph.");
        return;
    }
    ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 3.F);
    bool const entered = ImGui::InputTextWithHint("##library", "library name or path", libraryBuffer_.data(),
        libraryBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    if ((ImGui::SmallButton("Add") || entered) && libraryBuffer_[0] != '\0')
    {
        std::string const reference = libraryBuffer_.data();
        Apply("added library " + reference, [&]() { document_.AddComponentLibrary(reference); });
        libraryBuffer_[0] = '\0';
    }
    ItemTooltip("A component DLL, by name (trackfilter finds trackfilter.dll or libtrackfilter.so) or path, relative to "
                "network.json. Put it in the project's components/ folder to have it offered above.");
}

void GraphEditorView::SetComponentFolder(std::filesystem::path folder)
{
    componentFolder_ = std::move(folder);
    ScanComponentFolder();
}

void GraphEditorView::ScanComponentFolder()
{
    componentFiles_.clear();
    std::error_code error;
    for (auto const& entry : std::filesystem::directory_iterator(componentFolder_, error))
    {
        std::string const extension = entry.path().extension().string();
        if (entry.is_regular_file(error) && (extension == ".dll" || extension == ".so" || extension == ".dylib"))
        {
            componentFiles_.push_back(entry.path());
        }
    }
    std::sort(componentFiles_.begin(), componentFiles_.end());
}

void GraphEditorView::DrawProjectLibraries()
{
    if (componentFolder_.empty())
    {
        return;
    }
    std::vector<std::string> const& used = document_.ComponentReferences();
    bool offered = false;
    for (std::filesystem::path const& file : componentFiles_)
    {
        std::string const reference = "components/" + file.filename().string();
        if (std::find(used.begin(), used.end(), reference) != used.end())
        {
            continue;
        }
        offered = true;
        ImGui::PushID(reference.c_str());
        ImGui::TextUnformatted(file.filename().string().c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("Use"))
        {
            UseLibrary(file);
        }
        ItemTooltip("Load this library: its blocks appear above.");
        ImGui::PopID();
    }
    if (componentFiles_.empty())
    {
        MutedWrapped("No library in components/ yet.");
    }
    else if (!offered && libraries_.empty())
    {
        MutedWrapped("Every library of components/ is in use.");
    }
    if (ImGui::SmallButton("Rescan components/"))
    {
        ScanComponentFolder();
    }
    ItemTooltip("Look again for libraries copied into the project's components/ folder.");
    if (!componentError_.empty())
    {
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextColored(FaultText(), "%s", componentError_.c_str());
        ImGui::PopTextWrapPos();
    }
}

void GraphEditorView::UseLibrary(std::filesystem::path const& library)
{
    componentError_.clear();
    std::filesystem::path const target = componentFolder_ / library.filename();
    std::error_code error;
    if (!std::filesystem::equivalent(library, target, error))
    {
        std::filesystem::create_directories(componentFolder_, error);
        std::filesystem::copy_file(library, target, std::filesystem::copy_options::overwrite_existing, error);
        if (error)
        {
            componentError_ = "Cannot copy " + library.string() + " into components/: " + error.message();
            return;
        }
    }
    std::string const reference = "components/" + library.filename().string();
    Apply("added library " + reference, [&]() { document_.AddComponentLibrary(reference); });
    ScanComponentFolder();
}

void GraphEditorView::DrawComponentParameters(editor::EditorNode const& node)
{
    component::ComponentRef const* const component = FindComponent(node.type);
    if (component == nullptr)
    {
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextColored(FaultText(), "No library of this graph provides %s: add its library in the palette.",
            node.type.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    std::string const name = node.name;
    nlohmann::ordered_json config = node.parameters.value("config", nlohmann::ordered_json::object());
    for (component::SettingSpec const& setting : component->manifest->config)
    {
        ImGui::PushID(setting.name.c_str());
        bool changed = false;
        if (setting.type == component::SettingSpec::Type::Bool)
        {
            bool value = config.value(setting.name, setting.defaultValue != 0.0);
            changed = ImGui::Checkbox(setting.name.c_str(), &value);
            config[setting.name] = value;
        }
        else
        {
            double value = config.value(setting.name, setting.defaultValue);
            char const* const format = setting.type == component::SettingSpec::Type::Int ? "%.0f" : "%.6g";
            ImGui::InputScalar(setting.name.c_str(), ImGuiDataType_Double, &value, nullptr, nullptr, format);
            // Written once the field is left (Enter, Tab or a click elsewhere), not at every keystroke.
            changed = ImGui::IsItemDeactivatedAfterEdit();
            value = std::clamp(value, setting.minimum, setting.maximum);
            if (setting.type == component::SettingSpec::Type::Int)
            {
                value = std::round(value);
            }
            config[setting.name] = value;
        }
        ImGui::SetItemTooltip("Default %g, range [%g, %g]. Type a value, then Enter.", setting.defaultValue,
            setting.minimum, setting.maximum);
        if (changed)
        {
            Apply("changed " + name, [&]() { document_.SetParameter(network_, name, "config", config); });
        }
        ImGui::PopID();
    }
    if (component->manifest->config.empty())
    {
        ImGui::TextDisabled("No setting.");
    }
}

} // namespace ppokit::studio
