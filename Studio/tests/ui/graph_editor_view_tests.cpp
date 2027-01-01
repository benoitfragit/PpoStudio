// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The imnodes editor view, run headless: real ImGui and imnodes frames without a
 *        renderer. Draws the Blue graph (every block kind but Bernoulli), a broken graph,
 *        both networks, keyboard undo/redo and saving, and types in the number fields of
 *        the inspector (convolution counts, layers and width, mask fill, log-std bounds).
 */
#include "page_text.hpp"
#include "graph_blocks.hpp"
#include "graph_editor_view.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/recent_projects.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

using namespace ppokit;
using editor::Network;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream file(path);
    std::stringstream text;
    text << file.rdbuf();
    return text.str();
}

/** @brief ImGui and imnodes contexts for headless frames; the font atlas is built in memory. */
class HeadlessImGui final
{
public:
    HeadlessImGui()
    {
        ImGui::CreateContext();
        ImNodes::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1600.F, 900.F);
        io.DeltaTime = 1.F / 60.F;
        io.IniFilename = nullptr;
        // Like the studio renderer, so that fonts are rebuilt at every zoom size.
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
    }
    ~HeadlessImGui()
    {
        ImNodes::DestroyContext();
        ImGui::DestroyContext();
    }
    HeadlessImGui(HeadlessImGui const&) = delete;
    HeadlessImGui& operator=(HeadlessImGui const&) = delete;

    /** @brief One full frame of the editor in a full-screen window. */
    template <typename View>
    static void Frame(View& view)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("PPOKit studio", nullptr, ImGuiWindowFlags_NoDecoration);
        view.Draw();
        ImGui::End();
        ImGui::Render();
        AcceptTextures(*ImGui::GetDrawData());
    }

    /** @brief Plays the renderer: every texture ImGui asks for is accepted, none is uploaded. */
    static void AcceptTextures(ImDrawData const& data)
    {
        if (data.Textures == nullptr)
        {
            return;
        }
        for (ImTextureData* texture : *data.Textures)
        {
            if (texture->Status == ImTextureStatus_WantCreate)
            {
                texture->SetTexID(static_cast<ImTextureID>(texture->UniqueID + 1));
                texture->SetStatus(ImTextureStatus_OK);
            }
            else if (texture->Status == ImTextureStatus_WantUpdates)
            {
                texture->SetStatus(ImTextureStatus_OK);
            }
            else if (texture->Status == ImTextureStatus_WantDestroy)
            {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }

    /** @brief One frame, returning the text it draws (the status bar included), as ImGui logs it. */
    static std::string FrameText(studio::GraphEditorView& view)
    {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("PPOKit studio", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::LogToBuffer(4);
        view.Draw();
        std::string const text = EndLog();
        ImGui::End();
        ImGui::Render();
        AcceptTextures(*ImGui::GetDrawData());
        return text;
    }

    /** @brief Presses `key` for one frame, then releases it. */
    static void Press(studio::GraphEditorView& view, ImGuiKey key)
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(key, true);
        Frame(view);
        io.AddKeyEvent(key, false);
        Frame(view);
    }

    /** @brief Types `text`, one character per frame. */
    static void Type(studio::GraphEditorView& view, char const* text)
    {
        for (char const* character = text; *character != '\0'; ++character)
        {
            ImGui::GetIO().AddInputCharacter(static_cast<unsigned int>(*character));
            Frame(view);
        }
    }

    /** @brief Presses Ctrl + `key` for one frame, then releases it. */
    static void Chord(studio::GraphEditorView& view, ImGuiKey key)
    {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Ctrl, true);
        io.AddKeyEvent(key, true);
        Frame(view);
        io.AddKeyEvent(key, false);
        io.AddKeyEvent(ImGuiMod_Ctrl, false);
        Frame(view);
    }
};

void DrawsTheBlueGraph(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    auto document = editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS));
    studio::GraphEditorView view(task, std::move(document), {});
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    view.SelectNetwork(Network::Critic);
    for (int frame = 0; frame < 2; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "the Blue graph is drawn valid");
    Check(!view.Dirty(), "drawing does not modify the graph");
}

/** @brief The Blue graph is fitted (below 100 %), zooms around a point, stays unmodified and fits again. */
void ZoomsAndFits(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    auto document = editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS));
    studio::GraphEditorView view(task, std::move(document), {});
    for (int frame = 0; frame < 5; ++frame)
    {
        imgui.Frame(view);
    }
    view.FitCanvas();
    for (int frame = 0; frame < 4; ++frame)
    {
        imgui.Frame(view);
    }
    float const fitted = view.Zoom();
    std::string const layout = view.Document().LayoutJson();
    Check(fitted < 1.F && fitted >= 0.3F, "the Blue actor is fitted to the canvas, below 100 %");
    view.ZoomCanvas(1.5F, ImVec2(100.F, 100.F));
    imgui.Frame(view);
    Check(std::abs(view.Zoom() - fitted * 1.5F) < 1e-4F, "zooming multiplies the zoom");
    view.ZoomCanvas(100.F, ImVec2(0.F, 0.F));
    Check(view.Zoom() == 2.5F, "the zoom stops at 250 %");
    imgui.Frame(view);
    view.FitCanvas();
    for (int frame = 0; frame < 4; ++frame)
    {
        imgui.Frame(view); // The fit waits for the node sizes to settle.
    }
    // Text sizes round differently at 250 %: the measured network differs by a few pixels.
    Check(std::abs(view.Zoom() - fitted) < 0.02F * fitted, "Fit comes back to the fitted zoom");
    Check(!view.Dirty(), "zooming does not modify the graph");
    Check(view.Document().LayoutJson() == layout, "zooming keeps the saved positions (at 100 %)");
}

/** @brief Nodes placed automatically (no layout file) do not overlap in a column. */
void PlacesWithoutOverlap()
{
    auto const document = editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS));
    std::vector<editor::EditorNode> const& nodes = document.At(Network::Actor).nodes;
    for (std::size_t first = 0; first < nodes.size(); ++first)
    {
        for (std::size_t second = first + 1; second < nodes.size(); ++second)
        {
            bool const sameColumn = nodes[first].position.x == nodes[second].position.x;
            float const distance = std::abs(nodes[first].position.y - nodes[second].position.y);
            Check(!sameColumn || distance >= 140.F,
                nodes[first].name + " and " + nodes[second].name + " are at least one node apart");
        }
    }
}

void DrawsErrors(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    auto document = editor::GraphDocument::Open(R"({
      "schema": "ppokit.graph/2",
      "actor": { "nodes": { "own": { "type": "input", "from": "observation.own" },
                            "joined": { "type": "concat" },
                            "odd": { "type": "transformer" } },
                 "edges": [ ["own", "joined.in1"], ["own", "joined.in3"], ["own", "missing"] ] }
    })");
    studio::GraphEditorView view(task, std::move(document), {});
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(!view.LastValidation().valid && !view.LastValidation().message.empty(),
        "a broken graph is drawn with its error");
}

/**
 * @brief A Conv 1D on the lidar of Blue: drawn with its layout, its settings shown in the
 *        inspector without modifying the graph, and a wrong setting drawn with its error.
 */
void DrawsConvolution(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const lidar = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, lidar, "from", "observation.lidar");
    std::string const scan = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {240, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {480, 0});
    document.Connect(Network::Actor, lidar, scan, "");
    document.Connect(Network::Actor, scan, policy, "");
    std::string const own = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, own, "from", "observation.own");
    document.Connect(Network::Critic, own, document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const graph = document.GraphJson();

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(scan);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "a Conv 1D from the palette is drawn valid: " + view.LastValidation().message);
    Check(view.LastValidation().actorLayouts.count(scan) == 1
            && view.LastValidation().actorLayouts.at(scan) == "8 filters x 61 positions",
        "the view knows how to read the output of the Conv 1D");
    Check(view.Document().GraphJson() == graph, "drawing a Conv 1D and its settings does not modify the graph");

    auto broken = editor::GraphDocument::Open(graph);
    broken.SetParameter(Network::Actor, scan, "channels", 2);
    studio::GraphEditorView brokenView(task, std::move(broken), {});
    brokenView.OpenSettings(scan);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(brokenView);
    }
    Check(!brokenView.LastValidation().valid && brokenView.LastValidation().node == scan
            && brokenView.LastValidation().detail.find("is not a multiple of channels 2") != std::string::npos,
        "a Conv 1D whose channels do not divide its input is drawn with its error: "
            + brokenView.LastValidation().message);
}

/**
 * @brief A Conv 2D after a layer of 24 values: drawn with its error until its grid is set,
 *        then with its layout, its settings shown in the inspector without modifying the graph.
 */
void DrawsGridConvolution(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const lifted = document.AddNode(Network::Actor, schema::BlockType::Dense, {240, 0});
    document.SetParameter(Network::Actor, lifted, "width", 24);
    std::string const grid = document.AddNode(Network::Actor, schema::BlockType::Conv2d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, own, lifted, "");
    document.Connect(Network::Actor, lifted, grid, "");
    document.Connect(Network::Actor, grid, policy, "");
    std::string const criticOwn = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, criticOwn, "from", "observation.own");
    document.Connect(Network::Critic, criticOwn,
        document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const fromPalette = document.GraphJson();

    studio::GraphEditorView fresh(task, editor::GraphDocument::Open(fromPalette), {});
    fresh.OpenSettings(grid);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(fresh);
    }
    Check(!fresh.LastValidation().valid && fresh.LastValidation().node == grid
            && fresh.LastValidation().detail.find("is not channels 1 x height 3 x width 3") != std::string::npos,
        "a Conv 2D from the palette asks for its grid: " + fresh.LastValidation().message);
    Check(fresh.Document().GraphJson() == fromPalette, "drawing the error of a Conv 2D does not modify the graph");

    document.SetParameters(Network::Actor, grid, nlohmann::ordered_json{{"height", 4}, {"width", 6},
        {"padding", "circular_width"}});
    std::string const graph = document.GraphJson();
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(grid);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "a Conv 2D with its grid is drawn valid: " + view.LastValidation().message);
    Check(view.LastValidation().actorLayouts.count(grid) == 1
            && view.LastValidation().actorLayouts.at(grid) == "8 filters x 4 rows x 6 columns",
        "the view knows how to read the output of the Conv 2D");
    Check(view.Document().GraphJson() == graph, "drawing a Conv 2D and its settings does not modify the graph");
}

/** @brief The panel on the right of the canvas, or null: not one of the lists inside it. */
ImGuiWindow* BlockPanel()
{
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    {
        std::string const name = window->Name;
        std::size_t const panel = name.find("block-panel");
        if (panel != std::string::npos && name.find('/', panel) == std::string::npos) return window;
    }
    return nullptr;
}

/**
 * @brief Identifier of the number field `label` of a node of the actor shown in the
 *        inspector (its text box), or 0: the view scopes it by network and node.
 */
ImGuiID NumberFieldId(std::string const& node, char const* label)
{
    ImGuiWindow const* const panel = BlockPanel();
    if (panel == nullptr) return 0;
    int const network = static_cast<int>(Network::Actor);
    ImGuiID const networkScope = ImHashData(&network, sizeof(network), panel->ID);
    // The name of the setting is beside its field: the field has it as an identifier only.
    return ImHashStr(("##" + std::string(label)).c_str(), 0, ImHashStr(node.c_str(), 0, networkScope));
}

/** @brief Puts the keyboard in the number field `label` of `node`, as a click in it would, its text selected. */
bool EnterNumberField(HeadlessImGui& imgui, studio::GraphEditorView& view, std::string const& node, char const* label)
{
    ImGuiID const field = NumberFieldId(node, label);
    ImGui::ActivateItemByID(field);
    ImGui::GetCurrentContext()->NavNextActivateFlags = ImGuiActivateFlags_PreferInput;
    imgui.Frame(view);
    imgui.Frame(view);
    return field != 0 && ImGui::GetActiveID() == field;
}

/** @brief A count of a node of the actor, as graph.json holds it. */
int CountOf(studio::GraphEditorView const& view, std::string const& node, char const* key)
{
    for (editor::EditorNode const& candidate : view.Document().At(Network::Actor).nodes)
    {
        if (candidate.name == node)
        {
            return candidate.parameters.value(key, 0);
        }
    }
    return -1;
}

/** @brief A real setting of a node of the actor, as graph.json holds it; NaN when the node does not have it. */
double RealOf(studio::GraphEditorView const& view, std::string const& node, char const* key)
{
    for (editor::EditorNode const& candidate : view.Document().At(Network::Actor).nodes)
    {
        if (candidate.name == node)
        {
            return candidate.parameters.value(key, std::nan(""));
        }
    }
    return std::nan("");
}

/**
 * @brief Typing in the count fields of a Conv 1D: digits are held while the field is edited,
 *        applied once when it is left (Enter, Tab, another node selected), given up on
 *        Escape; a step button applies when it is released, without Enter; a value out of
 *        range is refused with a message.
 */
void TypesConvolutionCounts(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const lidar = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, lidar, "from", "observation.lidar");
    std::string const scan = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {240, 0});
    std::string const deeper = document.AddNode(Network::Actor, schema::BlockType::Conv1d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, lidar, scan, "");
    document.Connect(Network::Actor, scan, deeper, "");
    document.Connect(Network::Actor, deeper, policy, "");
    std::string const own = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, own, "from", "observation.own");
    document.Connect(Network::Critic, own, document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const graph = document.GraphJson();

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(scan);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }

    // Enter applies what was typed, once.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard");
    imgui.Type(view, "16");
    Check(CountOf(view, scan, "filters") == 8 && !view.Dirty(), "digits being typed are not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, scan, "filters") == 16 && view.Dirty()
            && view.LastValidation().actorLayouts.at(scan) == "16 filters x 61 positions",
        "Enter applies the count typed and the graph is validated again");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the count typed is one undo step, whatever its number of digits");

    // Escape gives up.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard again");
    imgui.Type(view, "32");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the count typed");

    // A value out of range is refused, with a message in the status bar.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard a third time");
    imgui.Type(view, "0");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Filters: at least 1") != std::string::npos,
        "a count of zero is refused with a message");
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard a fourth time");
    imgui.Type(view, "5000");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Filters: at most 4096") != std::string::npos,
        "a count above the largest size is refused with a message");

    // Tab leaves the field: the count is applied.
    Check(EnterNumberField(imgui, view, scan, "Kernel"), "the Kernel field takes the keyboard");
    imgui.Type(view, "5");
    Check(CountOf(view, scan, "kernel") == 3, "the kernel being typed is not applied");
    imgui.Press(view, ImGuiKey_Tab);
    imgui.Frame(view);
    Check(CountOf(view, scan, "kernel") == 5, "leaving the field with Tab applies the count");

    // A step button applies when it is released, without Enter.
    ImGui::ClearActiveID();
    imgui.Frame(view);
    ImGui::ActivateItemByID(ImHashStr("+", 0, NumberFieldId(scan, "Stride")));
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, scan, "stride") == 2, "the + button applies the next count");

    // Selecting another node leaves the field: the count is applied to the node it was typed for, and the same
    // field of the node now shown does not take over the text.
    Check(EnterNumberField(imgui, view, scan, "Filters"), "the Filters field takes the keyboard a last time");
    imgui.Type(view, "12");
    view.OpenSettings(deeper);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, scan, "filters") == 12 && view.LastValidation().valid,
        "selecting another node applies the count being typed to its node");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, deeper, "filters") == 8 && ImGui::GetActiveID() == 0,
        "the node selected meanwhile keeps its own count: its field did not take over the text");
}

/** @brief A Conv 2D from the palette, after a layer of 24 values: typing its grid makes the graph valid. */
void TypesTheGridOfAConvolution(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const lifted = document.AddNode(Network::Actor, schema::BlockType::Dense, {240, 0});
    document.SetParameter(Network::Actor, lifted, "width", 24);
    std::string const grid = document.AddNode(Network::Actor, schema::BlockType::Conv2d, {480, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {720, 0});
    document.Connect(Network::Actor, own, lifted, "");
    document.Connect(Network::Actor, lifted, grid, "");
    document.Connect(Network::Actor, grid, policy, "");
    std::string const criticOwn = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, criticOwn, "from", "observation.own");
    document.Connect(Network::Critic, criticOwn,
        document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(grid);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(!view.LastValidation().valid, "a Conv 2D from the palette asks for its grid");
    Check(EnterNumberField(imgui, view, grid, "Height"), "the Height field takes the keyboard");
    imgui.Type(view, "4");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, grid, "height") == 4 && !view.LastValidation().valid
            && view.LastValidation().detail.find("is not channels 1 x height 4 x width 3") != std::string::npos,
        "the height typed is applied and the message follows: " + view.LastValidation().message);
    Check(EnterNumberField(imgui, view, grid, "Width"), "the Width field takes the keyboard");
    imgui.Type(view, "6");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, grid, "width") == 6 && view.LastValidation().valid
            && view.LastValidation().actorLayouts.at(grid) == "8 filters x 4 rows x 6 columns",
        "typing the grid of the input makes the Conv 2D valid: " + view.LastValidation().message);
}

/**
 * @brief An actor with every block whose inspector has a number field that is not a
 *        convolution count: two MLPs (Layers, Width), a max pool with a custom mask fill
 *        and a Gaussian head whose log-std follows the state (Log-std min and max).
 */
editor::GraphDocument NumberSettingsDocument()
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const red = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 200});
    document.SetParameter(Network::Actor, red, "from", "observation.red_tracks");
    std::string const best = document.AddNode(Network::Actor, schema::BlockType::MaskedPool, {240, 200});
    document.SetParameter(Network::Actor, best, "mode", "max");
    document.SetParameter(Network::Actor, best, "mask_fill", -1.0e9);
    std::string const features = document.AddNode(Network::Actor, schema::BlockType::Concat, {480, 0});
    std::string const trunk = document.AddNode(Network::Actor, schema::BlockType::Mlp, {720, 0});
    std::string const deeper = document.AddNode(Network::Actor, schema::BlockType::Mlp, {960, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {1200, 0});
    nlohmann::ordered_json logStd;
    logStd["log_std"] = "state";
    logStd["log_std_min"] = -20.F;
    logStd["log_std_max"] = 2.F;
    document.SetParameters(Network::Actor, policy, logStd);
    document.Connect(Network::Actor, red, best, "");
    document.Connect(Network::Actor, own, features, "in1");
    document.Connect(Network::Actor, best, features, "in2");
    document.Connect(Network::Actor, features, trunk, "");
    document.Connect(Network::Actor, trunk, deeper, "");
    document.Connect(Network::Actor, deeper, policy, "");
    std::string const criticOwn = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, criticOwn, "from", "observation.own");
    document.Connect(Network::Critic, criticOwn,
        document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    return document;
}

/** @brief Name of the node of `type` of rank `rank` (0 for the first) in the actor of `document`, or nothing. */
std::string NodeOfType(editor::GraphDocument const& document, char const* type, std::size_t rank = 0)
{
    for (editor::EditorNode const& node : document.At(Network::Actor).nodes)
    {
        if (node.type != type)
        {
            continue;
        }
        if (rank == 0)
        {
            return node.name;
        }
        --rank;
    }
    return {};
}

/**
 * @brief The inspector of an MLP, of a max pool with a mask fill and of a Gaussian head with a
 *        state log-std is drawn with the assertions of Dear ImGui on (its number fields must
 *        not ask InputInt, InputFloat or InputDouble for "Enter returns true"), without
 *        modifying the graph.
 */
void DrawsNumberSettings(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = NumberSettingsDocument();
    std::string const graph = document.GraphJson();
    std::string const trunk = NodeOfType(document, "mlp");
    std::string const best = NodeOfType(document, "masked_pool");
    std::string const policy = NodeOfType(document, "gaussian_head");
    studio::GraphEditorView view(task, std::move(document), {});
    for (std::string const& node : {trunk, best, policy})
    {
        view.OpenSettings(node);
        for (int frame = 0; frame < 3; ++frame)
        {
            imgui.Frame(view);
        }
        Check(view.LastValidation().valid, "the number settings of " + node + " are drawn on a valid graph: "
            + view.LastValidation().message);
    }
    Check(view.Document().GraphJson() == graph, "drawing the number settings does not modify the graph");
}

/**
 * @brief Typing Layers and Width of an MLP: held while the field is edited, applied once when
 *        it is left (Enter, Tab, another node selected), given up on Escape; a step button
 *        applies when it is released; a count below one is refused with a message.
 */
void TypesLayerCounts(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = NumberSettingsDocument();
    std::string const graph = document.GraphJson();
    std::string const trunk = NodeOfType(document, "mlp");
    std::string const deeper = NodeOfType(document, "mlp", 1);
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(trunk);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(!deeper.empty() && deeper != trunk, "the document has a second MLP");

    // Enter applies what was typed, once.
    Check(EnterNumberField(imgui, view, trunk, "Layers"), "the Layers field takes the keyboard");
    imgui.Type(view, "3");
    Check(CountOf(view, trunk, "layers") == 2 && !view.Dirty(), "the layers being typed are not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, trunk, "layers") == 3 && view.Dirty() && view.LastValidation().valid,
        "Enter applies the layers typed");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the layers typed are one undo step");

    // Escape gives up.
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard");
    imgui.Type(view, "128");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the width typed");

    // A count below one is refused, with a message in the status bar.
    Check(EnterNumberField(imgui, view, trunk, "Layers"), "the Layers field takes the keyboard again");
    imgui.Type(view, "0");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Layers: at least 1") != std::string::npos,
        "zero layers are refused with a message");
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard again");
    imgui.Type(view, "-8");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Width: at least 1") != std::string::npos,
        "a negative width is refused with a message");

    // Tab leaves the field: the width is applied, in one undo step whatever its number of digits.
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard a third time");
    imgui.Type(view, "128");
    Check(CountOf(view, trunk, "width") == 64, "the width being typed is not applied");
    imgui.Press(view, ImGuiKey_Tab);
    imgui.Frame(view);
    Check(CountOf(view, trunk, "width") == 128, "leaving the field with Tab applies the width");
    ImGui::ClearActiveID();
    imgui.Frame(view);
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the width typed is one undo step");

    // A step button applies when it is released, without Enter, with the step of its field.
    ImGui::ActivateItemByID(ImHashStr("+", 0, NumberFieldId(trunk, "Width")));
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, trunk, "width") == 72, "the + button of Width adds 8");

    // Selecting another node leaves the field: the width goes to the node it was typed for.
    Check(EnterNumberField(imgui, view, trunk, "Width"), "the Width field takes the keyboard a last time");
    imgui.Type(view, "32");
    view.OpenSettings(deeper);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(CountOf(view, trunk, "width") == 32 && view.LastValidation().valid,
        "selecting another node applies the width being typed to its node");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, deeper, "width") == 64 && ImGui::GetActiveID() == 0,
        "the MLP selected meanwhile keeps its own width: its field did not take over the text");
}

/**
 * @brief Typing the mask fill of a max pool and the log-std bounds of a Gaussian head: applied
 *        once when the field is left, given up on Escape (also when the value shown is
 *        rounded), a fill that is not finite refused with its message, and bounds in the
 *        wrong order reported by the validation as before.
 */
void TypesRealSettings(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = NumberSettingsDocument();
    std::string const best = NodeOfType(document, "masked_pool");
    std::string const policy = NodeOfType(document, "gaussian_head");
    std::string const trunk = NodeOfType(document, "mlp");
    // A bound with more digits than its field shows ("-4.123").
    document.SetParameter(Network::Actor, policy, "log_std_min", -4.12345F);
    std::string const graph = document.GraphJson();
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(best);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }

    // Mask fill: Enter applies once, Escape gives up, a value that is not finite is refused.
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard");
    imgui.Type(view, "-5.5");
    Check(RealOf(view, best, "mask_fill") == -1.0e9 && !view.Dirty(), "the fill being typed is not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, best, "mask_fill") == -5.5 && view.LastValidation().valid, "Enter applies the fill typed");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the fill typed is one undo step");
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard again");
    imgui.Type(view, "7");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the fill typed");
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard a third time");
    imgui.Type(view, "1e999");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph
            && imgui.FrameText(view).find("Mask fill must be finite.") != std::string::npos,
        "a fill that is not finite is refused with its message");

    // Selecting another node leaves the field: the fill goes to the pool, not to the node now shown.
    Check(EnterNumberField(imgui, view, best, "Mask fill"), "the Mask fill field takes the keyboard a last time");
    imgui.Type(view, "-3");
    view.OpenSettings(trunk);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(RealOf(view, best, "mask_fill") == -3.0 && std::isnan(RealOf(view, trunk, "mask_fill")),
        "selecting another node applies the fill being typed to its pool");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "that fill is one undo step");

    // Log-std bounds: Escape leaves a bound as it is, even one the field shows rounded.
    view.OpenSettings(policy);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(EnterNumberField(imgui, view, policy, "Log-std min"), "the Log-std min field takes the keyboard");
    imgui.Type(view, "-9");
    imgui.Press(view, ImGuiKey_Escape);
    imgui.Frame(view);
    Check(view.Document().GraphJson() == graph, "Escape gives up the bound typed and keeps every digit of the old one");

    // Enter applies a bound, once; Tab too.
    Check(EnterNumberField(imgui, view, policy, "Log-std min"), "the Log-std min field takes the keyboard again");
    imgui.Type(view, "-6.5");
    Check(RealOf(view, policy, "log_std_min") == static_cast<double>(-4.12345F),
        "the bound being typed is not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, policy, "log_std_min") == -6.5 && view.LastValidation().valid, "Enter applies the bound typed");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the bound typed is one undo step");
    Check(EnterNumberField(imgui, view, policy, "Log-std max"), "the Log-std max field takes the keyboard");
    imgui.Type(view, "1.5");
    imgui.Press(view, ImGuiKey_Tab);
    imgui.Frame(view);
    Check(RealOf(view, policy, "log_std_max") == 1.5 && view.LastValidation().valid,
        "leaving the field with Tab applies the bound");

    // Bounds in the wrong order are applied and reported by the validation, as before.
    ImGui::ClearActiveID();
    imgui.Frame(view);
    Check(EnterNumberField(imgui, view, policy, "Log-std min"), "the Log-std min field takes the keyboard a last time");
    imgui.Type(view, "3");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, policy, "log_std_min") == 3.0 && !view.LastValidation().valid
            && view.LastValidation().node == policy,
        "a minimum above the maximum is shown with its error on the head: " + view.LastValidation().message);
}

/**
 * @brief A GRU from the palette: drawn valid with the memory it keeps, on the node and in
 *        the inspector, without modifying the graph; its width typed in the inspector is
 *        applied when the field is left, in one undo step, and a width of zero is refused.
 */
void DrawsAndTypesMemory(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const memory = document.AddNode(Network::Actor, schema::BlockType::Gru, {240, 0});
    std::string const policy = document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {480, 0});
    document.Connect(Network::Actor, own, memory, "");
    document.Connect(Network::Actor, memory, policy, "");
    std::string const state = document.AddNode(Network::Critic, schema::BlockType::Input, {0, 0});
    document.SetParameter(Network::Critic, state, "from", "observation.own");
    document.Connect(Network::Critic, state, document.AddNode(Network::Critic, schema::BlockType::Value, {240, 0}), "");
    std::string const graph = document.GraphJson();

    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(memory);
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    std::string const drawn = imgui.FrameText(view);
    Check(view.LastValidation().valid, "a GRU from the palette is drawn valid: " + view.LastValidation().message);
    Check(view.LastValidation().actorLayouts.count(memory) == 1
            && drawn.find("memory of 32 values, cleared at each episode") != std::string::npos
            && drawn.find("State memory of 32 values") != std::string::npos,
        "the node and the inspector say what the GRU remembers");
    Check(view.Document().GraphJson() == graph, "drawing a GRU and its setting does not modify the graph");

    Check(EnterNumberField(imgui, view, memory, "Width"), "the Width field of the GRU takes the keyboard");
    imgui.Type(view, "16");
    Check(CountOf(view, memory, "width") == 32 && !view.Dirty(), "the width being typed is not applied");
    imgui.Press(view, ImGuiKey_Enter);
    Check(CountOf(view, memory, "width") == 16 && view.LastValidation().valid
            && view.LastValidation().actorLayouts.at(memory) == "memory of 16 values, cleared at each episode",
        "Enter applies the width typed: the memory has that size");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == graph, "the width typed is one undo step");

    Check(EnterNumberField(imgui, view, memory, "Width"), "the Width field takes the keyboard again");
    imgui.Type(view, "0");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().GraphJson() == graph && imgui.FrameText(view).find("Width: at least 1") != std::string::npos,
        "a memory of zero values is refused with a message");
}

void KeyboardUndoRedo(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    document.AddNode(Network::Actor, schema::BlockType::Dense, {0, 0});
    studio::GraphEditorView view(task, std::move(document), {});
    imgui.Frame(view);
    Check(view.Document().At(Network::Actor).nodes.size() == 1, "the document is shown as given");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().At(Network::Actor).nodes.empty(), "Ctrl+Z undoes");
    Check(view.Dirty(), "a document that differs from the one opened is to save");
    imgui.Chord(view, ImGuiKey_Y);
    Check(view.Document().At(Network::Actor).nodes.size() == 1, "Ctrl+Y redoes");
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "back to the document as opened, nothing is to save");
}

/** @brief A click of a mouse button at a point of the screen: the pointer moves, presses, then releases. */
void Click(HeadlessImGui& imgui, studio::GraphEditorView& view, ImVec2 point, ImGuiMouseButton button = ImGuiMouseButton_Left)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(button, true);
    imgui.Frame(view);
    io.AddMouseButtonEvent(button, false);
    imgui.Frame(view);
    imgui.Frame(view);
}

/** @brief Two clicks at the same point, close enough in time to be a double-click. */
void DoubleClick(HeadlessImGui& imgui, studio::GraphEditorView& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    imgui.Frame(view);
    for (int click = 0; click < 2; ++click)
    {
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        imgui.Frame(view);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        imgui.Frame(view);
    }
    imgui.Frame(view);
}

/** @brief An input, then two dense layers one after the other: three blocks, two wires. */
editor::GraphDocument Chain()
{
    editor::GraphDocument document;
    std::string const input = document.AddNode(Network::Actor, schema::BlockType::Input, {40, 60});
    std::string const first = document.AddNode(Network::Actor, schema::BlockType::Dense, {330, 60});
    std::string const second = document.AddNode(Network::Actor, schema::BlockType::Dense, {620, 60});
    document.Connect(Network::Actor, input, first, "");
    document.Connect(Network::Actor, first, second, "");
    return document;
}

/** @brief Frames until the canvas has measured its blocks and fitted them. */
void Settle(HeadlessImGui& imgui, studio::GraphEditorView& view)
{
    for (int frame = 0; frame < 6; ++frame)
    {
        imgui.Frame(view);
    }
}

std::size_t NodeCount(studio::GraphEditorView const& view)
{
    return view.Document().At(Network::Actor).nodes.size();
}

std::size_t WireCount(studio::GraphEditorView const& view)
{
    return view.Document().At(Network::Actor).edges.size();
}

/** @brief Whether the actor has a wire from `source` to `target`. */
bool Wired(studio::GraphEditorView const& view, std::string const& source, std::string const& target)
{
    for (editor::EditorEdge const& wire : view.Document().At(Network::Actor).edges)
    {
        if (wire.source == source && wire.target == target)
        {
            return true;
        }
    }
    return false;
}

/** @brief Middle of the entry at `row` (from 0) of the popup menu that is open, in screen pixels. */
ImVec2 MenuEntry(int row)
{
    for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
    {
        if (window->Active && (window->Flags & ImGuiWindowFlags_Popup) != 0 && (window->Flags & ImGuiWindowFlags_Tooltip) == 0)
        {
            ImGuiStyle const& style = ImGui::GetStyle();
            float const line = ImGui::GetTextLineHeight() + style.ItemSpacing.y;
            return ImVec2(window->Pos.x + window->Size.x * 0.5F,
                window->Pos.y + style.WindowPadding.y + line * (static_cast<float>(row) + 0.5F) - style.ItemSpacing.y * 0.5F);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/**
 * @brief Removing: Delete, the Remove button and the right-click menu remove the selected
 *        block with its wires; a selected wire is removed alone; each is one undo step; the
 *        Remove button does nothing while nothing is selected.
 */
void RemovesBlocksAndWires(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    std::string const before = view.Document().GraphJson();

    Click(imgui, view, view.NodeCenter("dense_1"));
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "Delete removes the selected block and its two connections");
    Check(view.UnsavedChangesText() == "removed dense_1" && view.Dirty(), "the removal is noted as an unsaved change");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before && !view.Dirty(), "one undo brings the block back with its connections");
    imgui.Chord(view, ImGuiKey_Y);
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "redo removes it again");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    Click(imgui, view, view.NodeCenter("dense_1"));
    Click(imgui, view, view.LastHotspots().remove);
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "the Remove button removes the selected block and its connections");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    Check(view.Document().GraphJson() == before, "one undo puts back what the Remove button removed");

    // Nothing selected: a click on the empty canvas, then on Remove, changes nothing.
    ImVec2 const empty(view.CanvasOrigin().x + 30.F, view.CanvasOrigin().y + 600.F);
    Click(imgui, view, empty);
    Click(imgui, view, view.LastHotspots().remove);
    Check(view.Document().GraphJson() == before, "Remove does nothing while nothing is selected");

    Click(imgui, view, view.NodeCenter("dense_2"), ImGuiMouseButton_Right);
    // The menu lies over the canvas: the wheel and the clicks are for the menu.
    float const zoom = view.Zoom();
    ImVec2 const removeEntry = MenuEntry(1);
    ImGui::GetIO().AddMousePosEvent(removeEntry.x, removeEntry.y);
    imgui.Frame(view);
    ImGui::GetIO().AddMouseWheelEvent(0.F, 1.F);
    imgui.Frame(view);
    imgui.Frame(view);
    Check(view.Zoom() == zoom, "the wheel over the menu of a block does not zoom the canvas");
    Click(imgui, view, removeEntry);
    Check(view.UnsavedChangesText() == "removed dense_2", "Remove is the only change: " + view.UnsavedChangesText());
    Check(NodeCount(view) == 2 && WireCount(view) == 1 && Wired(view, "input_1", "dense_1"),
        "right-click then Remove removes the block and its connection");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    ImVec2 const middle = view.WireMiddle(1);
    Click(imgui, view, ImVec2(view.CanvasOrigin().x + middle.x, view.CanvasOrigin().y + middle.y));
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 3 && WireCount(view) == 1 && !Wired(view, "dense_1", "dense_2"),
        "Delete removes the selected connection and leaves the blocks");
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo brings the connection back");

    // The same through the class, without a frame in between: what a test or a caller selects is removed.
    view.SelectWire(0);
    view.RemoveSelection();
    Check(WireCount(view) == 1 && !Wired(view, "input_1", "dense_1"), "a wire selected through the view is removed");
    view.SelectNode("dense_2");
    view.RemoveSelection();
    Check(NodeCount(view) == 2 && WireCount(view) == 0, "a block selected through the view is removed with its wire");
}

/**
 * @brief "Show" beside a problem: a pin left unwired is shown on the canvas, the whole network
 *        fitted and the block selected, without a panel over it; a setting that is named
 *        opens the settings of its block.
 */
void ShowsTheProblem(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, editor::GraphDocument::Open(ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS)), {});
    Settle(imgui, view);
    Check(view.LastValidation().valid, "the Blue actor validates: " + view.ValidationText());
    view.FitCanvas();
    Settle(imgui, view);
    float const fitted = view.Zoom();
    std::size_t const blocks = NodeCount(view);
    view.SelectWire(0);
    view.RemoveSelection();
    Settle(imgui, view);
    editor::Validation const problem = view.LastValidation();
    Check(!problem.valid && !problem.node.empty() && problem.detail.find("not wired") != std::string::npos,
        "a block whose input was unwired is the problem: " + view.ValidationText());
    view.ZoomCanvas(100.F, ImVec2(0.F, 0.F));
    imgui.Frame(view);
    view.ShowProblem();
    Settle(imgui, view);
    Check(view.ShownPanel() == studio::GraphEditorView::Panel::None, "a pin to wire opens no panel");
    Check(std::abs(view.Zoom() - fitted) < 0.02F * fitted, "the whole network is back in view");
    view.RemoveSelection();
    auto const& nodes = view.Document().At(Network::Actor).nodes;
    Check(NodeCount(view) == blocks - 1
            && std::none_of(nodes.begin(), nodes.end(), [&](auto const& node) { return node.name == problem.node; }),
        "and the block is the one selected");

    // The input of this chain names no observation of the task: a setting, "from".
    studio::GraphEditorView chain(task, Chain(), {});
    Settle(imgui, chain);
    Check(chain.LastValidation().node == "input_1" && chain.LastValidation().field == "from",
        "a setting of a block is the problem: " + chain.ValidationText());
    chain.ShowProblem();
    Settle(imgui, chain);
    Check(chain.ShownPanel() == studio::GraphEditorView::Panel::Settings && chain.SettingsNode() == "input_1",
        "a setting that is named opens the settings of its block");
}

/**
 * @brief The critic of a team, chosen with the mouse only: "Show" beside the problem opens the panel,
 *        the block then the groups are taken in their lists, and the network trains.
 */
void ChoosesTheTeamCritic(HeadlessImGui& imgui)
{
    using Panel = studio::GraphEditorView::Panel;
    auto const task = schema::LoadTaskSchema(PPOKIT_TEAM_GRAPH "/task.json");
    std::string const written = editor::GraphDocument::Open(ReadFile(PPOKIT_TEAM_GRAPH "/network.json")).GraphJson();
    nlohmann::ordered_json network = nlohmann::ordered_json::parse(written);
    network.erase("team_critic");
    editor::GraphDocument document = editor::GraphDocument::Open(network.dump());
    document.SetTeamCriticRequired(true);
    studio::GraphEditorView view(task, std::move(document), {});
    Settle(imgui, view);
    Check(view.ShownPanel() == Panel::None && view.LastHotspots().teamCritic.x == 0.F,
        "beside the actor, nothing speaks of the team critic");
    view.ShowProblem();
    Settle(imgui, view);
    Check(view.ShownPanel() == Panel::Team, "Show opens what the critic of the team sees");
    Click(imgui, view, view.LastHotspots().teamCritic);
    Check(view.ShownPanel() == Panel::None, "its button closes it");
    Click(imgui, view, view.LastHotspots().teamCritic);
    Check(view.ShownPanel() == Panel::Team, "and opens it again");
    Settle(imgui, view);

    // Nothing can be given to a group before the block is known.
    Click(imgui, view, view.TeamPanel().FieldCenter("own"));
    Check(MenuEntry(0).x < 0.F, "the groups wait for the block");
    // One block has the size of the groups; the groups are listed in the order of task.json.
    std::pair<char const*, int> const choices[] = {
        {"features", 0}, {"own", 0}, {"mean", 2}, {"max", 2}, {"living_fraction", 0}, {"team_fraction", 1}};
    for (auto const& [field, row] : choices)
    {
        Click(imgui, view, view.TeamPanel().FieldCenter(field));
        imgui.Frame(view);
        Click(imgui, view, MenuEntry(row));
        Settle(imgui, view);
    }
    // "mean" took critic.team_max by mistake; "max" takes it back, and "mean" is left to choose.
    Check(view.Document().TeamCritic().value("max", "") == "critic.team_max"
            && !view.Document().TeamCritic().contains("mean"),
        "a group taken from another part leaves it without: " + view.Document().TeamCritic().dump());
    Check(view.LastValidation().teamCritic && view.LastValidation().field == "mean", "which is the problem said");
    Click(imgui, view, view.TeamPanel().FieldCenter("mean"));
    imgui.Frame(view);
    Click(imgui, view, MenuEntry(1));
    Settle(imgui, view);
    Check(view.LastValidation().valid, "the network trains: " + view.ValidationText());
    Check(view.Document().GraphJson() == written, "the file is the one written by hand");
    for (int step = 0; step < 7; ++step) imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().TeamCritic().is_null() && !view.Dirty(), "Ctrl+Z undoes each choice");
    imgui.Chord(view, ImGuiKey_Y);
    Check(view.Document().TeamCritic().value("features", "") == "embed", "Ctrl+Y makes it again");

    // What no field can hold goes with its own button.
    view.Change("odd", [&written](editor::GraphDocument& changed) {
        changed.SetTeamCritic(nlohmann::ordered_json::parse(written).at("team_critic"));
        changed.SetTeamCritic({{"pad_features", "yes"}, {"colour", 1}});
    });
    for (char const* key : {"colour", "pad_features"})
    {
        Settle(imgui, view);
        Check(!view.LastValidation().valid && imgui.FrameText(view).find(key) != std::string::npos,
            std::string(key) + " is shown as a problem");
        Click(imgui, view, view.TeamPanel().FieldCenter(std::string("remove ") + key));
    }
    Settle(imgui, view);
    Check(view.LastValidation().valid, "a section with refused settings is repaired with the mouse: " + view.ValidationText());

    view.SetReadOnly("compiled");
    Settle(imgui, view);
    std::string const before = view.Document().GraphJson();
    Click(imgui, view, view.TeamPanel().FieldCenter("own"));
    Check(MenuEntry(0).x < 0.F && view.Document().GraphJson() == before, "a network to read only is not changed here");
    view.ShowNetwork(Network::Actor);
    Check(view.ShownPanel() == Panel::None, "the panel stays with the critic");
}

/**
 * @brief A Select block whose input has names: boxes, a search, an order changed with the arrows or by
 *        dragging; the file keeps numbers. Without names, the field of numbers is there as before.
 */
void ChoosesValuesByName(HeadlessImGui& imgui)
{
    auto const task = schema::ParseTaskSchema(R"({ "schema": "ppokit.task/1", "name": "t", "namespace": "t",
      "observation": { "flight": { "fields": ["airspeed", "altitude", "climb", "heading_sin", "heading_cos"] },
                       "lidar": { "size": 6 } },
      "actions": { "u": { "head": "gaussian", "names": ["x"], "bounds": [-1, 1], "map": "clip" } },
      "rewards": { "r": { "weight": 1 } } })", "task.json");
    editor::GraphDocument document;
    std::string const input = document.AddNode(Network::Actor, schema::BlockType::Input, {40, 60});
    document.SetParameter(Network::Actor, input, "from", "observation.flight");
    std::string const select = document.AddNode(Network::Actor, schema::BlockType::Select, {330, 60});
    document.SetParameter(Network::Actor, select, "indices", nlohmann::ordered_json::array({4, 0}));
    document.Connect(Network::Actor, input, select, "");
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(select);
    Settle(imgui, view);
    auto const indices = [&view]() { return view.Document().At(Network::Actor).nodes[1].parameters.at("indices").dump(); };
    std::string const text = imgui.FrameText(view);
    Check(text.find("heading_cos") != std::string::npos && text.find("Indices") == std::string::npos,
        "the values are shown by name, not by number");
    Check(indices() == "[4,0]" && !view.Dirty(), "showing them changes nothing");

    studio::SelectPanel& panel = view.SelectionPanel();
    Click(imgui, view, panel.BoxCenter("climb"));
    Check(indices() == "[4,0,2]", "a box checked adds its value at the end: " + indices());
    Click(imgui, view, panel.KeptCenter(2, "up"));
    Check(indices() == "[4,2,0]", "an arrow moves it: " + indices());
    Click(imgui, view, panel.KeptCenter(0, "up"));
    Check(indices() == "[4,2,0]", "the first one cannot go higher");
    Click(imgui, view, panel.BoxCenter("heading_cos"));
    Check(indices() == "[2,0]", "a box unchecked takes its value away, the order stays: " + indices());
    imgui.Chord(view, ImGuiKey_Z);
    Check(indices() == "[4,2,0]", "one undo brings it back in its place");

    // The last one is dragged onto the first.
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const from = panel.KeptRow(2);
    ImVec2 const onto = panel.KeptRow(0);
    io.AddMousePosEvent(from.x, from.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    imgui.Frame(view);
    for (float const part : {0.3F, 0.6F, 1.F})
    {
        io.AddMousePosEvent(from.x + (onto.x - from.x) * part, from.y + (onto.y - from.y) * part);
        imgui.Frame(view);
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    imgui.Frame(view);
    imgui.Frame(view);
    Check(indices() == "[0,4,2]", "a value dragged takes the place it is dropped on: " + indices());

    // A value kept twice, or outside the input, is taken away by its cross alone.
    view.Change("twice", [&](editor::GraphDocument& changed) {
        changed.SetParameter(Network::Actor, select, "indices", nlohmann::ordered_json::array({0, 9, 0}));
    });
    Settle(imgui, view);
    Check(imgui.FrameText(view).find("9 (not in the input)") != std::string::npos, "a value outside the input is shown");
    Click(imgui, view, panel.KeptCenter(1, "remove"));
    Click(imgui, view, panel.KeptCenter(1, "remove"));
    Check(indices() == "[0]" && panel.KeptCenter(0, "remove").x == 0.F, "a cross removes its row only: " + indices());
    Click(imgui, view, panel.BoxCenter("airspeed"));
    Settle(imgui, view);
    Check(indices() == "[]" && view.LastValidation().node == select, "an empty choice is said: " + view.ValidationText());
    panel.SetSearch("HEAD");
    Settle(imgui, view);
    Check(panel.BoxCenter("altitude").x == 0.F && panel.BoxCenter("heading_sin").x > 0.F, "the search keeps what it names");
    Click(imgui, view, panel.BoxCenter("heading_sin"));
    Check(indices() == "[3]", "and its boxes are the right values: " + indices());

    view.Change("input", [&](editor::GraphDocument& changed) {
        changed.SetParameter(Network::Actor, input, "from", "observation.lidar");
    });
    Settle(imgui, view);
    Check(imgui.FrameText(view).find("Indices") != std::string::npos, "an input without names keeps the field of numbers");
}

/** @brief A select on a set: its columns are chosen once, by name, and the node gives the same entities. */
void ChoosesColumnsOfASet(HeadlessImGui& imgui)
{
    auto const task = schema::ParseTaskSchema(R"({ "schema": "ppokit.task/1", "name": "t", "namespace": "t",
      "observation": { "own": { "fields": ["speed"] },
                       "mates": { "set": { "capacity": 3, "mask": "last", "fields": ["north", "east", "speed", "present"] } } },
      "actions": { "u": { "head": "gaussian", "names": ["x"], "bounds": [-1, 1], "map": "clip" } },
      "rewards": { "r": { "weight": 1 } } })", "task.json");
    editor::GraphDocument document;
    auto const add = [&](Network network, schema::BlockType type, float x) { return document.AddNode(network, type, {x, 60}); };
    std::string const mates = add(Network::Actor, schema::BlockType::Input, 40);
    document.SetParameter(Network::Actor, mates, "from", "observation.mates");
    std::string const select = add(Network::Actor, schema::BlockType::Select, 230);
    std::string const pool = add(Network::Actor, schema::BlockType::MaskedPool, 420);
    std::string const head = add(Network::Actor, schema::BlockType::GaussianHead, 610);
    document.Connect(Network::Actor, mates, select, "");
    document.Connect(Network::Actor, select, pool, "");
    document.Connect(Network::Actor, pool, head, "");
    std::string const own = add(Network::Critic, schema::BlockType::Input, 40);
    document.SetParameter(Network::Critic, own, "from", "observation.own");
    document.Connect(Network::Critic, own, add(Network::Critic, schema::BlockType::Value, 230), "");
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings(select);
    Settle(imgui, view);
    Check(view.LastValidation().valid, "a select on a set is valid: " + view.ValidationText());
    Click(imgui, view, view.SelectionPanel().BoxCenter("speed"));
    Click(imgui, view, view.SelectionPanel().BoxCenter("north"));
    Settle(imgui, view);
    Check(view.Document().At(Network::Actor).nodes[1].parameters.at("indices").dump() == "[2]"
            && view.LastValidation().actorShapes.at(select) == graph::Shape::Set(3, 1),
        "its columns are chosen by name and its output is a set of the same entities");
    Check(view.LastValidation().valid && imgui.FrameText(view).find("set[3 x 1]") != std::string::npos,
        "the presence may be left out: " + view.ValidationText());

    // The columns of a set without names are chosen by number, and it is not called a vector.
    auto unnamed = task;
    unnamed.observation.groups[1].featureNames.clear();
    view.SetTask(unnamed);
    Settle(imgui, view);
    std::string const text = imgui.FrameText(view);
    Check(text.find("Indices") != std::string::npos && text.find("input vector") == std::string::npos,
        "the field of numbers speaks of a vector and of a set");
    view.Change("empty", [&](editor::GraphDocument& changed) {
        changed.SetParameter(Network::Actor, select, "indices", nlohmann::ordered_json::array());
    });
    Settle(imgui, view);
    Check(!view.LastValidation().valid && view.ValidationText().find("vector") == std::string::npos,
        "and so does the problem: " + view.ValidationText());
}

/** @brief A long input: only the rows in view are drawn, and the last one is reached by the search. */
void DrawsOnlyTheRowsInView(HeadlessImGui& imgui)
{
    constexpr std::size_t Count = 3000;
    std::vector<editor::FeatureName> names;
    std::vector<std::size_t> indices;
    for (std::size_t index = 0; index < Count; ++index)
    {
        names.push_back({"value" + std::to_string(index), false});
        indices.push_back(index);
    }
    struct Page final
    {
        studio::SelectPanel panel;
        std::vector<editor::FeatureName> const& names;
        std::vector<std::size_t> const& indices;
        void Draw() { panel.Draw("select", names, indices); }
    } page{{}, names, indices};
    imgui.Frame(page);
    imgui.Frame(page);
    Check(page.panel.KeptRow(0).x > 0.F && page.panel.BoxCenter("value0").x > 0.F, "the first rows are drawn");
    Check(page.panel.KeptRow(Count - 1).x == 0.F && page.panel.BoxCenter("value2999").x == 0.F,
        "the rows out of view are not");
    page.panel.SetSearch("value2999");
    imgui.Frame(page);
    imgui.Frame(page);
    Check(page.panel.BoxCenter("value2999").x > 0.F, "the search brings the last one");
}

/**
 * @brief The Blocks panel: its families and its search; a block dropped on the canvas is
 *        added, dropped on a wire it is inserted between the two blocks; each is one undo step.
 */
void AddsBlocksFromThePanel(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    std::string const before = view.Document().GraphJson();
    Check(view.ShownPanel() == studio::GraphEditorView::Panel::None, "the canvas starts without panel");
    Click(imgui, view, view.LastHotspots().addBlock);
    Check(view.ShownPanel() == studio::GraphEditorView::Panel::Blocks, "+ Add block opens the Blocks panel");

    std::vector<studio::OfferedCategory> const families = view.Blocks().Offered();
    std::string titles;
    for (studio::OfferedCategory const& family : families)
    {
        titles += family.title + (family.collapsed ? "- " : " ");
    }
    Check(titles == "Inputs Dense Combine Sets Convolution Memory Outputs Custom- ",
        "the blocks are listed by family, Custom folded: " + titles);
    Check(families[1].blocks == (std::vector<std::string>{"Dense", "MLP", "Layer norm", "Embedding"}), "the Dense family lists the dense blocks");
    view.Blocks().SetSearch("conv");
    std::vector<studio::OfferedCategory> const found = view.Blocks().Offered();
    Check(found.size() == 1 && found[0].title == "Convolution" && found[0].blocks == (std::vector<std::string>{"Conv 1D", "Conv 2D", "Pool 2D"}),
        "the search keeps the blocks that match, whatever the case");
    view.Blocks().SetSearch("memory");
    Check(view.Blocks().Offered().size() == 1 && (view.Blocks().Offered()[0].blocks == std::vector<std::string>{"GRU (memory)", "LSTM (memory)"}),
        "the search also matches a family");
    view.Blocks().SetSearch("");
    view.Blocks().SetCollapsed("Sets", true);
    imgui.Frame(view);
    Check(view.Blocks().Offered()[3].collapsed && view.Blocks().OfferCenter("Masked pool").x == 0.F && view.Blocks().OfferCenter("MLP").x > 0.F,
        "a folded family draws none of its blocks");
    view.ShowNetwork(Network::Observers);
    Check(view.Blocks().Offered()[0].blocks == std::vector<std::string>{"Input"} && view.Blocks().Offered().size() == 2,
        "the observers are offered inputs and custom blocks only");
    view.ShowNetwork(Network::Actor);
    Settle(imgui, view);

    // Dragged from the panel and dropped on the empty canvas: added there.
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const source = view.Blocks().OfferCenter("MLP");
    ImVec2 const target(view.CanvasOrigin().x + 200.F, view.CanvasOrigin().y + 420.F);
    io.AddMousePosEvent(source.x, source.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    imgui.Frame(view);
    for (int step = 1; step <= 6; ++step)
    {
        float const share = static_cast<float>(step) / 6.F;
        io.AddMousePosEvent(source.x + (target.x - source.x) * share, source.y + (target.y - source.y) * share);
        imgui.Frame(view);
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    imgui.Frame(view);
    imgui.Frame(view);
    Check(NodeCount(view) == 4 && WireCount(view) == 2, "a block dragged from the panel onto the canvas is added");
    Check(view.UnsavedChangesText() == "added MLP", "the addition is noted: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo removes the block added");
    Settle(imgui, view);

    // Dropped on a wire: inserted between the two blocks the wire joins.
    std::string const inserted = view.DropBlock("MLP", view.WireMiddle(1));
    Check(NodeCount(view) == 4 && WireCount(view) == 3 && Wired(view, "dense_1", inserted) && Wired(view, inserted, "dense_2")
            && !Wired(view, "dense_1", "dense_2"),
        "a block dropped on a wire is inserted between its two blocks");
    Check(view.UnsavedChangesText() == "inserted MLP between dense_1 and dense_2", "the insertion is noted: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo takes the block out and puts the wire back");
    imgui.Chord(view, ImGuiKey_Y);
    Check(NodeCount(view) == 4 && WireCount(view) == 3, "one redo inserts it again");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    // A block without output cannot sit on a wire: it is added beside it.
    std::string const head = view.DropBlock("Gaussian head", view.WireMiddle(1));
    Check(!head.empty() && NodeCount(view) == 4 && WireCount(view) == 2 && Wired(view, "dense_1", "dense_2"),
        "a head dropped on a wire is added without cutting the wire");
    Check(view.DropBlock("No such block", ImVec2(10.F, 10.F)).empty(), "a block the panel does not offer is not added");
    view.SetReadOnly("compiled into its program");
    Check(view.DropBlock("MLP", ImVec2(10.F, 10.F)).empty() && NodeCount(view) == 4, "a read-only network takes no block");
}

/** @brief Opens the list "Mode" of the settings and takes `label` in it, as the keyboard would. */
void ChooseMode(HeadlessImGui& imgui, studio::GraphEditorView& view, char const* label)
{
    ImGui::ActivateItemByID(ImHashStr("##Mode", 0, BlockPanel()->ID));
    Settle(imgui, view);
    ImGuiContext const& context = *ImGui::GetCurrentContext();
    Check(!context.OpenPopupStack.empty() && context.OpenPopupStack.back().Window != nullptr, "the list of modes opens");
    if (context.OpenPopupStack.empty() || context.OpenPopupStack.back().Window == nullptr) return;
    ImGui::ActivateItemByID(ImHashStr(label, 0, context.OpenPopupStack.back().Window->ID));
    Settle(imgui, view);
}

/** @brief The dynamic range: offered, its ports named, its mode by name, and the scale for the margins only. */
void SetsADynamicRange(HeadlessImGui& imgui, float scale)
{
    std::string const at = " at " + std::to_string(static_cast<int>(scale * 100.F)) + " %";
    auto const task = schema::LoadTaskSchema(PPOKIT_DYNAMIC_RANGE "/task.json");
    ImGui::GetStyle().FontScaleMain = scale;
    studio::GraphEditorView view(task, editor::GraphDocument::Open(ReadFile(PPOKIT_DYNAMIC_RANGE "/network.json")), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    std::vector<std::string> const combine = view.Blocks().Offered()[2].blocks;
    Check(std::find(combine.begin(), combine.end(), "Dynamic range") != combine.end(), "the blocks offer a dynamic range");

    view.OpenSettings("range");
    Settle(imgui, view);
    std::string text = imgui.FrameText(view);
    for (char const* const shown : {"Value", "Minimum", "Maximum", "Margins", "vector[2]", "Scale", "input unit"})
    {
        Check(text.find(shown) != std::string::npos, std::string("the block and its settings show ") + shown + at);
    }
    auto const fits = [] { return BlockPanel()->ContentSize.x <= BlockPanel()->InnerRect.GetWidth(); };
    Check(fits(), "the settings fit their panel" + at);

    std::string const before = view.Document().GraphJson();
    ChooseMode(imgui, view, studio::CenteredRangeLabel);
    auto const parameters = [&view] { return view.Document().At(Network::Actor).nodes[4].parameters.dump(); };
    Check(parameters() == R"({"mode":"centered"})" && view.LastValidation().valid, "another mode has no scale: " + parameters());
    text = imgui.FrameText(view);
    Check(text.find(studio::CenteredRangeLabel) != std::string::npos && text.find("input unit") == std::string::npos,
        "the scale is hidden" + at);
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().GraphJson() == before, "one undo brings the margins and their scale back: " + parameters());
    imgui.Chord(view, ImGuiKey_Y);
    ChooseMode(imgui, view, studio::MarginsRangeLabel);
    Check(parameters() == R"({"mode":"margins","scale":1})" && view.LastValidation().valid, "the margins start with a scale of 1: " + parameters());
    Settle(imgui, view);

    // What is typed is kept, also when it is wrong: the block says it until it is corrected.
    Check(EnterNumberField(imgui, view, "range", "Scale"), "the Scale field takes the keyboard");
    imgui.Type(view, "-20");
    imgui.Press(view, ImGuiKey_Enter);
    Settle(imgui, view);
    Check(RealOf(view, "range", "scale") == -20.0 && view.LastValidation().node == "range" && view.LastValidation().field == "scale"
            && view.ValidationText().find("positive") != std::string::npos,
        "a negative scale is kept and refused: " + view.ValidationText());
    Check(imgui.FrameText(view).find("vector[2]") != std::string::npos && fits(), "the width of the output is still shown" + at);
    Check(EnterNumberField(imgui, view, "range", "Scale"), "the Scale field takes the keyboard again");
    imgui.Type(view, "50");
    imgui.Press(view, ImGuiKey_Enter);
    Check(RealOf(view, "range", "scale") == 50.0 && view.LastValidation().valid, "the scale typed is applied");

    view.Change("unwired", [](editor::GraphDocument& document) { document.Disconnect(Network::Actor, "range", "maximum"); });
    Settle(imgui, view);
    Check(view.ValidationText().find("Maximum: input port is not wired: wire a select") != std::string::npos,
        "the port to wire is named as the block shows it: " + view.ValidationText());
    ImGui::GetStyle().FontScaleMain = 1.F;
    Settle(imgui, view);
}

/** @brief The mouse on the canvas: the wheel zooms, and moving a block is a change to save that one undo takes back. */
void UsesTheMouseOnTheCanvas(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    ImGuiIO& io = ImGui::GetIO();
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    float const before = view.Zoom();
    ImVec2 const node = view.NodeCenter("dense_1");
    io.AddMousePosEvent(node.x, node.y + 200.F);
    imgui.Frame(view);
    io.AddMouseWheelEvent(0.F, 1.F);
    imgui.Frame(view);
    imgui.Frame(view);
    Check(view.Zoom() > before, "the wheel over the canvas zooms in");
    io.AddMouseWheelEvent(0.F, -1.F);
    imgui.Frame(view);
    Settle(imgui, view);
    Check(std::abs(view.Zoom() - before) < 1e-3F, "and back out");

    std::string const layout = view.Document().LayoutJson();
    ImVec2 const start = view.NodeCenter("dense_1");
    io.AddMousePosEvent(start.x, start.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    imgui.Frame(view);
    for (int step = 1; step <= 5; ++step)
    {
        io.AddMousePosEvent(start.x, start.y + 20.F * static_cast<float>(step));
        imgui.Frame(view);
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    imgui.Frame(view);
    imgui.Frame(view);
    Check(view.Document().LayoutJson() != layout, "a block follows the mouse");
    Check(view.Dirty() && view.UnsavedChangesText() == "moved blocks", "a moved block is a change to save: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Document().LayoutJson() == layout, "one undo puts it back");
}

/**
 * @brief The panel on the right shows one thing at a time: a double-click on a block puts its
 *        settings in place of the Blocks; Back and Escape return page by page, the Blocks as
 *        they were left; a block removed meanwhile is skipped; x closes the panel.
 */
void NavigatesThePanel(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    using Panel = studio::GraphEditorView::Panel;
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    view.Blocks().SetSearch("conv");
    view.Blocks().SetCollapsed("Convolution", true);
    Settle(imgui, view);
    Check(view.BackLabel().empty(), "the Blocks opened first have nothing to go back to");

    DoubleClick(imgui, view, view.NodeCenter("dense_1"));
    Check(view.ShownPanel() == Panel::Settings && view.SettingsNode() == "dense_1",
        "a double-click on a block shows its settings in place of the Blocks");
    Check(view.BackLabel() == "Blocks", "Back then returns to the Blocks");
    Check(imgui.FrameText(view).find("Activation") != std::string::npos, "the settings of the block are drawn");
    DoubleClick(imgui, view, view.NodeCenter("dense_2"));
    Check(view.SettingsNode() == "dense_2" && view.BackLabel() == "dense_1", "a second block is one more page: Back names the first");
    DoubleClick(imgui, view, view.NodeCenter("dense_2"));
    Check(view.BackLabel() == "dense_1", "the block already shown is not a new page");

    Click(imgui, view, view.LastHotspots().back);
    Check(view.SettingsNode() == "dense_1" && view.BackLabel() == "Blocks", "Back returns to the settings of the first block");
    imgui.Press(view, ImGuiKey_Escape);
    Check(view.ShownPanel() == Panel::Blocks && view.BackLabel().empty(), "Escape does as Back: the Blocks are shown again");
    std::vector<studio::OfferedCategory> const families = view.Blocks().Offered();
    Check(families.size() == 1 && families[0].title == "Convolution", "the Blocks come back with their search");
    view.Blocks().SetSearch("");
    Check(view.Blocks().Offered()[4].collapsed, "and with their folded families");

    // A block of the history that was removed is skipped.
    view.OpenSettings("dense_1");
    view.OpenSettings("dense_2");
    view.SelectNode("dense_1");
    view.RemoveSelection();
    imgui.Frame(view);
    Check(view.SettingsNode() == "dense_2" && view.BackLabel() == "Blocks", "Back skips a block removed meanwhile");
    // The block shown is removed: the panel goes back by itself.
    view.SelectNode("dense_2");
    view.RemoveSelection();
    imgui.Frame(view);
    Check(view.ShownPanel() == Panel::Blocks, "when the block shown is removed the panel returns to the page before");

    view.OpenSettings("input_1");
    imgui.Frame(view);
    Click(imgui, view, view.LastHotspots().close);
    Check(view.ShownPanel() == Panel::None, "x closes the panel, whatever it shows");
    view.OpenSettings("input_1");
    Check(view.BackLabel().empty(), "settings opened on a closed panel have no Back");
    imgui.Press(view, ImGuiKey_Escape);
    Check(view.ShownPanel() == Panel::None, "Escape then closes the panel");
    view.OpenSettings("no_such_block");
    Check(view.ShownPanel() == Panel::None, "a block that does not exist has no settings to show");
}

/** @brief What is to save: counted and said under the graph, written by Ctrl+S, known again after an undo. */
void TracksUnsavedChanges(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_unsaved_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const graphPath = folder / "network.json";
    studio::GraphEditorView view(task, Chain(), {graphPath, {}});
    Settle(imgui, view);
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "a network just opened has nothing to save");
    Check(imgui.FrameText(view).find("unsaved") == std::string::npos, "and the status line does not speak of saving");

    view.DropBlock("GRU (memory)", ImVec2(200.F, 400.F));
    view.DropBlock("MLP", ImVec2(500.F, 400.F));
    Check(view.Dirty() && view.UnsavedChanges().size() == 2 && view.UnsavedChangesText() == "added GRU (memory), added MLP",
        "each change is listed in plain words: " + view.UnsavedChangesText());
    Check(imgui.FrameText(view).find("2 unsaved changes") != std::string::npos, "the header counts the unsaved changes");
    imgui.Chord(view, ImGuiKey_S);
    Check(!view.Dirty() && view.UnsavedChanges().empty() && std::filesystem::exists(graphPath), "Ctrl+S saves and clears the list");
    Check(ReadFile(graphPath).find("gru_1") != std::string::npos, "the file holds the blocks added");

    imgui.Chord(view, ImGuiKey_Z);
    Check(view.Dirty() && view.UnsavedChangesText() == "undid a saved change", "undoing past the save is a change to save");
    imgui.Chord(view, ImGuiKey_Y);
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "redoing it leaves nothing to save");

    // The file is written by another program while the page has a change to save.
    std::string const theirs = "{ \"written\": \"elsewhere\" }";
    std::ofstream(graphPath) << theirs;
    view.DropBlock("MLP", ImVec2(700.F, 400.F));
    char const* const refusal = "Not saved: network.json changed on disk. Save again to replace it.";
    Check(!view.Save() && !view.Save() && ReadFile(graphPath) == theirs, "a launch that saves never overwrites the file of another program");
    imgui.Chord(view, ImGuiKey_S);
    Check(ReadFile(graphPath) == theirs && view.Dirty() && imgui.FrameText(view).find(refusal) != std::string::npos,
        "Ctrl+S says it first: " + imgui.FrameText(view));
    char const* const useFile = "Open the file and lose this drawing";
    Check(imgui.FrameText(view).find(useFile) == std::string::npos, "the file is looked at when the window asks for it");
    view.WatchFile();
    Check(imgui.FrameText(view).find(useFile) != std::string::npos && !view.TakeFileRequest(), "the page then offers the file");
    Click(imgui, view, view.LastHotspots().useFile);
    Check(view.TakeFileRequest() && !view.TakeFileRequest() && view.Dirty() && ReadFile(graphPath) == theirs,
        "a click asks for the file once, and changes nothing itself");
    std::ofstream(graphPath) << theirs << "\n";
    // Refused for another reason first: that says nothing of the file.
    view.SetReadOnly("Read only for a moment.");
    imgui.Chord(view, ImGuiKey_S);
    view.SetReadOnly({});
    imgui.Chord(view, ImGuiKey_S);
    Check(ReadFile(graphPath) == theirs + "\n" && view.Dirty(), "a file changed once more is said again");
    imgui.Chord(view, ImGuiKey_S);
    Check(!view.Dirty() && ReadFile(graphPath).find("gru_1") != std::string::npos, "pressed again, it replaces the file");
    std::filesystem::remove_all(folder);
}

void Saves(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_view_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const graphPath = folder / "graph_blocks.json";
    std::string const original = ReadFile(PPOKIT_BLUE_GRAPH_BLOCKS);
    auto document = editor::GraphDocument::Open(original);
    studio::GraphEditorView view(task, std::move(document), {graphPath, {}});
    imgui.Frame(view);
    imgui.Chord(view, ImGuiKey_S);
    Check(std::filesystem::exists(graphPath) && std::filesystem::exists(folder / "graph_blocks.layout.json"),
        "Ctrl+S writes the graph and its layout");
    Check(!view.Dirty(), "saving clears the dirty flag");
    auto const reopened = editor::GraphDocument::Open(ReadFile(graphPath), ReadFile(folder / "graph_blocks.layout.json"));
    Check(reopened.GraphJson() == view.Document().GraphJson(), "the saved graph reopens identical");
    Check(reopened.Validate(task).valid, "the saved graph is valid");
    std::filesystem::remove_all(folder);
}

/**
 * @brief The inputs of a Concat stay in order: the one whose wire was removed is free again at its own
 *        row, above those still wired, and the problem says which input to wire.
 */
void KeepsTheInputsInOrder(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string const own = document.AddNode(Network::Actor, schema::BlockType::Input, {40, 60});
    document.SetParameter(Network::Actor, own, "from", "observation.own");
    std::string const lidar = document.AddNode(Network::Actor, schema::BlockType::Input, {40, 260});
    document.SetParameter(Network::Actor, lidar, "from", "observation.lidar");
    std::string const joined = document.AddNode(Network::Actor, schema::BlockType::Concat, {330, 60});
    document.Connect(Network::Actor, own, joined, "in1");
    document.Connect(Network::Actor, lidar, joined, "in2");
    document.Connect(Network::Actor, joined, document.AddNode(Network::Actor, schema::BlockType::GaussianHead, {620, 60}), "");
    studio::GraphEditorView view(task, std::move(document), {});
    Settle(imgui, view);
    view.SelectWire(0);
    view.RemoveSelection();
    Settle(imgui, view);
    std::string const text = imgui.FrameText(view);
    Check(text.find("in1") < text.find("in2") && text.find("in2") != std::string::npos,
        "the free input keeps its row, above the one still wired: " + text);
    Check(view.ValidationText() == "Connect in1 of concat_1." && text.find("Show") != std::string::npos,
        "the problem names the input to wire, and Show goes to it: " + view.ValidationText());
    view.ShowProblem();
    Settle(imgui, view);
    Check(view.ShownPanel() == studio::GraphEditorView::Panel::None, "an input to wire opens no panel");
    view.RemoveSelection();
    Check(NodeCount(view) == 3 && WireCount(view) == 0, "Show selected the block with the free input");
}

/** @brief Ctrl+S while a field of the panel has the cursor: what was typed is taken, then the network is saved. */
void SavesFromAField(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_field_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const graphPath = folder / "network.json";
    studio::GraphEditorView view(task, Chain(), {graphPath, {}});
    view.OpenSettings("dense_1");
    Settle(imgui, view);
    Check(EnterNumberField(imgui, view, "dense_1", "Width"), "the cursor is in the width of the block");
    imgui.Type(view, "48");
    imgui.Chord(view, ImGuiKey_S);
    Check(CountOf(view, "dense_1", "width") == 48 && !view.Dirty() && ReadFile(graphPath).find("48") != std::string::npos,
        "Ctrl+S takes the width being typed and saves it: " + ReadFile(graphPath));
    imgui.Chord(view, ImGuiKey_Z);
    Check(CountOf(view, "dense_1", "width") != 48, "the width typed is one change, undone at once: the field was left");

    // What cannot be taken is not hidden by "Saved".
    std::string const saved = ReadFile(graphPath);
    Check(EnterNumberField(imgui, view, "dense_1", "Width"), "the cursor is in the width again");
    imgui.Type(view, "0");
    imgui.Chord(view, ImGuiKey_S);
    std::string const said = imgui.FrameText(view);
    Check(ReadFile(graphPath) == saved && view.Dirty() && said.find("Width: at least 1") != std::string::npos,
        "a width refused: nothing is saved and the page still says why: " + said);
    imgui.Chord(view, ImGuiKey_S);
    Check(!view.Dirty() && ReadFile(graphPath) != saved && imgui.FrameText(view).find("Saved network.json") != std::string::npos,
        "asked again, the rest is saved: " + imgui.FrameText(view));

    // The button takes the field as Ctrl+S does.
    Check(EnterNumberField(imgui, view, "dense_1", "Width"), "the cursor is in the width once more");
    imgui.Type(view, "64");
    Click(imgui, view, view.LastHotspots().save);
    Check(!view.Dirty() && ReadFile(graphPath).find("64") != std::string::npos, "Save takes the width being typed: " + ReadFile(graphPath));
    imgui.Chord(view, ImGuiKey_Z);
    std::string const kept = ReadFile(graphPath);
    Check(view.Dirty() && EnterNumberField(imgui, view, "dense_1", "Width"), "another change waits, and the cursor is in the width");
    imgui.Type(view, "0");
    Click(imgui, view, view.LastHotspots().save);
    std::string const answer = imgui.FrameText(view);
    Check(ReadFile(graphPath) == kept && view.Dirty() && answer.find("Width: at least 1") != std::string::npos,
        "a width refused by a click on Save: nothing is saved and the page says why: " + answer);
    Click(imgui, view, view.LastHotspots().save);
    Check(!view.Dirty() && ReadFile(graphPath) != kept, "clicked again, the rest is saved: " + imgui.FrameText(view));

    // Nothing to save: the file is not written again.
    auto const written = std::filesystem::last_write_time(graphPath) - std::chrono::hours(1);
    std::filesystem::last_write_time(graphPath, written);
    imgui.Chord(view, ImGuiKey_S);
    Check(std::filesystem::last_write_time(graphPath) == written, "Ctrl+S without a change leaves the file as it is");
    std::filesystem::remove_all(folder);
}

/** @brief What is selected stays selected when an undo or a redo brings back or takes away a block or a wire before it. */
void KeepsTheSelection(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.NodeCenter("dense_1"));
    imgui.Press(view, ImGuiKey_Delete);
    Settle(imgui, view);
    Click(imgui, view, view.NodeCenter("dense_2"));
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    Check(NodeCount(view) == 3 && WireCount(view) == 2, "undo brings the first block back");
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 2 && Wired(view, "input_1", "dense_1"),
        "Delete then removes the block that was selected, not the one that came back");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);

    // The block selected goes away with a redo: nothing is selected in its place.
    Click(imgui, view, view.NodeCenter("dense_1"));
    imgui.Press(view, ImGuiKey_Delete);
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    Click(imgui, view, view.NodeCenter("dense_1"));
    imgui.Chord(view, ImGuiKey_Y);
    Settle(imgui, view);
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 2, "a block that a redo removed leaves no other block selected");
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    Check(NodeCount(view) == 3 && WireCount(view) == 2, "and the network is back");

    // The same for a wire.
    view.SelectWire(0);
    view.RemoveSelection();
    Settle(imgui, view);
    ImVec2 const middle = view.WireMiddle(0);
    Click(imgui, view, ImVec2(view.CanvasOrigin().x + middle.x, view.CanvasOrigin().y + middle.y));
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 3 && WireCount(view) == 1 && Wired(view, "input_1", "dense_1"),
        "Delete removes the wire that was selected, not the one that came back");
}

/** @brief A press at a point of the canvas, the pointer moved by `way`, then released. */
void Drag(HeadlessImGui& imgui, studio::GraphEditorView& view, ImVec2 from, ImVec2 way)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(from.x, from.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    imgui.Frame(view);
    for (int step = 1; step <= 4; ++step)
    {
        float const share = static_cast<float>(step) / 4.F;
        io.AddMousePosEvent(from.x + way.x * share, from.y + way.y * share);
        imgui.Frame(view);
    }
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    imgui.Frame(view);
    imgui.Frame(view);
}

/** @brief A block just dropped from the panel is selected: Delete removes it, without a click on the canvas first. */
void DeletesABlockJustDropped(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    Settle(imgui, view);
    ImVec2 const source = view.Blocks().OfferCenter("MLP");
    ImVec2 const target(view.CanvasOrigin().x + 200.F, view.CanvasOrigin().y + 420.F);
    Drag(imgui, view, source, ImVec2(target.x - source.x, target.y - source.y));
    Check(NodeCount(view) == 4, "the block is dropped on the canvas");
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 3 && WireCount(view) == 2, "Delete removes the block just dropped");

    // While a field has the cursor, Delete is for its text.
    view.OpenSettings("dense_1");
    view.SelectNode("dense_1");
    Settle(imgui, view);
    Check(EnterNumberField(imgui, view, "dense_1", "Width"), "the cursor is in a field");
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 3, "Delete in a field removes no block");
    imgui.Press(view, ImGuiKey_Escape);

    // The menu of a block says "Remove  Del": the key removes that block, not another one that is selected.
    view.ClosePanel();
    Settle(imgui, view);
    Click(imgui, view, view.NodeCenter("dense_1"));
    Click(imgui, view, view.NodeCenter("dense_2"), ImGuiMouseButton_Right);
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 2 && Wired(view, "input_1", "dense_1"), "Del in the menu of a block removes this block");
}

/** @brief The text field at `rank` (from 0) of the panel, found as the mouse finds it: where the cursor becomes a text cursor. */
ImVec2 PanelTextField(HeadlessImGui& imgui, studio::GraphEditorView& view, int rank)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 found(-1.F, -1.F);
    for (ImGuiWindow const* window : ImGui::GetCurrentContext()->Windows)
    {
        if (!window->Active || std::string(window->Name).find("block-panel") == std::string::npos)
        {
            continue;
        }
        bool inside = false;
        ImVec2 const corner = window->Pos;
        ImVec2 const size = window->Size;
        for (float y = corner.y; y < corner.y + size.y && found.x < 0.F; y += 3.F)
        {
            // In the column of the values, before the buttons of a number.
            io.AddMousePosEvent(corner.x + size.x * 0.6F, y);
            imgui.Frame(view);
            bool const text = ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput;
            if (text && !inside && rank-- == 0)
            {
                found = ImVec2(corner.x + size.x * 0.6F, y + 6.F);
            }
            inside = text;
        }
        break;
    }
    return found;
}

/** @brief Clicks in a text field of the panel and types `text` in place of what it holds, without leaving it. */
void Retype(HeadlessImGui& imgui, studio::GraphEditorView& view, ImVec2 field, char const* text)
{
    Click(imgui, view, field);
    imgui.Chord(view, ImGuiKey_A);
    imgui.Type(view, text);
}

/** @brief A name or a list of values is taken when its field is left, as a number is; Escape gives it up. */
void TakesTheTextOfAFieldLeft(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document = Chain();
    std::string const kept = document.AddNode(Network::Actor, schema::BlockType::Select, {910, 60});
    document.Connect(Network::Actor, "dense_2", kept, "");
    studio::GraphEditorView view(task, std::move(document), {});
    Settle(imgui, view);
    ImVec2 const empty(view.CanvasOrigin().x + 30.F, view.CanvasOrigin().y + 600.F);
    view.OpenSettings("dense_1");
    Settle(imgui, view);
    ImVec2 const name = PanelTextField(imgui, view, 0);
    Check(name.x > 0.F, "the settings start with the name of the block");
    Retype(imgui, view, name, "body");
    Click(imgui, view, empty);
    Check(Wired(view, "input_1", "body") && view.SettingsNode() == "body",
        "a name typed then a click elsewhere: the block has it: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Check(Wired(view, "input_1", "dense_1") && !view.Dirty(), "one undo gives the former name back");

    view.OpenSettings("dense_1");
    Settle(imgui, view);
    Retype(imgui, view, name, "other");
    imgui.Press(view, ImGuiKey_Escape);
    Click(imgui, view, empty);
    Check(Wired(view, "input_1", "dense_1") && !view.Dirty(), "Escape gives the name up: " + view.UnsavedChangesText());

    // A name that cannot be one: the reason in plain words, and the block keeps its name.
    Retype(imgui, view, name, "1st");
    Click(imgui, view, empty);
    std::string said = imgui.FrameText(view);
    Check(Wired(view, "input_1", "dense_1") && said.find("Use letters, numbers and underscores. Start with a letter or underscore.") != std::string::npos
            && said.find("PPOKit") == std::string::npos,
        "a name that starts with a digit is refused: " + said);
    Retype(imgui, view, name, "dense_2");
    Click(imgui, view, empty);
    said = imgui.FrameText(view);
    Check(Wired(view, "input_1", "dense_1") && said.find("This name is already used. Choose another name.") != std::string::npos,
        "the name of another block is refused: " + said);

    view.OpenSettings(kept);
    Settle(imgui, view);
    ImVec2 const indices = PanelTextField(imgui, view, 1);
    Check(indices.x > 0.F, "the values kept are chosen by number");
    Retype(imgui, view, indices, "0, 2");
    Click(imgui, view, empty);
    editor::EditorNode const& select = view.Document().At(Network::Actor).nodes.back();
    Check(select.parameters.value("indices", nlohmann::ordered_json()) == nlohmann::ordered_json({0, 2}),
        "a list typed then a click elsewhere: the block has it: " + select.parameters.dump());
}

/** @brief A block that an undo or a redo renames is the same block: still selected, with its settings still shown. */
void KeepsTheBlockRenamed(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.NodeCenter("dense_1"));
    view.OpenSettings("dense_1");
    Settle(imgui, view);
    Retype(imgui, view, PanelTextField(imgui, view, 0), "body");
    imgui.Press(view, ImGuiKey_Enter);
    Settle(imgui, view);
    Check(Wired(view, "input_1", "body"), "the block has another name: " + view.UnsavedChangesText());
    imgui.Chord(view, ImGuiKey_Z);
    Settle(imgui, view);
    Check(Wired(view, "input_1", "dense_1") && view.SettingsNode() == "dense_1",
        "undone, its settings are still shown: '" + view.SettingsNode() + "'");
    imgui.Chord(view, ImGuiKey_Y);
    Settle(imgui, view);
    Check(Wired(view, "input_1", "body") && view.SettingsNode() == "body", "redone too: '" + view.SettingsNode() + "'");
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 2 && !Wired(view, "input_1", "body"), "and Delete removes it: it is still selected");
}

/** @brief Without a middle button (a laptop), Shift and a drag of the background move the canvas; the blocks stay where they are saved. */
void MovesTheCanvasWithShift(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    ImVec2 const before = view.NodeCenter("dense_1");
    std::string const layout = view.Document().LayoutJson();
    ImVec2 const empty(view.CanvasOrigin().x + 60.F, view.CanvasOrigin().y + 500.F);
    ImGui::GetIO().AddKeyEvent(ImGuiMod_Shift, true);
    imgui.Frame(view);
    Drag(imgui, view, empty, ImVec2(80.F, 40.F));
    ImGui::GetIO().AddKeyEvent(ImGuiMod_Shift, false);
    imgui.Frame(view);
    ImVec2 const after = view.NodeCenter("dense_1");
    Check(std::abs(after.x - before.x - 80.F) < 1.5F && std::abs(after.y - before.y - 40.F) < 1.5F,
        "Shift and a drag of the background move the canvas by " + std::to_string(after.x - before.x) + ", "
            + std::to_string(after.y - before.y));
    Check(!view.Dirty() && view.Document().LayoutJson() == layout, "and change nothing of the network");

    // A plain drag on the background still draws the box that selects blocks.
    ImVec2 const corner(view.CanvasOrigin().x + 2.F, view.CanvasOrigin().y + 2.F);
    Drag(imgui, view, corner, ImVec2(1200.F, 400.F));
    imgui.Press(view, ImGuiKey_Delete);
    Check(NodeCount(view) == 0, "a drag without Shift still selects the blocks it covers");
}

/** @brief A point inside the button `label` above the canvas, found by moving the mouse over it. */
ImVec2 ButtonAboveTheCanvas(HeadlessImGui& imgui, studio::GraphEditorView& view, char const* label)
{
    ImGuiContext const& context = *ImGui::GetCurrentContext();
    ImGuiID const wanted = ImHashStr(label, 0, ImGui::FindWindowByName("PPOKit studio")->ID);
    for (float y = 4.F; y < view.CanvasOrigin().y; y += 8.F)
    {
        for (float x = 4.F; x < ImGui::GetIO().DisplaySize.x; x += 10.F)
        {
            ImGui::GetIO().AddMousePosEvent(x, y);
            imgui.Frame(view);
            if (context.HoveredId == wanted) return ImVec2(x, y);
        }
    }
    return ImVec2(-1.F, -1.F);
}

/** @brief A double-click at the right end of the canvas, its button held a while: the panel that opens there moves no block, and hides none. */
void OpeningTheSettingsMovesNothing(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    ImGuiIO& io = ImGui::GetIO();
    // The last block goes under the place of the panel.
    float const right = io.DisplaySize.x - 60.F;
    ImVec2 const from = view.NodeCenter("dense_2");
    io.AddMousePosEvent(from.x, from.y);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    imgui.Frame(view);
    io.AddMousePosEvent(right, from.y);
    imgui.Frame(view);
    imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Settle(imgui, view);
    ImVec2 const block = view.NodeCenter("dense_2");
    std::string const layout = view.Document().LayoutJson();
    io.AddMousePosEvent(block.x, block.y);
    for (int frame = 0; frame < 60; ++frame) imgui.Frame(view); // long after the drag: this is another click
    for (bool const down : {true, false, true})
    {
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
        imgui.Frame(view);
    }
    for (int frame = 0; frame < 12; ++frame) imgui.Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Settle(imgui, view);
    io.AddMousePosEvent(-1.F, -1.F);
    imgui.Frame(view);
    Check(view.SettingsNode() == "dense_2", "the double-click opens the settings of the block");
    Check(view.Document().LayoutJson() == layout, "the panel that opens over the block moves no block of the network");
    float const canvasRight = view.LastHotspots().close.x - 200.F;
    Check(view.NodeCenter("dense_2").x < canvasRight && view.NodeCenter("dense_2").y == block.y, "the canvas slides to keep the block in view");
    view.ClosePanel();
    view.FitCanvas();
    Settle(imgui, view);
    Settle(imgui, view);
    ImVec2 const first = view.NodeCenter("input_1");
    DoubleClick(imgui, view, first);
    Settle(imgui, view);
    Check(view.SettingsNode() == "input_1" && std::abs(view.NodeCenter("input_1").x - first.x) < 1.F, "it stays where it is when the block is in view");
}

/** @brief Bottom of the canvas drawn last, in screen pixels. */
float CanvasBottom()
{
    for (ImGuiWindow const* const window : ImGui::GetCurrentContext()->Windows)
    {
        std::string const name = window->Name;
        if (window->WasActive && name.find("/canvas_") != std::string::npos && name.find('/', name.find("/canvas_") + 1) == std::string::npos)
        {
            return window->Pos.y + window->Size.y;
        }
    }
    return 0.F;
}

/** @brief Save is there only with something to save, and the canvas stays where it is whatever the page says under it. */
void OnlyTheWordsChange(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_state_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    studio::GraphEditorView view(task, Chain(), {folder / "network.json", {}});
    Settle(imgui, view);
    ImVec2 const canvas = view.CanvasOrigin();
    float const bottom = CanvasBottom();
    ImVec2 const add = view.LastHotspots().addBlock;
    Check(view.LastHotspots().save.x == 0.F && imgui.FrameText(view).find("Save") == std::string::npos, "nothing to save: no Save");
    Check(bottom > ImGui::GetIO().DisplaySize.y - 3.F * ImGui::GetFrameHeight(), "the canvas goes down to the bottom of the page");
    auto const still = [&](std::string const& when) {
        Settle(imgui, view);
        ImVec2 const now = view.CanvasOrigin();
        Check(now.x == canvas.x && now.y == canvas.y && CanvasBottom() == bottom && view.LastHotspots().addBlock.x == add.x,
            "the canvas and the tools stay in place " + when);
    };
    view.OpenSettings("dense_1");
    still("beside a panel");
    // The name, then the width.
    Retype(imgui, view, PanelTextField(imgui, view, 1), "48");
    still("while a number is typed");
    Check(view.LastHotspots().save.x > 0.F, "a number being typed can be saved");
    Click(imgui, view, view.LastHotspots().save);
    Check(!view.Dirty(), "Save takes it");
    still("after a save, which the page says");
    Check(view.LastHotspots().save.x == 0.F, "once saved, Save goes away");
    view.SelectNode("dense_2");
    view.RemoveSelection();
    Check(!view.LastValidation().valid, "a network without output does not train");
    still("with a problem");
    view.SetReadOnly("");
    view.SetEditingAllowed(false);
    still("while a program runs");
    std::filesystem::remove_all(folder);
}

/** @brief A click on a block of the list adds it in the middle of the canvas, beside the one added before. */
void AddsABlockByAClick(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    Settle(imgui, view);
    std::size_t const nodes = NodeCount(view);
    std::size_t const wires = WireCount(view);
    Click(imgui, view, view.Blocks().OfferCenter("Dense"));
    Click(imgui, view, view.Blocks().OfferCenter("Dense"));
    Settle(imgui, view);
    auto const& all = view.Document().At(Network::Actor).nodes;
    Check(NodeCount(view) == nodes + 2 && WireCount(view) == wires, "each click adds a block and wires nothing");
    Check(all.size() >= 2 && (all[all.size() - 1].position.x != all[all.size() - 2].position.x), "the second block does not hide the first");
    view.SetEditingAllowed(false);
    Click(imgui, view, view.Blocks().OfferCenter("Dense"));
    Check(NodeCount(view) == nodes + 2, "nothing is added while the network cannot change");
    view.SetEditingAllowed(true);
    view.OpenSettings(view.Document().At(Network::Actor).nodes.back().name);
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().removeBlock);
    Check(NodeCount(view) == nodes + 1 && view.ShownPanel() == studio::GraphEditorView::Panel::Blocks,
        "the bin of its settings removes a block, and the panel goes back to the list");
}

/** @brief The tools stay on one line, one after the other, in a narrow window. */
void TheToolsFitANarrowWindow(HeadlessImGui& imgui)
{
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const large = io.DisplaySize;
    io.DisplaySize = ImVec2(560.F, 460.F); // what 900 x 600 leaves to a page, at the size of this font
    auto const task = schema::LoadTaskSchema(PPOKIT_TEAM_GRAPH "/task.json");
    studio::GraphEditorView view(task, editor::GraphDocument::Open(ReadFile(PPOKIT_TEAM_GRAPH "/network.json")), {});
    view.ShowNetwork(Network::Critic);
    Settle(imgui, view);
    studio::GraphEditorView::Hotspots const& places = view.LastHotspots();
    ImVec2 const zoom = ButtonAboveTheCanvas(imgui, view, "zoom-out");
    ImVec2 const fit = ButtonAboveTheCanvas(imgui, view, "fit");
    Check(places.addBlock.x < places.remove.x && places.remove.x < places.teamCritic.x && places.teamCritic.x < zoom.x && zoom.x < fit.x
            && fit.x < io.DisplaySize.x,
        "the tools are one after the other: " + std::to_string(places.teamCritic.x) + ", " + std::to_string(zoom.x) + ", " + std::to_string(fit.x));
    Check(std::abs(places.addBlock.y - places.teamCritic.y) < 1.F && std::abs(zoom.y - places.addBlock.y) < ImGui::GetFrameHeight(), "on the same line");
    io.DisplaySize = large;
}

/** @brief A click on a block selects it: at no zoom does it leave something to save. */
void AClickMovesNoBlock(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    for (int step = 0; step < 12; ++step)
    {
        view.ZoomCanvas(0.95F, ImVec2(0.F, 0.F));
        Settle(imgui, view);
        for (char const* block : {"input_1", "dense_1", "dense_2"}) Click(imgui, view, view.NodeCenter(block));
    }
    Check(!view.Dirty() && view.UnsavedChanges().empty(), "a click on a block moves none, at any zoom: " + view.UnsavedChangesText());
}

/** @brief The zoom buttons keep the middle of the canvas in place, as the wheel keeps the point under the pointer. */
void ZoomsAboutTheMiddle(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    ImVec2 const canvas(ImGui::GetIO().DisplaySize.x - ImGui::GetStyle().WindowPadding.x - view.CanvasOrigin().x, 0.F);
    float const middle = view.CanvasOrigin().x + canvas.x * 0.5F;
    float const before = view.NodeCenter("dense_2").x - middle;
    float const zoom = view.Zoom();
    ImVec2 const button = ButtonAboveTheCanvas(imgui, view, "zoom-in");
    Check(button.x > 0.F, "the zoom button is found");
    Click(imgui, view, button);
    Settle(imgui, view);
    float const after = view.NodeCenter("dense_2").x - middle;
    Check(view.Zoom() > zoom && std::abs(after - before * view.Zoom() / zoom) < 6.F,
        "the zoom button zooms about the middle of the canvas: a block at " + std::to_string(before) + " goes to "
            + std::to_string(after));
}

/** @brief A large network opens at a size one can read, from its inputs; Fit then shows the whole of it, smaller. */
void OpensAtAReadableSize(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    editor::GraphDocument document;
    std::string last = document.AddNode(Network::Actor, schema::BlockType::Input, {40, 60});
    for (int layer = 1; layer <= 14; ++layer)
    {
        std::string const next = document.AddNode(Network::Actor, schema::BlockType::Dense, {40.F + 280.F * static_cast<float>(layer), 60});
        document.Connect(Network::Actor, last, next, "");
        last = next;
    }
    studio::GraphEditorView view(task, std::move(document), {});
    Settle(imgui, view);
    Check(view.Zoom() > 0.69F && view.Zoom() <= 1.F, "a network wider than the canvas opens readable: " + std::to_string(view.Zoom()));
    ImVec2 const input = view.NodeCenter("input_1");
    Check(input.x > view.CanvasOrigin().x && input.x < view.CanvasOrigin().x + 300.F, "with its inputs in view");
    view.FitCanvas();
    Settle(imgui, view);
    ImVec2 const end = view.NodeCenter(last);
    Check(view.Zoom() < 0.6F && end.x < ImGui::GetIO().DisplaySize.x, "Fit shows the whole network: " + std::to_string(view.Zoom()));
}

/** @brief Relative luminance of an opaque color, as WCAG 2 defines it. */
float Luminance(ImU32 color)
{
    auto const linear = [](float value) {
        return value <= 0.04045F ? value / 12.92F : std::pow((value + 0.055F) / 1.055F, 2.4F);
    };
    ImVec4 const channels = ImGui::ColorConvertU32ToFloat4(color);
    return 0.2126F * linear(channels.x) + 0.7152F * linear(channels.y) + 0.0722F * linear(channels.z);
}

/** @brief The triangle of `list` that starts at `index` of its indices. */
std::array<ImDrawVert, 3> TriangleAt(ImDrawList const& list, int index)
{
    return {list.VtxBuffer[list.IdxBuffer[index]], list.VtxBuffer[list.IdxBuffer[index + 1]],
        list.VtxBuffer[list.IdxBuffer[index + 2]]};
}

/** @brief The color that the first `count` indices of `list` filled under `point`; 0 for none. */
ImU32 FilledUnder(ImDrawList const& list, int count, ImVec2 point)
{
    ImVec2 const solid = ImGui::GetIO().Fonts->TexUvWhitePixel;
    ImU32 color = 0;
    for (int index = 0; index < count; index += 3)
    {
        auto const [a, b, c] = TriangleAt(list, index);
        if (a.uv.x == solid.x && a.uv.y == solid.y && ImTriangleContainsPoint(a.pos, b.pos, c.pos, point)) color = a.col;
    }
    return color;
}

/** @brief Lowest contrast (1 to 21) between the title bar under `center` and the letters written on it; 0 without letters. */
float TitleContrast(ImVec2 center)
{
    float lowest = 0.F;
    for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
    {
        ImU32 const title = FilledUnder(*list, list->IdxBuffer.Size, center);
        for (int index = 0; title != 0 && index < list->IdxBuffer.Size; index += 3)
        {
            // Only a letter reads its picture over some height: a line keeps one row of it, a filled shape one point.
            auto const [a, b, c] = TriangleAt(*list, index);
            if (a.uv.y == c.uv.y || std::abs(a.pos.y - center.y) > 20.F) continue;
            if (FilledUnder(*list, index, a.pos) != title) continue;
            float const letter = Luminance(a.col) + 0.05F;
            float const behind = Luminance(title) + 0.05F;
            float const contrast = std::max(letter, behind) / std::min(letter, behind);
            lowest = lowest == 0.F ? contrast : std::min(lowest, contrast);
        }
    }
    return lowest;
}

/** @brief The name and the kind of a block are read on its title: selected or not, faulty or not. */
void TitlesAreReadable(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    constexpr float Readable = 4.5F;
    ImGuiStyle const plain = ImGui::GetStyle();
    ImNodesStyle const plainNodes = ImNodes::GetStyle();
    studio::ApplyStudioTheme();
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    std::string const faulty = view.LastValidation().node;
    Check(faulty == "input_1", "one of the blocks is to fix: " + view.ValidationText());
    for (std::string const& name : {std::string("dense_1"), faulty})
    {
        std::string const what = name == faulty ? "a block to fix" : "a block";
        ImVec2 const center = view.NodeCenter(name);
        float const rest = TitleContrast(center);
        Check(rest >= Readable, "the title of " + what + " is readable: " + std::to_string(rest));
        ImGui::GetIO().AddMousePosEvent(center.x, center.y);
        Settle(imgui, view);
        float const hovered = TitleContrast(center);
        Check(hovered >= Readable, "also under the pointer: " + std::to_string(hovered));
        Click(imgui, view, center);
        float const selected = TitleContrast(center);
        Check(selected >= Readable, "also when it is selected: " + std::to_string(selected));
    }
    ImGui::GetStyle() = plain;
    ImNodes::GetStyle() = plainNodes;
}

/** @brief Train saves the network, then locks it: the page says why nothing can be changed, on its line and on each dimmed tool. */
void SaysWhyTheNetworkIsLocked(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_locked_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    studio::GraphEditorView view(task, Chain(), {folder / "network.json", {}});
    view.DropBlock("MLP", ImVec2(500.F, 400.F));
    Settle(imgui, view);
    Check(view.Save(), "the network is saved");
    view.SetEditingAllowed(false);
    std::string const reason = "Read only while a program runs.";
    std::string const text = imgui.FrameText(view);
    Check(text.find(reason + " Saved network.json") != std::string::npos, "the reason comes before what was done last: " + text);
    // The line says it once; the tooltip of what is under the pointer, a second time.
    auto const under = [&](ImVec2 const& tool) {
        ImGui::GetIO().AddMousePosEvent(tool.x, tool.y);
        for (int frame = 0; frame < 40; ++frame) imgui.Frame(view);
        return imgui.FrameText(view);
    };
    auto const saidTwice = [&reason](std::string const& page) { return page.find(reason) != page.rfind(reason); };
    std::string page = under(view.LastHotspots().addBlock);
    Check(saidTwice(page), "the tooltip of Add block says it too: " + page);
    page = under(view.LastHotspots().remove);
    Check(saidTwice(page), "and so does the one of Remove: " + page);
    Click(imgui, view, view.NodeCenter("dense_2"), ImGuiMouseButton_Right);
    page = under(MenuEntry(1));
    Check(saidTwice(page), "and the one of Remove in the menu of a block: " + page);
    Click(imgui, view, ImVec2(view.CanvasOrigin().x + 30.F, view.CanvasOrigin().y + 600.F));
    view.SetEditingAllowed(true);
    page = under(view.LastHotspots().remove);
    Check(page.find("Remove what is selected") != std::string::npos && page.find(reason) == std::string::npos,
        "once the program ended, a tool says what it does: " + page);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    std::filesystem::remove_all(folder);
}

/** @brief The libraries of a network that is locked stay as they are; one of the project is never replaced without a word. */
void KeepsTheLibrariesOfTheProject(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_library_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder / "components");
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    for (studio::OfferedCategory const& family : view.Blocks().Offered())
        view.Blocks().SetCollapsed(family.title, family.title != "Custom");
    Settle(imgui, view);
    view.SetEditingAllowed(false);
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().library);
    imgui.Type(view, "filter");
    imgui.Press(view, ImGuiKey_Enter);
    Check(view.Document().ComponentReferences().empty() && !view.Dirty(), "a network used by a run takes no library");

    view.SetEditingAllowed(true);
    view.SetComponentFolder(folder / "components");
    std::ofstream(folder / "components" / "filter.so") << "the one of the project";
    std::ofstream(folder / "filter.so") << "another one";
    view.Blocks().UseLibrary(folder / "filter.so");
    std::string const text = imgui.FrameText(view);
    Check(ReadFile(folder / "components" / "filter.so") == "the one of the project" && view.Document().ComponentReferences().empty(),
        "a library of the project is not replaced by another file of its name");
    Check(text.find("components/ already has a library named filter.so") != std::string::npos, "and the panel says why: " + text);
    std::ofstream(folder / "filter.so") << "the one of the project";
    view.Blocks().UseLibrary(folder / "filter.so");
    Check(view.Document().ComponentReferences() == std::vector<std::string>{"components/filter.so"}, "the same file is the one the project has");
    std::ofstream(folder / "scale.so") << "a new one";
    view.Blocks().UseLibrary(folder / "scale.so");
    Check(ReadFile(folder / "components" / "scale.so") == "a new one"
            && view.Document().ComponentReferences() == std::vector<std::string>{"components/filter.so", "components/scale.so"},
        "one the project does not have is copied there and used");
    std::filesystem::remove_all(folder);
}

/** @brief Saved, a block moved, then the file written by another program: the line says so beside the link that opens it. */
void SaysThatTheFileChanged(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_studio_changed_file_tests";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    studio::GraphEditorView view(task, Chain(), {folder / "network.json", {}});
    view.DropBlock("MLP", ImVec2(500.F, 400.F));
    Settle(imgui, view);
    Check(view.Save(), "the network is saved");
    Drag(imgui, view, view.NodeCenter("dense_1"), ImVec2(40.F, 30.F));
    Check(view.Dirty(), "a block was moved");
    std::ofstream(folder / "network.json", std::ios::app) << "\n";
    view.WatchFile();
    std::string const offered = imgui.FrameText(view);
    Check(offered.find("network.json changed on disk. Open the file and lose this drawing") != std::string::npos,
        "the reason of the link is said, not the Save before it: " + offered);
    view.Change("a wire", [](editor::GraphDocument&) { throw std::invalid_argument("This wire closes a loop."); });
    std::string const refused = imgui.FrameText(view);
    Check(refused.find("network.json changed on disk. This wire closes a loop.") != std::string::npos,
        "a refusal is still said: " + refused);
    std::filesystem::remove_all(folder);
}

} // namespace

#ifdef PPOKIT_TEST_COMPONENTS
/** @brief A graph with a component: its node, its settings in the inspector, the library in the palette. */
void DrawsComponents(HeadlessImGui& imgui)
{
    auto const task = schema::LoadTaskSchema(PPOKIT_CORRIDOR_TASK);
    std::string const graph = R"({ "schema": "ppokit.graph/2", "components": ["ppokit_test_components"],
      "actor": { "nodes": { "state": { "type": "input", "from": "observation.state" },
                            "scaled": { "type": "component:scale@1", "config": { "initial": 2 } },
                            "trunk": { "type": "mlp", "layers": 1, "width": 8, "activation": "tanh" },
                            "policy": { "type": "gaussian_head" } },
                 "edges": [ ["state", "scaled"], ["scaled", "trunk"], ["trunk", "policy"] ] },
      "critic": { "nodes": { "state": { "type": "input", "from": "observation.state" },
                             "value": { "type": "value" } },
                  "edges": [ ["state", "value"] ] } })";
    auto document = editor::GraphDocument::Open(graph);
    document.SetDirectory(std::filesystem::path(PPOKIT_TEST_COMPONENTS).parent_path());
    studio::GraphEditorView view(task, std::move(document), {});
    view.OpenSettings("scaled");
    for (int frame = 0; frame < 3; ++frame)
    {
        imgui.Frame(view);
    }
    Check(view.LastValidation().valid, "a graph with a component is drawn valid: " + view.LastValidation().message);
    Check(!view.Dirty(), "drawing a component node does not modify the graph");
}
#endif

/** @brief The rare settings of a block are in sight when its own value is not the usual one, whatever block was looked at before. */
void EachBlockHasItsOwnFold(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::string const graph = R"({ "schema": "ppokit.graph/2", "actor": { "nodes": {
        "red": { "type": "input", "from": "observation.red_tracks" },
        "usual": { "type": "masked_pool", "mode": "max" },
        "own": { "type": "masked_pool", "mode": "max", "mask_fill": -5.0 } }, "edges": [["red", "usual"], ["red", "own"]] } })";
    studio::GraphEditorView view(task, editor::GraphDocument::Open(graph, ""), {});
    Settle(imgui, view);
    // As in a program that was just opened: no fold was seen yet.
    for (ImGuiWindow* const window : ImGui::GetCurrentContext()->Windows) window->StateStorage.Clear();
    view.OpenSettings("usual");
    Settle(imgui, view);
    std::string const usual = imgui.FrameText(view);
    Check(usual.find("Own mask") == std::string::npos, "the usual mask is folded away: " + usual);
    view.OpenSettings("own");
    Settle(imgui, view);
    std::string const own = imgui.FrameText(view);
    Check(own.find("Own mask") != std::string::npos, "the mask of the next block, that was changed, is in sight: " + own);
}

/** @brief A fold opened by a value stays open when this value goes: nothing closes under the pointer. */
void AFoldStaysOpen(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    std::string const graph = R"({ "schema": "ppokit.graph/2", "actor": { "nodes": {
        "red": { "type": "input", "from": "observation.red_tracks" },
        "pool": { "type": "masked_pool", "mode": "max", "mask_fill": -5.0 } }, "edges": [["red", "pool"]] } })";
    studio::GraphEditorView view(task, editor::GraphDocument::Open(graph, ""), {});
    Settle(imgui, view);
    view.OpenSettings("pool");
    Settle(imgui, view);
    Check(imgui.FrameText(view).find("Own mask") != std::string::npos, "the mask that was changed is in sight");
    view.Change("mask", [](editor::GraphDocument& document) { document.SetParameter(Network::Actor, "pool", "mask_fill", nlohmann::ordered_json()); });
    imgui.FrameText(view);
    std::string const text = imgui.FrameText(view);
    Check(text.find("Own mask") != std::string::npos, "the mask put back stays in sight: " + text);
}

/** @brief A library typed in the Blocks panel: `~` is the home folder, as in the other paths of Studio. */
void ReadsTheHomeFolderOfALibrary(HeadlessImGui& imgui, schema::TaskSchema const& task)
{
    studio::GraphEditorView view(task, Chain(), {});
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().addBlock);
    for (studio::OfferedCategory const& family : view.Blocks().Offered())
        view.Blocks().SetCollapsed(family.title, family.title != "Custom");
    Settle(imgui, view);
    Click(imgui, view, view.LastHotspots().library);
    imgui.Type(view, "~/games/lib");
    imgui.Press(view, ImGuiKey_Enter);
    std::string const expected = editor::TypedPath("~/games/lib").u8string();
    std::vector<std::string> const& references = view.Document().ComponentReferences();
    Check(references == std::vector<std::string>{expected}, "~ is the home folder: " + (references.empty() ? "nothing added" : references.front()));
}

int main()
{
    try
    {
        HeadlessImGui imgui;
        auto const blue = schema::LoadTaskSchema(PPOKIT_BLUE_TASK);
        DrawsTheBlueGraph(imgui, blue);
        ZoomsAndFits(imgui, blue);
        UsesTheMouseOnTheCanvas(imgui, blue);
        PlacesWithoutOverlap();
        DrawsErrors(imgui, blue);
        DrawsConvolution(imgui, blue);
        DrawsGridConvolution(imgui, blue);
        TypesConvolutionCounts(imgui, blue);
        TypesTheGridOfAConvolution(imgui, blue);
        DrawsNumberSettings(imgui, blue);
        TypesLayerCounts(imgui, blue);
        TypesRealSettings(imgui, blue);
        DrawsAndTypesMemory(imgui, blue);
        KeyboardUndoRedo(imgui, blue);
        RemovesBlocksAndWires(imgui, blue);
        ShowsTheProblem(imgui, blue);
        ChoosesTheTeamCritic(imgui);
        ChoosesValuesByName(imgui);
        ChoosesColumnsOfASet(imgui);
        DrawsOnlyTheRowsInView(imgui);
        AddsBlocksFromThePanel(imgui, blue);
        for (float const scale : {1.F, 1.5F}) SetsADynamicRange(imgui, scale);
        NavigatesThePanel(imgui, blue);
        TracksUnsavedChanges(imgui, blue);
        Saves(imgui, blue);
        KeepsTheInputsInOrder(imgui, blue);
        SavesFromAField(imgui, blue);
        KeepsTheSelection(imgui, blue);
        DeletesABlockJustDropped(imgui, blue);
        TakesTheTextOfAFieldLeft(imgui, blue);
        KeepsTheBlockRenamed(imgui, blue);
        MovesTheCanvasWithShift(imgui, blue);
        OpeningTheSettingsMovesNothing(imgui, blue);
        OnlyTheWordsChange(imgui, blue);
        AddsABlockByAClick(imgui, blue);
        TheToolsFitANarrowWindow(imgui);
        AClickMovesNoBlock(imgui, blue);
        ZoomsAboutTheMiddle(imgui, blue);
        OpensAtAReadableSize(imgui, blue);
        TitlesAreReadable(imgui, blue);
        EachBlockHasItsOwnFold(imgui, blue);
        AFoldStaysOpen(imgui, blue);
        ReadsTheHomeFolderOfALibrary(imgui, blue);
        SaysWhyTheNetworkIsLocked(imgui, blue);
        KeepsTheLibrariesOfTheProject(imgui, blue);
        SaysThatTheFileChanged(imgui, blue);
#ifdef PPOKIT_TEST_COMPONENTS
        DrawsComponents(imgui);
#endif
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " editor view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio editor view tests passed\n";
    return 0;
}
