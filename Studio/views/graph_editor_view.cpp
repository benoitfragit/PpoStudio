// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The page of a network: its files, its history, its panel (documented in the header).
 */
#include "graph_editor_view.hpp"

#include "graph_state_line.hpp"
#include "open_file.hpp"
#include "page_keys.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::Network;

/** @brief Width of the panel on the right of the canvas, in font sizes. */
constexpr float PanelWidthInEms = 19.F;
/** @brief Room kept for the "?" after the title of the panel, in font sizes. */
constexpr float TitleHelpInEms = 1.8F;
/** @brief The canvas is never drawn smaller than this, in pixels, however small the window. */
constexpr float MinimumCanvasSize = 100.F;
/** @brief A block added by a click is moved by this much from the one already there, in units of the graph. */
constexpr float AddedBlockStep = 28.F;
/** @brief Positions of the actions in the header. */
constexpr std::size_t SaveAction = 0;
constexpr std::size_t OpenAction = 1;
constexpr char Purpose[] = "The blocks that turn what the agent sees into actions.\n"
                           "Drag from pin to pin to connect. Double-click a block for its settings. Del removes.";
/** @brief Said for a library the network names and that is not there: the build of the project makes it. */
constexpr char NotBuilt[] = "Not built yet: see the Overview.";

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
    : task_(std::move(task)), document_(std::move(document)), files_(std::move(files))
{
    if (files_.layout.empty() && !files_.graph.empty())
    {
        files_.layout = LayoutPathFor(files_.graph);
    }
    validation_ = document_.Validate(task_);
    // The document as opened is the saved one: nothing is to save until it changes.
    savedGraph_ = document_.GraphJson();
    savedLayout_ = document_.LayoutJson();
    onDisk_ = editor::TextsOnDisk({files_.graph});
}

void GraphEditorView::Draw()
{
    RefreshLibraries();
    HandleShortcuts();
    DrawHeader();
    DrawTools();
    // The canvas and the panel go down to the bottom of the page; the line of the state is under the canvas.
    float const height = std::max(MinimumCanvasSize, ImGui::GetContentRegionAvail().y);
    bool const panel = CurrentPage() != nullptr;
    float const panelWidth = panel ? PanelWidthInEms * ImGui::GetFontSize() + ImGui::GetStyle().ItemSpacing.x : 0.F;
    float const canvasWidth = std::max(MinimumCanvasSize, ImGui::GetContentRegionAvail().x - panelWidth);
    ImGui::BeginGroup();
    ImGui::PushStyleVarY(ImGuiStyleVar_ItemSpacing, 0.F);
    ImGui::BeginChild("canvas", ImVec2(canvasWidth, height - GraphStateHeight()), ImGuiChildFlags_None);
    canvas_.Draw();
    ImGui::EndChild();
    // A block dragged from the panel is dropped on the canvas, or on one of its wires.
    std::optional<std::string> const dropped = ReadOnly() ? std::nullopt : blocks_.AcceptDrop();
    if (dropped)
    {
        ImVec2 const mouse = ImGui::GetMousePos();
        DropBlock(*dropped, ImVec2(mouse.x - canvas_.Origin().x, mouse.y - canvas_.Origin().y));
    }
    DrawState(canvasWidth);
    ImGui::PopStyleVar();
    ImGui::EndGroup();
    if (panel)
    {
        ImGui::SameLine();
        BeginPanel("block-panel", ImVec2(0.F, height));
        DrawPanel();
        EndPanel();
    }
}

void GraphEditorView::DrawHeader()
{
    // The click also leaves the field being typed in: what it refuses is said, and nothing is saved.
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) pressedAt_ = ImGui::GetFrameCount();
    // What is being typed can be saved too: the click on Save takes it first.
    bool const typing = ShownPanel() == Panel::Settings && settings_.Typing();
    bool const toSave = (dirty_ || typing) && !files_.graph.empty();
    std::string const note = dirty_ ? editor::CountText(std::max<std::size_t>(1, changes_.size()), "unsaved change") : std::string();
    std::string const file = files_.graph.filename().u8string();
    std::string const open = "Open " + file;
    std::string const locked = Locked();
    std::optional<std::size_t> const action = ViewHeader("Network", Purpose,
        {{"Save",
             ReadOnly()          ? locked.c_str()
             : validation_.valid ? "Save the network and its layout (Ctrl+S)."
                                 : "Save as a draft (Ctrl+S): this network cannot train until its problem is fixed.",
             !ReadOnly(), true, toSave ? ViewAction::Place::Header : ViewAction::Place::Hidden},
            {open.c_str(), "Opens the file of the network with the program of your system.", true, false,
                files_.graph.empty() ? ViewAction::Place::Hidden : ViewAction::Place::Menu}},
        note.empty() ? nullptr : note.c_str());
    hotspots_.save = ViewActionCenter(SaveAction);
    if (action == SaveAction && refusedAt_ < pressedAt_) SaveFromPage();
    if (action == OpenAction && !OpenWithDefaultProgram(files_.graph)) Refuse("No program opens " + file + ".");
}

void GraphEditorView::DrawTools()
{
    GraphTools tools;
    tools.network = network_;
    tools.locked = Locked();
    tools.selection = canvas_.HasSelection();
    tools.canUndo = document_.CanUndo();
    tools.canRedo = document_.CanRedo();
    tools.teamOffered = network_ == Network::Critic && (editor::IsTeamTask(task_) || !document_.TeamCritic().is_null());
    tools.blocksShown = ShownPanel() == Panel::Blocks;
    tools.teamShown = ShownPanel() == Panel::Team;
    tools.zoom = Zoom();
    GraphToolPlaces places;
    GraphToolClick const click = DrawGraphTools(tools, places);
    hotspots_.addBlock = places.addBlock;
    hotspots_.remove = places.remove;
    hotspots_.teamCritic = places.teamCritic;
    if (click.network) ShowNetwork(*click.network);
    if (click.tool) UseTool(*click.tool);
}

void GraphEditorView::UseTool(GraphTool tool)
{
    switch (tool)
    {
    case GraphTool::AddBlock: ToggleBlocksPanel(); return;
    case GraphTool::Remove: RemoveSelection(); return;
    case GraphTool::Undo: UndoChange(); return;
    case GraphTool::Redo: RedoChange(); return;
    case GraphTool::TeamCritic: ToggleTeamPanel(); return;
    case GraphTool::ZoomOut: canvas_.ZoomAboutMiddle(1.F / CanvasZoomStep); return;
    case GraphTool::ZoomReset: canvas_.ZoomAboutMiddle(1.F / Zoom()); return;
    case GraphTool::ZoomIn: canvas_.ZoomAboutMiddle(CanvasZoomStep); return;
    case GraphTool::Fit: FitCanvas(); return;
    }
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
    settings_.CommitPendingNumber();
    network_ = network;
    canvas_.ForgetRequests();
    // What is shown belongs to the network left: the panel returns to the Blocks, or closes.
    pages_.erase(std::remove_if(pages_.begin(), pages_.end(),
                     [](PanelPage const& page) { return page.kind != Panel::Blocks; }),
        pages_.end());
    if (!pages_.empty()) blocks_.RestoreScroll();
}

void GraphEditorView::ToggleBlocksPanel()
{
    if (ShownPanel() == Panel::Blocks)
    {
        ClosePanel();
        return;
    }
    settings_.CommitPendingNumber();
    pages_.assign(1, PanelPage{Panel::Blocks, network_, {}});
    blocks_.RestoreScroll();
}

void GraphEditorView::ToggleTeamPanel()
{
    if (ShownPanel() == Panel::Team)
    {
        PanelBack();
        return;
    }
    ShowNetwork(Network::Critic);
    settings_.CommitPendingNumber();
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
    settings_.CommitPendingNumber();
    // The panel does not hide the block it is about.
    canvas_.Reveal(name);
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
            return page.kind == Panel::Settings ? page.node : (page.kind == Panel::Team ? "Team critic" : "Blocks");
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
    settings_.CommitPendingNumber();
    pages_.pop_back();
    while (!pages_.empty() && !PageExists(pages_.back()))
    {
        pages_.pop_back();
    }
    if (ShownPanel() == Panel::Blocks) blocks_.RestoreScroll();
}

void GraphEditorView::ClosePanel()
{
    settings_.CommitPendingNumber();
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

std::string GraphEditorView::DropBlock(std::string const& title, ImVec2 canvasPoint)
{
    if (ReadOnly())
    {
        return {};
    }
    std::optional<BlockOffer> const offer = blocks_.Find(title);
    if (!offer)
    {
        return {};
    }
    editor::Position const position = canvas_.GraphPosition(canvasPoint);
    // Only a block with an input and an output can sit between two others.
    std::optional<std::size_t> wire;
    if (offer->input && offer->output)
    {
        wire = canvas_.WireAt(canvasPoint);
    }
    std::string added;
    bool applied = false;
    if (!wire)
    {
        applied = Apply("added " + offer->title, [&](editor::GraphDocument& graph) {
            added = AddBlock(graph, network_, *offer, position);
        });
    }
    else
    {
        editor::EditorEdge const joined = document_.At(network_).edges[*wire];
        applied = Apply("inserted " + offer->title + " between " + joined.source + " and " + joined.target, [&](editor::GraphDocument& graph) {
            graph.Grouped([&]() {
                added = AddBlock(graph, network_, *offer, position);
                std::vector<std::string> const ports = InputPortsOf(*this, *FindNode(added));
                graph.Connect(network_, joined.source, added, StoredPort(ports.front()));
                graph.Connect(network_, added, joined.target, joined.port);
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

GraphEditorView::PanelTitle GraphEditorView::TitleOf(PanelPage const& page) const
{
    if (page.kind == Panel::Team) return {"Team critic", "What the critic of a team sees of it, besides its own observation."};
    if (page.kind == Panel::Blocks) return {"Blocks", "Drag a block onto the graph, or onto a wire to insert it there. A click adds it in the middle."};
    editor::EditorNode const* const node = FindNode(page.node);
    if (node == nullptr) return {page.node, {}};
    editor::BlockInfo const* const info = editor::FindBlock(node->type);
    if (info != nullptr) return {info->title, info->help};
    if (FindComponent(node->type) == nullptr) return {node->type, {}};
    return {node->type, "A block of a component library: its ports and its settings come from the library."};
}

GraphEditorView::PanelClick GraphEditorView::DrawPanelHeader(PanelPage const& page)
{
    PanelClick click = PanelClick::None;
    std::string const back = BackLabel();
    hotspots_.back = ImVec2();
    if (!back.empty())
    {
        if (IconButton("back", StudioIcon::Back, ("Back to " + back + " (Esc).").c_str())) click = PanelClick::Back;
        hotspots_.back = ItemCenter();
        ImGui::SameLine(0.F, 0.F);
    }
    bool const block = page.kind == Panel::Settings;
    float const buttons = ImGui::GetFrameHeight() * (block ? 2.F : 1.F);
    float const rightEnd = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    PanelTitle const title = TitleOf(page);
    float const lineY = ImGui::GetCursorPosY();
    // The title is on the line of the icons, and its "?" at the height of the title.
    ImGui::SetCursorPosY(lineY + ImGui::GetStyle().FramePadding.y);
    float const help = title.help.empty() ? 0.F : ImGui::GetFontSize() * TitleHelpInEms;
    TrimmedText(title.name.c_str(), rightEnd - buttons - help - ImGui::GetCursorPosX(), ImGui::GetStyleColorVec4(ImGuiCol_Text));
    if (!title.help.empty()) HelpMark(title.help.c_str());
    ImGui::SetCursorPos(ImVec2(rightEnd - buttons, lineY));
    if (block)
    {
        std::string const locked = Locked();
        if (IconButton("remove-block", StudioIcon::Remove, ReadOnly() ? locked.c_str() : "Remove this block and its connections.", !ReadOnly()))
        {
            click = PanelClick::Remove;
        }
        hotspots_.removeBlock = ItemCenter();
        ImGui::SameLine(0.F, 0.F);
    }
    if (IconButton("close", StudioIcon::Close, "Close this panel.")) click = PanelClick::Close;
    hotspots_.close = ItemCenter();
    ImGui::Separator();
    return click;
}

void GraphEditorView::DrawPanel()
{
    // A copy: the buttons of the header change the pages.
    PanelPage const page = pages_.back();
    PanelClick const click = DrawPanelHeader(page);
    if (page.kind == Panel::Blocks)
    {
        // Leaving the settings applies the number being typed there.
        settings_.CommitPendingNumber();
        std::optional<std::string> const chosen = blocks_.Draw();
        hotspots_.library = blocks_.LibraryCenter();
        if (chosen) AddInTheMiddle(*chosen);
    }
    else if (page.kind == Panel::Team)
    {
        DrawTeamPage();
    }
    else
    {
        settings_.Draw(page.node);
    }
    if (click == PanelClick::Back) PanelBack();
    if (click == PanelClick::Close) ClosePanel();
    if (click == PanelClick::Remove)
    {
        SelectNode(page.node);
        RemoveSelection();
    }
}

void GraphEditorView::AddInTheMiddle(std::string const& title)
{
    std::optional<BlockOffer> const offer = blocks_.Find(title);
    if (ReadOnly() || !offer) return;
    editor::Position position = canvas_.GraphPosition(canvas_.Middle());
    auto const taken = [&position](editor::EditorNode const& node) {
        return std::abs(node.position.x - position.x) < AddedBlockStep && std::abs(node.position.y - position.y) < AddedBlockStep;
    };
    // A block added after another one does not hide it.
    std::vector<editor::EditorNode> const& nodes = document_.At(network_).nodes;
    while (std::any_of(nodes.begin(), nodes.end(), taken))
    {
        position.x += AddedBlockStep;
        position.y += AddedBlockStep;
    }
    std::string added;
    if (Apply("added " + offer->title, [&](editor::GraphDocument& graph) { added = AddBlock(graph, network_, *offer, position); }))
    {
        SelectNode(added);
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
        Apply("changed the team critic", [&](editor::GraphDocument& graph) { graph.SetTeamCritic(*changes); });
    }
}

std::optional<GraphEditorView::InputToWire> GraphEditorView::FreeInput() const
{
    if (!validation_.network || !validation_.edge)
    {
        return std::nullopt;
    }
    editor::NetworkDocument const& network = document_.At(*validation_.network);
    if (*validation_.edge >= network.edges.size())
    {
        return std::nullopt;
    }
    editor::EditorEdge const& wire = network.edges[*validation_.edge];
    auto const named = [&network](std::string const& name) {
        return std::find_if(network.nodes.begin(), network.nodes.end(),
            [&name](editor::EditorNode const& node) { return node.name == name; });
    };
    auto const target = named(wire.target);
    if (target == network.nodes.end() || named(wire.source) == network.nodes.end())
    {
        return std::nullopt;
    }
    std::optional<schema::BlockType> const type = schema::BlockTypeFromName(target->type);
    if (!type || !schema::HasNumberedPorts(*type))
    {
        return std::nullopt;
    }
    std::string const free = document_.NextNumberedPort(*validation_.network, wire.target);
    return PortNumber(free) < PortNumber(wire.port) ? std::optional<InputToWire>({wire.target, free}) : std::nullopt;
}

std::string GraphEditorView::Locked() const
{
    if (!ReadOnly()) return {};
    return readOnlyReason_.empty() ? std::string(ReadOnlyWhileRunning) : "Read only. " + readOnlyReason_;
}

bool GraphEditorView::LibraryMissing() const
{
    // The words of ResolveNativeModule, followed by every place it looked in.
    return validation_.message.find("component library not found") != std::string::npos;
}

std::string GraphEditorView::ProblemBlock() const
{
    std::optional<InputToWire> const input = FreeInput();
    return input ? input->node : validation_.node;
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
    if (LibraryMissing())
    {
        return NotBuilt;
    }
    if (std::optional<InputToWire> const input = FreeInput())
    {
        std::string const network = *validation_.network == Network::Critic ? "Critic" : "Actor";
        return (*validation_.network == network_ ? "Connect " : network + ": connect ") + input->port + " of " + input->node + ".";
    }
    if (!validation_.network || validation_.node.empty() || validation_.detail.empty())
    {
        // Not about one block of the drawing: the message of the validation says where.
        return validation_.message;
    }
    // The block is named; its network too when it is not the one shown.
    std::string text = "Block " + validation_.node;
    if (*validation_.network != network_)
    {
        text = *validation_.network == Network::Critic ? "Critic, block " + validation_.node
            : (*validation_.network == Network::Actor ? "Actor, block " + validation_.node
                                                      : "Observers, block " + validation_.node);
    }
    if (!validation_.field.empty())
    {
        editor::EditorNode const* const block = studio::FindNode(document_, *validation_.network, validation_.node);
        text += ", " + (block != nullptr ? PortLabel(*block, validation_.field) : validation_.field);
    }
    return text + ": " + validation_.detail + ".";
}

void GraphEditorView::DrawState(float width)
{
    GraphState state;
    if (validation_.valid)
    {
        state.sentence = "Ready to train.";
        state.detail = dirty_ ? "The network trains as drawn. Train saves it first." : "The network trains as drawn.";
    }
    else
    {
        state.health = editor::Health::Watch;
        state.sentence = ValidationText();
        // Which library, and where it was looked for.
        if (LibraryMissing()) state.detail = validation_.message;
        state.showable = validation_.teamCritic || (validation_.network && !ProblemBlock().empty());
    }
    state.message = message_;
    state.refusal = refusal_ && !message_.empty();
    state.offerFile = theirs_ && dirty_ && !ReadOnly();
    // A refused Save says it already, and so does what is said of a file that does not read; another refusal comes after it.
    if (state.offerFile && (message_.empty() || refusal_) && message_.find("changed on disk") == std::string::npos)
    {
        state.message = files_.graph.filename().u8string() + " changed on disk." + (message_.empty() ? "" : " " + message_);
    }
    // Why nothing can be changed comes before what was done last.
    if (ReadOnly()) state.message = Locked() + (message_.empty() ? "" : " " + message_);
    GraphStateClick const click = DrawGraphState(state, width, hotspots_.useFile);
    if (click == GraphStateClick::Show) ShowProblem();
    if (click == GraphStateClick::TakeFile) fileAsked_ = true;
}

void GraphEditorView::HandleShortcuts()
{
    // Also from a field: what is typed there is taken, then saved. What could not be taken is said, and nothing is saved.
    bool const refused = refusedAt_ == ImGui::GetFrameCount() - 1;
    if (SavePressed() && !refused && !ReadOnly() && !files_.graph.empty())
    {
        std::error_code error;
        if (dirty_ || !std::filesystem::exists(files_.graph, error)) SaveFromPage();
    }
    // A menu of the top bar closes before this page is drawn: this Escape was for it.
    bool const menuWasOpen = menuOpen_;
    menuOpen_ = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    if (ImGui::GetIO().WantTextInput)
    {
        return; // Ctrl+Z and Escape in a text field edit the text, not the graph.
    }
    bool const menuOpen = menuOpen_ || menuWasOpen;
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) && !pages_.empty() && !canvas_.DraggingWire() && !menuOpen)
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
}

void GraphEditorView::ShowProblem()
{
    if (validation_.teamCritic)
    {
        if (ShownPanel() != Panel::Team) ToggleTeamPanel();
        return;
    }
    std::string const block = ProblemBlock();
    if (validation_.valid || !validation_.network || block.empty())
    {
        return;
    }
    // The block among the others: what it should be wired to is in view too.
    ShowNetwork(*validation_.network);
    SelectNode(block);
    FitCanvas();
    auto const& nodes = document_.At(network_).nodes;
    auto const node = std::find_if(nodes.begin(), nodes.end(),
        [&block](editor::EditorNode const& candidate) { return candidate.name == block; });
    if (node == nodes.end() || validation_.field.empty())
    {
        return;
    }
    // A setting that is named opens the settings; a pin or a wire is on the canvas.
    std::vector<std::string> const ports = InputPortsOf(*this, *node);
    if (std::find(ports.begin(), ports.end(), validation_.field) == ports.end())
    {
        OpenSettings(validation_.node);
    }
}

void GraphEditorView::FollowRename(Network network, std::string const& from, std::string const& to)
{
    for (PanelPage& page : pages_)
    {
        if (page.kind == Panel::Settings && page.network == network && page.node == from)
        {
            page.node = to;
        }
    }
    canvas_.FollowRename(network, from, to);
}

void GraphEditorView::StepHistory(void (editor::GraphDocument::*step)())
{
    auto const names = [this](Network network) {
        std::vector<std::string> list;
        for (editor::EditorNode const& node : document_.At(network).nodes) list.push_back(node.name);
        return list;
    };
    std::array<std::vector<std::string>, NetworkCount> before;
    for (Network const network : editor::AllNetworks) before[NetworkIndex(network)] = names(network);
    (document_.*step)();
    for (Network const network : editor::AllNetworks)
    {
        // Only a rename gives one block another name and leaves every other in its place.
        std::vector<std::string> const& was = before[NetworkIndex(network)];
        std::vector<std::string> const now = names(network);
        auto const [from, to] = std::mismatch(was.begin(), was.end(), now.begin(), now.end());
        if (was.size() == now.size() && from != was.end() && std::equal(from + 1, was.end(), to + 1))
        {
            FollowRename(network, *from, *to);
        }
    }
}

void GraphEditorView::UndoChange()
{
    if (!document_.CanUndo())
    {
        return;
    }
    StepHistory(&editor::GraphDocument::Undo);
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
    StepHistory(&editor::GraphDocument::Redo);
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

void GraphEditorView::SaveFromPage()
{
    if (ReadOnly() || !ChangedOnDisk())
    {
        // Another refusal, or none: a later Save has to say first that the file changed.
        refused_.reset();
        Save();
        return;
    }
    editor::FileTexts theirs = editor::TextsOnDisk({files_.graph});
    if (refused_ == theirs)
    {
        // Said, and asked again: the network of the page replaces the one of the file.
        onDisk_ = std::move(theirs);
        refused_.reset();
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
        Refuse("Save refused: stop the active run before changing network.json.");
        return false;
    }
    if (ChangedOnDisk())
    {
        Refuse("Not saved: " + files_.graph.filename().string() + " changed on disk. Save again to replace it.");
        return false;
    }
    try
    {
        std::string const graph = document_.GraphJson();
        std::string const layout = document_.LayoutJson();
        // Commit the graphical sidecar first. If the semantic graph write fails, training
        // still sees its previous compatible graph; a newer layout is harmless.
        artifacts::WriteFileAtomically(
            files_.layout, [&layout](std::ostream& out) { out << layout; }, artifacts::AtomicWriteOptions{},
            "PPOKit studio layout");
        artifacts::WriteFileAtomically(
            files_.graph, [&graph](std::ostream& out) { out << graph; }, artifacts::AtomicWriteOptions{},
            "PPOKit studio graph");
        savedGraph_ = graph;
        savedLayout_ = layout;
        onDisk_ = editor::TextsOnDisk({files_.graph});
        dirty_ = false;
        theirs_ = false;
        fileRemoved_ = false;
        changes_.clear();
        undoneChanges_.clear();
        ShowMessage("Saved " + files_.graph.filename().string()
            + (validation_.valid ? "" : " as a draft: it cannot train until its problem is fixed."));
        return true;
    }
    catch (std::exception const& error)
    {
        Refuse(std::string("Save failed: ") + error.what());
        return false;
    }
}

void GraphEditorView::KeepWithoutFile()
{
    onDisk_.clear();
    savedGraph_.clear();
    changes_ = {files_.graph.filename().string() + " was removed"};
    RefreshDirty();
    fileRemoved_ = true;
    ShowMessage(files_.graph.filename().string() + " was removed: the drawing is kept. Save writes it again.");
}

void GraphEditorView::Change(std::string const& what, std::function<void(editor::GraphDocument&)> const& change)
{
    if (!ReadOnly()) (void)Apply(what, change);
}

void GraphEditorView::SetTask(schema::TaskSchema task)
{
    task_ = std::move(task);
    Revalidate();
}

void GraphEditorView::Changed()
{
    fileRemoved_ = false;
    Revalidate();
    canvas_.DocumentChanged();
    RefreshDirty();
}

void GraphEditorView::RefreshDirty()
{
    dirty_ = document_.GraphJson() != savedGraph_ || document_.LayoutJson() != savedLayout_;
    if (!dirty_)
    {
        // Back to what was saved: nothing is left to save, whatever the path taken.
        changes_.clear();
    }
}

void GraphEditorView::Rename(std::string const& from, std::string const& to)
{
    Network const network = network_;
    if (Apply("renamed " + from + " to " + to, [&](editor::GraphDocument& graph) { graph.RenameNode(network, from, to); }))
    {
        FollowRename(network, from, to);
    }
}

void GraphEditorView::BeginMove()
{
    document_.BeginMove();
    layoutAtDragStart_ = document_.LayoutJson();
}

void GraphEditorView::MoveNode(std::string const& name, editor::Position position)
{
    document_.MoveNode(network_, name, position);
}

void GraphEditorView::EndMove()
{
    bool const moved = document_.LayoutJson() != layoutAtDragStart_;
    document_.EndMove();
    if (moved)
    {
        message_.clear();
        changes_.emplace_back("moved blocks");
        undoneChanges_.clear();
        fileRemoved_ = false;
        RefreshDirty();
    }
}

bool GraphEditorView::Apply(std::string description, GraphChange const& change)
{
    try
    {
        change(document_);
    }
    catch (std::invalid_argument const& error)
    {
        Refuse(error.what());
        return false;
    }
    message_.clear();
    changes_.push_back(std::move(description));
    undoneChanges_.clear();
    Changed();
    return true;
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

} // namespace ppokit::studio
