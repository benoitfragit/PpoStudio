// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The blocks to add to a network, and the libraries that bring some (documented in the header).
 */
#include "blocks_panel.hpp"

#include "file_dialogs.hpp"
#include "graph_blocks.hpp"
#include "search_field.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/editor/text_match.hpp"

#include <algorithm>
#include <cstdio>
#include <exception>
#include <limits>
#include <system_error>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::Network;

/** @brief Space between two lines of the list, in pixels: the list is long. */
constexpr float RowSpacing = 1.F;
/** @brief The small block before a name: its place, its size and its pins, in font sizes. */
constexpr float GlyphIndentInEms = 0.5F;
constexpr float GlyphWidthInEms = 1.1F;
constexpr float GlyphHeightInEms = 0.6F;
constexpr float GlyphPinInEms = 0.13F;
constexpr float GlyphGapInEms = 0.6F;
/** @brief Drag-and-drop payload of a block of the panel: its position in the blocks offered. */
constexpr char BlockPayload[] = "PPOKIT_BLOCK";
/** @brief Family of the blocks that come from component libraries. */
constexpr char CustomCategory[] = "Custom";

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

/** @brief Whether two files hold the same bytes; false when one cannot be read. */
bool SameBytes(std::filesystem::path const& first, std::filesystem::path const& second)
{
    try
    {
        return artifacts::Sha256OfFile(first) == artifacts::Sha256OfFile(second);
    }
    catch (std::exception const&)
    {
        return false;
    }
}

/**
 * @brief One library: its name, cut when it is too long, and what can be done with it at the right end.
 * @param locked Why that cannot be done now; empty when it can.
 * @return True when clicked.
 */
bool LibraryRow(std::string const& name, char const* id, StudioIcon icon, char const* help, std::string const& locked)
{
    float const rightEnd = ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x;
    float const button = ImGui::GetFrameHeight();
    ImGui::AlignTextToFramePadding();
    TrimmedText(name.c_str(), ImGui::GetContentRegionAvail().x - button - ImGui::GetStyle().ItemSpacing.x, MutedText);
    ImGui::SameLine();
    ImGui::SetCursorPosX(rightEnd - button);
    return IconButton(id, icon, locked.empty() ? help : locked.c_str(), locked.empty());
}

} // namespace

std::string AddBlock(editor::GraphDocument& graph, Network network, BlockOffer const& offer, editor::Position position)
{
    if (offer.component != nullptr)
    {
        return graph.AddComponentNode(network, *offer.component, position);
    }
    return graph.AddNode(network, *offer.type, position);
}

std::optional<BlockOffer> BlocksPanel::Find(std::string const& title) const
{
    std::vector<BlockOffer> offers = Offers();
    auto const offer = std::find_if(offers.begin(), offers.end(),
        [&title](BlockOffer const& candidate) { return candidate.title == title; });
    return offer == offers.end() ? std::nullopt : std::optional<BlockOffer>(std::move(*offer));
}

std::optional<std::string> BlocksPanel::AcceptDrop() const
{
    std::optional<std::string> dropped;
    if (!ImGui::BeginDragDropTarget())
    {
        return dropped;
    }
    if (ImGuiPayload const* const payload = ImGui::AcceptDragDropPayload(BlockPayload))
    {
        std::size_t const index = *static_cast<std::size_t const*>(payload->Data);
        std::vector<BlockOffer> const offers = Offers();
        if (index < offers.size()) dropped = offers[index].title;
    }
    ImGui::EndDragDropTarget();
    return dropped;
}

void BlocksPanel::SetSearch(std::string const& text)
{
    std::snprintf(search_.data(), search_.size(), "%s", text.c_str());
}

void BlocksPanel::SetCollapsed(std::string const& category, bool collapsed)
{
    if (collapsed)
    {
        collapsed_.insert(category);
    }
    else
    {
        collapsed_.erase(category);
    }
}

std::vector<BlockOffer> BlocksPanel::Offers() const
{
    std::vector<BlockOffer> offers;
    for (editor::BlockInfo const& info : editor::BlockCatalog())
    {
        if (!OffersBlock(edits_.ShownNetwork(), info.type))
        {
            continue;
        }
        BlockOffer offer;
        offer.category = info.category;
        offer.title = info.title;
        offer.help = info.help;
        offer.type = info.type;
        offer.input = info.type != schema::BlockType::Input;
        offer.output = HasOutputPin(edits_.ShownNetwork(), &info);
        offers.push_back(std::move(offer));
    }
    for (editor::ComponentLibrary const& library : edits_.Libraries())
    {
        for (component::ComponentRef const& component : library.components)
        {
            if (!OffersComponent(edits_.ShownNetwork(), component))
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

std::vector<OfferedCategory> BlocksPanel::Offered() const
{
    std::string const search = search_.data();
    std::vector<OfferedCategory> categories;
    for (BlockOffer const& offer : Offers())
    {
        if (!search.empty() && !editor::ContainsIgnoringCase(offer.title, search) && !editor::ContainsIgnoringCase(offer.category, search))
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
    if (search.empty() && !hasCustom)
    {
        // Listed even when empty: it is where a component library is added.
        categories.push_back({CustomCategory, false, {}});
    }
    for (OfferedCategory& category : categories)
    {
        // A search shows its matches wherever they are.
        category.collapsed = search.empty() && collapsed_.count(category.title) != 0;
    }
    return categories;
}

ImVec2 BlocksPanel::OfferCenter(std::string const& title) const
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

std::optional<std::string> BlocksPanel::Draw()
{
    std::optional<std::string> chosen;
    SearchField("##search", "Search blocks\xE2\x80\xA6", search_.data(), search_.size());
    std::vector<BlockOffer> const offers = Offers();
    offerCenters_.clear();
    ImGui::BeginChild("blocks-list", ImVec2(0.F, 0.F), ImGuiChildFlags_None);
    if (restoreScroll_)
    {
        ImGui::SetScrollY(scroll_);
        restoreScroll_ = false;
    }
    else
    {
        scroll_ = ImGui::GetScrollY();
    }
    ImGui::PushStyleVarY(ImGuiStyleVar_ItemSpacing, RowSpacing);
    for (OfferedCategory const& category : Offered())
    {
        bool open = !category.collapsed;
        std::string const label = category.title + "###family-" + category.title;
        bool const before = open;
        FoldLine(label.c_str(), std::to_string(category.blocks.size()).c_str(), open);
        if (open != before) SetCollapsed(category.title, !open);
        if (!open) continue;
        for (std::string const& title : category.blocks)
        {
            auto const offer = std::find_if(offers.begin(), offers.end(),
                [&title](BlockOffer const& candidate) { return candidate.title == title; });
            // Read only: the blocks are listed, none can be added.
            ImGui::BeginDisabled(edits_.ReadOnly());
            if (DrawBlock(*offer, static_cast<std::size_t>(offer - offers.begin()))) chosen = title;
            ImGui::EndDisabled();
        }
        if (category.title == CustomCategory)
        {
            DrawLibraries();
        }
    }
    ImGui::PopStyleVar();
    ImGui::EndChild();
    return chosen;
}

bool BlocksPanel::DrawBlock(BlockOffer const& offer, std::size_t index)
{
    float const em = ImGui::GetFontSize();
    ImVec2 const size(ImGui::GetContentRegionAvail().x, ImGui::GetFrameHeight());
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImVec2 const end(corner.x + size.x, corner.y + size.y);
    ImGui::PushID(static_cast<int>(index));
    // The release that ends a drag over its own line adds nothing.
    bool const chosen = ImGui::InvisibleButton("block", size) && ImGui::GetDragDropPayload() == nullptr;
    offerCenters_.emplace_back(offer.title, ItemCenter());
    bool const hovered = ImGui::IsItemHovered() || ImGui::IsItemActive();
    ItemTooltip(offer.help.c_str());
    if (ImGui::BeginDragDropSource())
    {
        ImGui::SetDragDropPayload(BlockPayload, &index, sizeof index);
        ImGui::TextUnformatted(offer.title.c_str());
        ImGui::EndDragDropSource();
    }
    ImGui::PopID();

    ImDrawList& drawList = *ImGui::GetWindowDrawList();
    if (hovered) drawList.AddRectFilled(corner, end, ImGui::GetColorU32(ImGuiCol_HeaderHovered), ImGui::GetStyle().FrameRounding);
    // A small block with the pins it has on the graph: an input on its left, an output on its right.
    float const middle = corner.y + size.y * 0.5F;
    ImVec2 const glyph(corner.x + em * GlyphIndentInEms, middle - em * GlyphHeightInEms * 0.5F);
    ImVec2 const glyphEnd(glyph.x + em * GlyphWidthInEms, middle + em * GlyphHeightInEms * 0.5F);
    drawList.AddRect(glyph, glyphEnd, ImGui::GetColorU32(hovered ? PrimaryAccent : FaintText), em * 0.12F);
    ImU32 const pin = ImGui::GetColorU32(PrimaryAccent);
    if (offer.input) drawList.AddCircleFilled(ImVec2(glyph.x, middle), em * GlyphPinInEms, pin);
    if (offer.output) drawList.AddCircleFilled(ImVec2(glyphEnd.x, middle), em * GlyphPinInEms, pin);
    ImGui::SetCursorScreenPos(ImVec2(glyphEnd.x + em * GlyphGapInEms, corner.y + ImGui::GetStyle().FramePadding.y));
    TrimmedText(offer.title.c_str(), end.x - ImGui::GetCursorScreenPos().x, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    ImGui::SetCursorScreenPos(corner);
    ImGui::Dummy(size);
    return chosen;
}

void BlocksPanel::DrawLibraries()
{
    std::string const locked = edits_.Locked();
    std::string removed;
    for (editor::ComponentLibrary const& library : edits_.Libraries())
    {
        ImGui::PushID(library.reference.c_str());
        if (LibraryRow(library.reference, "remove", StudioIcon::Remove,
                "Remove this library from the network. Its blocks stay, and are reported.", locked))
        {
            removed = library.reference;
        }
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
        edits_.Apply("removed library " + removed, [&](editor::GraphDocument& graph) { graph.RemoveComponentLibrary(removed); });
    }
    DrawProjectLibraries();
    if (NativeDialogsAvailable() && !componentFolder_.empty())
    {
        if (IconLabelButton("Add a library...", StudioIcon::New, nullptr, locked.empty()))
        {
            if (std::optional<std::filesystem::path> const library = PickComponentLibrary(componentFolder_))
            {
                UseLibrary(*library);
            }
        }
        ItemTooltip(!locked.empty() ? locked.c_str()
                                    : "Choose a component library: it is copied into the project's components/ folder, and its blocks "
                                      "appear above, ready to drag onto the graph.");
        return;
    }
    ImGui::BeginDisabled(!locked.empty());
    ImGui::SetNextItemWidth(-ImGui::GetFontSize() * 3.F);
    bool const entered = ImGui::InputTextWithHint("##library", "library name or path", libraryBuffer_.data(),
        libraryBuffer_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    libraryCenter_ = ItemCenter();
    ImGui::SameLine();
    if ((ImGui::SmallButton("Add") || entered) && libraryBuffer_[0] != '\0')
    {
        std::string const reference = editor::TypedPath(libraryBuffer_.data()).u8string();
        edits_.Apply("added library " + reference, [&](editor::GraphDocument& graph) { graph.AddComponentLibrary(reference); });
        libraryBuffer_[0] = '\0';
    }
    ImGui::EndDisabled();
    ItemTooltip(!locked.empty() ? locked.c_str()
                                : "A component DLL, by name (trackfilter finds trackfilter.dll or libtrackfilter.so) or path, relative to "
                                  "network.json. Put it in the project's components/ folder to have it offered above.");
}

void BlocksPanel::SetComponentFolder(std::filesystem::path folder)
{
    componentFolder_ = std::move(folder);
    ScanComponentFolder();
}

void BlocksPanel::ScanComponentFolder()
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

void BlocksPanel::DrawProjectLibraries()
{
    if (componentFolder_.empty())
    {
        return;
    }
    std::vector<std::string> const& used = edits_.Document().ComponentReferences();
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
        if (LibraryRow(file.filename().string(), "use", StudioIcon::New, "Use this library: its blocks appear above.", edits_.Locked()))
        {
            UseLibrary(file);
        }
        ImGui::PopID();
    }
    if (componentFiles_.empty())
    {
        MutedWrapped("No library in components/ yet.");
    }
    else if (!offered && edits_.Libraries().empty())
    {
        MutedWrapped("Every library of components/ is in use.");
    }
    if (ImGui::TextLink("Look again"))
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

void BlocksPanel::UseLibrary(std::filesystem::path const& library)
{
    componentError_.clear();
    std::filesystem::path const target = componentFolder_ / library.filename();
    std::error_code error;
    bool const there = std::filesystem::exists(target, error);
    if (!there || !SameBytes(library, target))
    {
        // A program that has the former one open could end if it was written over.
        if (there)
        {
            componentError_ = "Not added: components/ already has a library named " + library.filename().string()
                + ". Remove it from the folder first.";
            return;
        }
        std::filesystem::create_directories(componentFolder_, error);
        std::filesystem::copy_file(library, target, error);
        if (error)
        {
            componentError_ = "Cannot copy " + library.string() + " into components/: " + error.message();
            return;
        }
    }
    std::string const reference = "components/" + library.filename().string();
    edits_.Apply("added library " + reference, [&](editor::GraphDocument& graph) { graph.AddComponentLibrary(reference); });
    ScanComponentFolder();
}

} // namespace ppokit::studio
