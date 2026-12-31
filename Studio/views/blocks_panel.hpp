// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The blocks that can be added to a network, in the panel of the network editor: families that fold, a
 *        search, and the component libraries that bring blocks of their own.
 * @details A block is dragged from the panel onto the canvas, or onto a wire to be inserted there. Drawing needs a
 * current ImGui context, nothing else.
 */
#pragma once

#include "graph_edits.hpp"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

/** @brief One block the panel can add: a built-in type, or a component of a library. */
struct BlockOffer final
{
    std::string category;
    std::string title;
    std::string help;
    std::optional<schema::BlockType> type;
    /** @brief Component of a library; null for a built-in type. */
    component::ComponentRef const* component = nullptr;
    /** @brief Whether the block takes an input and gives an output: the pins of its drawing. */
    bool input = false;
    bool output = false;
};

/** @brief One family of the panel: its title, whether it is folded, and its blocks after the search. */
struct OfferedCategory final
{
    std::string title;
    bool collapsed = false;
    std::vector<std::string> blocks;
};

/** @brief Adds the block of an offer to a network. @return Its name. */
std::string AddBlock(editor::GraphDocument& graph, editor::Network network, BlockOffer const& offer,
    editor::Position position);

class BlocksPanel final
{
public:
    explicit BlocksPanel(GraphEdits& edits) noexcept : edits_(edits) {}

    /**
     * @brief Draws the search field and the families of blocks, in a list that scrolls.
     * @return The title of the block clicked in this frame: it is to be added.
     */
    std::optional<std::string> Draw();
    /** @brief The block dropped on the item drawn last, by its title, if one was in this frame. */
    std::optional<std::string> AcceptDrop() const;

    /** @brief The block `title` among those the panel can add to the network shown. */
    std::optional<BlockOffer> Find(std::string const& title) const;
    /** @brief What the panel lists for the network shown, family by family; families without match are left out. */
    std::vector<OfferedCategory> Offered() const;
    /** @brief Text typed in the search field. */
    void SetSearch(std::string const& text);
    /** @brief Folds or unfolds a family, as a click on its title would. */
    void SetCollapsed(std::string const& category, bool collapsed);
    /** @brief The list is shown again: it goes back to where it was scrolled. */
    void RestoreScroll() noexcept { restoreScroll_ = true; }

    /** @brief The project's components/ folder: its libraries are offered, and "Add a library..." copies one there. */
    void SetComponentFolder(std::filesystem::path folder);

    /** @brief Copies `library` into the components folder and uses it; another file of its name there is never replaced. */
    void UseLibrary(std::filesystem::path const& library);

    /** @brief Middle of a block of the list in the last Draw, in screen pixels; zero when not drawn. */
    ImVec2 OfferCenter(std::string const& title) const;
    /** @brief Middle of the field where a library is typed, in the last Draw. */
    ImVec2 LibraryCenter() const noexcept { return libraryCenter_; }

private:
    /** @brief Every block the panel can add to the network shown. */
    std::vector<BlockOffer> Offers() const;
    /** @brief One line of the list, dragged onto the canvas or clicked: a small block with its pins, and its name. */
    bool DrawBlock(BlockOffer const& offer, std::size_t index);
    /** @brief Under the Custom family: the libraries the graph uses, those of the project, and how to add one. */
    void DrawLibraries();
    /** @brief Libraries of the components folder not used by the graph yet, with a "Use" button. */
    void DrawProjectLibraries();
    /** @brief Reads the components folder again. */
    void ScanComponentFolder();

    GraphEdits& edits_;
    /** @brief Search text, folded families and scroll: kept while the panel shows something else. */
    std::array<char, 64> search_{};
    std::set<std::string> collapsed_{"Custom"};
    float scroll_ = 0.F;
    bool restoreScroll_ = false;
    /** @brief components/ of the project, and the libraries found there. */
    std::filesystem::path componentFolder_;
    std::vector<std::filesystem::path> componentFiles_;
    std::string componentError_;
    std::array<char, 256> libraryBuffer_{};
    /** @brief Middle of each block drawn in the last frame, by title. */
    std::vector<std::pair<std::string, ImVec2>> offerCenters_;
    ImVec2 libraryCenter_{};
};

} // namespace ppokit::studio
