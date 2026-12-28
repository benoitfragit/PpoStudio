// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/observation_panel.hpp
 * @brief The settings of a node of the observation, of the rewards or of the actions, in the panel of the network editor.
 * @details Draws a signal, a computation, a group, a reward or an action, and returns the change the user asked for; the editor applies
 * it, with its undo history. Drawing needs a current ImGui context, nothing else.
 */
#pragma once

#include "select_panel.hpp"

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/editor/observation_graph.hpp"

#include <imgui.h>

#include <array>
#include <functional>
#include <map>
#include <optional>
#include <string>

namespace ppokit::studio {

/** @brief What a node is, under its name: "Range", "Signal", "Computed group"... */
std::string ObservationTitle(editor::EditorNode const& node);
/** @brief One line on the node itself: the signal it reads, how many values the game writes in the group, or a weight. */
std::string ObservationNote(editor::EditorNode const& node, schema::TaskSchema const& game);
/** @brief What the settings say first: the help of a computation, or that of the signal. */
std::string ObservationHelp(editor::EditorNode const& node, schema::SignalCatalog const& signals);
/** @brief "m/s, 3 values (north, east, up)" and the help of the game. */
std::string SignalText(schema::SignalSpec const& signal);

class ObservationPanel final
{
public:
    /** @brief A change of the document, in plain words. */
    struct Edit final
    {
        std::string description;
        std::function<void(editor::GraphDocument&)> change;
    };

    /**
     * @brief Draws the settings of `node`.
     * @param game What the game writes: the groups and the rewards that can be given back to it, and the bounds of the actions.
     * @param network The drawing that holds `node`.
     * @return Nothing when the user changed nothing in this frame.
     */
    std::optional<Edit> Draw(editor::GraphDocument const& document, editor::Validation const& validation,
        schema::TaskSchema const& game, editor::EditorNode const& node, editor::Network network);

    /** @brief Middle of an item in the last Draw ("minimum", "compute", "weight", "remove speed", or a value of a Select); (0, 0) when not drawn. */
    ImVec2 Center(std::string const& item) const;

private:
    std::optional<Edit> DrawSignal(editor::GraphDocument const& document, editor::EditorNode const& node);
    std::optional<Edit> DrawPolicy(editor::EditorNode const& node);
    std::optional<Edit> DrawPorts(editor::GraphDocument const& document, editor::EditorNode const& node);
    std::optional<Edit> DrawGroup(editor::GraphDocument const& document, editor::Validation const& validation,
        schema::TaskSchema const& game, editor::EditorNode const& node);
    std::optional<Edit> DrawReward(editor::GraphDocument const& document, editor::Validation const& validation,
        schema::TaskSchema const& game, editor::EditorNode const& node);
    std::optional<Edit> DrawCommand(editor::GraphDocument const& document, editor::Validation const& validation,
        schema::TaskSchema const& game, editor::EditorNode const& node);
    std::optional<Edit> DrawFields(editor::GraphDocument const& document, editor::Validation const& validation,
        editor::EditorNode const& node);
    std::optional<Edit> DrawSelection(editor::GraphDocument const& document, editor::Validation const& validation,
        editor::EditorNode const& node);
    /** @brief A text applied when its field is left (Enter, Tab, a click elsewhere); what was typed when it is. */
    std::optional<std::string> DrawText(char const* label, std::string const& item, std::string const& value);
    void Note(std::string const& item);

    /** @brief The drawing of the node shown. */
    editor::Network network_ = editor::Network::Observation;
    std::map<std::string, ImVec2> centers_;
    SelectPanel selectPanel_;
    /** @brief The field being typed in, and what it holds. */
    std::string typing_;
    std::array<char, 256> text_{};
};

} // namespace ppokit::studio
