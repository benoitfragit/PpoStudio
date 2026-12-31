// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The graph being edited, as the parts of the network editor see it (the canvas, the list of blocks, the
 *        settings of a block): they read it and change it through the editor, which keeps the history and what is
 *        to save.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <functional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief One change of the graph. A std::invalid_argument it throws refuses it: its text says why. */
using GraphChange = std::function<void(editor::GraphDocument&)>;

class GraphEdits
{
public:
    virtual ~GraphEdits() = default;
    virtual editor::GraphDocument const& Document() const noexcept = 0;
    virtual editor::Validation const& LastValidation() const noexcept = 0;
    virtual schema::TaskSchema const& Task() const noexcept = 0;
    /** @brief The network on the canvas: actor, critic or observers. */
    virtual editor::Network ShownNetwork() const noexcept = 0;
    /** @brief The network cannot be changed here, for good or during a run. */
    virtual bool ReadOnly() const noexcept = 0;
    /** @brief Why it cannot, for the tooltip of what is dimmed; empty when it can. */
    virtual std::string Locked() const = 0;
    /** @brief The libraries network.json names, opened. */
    virtual std::vector<editor::ComponentLibrary> const& Libraries() const noexcept = 0;
    /** @brief The component of a "component:<name>@<version>" block, or null when no library provides it. */
    virtual component::ComponentRef const* FindComponent(std::string const& type) const = 0;

    /**
     * @brief Applies a change of the user as one undo step.
     * @param what The change in plain words ("added GRU"), listed among the unsaved changes.
     * @return False when it was refused: the page then says why.
     */
    virtual bool Apply(std::string what, GraphChange const& change) = 0;
    /** @brief Gives a block of the network shown another name: what shows it and what selects it follow. */
    virtual void Rename(std::string const& from, std::string const& to) = 0;
    /** @brief A drag of blocks, recorded as one undo step: begun, then each block at its place, then ended. */
    virtual void BeginMove() = 0;
    virtual void MoveNode(std::string const& name, editor::Position position) = 0;
    virtual void EndMove() = 0;
    /** @brief Shows the settings of a block in the panel. */
    virtual void OpenSettings(std::string name) = 0;
    /** @brief Says why something was not done. */
    virtual void Refuse(std::string why) = 0;
};

} // namespace ppokit::studio
