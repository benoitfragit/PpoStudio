// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The settings of a block, in the panel of the network editor: its name, what it gives, its parameters.
 * @details What is typed in a field is applied when the field is left (Enter, Tab, a click elsewhere, another block
 * shown), as one undo step; Escape gives up. Drawing needs a current ImGui context, nothing else.
 */
#pragma once

#include "graph_edits.hpp"
#include "select_panel.hpp"

#include <array>
#include <optional>
#include <string>

namespace ppokit::studio {

class BlockSettings final
{
public:
    explicit BlockSettings(GraphEdits& edits) noexcept : edits_(edits) {}

    /** @brief Draws the settings of a block of the network shown and applies what the user changes. */
    void Draw(std::string const& name);
    /** @brief A field holds a value that is not applied yet: it will be when the field is left. */
    bool Typing() const noexcept { return typing_ || (pendingNumber_ && pendingNumber_->value != pendingNumber_->shown); }
    /**
     * @brief Applies the number being typed, if any, as one document change; the page says why when it cannot be.
     */
    void CommitPendingNumber();
    /** @brief The choice by name of the Select block shown, for headless input tests. */
    SelectPanel& Selection() noexcept { return selectPanel_; }

private:
    /** @brief Writes one setting of a block; a null value takes it out of network.json. */
    void Set(std::string const& block, char const* key, nlohmann::ordered_json const& value);
    /** @brief Writes several settings of a block as one change. */
    void SetTogether(std::string const& block, nlohmann::ordered_json const& changes);
    /** @brief The name of the block. @return True when it has just been given another one. */
    bool DrawName(editor::EditorNode const& node);
    /** @brief What the block gives: its shape, its memory, how to read a grid. */
    void DrawOutput(editor::EditorNode const& node);
    void DrawParameters(editor::EditorNode const& node);
    /** @brief The group of observations an input reads. */
    void DrawInputGroup(editor::EditorNode const& node);
    /** @brief A setting that is on or off, absent from network.json when off. @return True when it changed. */
    bool DrawSwitch(editor::EditorNode const& node, char const* label, char const* key, char const* help);
    /** @brief What a Select block keeps: by name when task.json names its input, by number otherwise. */
    void DrawSelection(editor::EditorNode const& node);
    /** @brief Activation of a layer (dense, mlp, entity encoder, convolution). */
    void DrawActivation(editor::EditorNode const& node);
    /** @brief Step buttons of a whole-number field (click, Ctrl + click) and the largest value it applies. */
    struct CountRange final
    {
        int step;
        int fastStep;
        int maximum;
    };
    /**
     * @brief A whole-number setting, at least 1, with its step buttons. What is typed is held
     *        and applied when the field is left (Enter, Tab, a click elsewhere, another node
     *        selected); a step button applies when it is released. Escape gives up.
     * @param node Node shown in the inspector.
     * @param label Name of the field, also used in messages.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Value shown when the parameter is absent from the node.
     * @param range Steps of the buttons and largest value applied.
     * @param help Text of the help mark after the field.
     */
    void DrawWholeNumber(editor::EditorNode const& node, char const* label, char const* key, int fallback,
        CountRange const& range, char const* help);
    /**
     * @brief A size of a convolution: a whole-number setting from 1 to 4096 (DrawWholeNumber).
     * @param node Node shown in the inspector.
     * @param label Name of the field, also used in messages.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Value shown when the parameter is absent from the node.
     * @param help Text of the help mark after the field.
     */
    void DrawCount(editor::EditorNode const& node, char const* label, char const* key, int fallback, char const* help);
    /**
     * @brief A bound of the state log-std of a Gaussian head, held and applied as the other
     *        number fields (Enter, Tab, a click elsewhere, another node selected; Escape gives up).
     * @param node Gaussian head shown in the inspector.
     * @param label Name of the field.
     * @param key Parameter of graph.json the field edits.
     * @param fallback Bound shown when the parameter is absent from the node.
     * @param help What the bound does, behind its "?".
     */
    void DrawLogStdBound(editor::EditorNode const& node, char const* label, char const* key, float fallback, char const* help);
    /**
     * @brief The value being typed in the number field `key` of `node`.
     * @return Null when that field is not being edited: it then shows the value of the node.
     */
    nlohmann::ordered_json const* HeldNumber(editor::EditorNode const& node, char const* key) const;
    /**
     * @brief Opens the identifier scope of a number field of `node`: the same field of another
     *        node, selected while this one is typed in, is another widget and does not take
     *        over the text being edited. Closed by EndNumberField.
     */
    void BeginNumberField(editor::EditorNode const& node);
    /**
     * @brief Holds a value just typed, or stepped, in the number field `key` of `node`: it is
     *        applied when the field is left, not before.
     * @param shown Value of the node, as graph.json holds it.
     * @param value Value typed, as graph.json would hold it.
     * @param refusal Why the value cannot be applied (shown in the status bar); empty when it can.
     */
    void HoldNumber(editor::EditorNode const& node, char const* key, nlohmann::ordered_json shown,
        nlohmann::ordered_json value, std::string refusal);
    /** @brief Applies the held number when the field just drawn was left, and closes its identifier scope. */
    void EndNumberField();
    /** @brief The fold of the setting of `node` that is rarely changed: seen at once only when it `changed`, whatever block was shown before. */
    bool AdvancedFold(editor::EditorNode const& node, bool changed);
    /**
     * @brief Channels, filters, kernel, stride and padding of a convolution.
     * @param grid True for a Conv 2D: also the height and width of its input grid.
     */
    void DrawConvolution(editor::EditorNode const& node, bool grid);
    /** @brief The settings of the blocks of ppokit/graph/blocks_extra.hpp (layer_norm, add...). */
    void DrawExtraParameters(editor::EditorNode const& node, schema::BlockType type);
    void DrawEpsilon(editor::EditorNode const& node);
    void DrawGridPool(editor::EditorNode const& node);
    /** @brief Mode of a dynamic range and, for the margins only, their scale. */
    void DrawDynamicRange(editor::EditorNode const& node);
    void DrawRangeScale(editor::EditorNode const& node);
    /** @brief How encoders, pools and attention treat absent entities (their mask fill). */
    void DrawMaskParameters(editor::EditorNode const& node, schema::BlockType type);
    void DrawMaskFill(editor::EditorNode const& node);
    /** @brief "Own keys" of a masked attention: adds or removes its keys port. */
    void DrawAttentionKeys(editor::EditorNode const& node);
    /** @brief Lists, in plain words, the actions of task.json a head node produces. */
    void DrawHeadActions(schema::BlockType head);
    /** @brief Log-std of a Gaussian head: a learned parameter, or a clamped dense layer (state). */
    void DrawLogStd(editor::EditorNode const& node);
    /** @brief Actor block whose parameters a critic layer shares (joint optimizer). */
    void DrawShare(editor::EditorNode const& node);
    void DrawComponentParameters(editor::EditorNode const& node);

    GraphEdits& edits_;
    /** @brief The name or the indices typed are not those of the block yet. */
    bool typing_ = false;
    SelectPanel selectPanel_;
    std::array<char, 64> renameBuffer_{};
    /** @brief Long enough for the numbers of thousands of values: a shorter one cut the list it shows. */
    std::array<char, 32768> indicesBuffer_{};
    /** @brief A number typed in the inspector and not applied yet: its field is still being edited. */
    struct PendingNumber final
    {
        editor::Network network = editor::Network::Actor;
        std::string node;
        /** @brief Parameter of graph.json the field edits. */
        std::string key;
        /** @brief Value the field showed before the edit, and the value typed, as graph.json holds them. */
        nlohmann::ordered_json shown;
        nlohmann::ordered_json value;
        /** @brief Why the value typed cannot be applied; empty when it can. */
        std::string refusal;
    };
    std::optional<PendingNumber> pendingNumber_;
};

} // namespace ppokit::studio
