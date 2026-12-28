// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file ppokit/editor/media_input.hpp
 * @brief A few ordinary blocks after an input that reads pixels or text. Only the blocks are saved.
 */
#pragma once

#include "ppokit/editor/graph_document.hpp"
#include "ppokit/environment/media.hpp"

namespace ppokit::editor {

/** @brief Shape of the group as written by the game and settings of the blocks to add. */
struct MediaInput final
{
    enum class Kind { Image, Video, Text };
    enum class Memory { None, Gru, Lstm };

    Kind kind = Kind::Image;
    Memory memory = Memory::None;
    int width = 32;
    int height = 32;
    int channels = 1;
    int frames = 1;
    int filters = 8;
    bool pool = true;
    int memoryWidth = 32;
    int categories = static_cast<int>(media::TextCategories);
    int embeddingWidth = 8;
};

/** @brief What the panel can show before touching the drawing. */
struct MediaPreview final
{
    std::string problem;
    std::size_t outputs = 0;
    std::size_t weights = 0;
};

/** @brief A plain observation group of the actor or critic, including one drawn in Observation. */
schema::ObservationGroup const* MediaGroup(schema::TaskSchema const& task, Network network, EditorNode const& input);

MediaPreview PreviewMediaInput(schema::ObservationGroup const& group, MediaInput const& settings);

/**
 * @brief Wires the blocks between the input and its readers, as one undo step. Returns the last block.
 * @throws std::invalid_argument on a missing group, wrong shape or change that breaks a valid graph.
 */
std::string InsertMediaInput(GraphDocument& document, Network network, std::string input, schema::TaskSchema const& game,
    MediaInput const& settings, float column = 320.F);

} // namespace ppokit::editor
