// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/run_training_state.cpp
 * @brief Reads the state ppokit-run publishes with a generation (documented in the header).
 */
#include "ppokit/editor/run_training_state.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>

namespace ppokit::editor {

RunTrainingState DecodeRunTrainingState(std::string const& text)
{
    auto const document = nlohmann::json::parse(text, nullptr, false);
    if (!document.is_object() || document.value("schema", std::string{}) != RunTrainingStateSchema)
    {
        return {text, {}, std::nullopt, std::nullopt};
    }
    if (!document.contains("environment") || !document.at("environment").is_string())
    {
        throw std::runtime_error("published run state has no environment state");
    }
    RunTrainingState state{document.at("environment").get<std::string>(), {}, std::nullopt, std::nullopt};
    if (document.contains("other_environments"))
    {
        nlohmann::json const& others = document.at("other_environments");
        bool const texts = others.is_array() && std::all_of(others.begin(), others.end(),
            [](nlohmann::json const& other) { return other.is_string(); });
        if (!texts)
        {
            throw std::runtime_error("published states of the other environments are not a list of texts");
        }
        state.otherEnvironments = others.get<std::vector<std::string>>();
    }
    if (document.contains("curriculum"))
    {
        if (!document.at("curriculum").is_string())
        {
            throw std::runtime_error("published curriculum state is not text");
        }
        state.curriculum = document.at("curriculum").get<std::string>();
        if (document.contains("curriculum_paused_since"))
        {
            if (!document.at("curriculum_paused_since").is_number_unsigned())
            {
                throw std::runtime_error("published curriculum pause is not an update number");
            }
            state.curriculumPausedSince = document.at("curriculum_paused_since").get<std::uint64_t>();
        }
    }
    return state;
}

} // namespace ppokit::editor
