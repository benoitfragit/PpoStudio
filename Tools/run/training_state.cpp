// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "training_state.hpp"
#include <nlohmann/json.hpp>
#include <iterator>
#include <utility>

namespace ppokit::tools {

TrainingStateEnvelope DecodeTrainingState(std::string const& text)
{
    return editor::DecodeRunTrainingState(text);
}

std::string EncodeTrainingState(std::vector<std::string> environments, runtime::CurriculumEngine const* curriculum,
    PausedCurriculum const* paused, tools::Competition const* competition)
{
    nlohmann::json state{{"schema", editor::RunTrainingStateSchema}, {"environment", std::move(environments.at(0))}};
    if (environments.size() > 1)
    {
        state["other_environments"] = std::vector<std::string>(
            std::make_move_iterator(environments.begin() + 1), std::make_move_iterator(environments.end()));
    }
    if (competition) state["competition"] = competition->State();
    if (curriculum != nullptr) state["curriculum"] = curriculum->StateJson();
    else if (paused != nullptr)
    {
        state["curriculum"] = paused->state;
        state["curriculum_paused_since"] = paused->since;
    }
    return state.dump();
}

} // namespace ppokit::tools
