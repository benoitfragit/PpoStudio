// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tools/value_recorder.hpp
 * @brief Records the signals and the blocks of compute.json beside the decision X-ray (ppokit/view/value_trace.hpp).
 * @details Called beside XrayProbe, with the same records. It reads what the environment has already read.
 */
#pragma once

#include "ppokit/compute/block_values.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/view/value_trace.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace ppokit::tools {

class ValueRecorder final
{
public:
    /** @throws std::runtime_error when the file cannot be created. */
    ValueRecorder(std::filesystem::path const& file, schema::ComputeSchema const& compute);

    void StartEpisode(std::uint32_t episode);
    /** @brief The state the next action is chosen in. */
    void Decide(environment::Environment const& environment);
    /** @brief The step it led to: writes its record, and the last state of an episode that ends. */
    void Close(environment::Environment const& environment, bool ended);
    void Finish() { file_.Finish(); }

private:
    compute::BlockValues values_;
    view::ValueTraceWriter file_;
    std::vector<double> row_;
    std::uint32_t episode_ = 0;
    std::uint32_t step_ = 0;
};

} // namespace ppokit::tools
