// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include <imgui.h>
#include <nlohmann/json.hpp>

namespace ppokit::studio {

/** @brief A drop waits here until the model has been copied, without adding an empty block to the drawing. */
class PolicyPicker final
{
public:
    struct Hotspots final
    {
        ImVec2 firstEntry{};
        ImVec2 copy{};
    };
    /** @brief Returns true on import or cancellation. A cancellation leaves node empty. */
    bool Draw(std::filesystem::path const& project, nlohmann::ordered_json& node, Hotspots& buttons);

private:
    void Browse(std::filesystem::path const& path);

    bool opening_ = true;
    std::filesystem::path folder_;
    std::vector<std::string> entries_;
    std::array<char, 4096> file_{};
    std::array<char, 4096> source_{};
    std::array<char, 128> model_{};
    std::string error_;
};

} // namespace ppokit::studio
