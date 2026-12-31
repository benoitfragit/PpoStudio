// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/export_session.hpp"
#include "ppokit/editor/trained_agents.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

struct LaunchSettings;

/** @brief Lives only while the project shows the modal. Closing cancels and drops its temporary files. */
class ExportPanel final
{
public:
    /** @param agents What the project has to export (ReadTrainedAgents); without it, ppokit-run says what is missing. */
    ExportPanel(schema::Project const& project, std::vector<std::filesystem::path> const& programs,
        editor::ExportAction action, std::optional<editor::TrainedAgents> agents = std::nullopt);
    /** @brief What the project has to export now: a training may save its first agent while the panel is open. */
    void SetAgents(editor::TrainedAgents agents) { agents_ = std::move(agents); }
    /** @return False once closed. */
    bool Draw(LaunchSettings* settings, std::filesystem::path& lastOnnxExport);

private:
    void Source(std::filesystem::path const& lastOnnxExport);
    /** @brief Why the agent chosen cannot be exported; empty when it can. */
    std::string Missing() const;
    void Form(std::filesystem::path const& lastOnnxExport);
    void Result(LaunchSettings* settings);
    void Check();

    std::filesystem::path root_;
    std::filesystem::path project_;
    std::filesystem::path runner_;
    std::optional<editor::TrainedAgents> agents_;
    editor::ExportSession job_;
    editor::ExportRequest request_;
    int source_ = 0;
    std::string destination_;
    std::string input_;
    std::string problem_;
    bool opening_ = true;
};

} // namespace ppokit::studio
