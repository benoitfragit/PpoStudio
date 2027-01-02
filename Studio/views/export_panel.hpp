// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The dialog that exports an agent (C99 or ONNX) or imports one: fields, a check, then a save.
 */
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
    /**
     * @param agents What the project has to export (ReadTrainedAgents).
     * @param source The agent chosen when the dialog opens. It then changes only when the user says so.
     */
    ExportPanel(schema::Project const& project, std::vector<std::filesystem::path> const& programs,
        editor::ExportAction action, editor::TrainedAgents agents, editor::ExportSource source);
    /** @brief What the project has to export now: a training may save its first agent while the panel is open. */
    void SetAgents(editor::TrainedAgents agents) { agents_ = std::move(agents); }
    /** @brief BEST or LATEST just chosen in the dialog, once: the button that opened it then says the same. */
    std::optional<editor::ExportSource> TakeChoice() noexcept { return std::exchange(chosen_, std::nullopt); }
    /** @return False once closed. */
    bool Draw(LaunchSettings* settings, std::filesystem::path& lastOnnxExport);

private:
    /** @brief What Play can do with the policy just imported. */
    enum class PlayChoice { None, Offered, Chosen, PathTooLong };

    /** @brief The agent to export, and under it what it is, what is missing or the file to type. */
    void DrawAgent();
    /** @brief The model to import. */
    void DrawModel(std::filesystem::path const& lastOnnxExport);
    void DrawFields(std::filesystem::path const& lastOnnxExport);
    /** @brief What the check or the save answered, and the rest of its log behind a fold. */
    void DrawAnswer(PlayChoice play);
    /** @brief The main button of this moment, and what the buttons do. */
    void DrawButtons(LaunchSettings* settings, PlayChoice play, std::filesystem::path& lastOnnxExport);
    PlayChoice ForPlay(LaunchSettings const* settings) const;
    /** @brief Why the agent chosen cannot be exported; empty when it can. */
    std::string Missing() const;
    void Check();
    void Save(std::filesystem::path& lastOnnxExport);

    std::filesystem::path root_;
    std::filesystem::path project_;
    std::filesystem::path runner_;
    editor::TrainedAgents agents_;
    editor::ExportSession job_;
    editor::ExportRequest request_;
    std::optional<editor::ExportSource> chosen_;
    std::string destination_;
    std::string input_;
    std::string problem_;
    /** @brief "Use last export" was clicked. */
    bool useLastExport_ = false;
    bool opening_ = true;
    bool open_ = true;
};

} // namespace ppokit::studio
