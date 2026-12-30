// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/export_session.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::studio {

struct LaunchSettings;

/** @brief Lives only while the project shows the modal. Closing cancels and drops its temporary files. */
class ExportPanel final
{
public:
    ExportPanel(schema::Project const& project, std::vector<std::filesystem::path> const& programs,
        editor::ExportAction action);
    /** @return False once closed. */
    bool Draw(LaunchSettings* settings, std::filesystem::path& lastOnnxExport);

private:
    void Source(std::filesystem::path const& lastOnnxExport);
    void Form(std::filesystem::path const& lastOnnxExport);
    void Result(LaunchSettings* settings);
    void Check();

    std::filesystem::path root_;
    std::filesystem::path project_;
    std::filesystem::path runner_;
    editor::ExportSession job_;
    editor::ExportRequest request_;
    int source_ = 0;
    std::string destination_;
    std::string input_;
    std::string problem_;
    bool opening_ = true;
};

} // namespace ppokit::studio
