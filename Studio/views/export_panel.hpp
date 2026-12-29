// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/export_session.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief Lives only while the project shows the modal. Closing cancels and drops its temporary files. */
class ExportPanel final
{
public:
    ExportPanel(std::filesystem::path const& project, std::vector<std::filesystem::path> const& programs);
    /** @return False once closed. */
    bool Draw();

private:
    void Form();
    void Check();

    std::filesystem::path project_;
    std::filesystem::path runner_;
    editor::ExportSession job_;
    editor::ExportRequest request_;
    int source_ = 0;
    std::string destination_;
    std::string policy_;
    std::string problem_;
    bool opening_ = true;
};

} // namespace ppokit::studio
