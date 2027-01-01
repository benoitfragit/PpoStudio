// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/tools/policy_export.hpp"

namespace ppokit::tools::onnx {

// Both commands publish one new file only after validation. The returned summary
// is shown both in the terminal and in Studio's compatibility dialog.
std::string Export(PolicyExportSetup setup, std::filesystem::path const& output, std::string_view expectedDigest = {});
std::string Import(PolicyExportSetup setup, std::filesystem::path const& input, std::filesystem::path const& output);

} // namespace ppokit::tools::onnx
