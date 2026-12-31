// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief What the tests of the pages read: the text that ImGui logs of a frame.
 */
#pragma once

#include <imgui.h>
#include <imgui_internal.h>
#include <algorithm>
#include <string>

/**
 * @brief Ends the log that `ImGui::LogToBuffer` began.
 * @return Its text. ImGui ends its lines as the system does ("\r\n" on Windows): here they end the same everywhere.
 */
inline std::string EndLog()
{
    std::string text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    return text;
}
