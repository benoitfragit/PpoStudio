// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing and checks of the name and of the folder of a new project.
 */
#include "project_place.hpp"

#include "file_dialogs.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/tools/scaffold.hpp"

#include <algorithm>
#include <cstring>
#include <optional>

namespace ppokit::studio {
namespace {

/** @brief What a project is named with, in the help of the field. */
constexpr char NameRule[] = "Lowercase letters, digits and '_', starting with a letter. \"My Game\" becomes my_game.";
/** @brief Where the fields start, after their names, and width of the name, in font sizes. */
constexpr float FieldsInEms = 6.F;
constexpr float NameWidthInEms = 14.F;

template<std::size_t Size>
void CopyInto(std::array<char, Size>& buffer, std::string const& text)
{
    std::size_t const length = std::min(text.size(), buffer.size() - 1);
    std::memcpy(buffer.data(), text.data(), length);
    buffer[length] = '\0';
}

/** @brief The name of a field, then the cursor where the field starts. */
void FieldName(char const* name, char const* help)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(name);
    HelpMark(help);
    ImGui::SameLine(ImGui::GetFontSize() * FieldsInEms);
}

} // namespace

ProjectPlace::ProjectPlace(std::filesystem::path const& parent)
{
    std::error_code error;
    CopyInto(location_, (parent.empty() ? std::filesystem::current_path(error) : parent).u8string());
}

void ProjectPlace::Fill(std::string const& name, std::filesystem::path const& parent)
{
    CopyInto(name_, name);
    CopyInto(location_, parent.u8string());
}

std::string ProjectPlace::Name() const
{
    return tools::ProjectNameFrom(name_.data());
}

std::filesystem::path ProjectPlace::Parent() const
{
    return location_[0] == '\0' ? std::filesystem::path() : editor::TypedPath(location_.data());
}

bool ProjectPlace::Taken() const
{
    std::string const name = Name();
    return !name.empty() && location_[0] != '\0' && tools::ProjectFolderTaken(name, Parent());
}

std::string ProjectPlace::Problem() const
{
    if (Name().empty()) return "Give it a name first.";
    if (tools::ReservedProjectName(Name())) return "Choose another name: " + Name() + " is the name of the library.";
    if (Taken()) return "Choose another name: this one already exists in the folder.";
    if (location_[0] == '\0') return "Choose a folder first.";
    return {};
}

void ProjectPlace::DrawRemark() const
{
    std::string const name = Name();
    ImVec4 const watch = HealthColor(editor::Health::Watch);
    if (name_[0] != '\0' && name.empty())
    {
        ImGui::SameLine();
        ImGui::TextColored(watch, "a-z, 0-9 and _ only, a letter first");
    }
    else if (tools::ReservedProjectName(name))
    {
        ImGui::SameLine();
        ImGui::TextColored(watch, "%s is the name of the library", name.c_str());
    }
    else if (Taken())
    {
        ImGui::SameLine();
        ImGui::TextColored(watch, "%s already exists in this folder", name.c_str());
    }
    else if (!name.empty() && name != name_.data())
    {
        // "My Game" is welcome: the name of the folder and of the libraries is shown.
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "will be named %s", name.c_str());
    }
}

bool ProjectPlace::Draw()
{
    FieldName("Name", NameRule);
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * NameWidthInEms);
    if (focus_)
    {
        ImGui::SetKeyboardFocusHere();
        focus_ = false;
    }
    bool const named = ImGui::InputTextWithHint("##name", "e.g. lander", name_.data(), name_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    // Said while it is typed, not when Create stays dimmed or after it failed.
    DrawRemark();
    FieldName("Folder", "The folder of the project is created in this one.");
    bool const browse = NativeDialogsAvailable();
    ImGui::SetNextItemWidth(browse ? -ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x * 2.F : -1.F);
    bool const located = ImGui::InputText("##location", location_.data(), location_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    locationCenter_ = ItemCenter();
    if (browse)
    {
        ImGui::SameLine();
        if (IconButton("browse", StudioIcon::Open, "Choose the folder"))
        {
            if (std::optional<std::filesystem::path> const folder = PickFolder(Parent(), L"Where to create the project"))
                CopyInto(location_, folder->u8string());
        }
    }
    return named || located;
}

} // namespace ppokit::studio
