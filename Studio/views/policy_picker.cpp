// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/policy_picker.cpp
 * @brief Choose a specific policy file, with its task and network. Read folders on navigation only.
 */
#include "policy_picker.hpp"

#include "file_dialogs.hpp"
#include "studio_theme.hpp"

#include "ppokit/compute/frozen_policy.hpp"

#include <imgui.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

namespace ppokit::studio {
namespace {

namespace fs = std::filesystem;
constexpr char Title[] = "Add a frozen policy";

ImVec2 ItemCenter()
{
    auto const a = ImGui::GetItemRectMin();
    auto const b = ImGui::GetItemRectMax();
    return ImVec2((a.x + b.x) * .5F, (a.y + b.y) * .5F);
}

fs::path AbsolutePath(fs::path const& path)
{
    if (path.empty()) return {};
    fs::path result = fs::absolute(path).lexically_normal();
    if (!result.has_filename() && result != result.root_path()) result = result.parent_path();
    return result;
}

template<std::size_t Size>
void Set(std::array<char, Size>& field, std::string const& text)
{
    if (text.size() >= Size) throw std::runtime_error("Path too long to show. Choose a shorter path.");
    *std::copy(text.begin(), text.end(), field.begin()) = '\0';
}

} // namespace

void PolicyPicker::Browse(fs::path const& path)
{
    error_.clear();
    try
    {
        fs::path const selected = AbsolutePath(path);
        if (fs::is_regular_file(selected))
        {
            Set(file_, selected.u8string());
            // A snapshot can be several folders below its project. The proposed folder stays editable.
            fs::path source = selected.parent_path();
            while (source != source.root_path() && !fs::exists(source / "task.json")) source = source.parent_path();
            if (source == source.root_path()) source = selected.parent_path();
            Set(source_, source.u8string());
            std::string const name = source.filename().u8string();
            Set(model_, name.size() < model_.size() && schema::IsPolicyName(name) ? name : "model");
            return;
        }
        folder_ = selected;
        entries_.clear();
        file_[0] = source_[0] = model_[0] = '\0';
        for (auto const& entry : fs::directory_iterator(folder_))
        {
            std::error_code error;
            if (entry.is_directory(error)) entries_.push_back(entry.path().filename().u8string() + "/");
            else if (entry.path().extension() == ".ppokit" && entry.path().filename() != "latest.ppokit")
                entries_.push_back(entry.path().filename().u8string());
        }
        std::sort(entries_.begin(), entries_.end());
    }
    catch (std::exception const& error)
    {
        error_ = error.what();
    }
}

bool PolicyPicker::Draw(fs::path const& project, nlohmann::ordered_json& node, Hotspots& buttons)
{
    if (std::exchange(opening_, false))
    {
        Browse(project);
        ImGui::OpenPopup(Title);
    }
    ImGui::SetNextWindowSize(ImVec2(std::min(ImGui::GetFontSize() * 36.F, ImGui::GetIO().DisplaySize.x * .9F), 0.F));
    if (!ImGui::BeginPopupModal(Title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return true;
    ImGui::TextWrapped("Choose the trained .ppokit file. Studio copies it with its task, network and optional computation.");
    fs::path chosen;
    if (ImGui::Button("Up")) chosen = folder_.parent_path();
    if (NativeDialogsAvailable())
    {
        ImGui::SameLine();
        if (ImGui::Button("Browse...")) chosen = PickFolder(folder_, L"Find a trained policy").value_or(fs::path());
    }
    ImGui::SameLine();
    ImGui::TextWrapped("%s", folder_.u8string().c_str());
    if (ImGui::BeginListBox("##models", ImVec2(-1.F, ImGui::GetTextLineHeightWithSpacing() * 6.F)))
    {
        if (entries_.empty()) ImGui::TextDisabled("No policy files here.");
        for (std::size_t i = 0; i < entries_.size(); ++i)
        {
            auto const& name = entries_[i];
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(name.c_str())) chosen = folder_ / fs::u8path(name);
            if (i == 0) buttons.firstEntry = ItemCenter();
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
    if (!chosen.empty()) Browse(chosen);
    ImGui::PushItemWidth(-ImGui::GetFontSize() * 8.F);
    if (ImGui::InputTextWithHint("Policy file", "Path to a folder or .ppokit file", file_.data(), file_.size(),
            ImGuiInputTextFlags_EnterReturnsTrue))
        Browse(fs::u8path(file_.data()));
    ImGui::InputTextWithHint("Source folder", "Folder with task.json and network.json", source_.data(), source_.size());
    ImGui::InputTextWithHint("Model name", "Letters, digits and _", model_.data(), model_.size());
    ImGui::PopItemWidth();
    ImGui::TextDisabled("Copy to policies/%s/", model_[0] ? model_.data() : "<name>");
    if (!error_.empty())
    {
        ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(editor::Health::Watch));
        ImGui::TextWrapped("%s", error_.c_str());
        ImGui::PopStyleColor();
    }
    bool done = false;
    if (ImGui::Button("Copy and add"))
    {
        try
        {
            node = compute::ImportPolicy(AbsolutePath(project), model_.data(), AbsolutePath(fs::u8path(source_.data())),
                AbsolutePath(fs::u8path(file_.data())));
            done = true;
        }
        catch (std::exception const& error)
        {
            error_ = error.what();
        }
    }
    buttons.copy = ItemCenter();
    ImGui::SameLine();
    if (ImGui::Button("Cancel") || (!ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Escape))) done = true;
    if (done) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return done;
}

} // namespace ppokit::studio
