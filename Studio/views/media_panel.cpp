// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Studio/views/media_panel.cpp
 * @brief Show the number of inputs, outputs and weights while the shape is being edited.
 */
#include "media_panel.hpp"

#include "studio_theme.hpp"

#include <algorithm>
#include <cmath>

namespace ppokit::studio {
namespace {

using editor::MediaInput;
using Kind = MediaInput::Kind;
using Memory = MediaInput::Memory;

/** @brief Suggest a square when possible. Otherwise start with the closest pair of factors. */
MediaInput Suggest(std::size_t count)
{
    MediaInput settings;
    if (count == 0 || count > 1048576) return settings;
    int const values = static_cast<int>(count);
    int const side = static_cast<int>(std::sqrt(values / 3));
    if (3 * side * side == values) settings.channels = 3;
    int const pixels = values / settings.channels;
    int height = static_cast<int>(std::sqrt(pixels));
    while (pixels % height != 0) --height;
    settings.height = height;
    settings.width = pixels / height;
    settings.pool = height >= 2;
    return settings;
}

bool DrawPixels(MediaInput& settings)
{
    bool const video = settings.kind == Kind::Video;
    int colour = settings.channels == 3 ? 1 : 0;
    bool changed = ImGui::Combo("Planes", &colour, "Grey\0RGB\0");
    if (changed) settings.channels = colour == 0 ? 1 : 3;
    int dimensions[]{settings.width, settings.height};
    if (ImGui::InputInt2("Width, height", dimensions))
    {
        changed = true;
        settings.width = dimensions[0];
        settings.height = dimensions[1];
    }
    if (video)
    {
        if (ImGui::InputInt("Frames", &settings.frames)) changed = true;
        MutedWrapped("Oldest first. Use 1 for live video with memory.");
    }
    else
        MutedWrapped("One plane per channel, row by row. Check the suggested shape against the camera.");
    if (ImGui::InputInt("Filters", &settings.filters)) changed = true;
    if (ImGui::Checkbox("Max pool 2 x 2", &settings.pool)) changed = true;
    if (video)
    {
        int memory = static_cast<int>(settings.memory);
        if (ImGui::Combo("Memory", &memory, "None\0GRU\0LSTM\0"))
        {
            settings.memory = static_cast<Memory>(memory);
            changed = true;
        }
        if (settings.memory != Memory::None)
        {
            if (ImGui::InputInt("Memory width", &settings.memoryWidth)) changed = true;
            MutedWrapped("Recurrent training only. Resets each episode.");
        }
    }
    return changed;
}

} // namespace

bool MediaPanel::Draw(schema::ObservationGroup const& group, editor::Network network,
    std::function<std::string(editor::MediaInput const&)> const& insert)
{
    constexpr char Popup[] = "Read the observation";
    if (ImGui::Button("Image, video or text..."))
    {
        settings_ = Suggest(group.Size());
        refusal_.clear();
        ImGui::OpenPopup(Popup);
    }
    ImVec2 const room = ImGui::GetMainViewport()->WorkSize;
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetWorkCenter(), ImGuiCond_Always, ImVec2(0.5F, 0.5F));
    ImGui::SetNextWindowSize(ImVec2(std::min(ImGui::GetFontSize() * 28.F, room.x * 0.94F), 0.F));
    ImGui::SetNextWindowSizeConstraints(ImVec2(0, 0), ImVec2(room.x, room.y * 0.94F));
    if (!ImGui::BeginPopup(Popup)) return false;

    ImGui::TextWrapped("%s  /  %zu values", group.name.c_str(), group.Size());
    MutedWrapped(network == editor::Network::Actor ? "Actor only. Set the critic separately."
                                                  : "Critic only. Set the actor separately.");
    ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.58F);
    int kind = static_cast<int>(settings_.kind);
    if (ImGui::Combo("Read as", &kind, "Image\0Video\0Text\0"))
    {
        refusal_.clear();
        settings_.kind = static_cast<Kind>(kind);
        settings_.frames = 1;
        settings_.memory = settings_.kind == Kind::Video ? Memory::Gru : Memory::None;
    }
    if (settings_.kind == Kind::Text)
    {
        if (ImGui::InputInt("Categories", &settings_.categories)) refusal_.clear();
        if (ImGui::InputInt("Vector width", &settings_.embeddingWidth)) refusal_.clear();
        MutedWrapped("One ID per position, starting at 0. For UTF-8 use 257 categories: byte + 1, with 0 for padding. Padding is learned too.");
        MutedWrapped("Each position learns its own vectors: keep texts short, with a fixed layout.");
    }
    else if (DrawPixels(settings_))
        refusal_.clear();
    ImGui::PopItemWidth();

    editor::MediaPreview const preview = editor::PreviewMediaInput(group, settings_);
    ImGui::Separator();
    if (preview.problem.empty())
    {
        std::string blocks = settings_.kind == Kind::Text ? "Embedding" : "Conv 2D";
        if (settings_.kind != Kind::Text && settings_.pool) blocks += "  /  Pool 2D";
        if (settings_.memory != Memory::None) blocks += settings_.memory == Memory::Gru ? "  /  GRU" : "  /  LSTM";
        ImGui::TextColored(PrimaryAccent, "%s", blocks.c_str());
        ImGui::Text("%zu outputs, %zu encoder parameters", preview.outputs, preview.weights);
        if (refusal_.empty()) MutedWrapped("Rewires all readers of this input. Undo in one step.");
    }
    if (!preview.problem.empty() || !refusal_.empty())
    {
        ImGui::PushStyleColor(ImGuiCol_Text, HealthColor(editor::Health::Watch));
        ImGui::TextWrapped("%s", preview.problem.empty() ? refusal_.c_str() : preview.problem.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::BeginDisabled(!preview.problem.empty());
    bool const add = ImGui::Button("Insert blocks");
    ImGui::EndDisabled();
    ImGui::SameLine();
    bool const cancel = ImGui::Button("Cancel");
    if (add) refusal_ = insert(settings_);
    if (cancel || (add && refusal_.empty())) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    return add;
}

} // namespace ppokit::studio
