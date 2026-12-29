// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/select_panel.cpp
 * @brief Implementation of the choice of values by name (studio/select_panel.hpp).
 */
#include "select_panel.hpp"

#include "studio_theme.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <limits>

namespace ppokit::studio {
namespace {

/** @brief Drag-and-drop payload of a value kept: its place in the output. */
constexpr char KeptPayload[] = "PPOKIT_KEPT";
/** @brief Rows shown at once: beyond, a list scrolls. */
constexpr float ListRows = 8.F;
/** @brief Space above and below the text of a row, in pixels: the lists hold many. */
constexpr float RowPadding = 1.F;

ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/** @brief Whether `text` contains `part`, whatever the case of the letters. */
bool Matches(std::string const& text, std::string const& part)
{
    auto const sameLetter = [](char first, char second) {
        return std::tolower(static_cast<unsigned char>(first)) == std::tolower(static_cast<unsigned char>(second));
    };
    return std::search(text.begin(), text.end(), part.begin(), part.end(), sameLetter) != text.end();
}

/** @brief Opens a list of `count` low rows, which scrolls beyond ListRows; closed by EndRows. */
void BeginRows(char const* id, std::size_t count)
{
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(ImGui::GetStyle().FramePadding.x, RowPadding));
    float const shown = std::clamp(static_cast<float>(count), 1.F, ListRows);
    float const height = shown * ImGui::GetFrameHeightWithSpacing() - ImGui::GetStyle().ItemSpacing.y;
    ImGui::BeginChild(id, ImVec2(0.F, height), ImGuiChildFlags_None);
}

/** @brief Draws the rows in view among `count`, all of the same height. `kept` is drawn wherever it is. */
template <typename DrawRow>
void DrawRowsInView(std::size_t count, std::optional<std::size_t> kept, DrawRow const& drawRow)
{
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(count));
    if (kept && *kept < count) clipper.IncludeItemByIndex(static_cast<int>(*kept));
    while (clipper.Step())
    {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) drawRow(static_cast<std::size_t>(row));
    }
}

/** @brief The place of the value being dragged, if one is: its row must stay drawn. */
std::optional<std::size_t> DraggedPlace()
{
    ImGuiPayload const* const payload = ImGui::GetDragDropPayload();
    if (payload == nullptr || !payload->IsDataType(KeptPayload)) return std::nullopt;
    return *static_cast<std::size_t const*>(payload->Data);
}

void EndRows()
{
    ImGui::EndChild();
    ImGui::PopStyleVar();
}

} // namespace

std::optional<std::vector<std::size_t>> SelectPanel::Draw(std::string const& node,
    std::vector<editor::FeatureName> const& names, std::vector<std::size_t> const& indices)
{
    if (node != node_)
    {
        node_ = node;
        search_[0] = '\0';
    }
    centers_.clear();
    timesKept_.assign(names.size(), 0);
    for (std::size_t const index : indices)
    {
        if (index < names.size()) ++timesKept_[index];
    }
    std::optional<std::vector<std::size_t>> const checked = DrawOffered(names, indices);
    ImGui::Spacing();
    std::optional<std::vector<std::size_t>> const ordered = DrawKept(names, indices);
    return checked ? checked : ordered;
}

std::optional<std::vector<std::size_t>> SelectPanel::DrawKept(std::vector<editor::FeatureName> const& names,
    std::vector<std::size_t> const& indices)
{
    std::optional<std::vector<std::size_t>> changed;
    ImGui::SeparatorText(("Order of the " + std::to_string(indices.size()) + " kept").c_str());
    ImGuiStyle const& style = ImGui::GetStyle();
    BeginRows("kept", indices.size());
    float const button = ImGui::GetFrameHeight();
    DrawRowsInView(indices.size(), DraggedPlace(), [&](std::size_t place) {
        ImGui::PushID(static_cast<int>(place));
        std::size_t const index = indices[place];
        bool const known = index < names.size();
        std::string const name = known ? names[index].name : std::to_string(index) + " (not in the input)";
        // A box takes away a value of the input, whole: what no box can take away has a cross.
        bool const cross = !known || timesKept_[index] > 1;
        float const buttons = (cross ? 3.F : 2.F) * (button + style.ItemInnerSpacing.x);
        float const width = std::max(button, ImGui::GetContentRegionAvail().x - buttons);
        ImGui::PushStyleColor(ImGuiCol_Text, known ? ImGui::GetStyleColorVec4(ImGuiCol_Text) : HealthColor(editor::Health::Watch));
        ImGui::PushStyleVar(ImGuiStyleVar_SelectableTextAlign, ImVec2(0.F, 0.5F));
        ImGui::Selectable(name.c_str(), false, ImGuiSelectableFlags_None, ImVec2(width, button));
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();
        centers_["row " + std::to_string(place)] = ItemCenter();
        if (ImGui::BeginDragDropSource())
        {
            ImGui::SetDragDropPayload(KeptPayload, &place, sizeof place);
            ImGui::TextUnformatted(name.c_str());
            ImGui::EndDragDropSource();
        }
        if (ImGui::BeginDragDropTarget())
        {
            if (ImGuiPayload const* const payload = ImGui::AcceptDragDropPayload(KeptPayload))
            {
                changed = editor::MovedFeature(indices, *static_cast<std::size_t const*>(payload->Data), place);
            }
            ImGui::EndDragDropTarget();
        }
        // The name may be cut.
        ItemTooltip((name + "\nDrag it to change the order.").c_str());
        ImGui::SameLine(0.F, style.ItemInnerSpacing.x);
        ImGui::BeginDisabled(place == 0);
        if (ImGui::ArrowButton("up", ImGuiDir_Up)) changed = editor::MovedFeature(indices, place, place - 1);
        ImGui::EndDisabled();
        centers_["up " + std::to_string(place)] = ItemCenter();
        ImGui::SameLine(0.F, style.ItemInnerSpacing.x);
        ImGui::BeginDisabled(place + 1 == indices.size());
        if (ImGui::ArrowButton("down", ImGuiDir_Down)) changed = editor::MovedFeature(indices, place, place + 1);
        ImGui::EndDisabled();
        centers_["down " + std::to_string(place)] = ItemCenter();
        if (cross)
        {
            ImGui::SameLine(0.F, style.ItemInnerSpacing.x);
            if (ImGui::Button("\xC3\x97###remove", ImVec2(button, 0.F)))
            {
                changed = indices;
                changed->erase(changed->begin() + static_cast<std::ptrdiff_t>(place));
            }
            centers_["remove " + std::to_string(place)] = ItemCenter();
        }
        ImGui::PopID();
    });
    EndRows();
    return changed;
}

std::optional<std::vector<std::size_t>> SelectPanel::DrawOffered(std::vector<editor::FeatureName> const& names,
    std::vector<std::size_t> const& indices)
{
    std::optional<std::vector<std::size_t>> changed;
    ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
    ImGui::InputTextWithHint("##find-value", "Search values\xE2\x80\xA6", search_.data(), search_.size());
    centers_["search"] = ItemCenter();
    std::vector<std::size_t> shown;
    for (std::size_t index = 0; index < names.size(); ++index)
    {
        if (Matches(names[index].name, search_.data())) shown.push_back(index);
    }
    BeginRows("offered", shown.size());
    DrawRowsInView(shown.size(), std::nullopt, [&](std::size_t row) {
        std::size_t const index = shown[row];
        ImGui::PushID(static_cast<int>(index));
        bool kept = timesKept_[index] > 0;
        if (ImGui::Checkbox(names[index].name.c_str(), &kept)) changed = editor::ToggledFeature(indices, index);
        centers_["box " + names[index].name] = ItemCenter();
        if (names[index].presence)
        {
            ImGui::SameLine();
            ImGui::TextColored(FaintText, "presence");
            ItemTooltip("Which entities are present follows the set, whether this column is kept or not.");
        }
        ImGui::PopID();
    });
    if (shown.empty()) ImGui::TextColored(FaintText, "No value has this name.");
    EndRows();
    return changed;
}

void SelectPanel::SetSearch(std::string const& text)
{
    std::snprintf(search_.data(), search_.size(), "%s", text.c_str());
}

ImVec2 SelectPanel::Center(std::string const& item) const
{
    auto const found = centers_.find(item);
    return found == centers_.end() ? ImVec2() : found->second;
}

} // namespace ppokit::studio
