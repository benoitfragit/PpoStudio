// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/observation_panel.cpp
 * @brief Implementation of the settings of the observation (studio/observation_panel.hpp).
 */
#include "observation_panel.hpp"

#include "studio_theme.hpp"

#include "ppokit/editor/feature_names.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace ppokit::studio {
namespace {

using Json = nlohmann::ordered_json;
using editor::EditorNode;

constexpr char SignalPrefix[] = "signal.";

std::string PolicyModel(EditorNode const& node)
{
    auto const model = node.parameters.find("model");
    return model != node.parameters.end() && model->is_string() ? model->get<std::string>() : "(missing model)";
}

/** @brief The signal an input reads, or an empty text. */
std::string SignalOf(EditorNode const& node)
{
    auto const from = node.parameters.find("from");
    std::string const written = from != node.parameters.end() && from->is_string() ? from->get<std::string>() : std::string();
    return written.rfind(SignalPrefix, 0) == 0 ? written.substr(sizeof SignalPrefix - 1) : std::string();
}

schema::ObservationGroup const* GroupOfGame(schema::TaskSchema const& game, EditorNode const& node)
{
    std::string const name = editor::GroupName(node.name);
    auto const& groups = game.observation.groups;
    auto const found = std::find_if(groups.begin(), groups.end(),
        [&name](schema::ObservationGroup const& group) { return group.name == name; });
    return found == groups.end() ? nullptr : &*found;
}

std::string Count(std::size_t count, char const* one, char const* many)
{
    return std::to_string(count) + " " + (count == 1 ? one : many);
}

/** @brief The wire on a port, or null. */
editor::EditorEdge const* WireOn(editor::NetworkDocument const& drawing, std::string const& node, std::string const& port)
{
    auto const wire = std::find_if(drawing.edges.begin(), drawing.edges.end(),
        [&](editor::EditorEdge const& edge) { return edge.target == node && edge.port == port; });
    return wire == drawing.edges.end() ? nullptr : &*wire;
}

/** @brief "bent, airspeed" for a value of a vector, "speed" for a single one. */
std::string SourceText(editor::EditorEdge const& wire, editor::Validation const& validation)
{
    if (!wire.value) return wire.source;
    auto const values = validation.observationValues.find(wire.source);
    bool const named = values != validation.observationValues.end() && *wire.value < values->second.size() && !values->second[*wire.value].empty();
    return wire.source + ", " + (named ? values->second[*wire.value] : "value " + std::to_string(*wire.value));
}

} // namespace

std::string ObservationTitle(EditorNode const& node)
{
    if (node.type == editor::GameGroupType) return "Written by the game";
    if (node.type == editor::ComputedGroupType) return "Computed group";
    if (node.type == schema::ComputeTypeName(schema::ComputeType::Input)) return "Signal";
    editor::ComputeInfo const* const info = editor::FindComputation(node.type);
    return info != nullptr ? info->title : "unknown: " + node.type;
}

std::string ObservationNote(EditorNode const& node, schema::TaskSchema const& game)
{
    if (node.type == schema::ComputeTypeName(schema::ComputeType::Policy)) return PolicyModel(node);
    if (node.type == schema::ComputeTypeName(schema::ComputeType::Input))
    {
        std::string const signal = SignalOf(node);
        return signal.empty() ? "(choose a signal)" : signal;
    }
    if (node.type != editor::GameGroupType) return {};
    schema::ObservationGroup const* const group = GroupOfGame(game, node);
    if (group == nullptr) return {};
    std::string const values = Count(group->features, "value", "values");
    return group->isSet ? "set of " + std::to_string(group->capacity) + " x " + values : values;
}

std::string SignalText(schema::SignalSpec const& signal)
{
    std::string text = signal.kind == schema::SignalKind::Flag ? "true or false" : signal.unit;
    if (signal.size > 1)
    {
        text += (text.empty() ? "" : ", ") + Count(signal.size, "value", "values");
        std::string names;
        for (std::string const& name : signal.names) names += (names.empty() ? "" : ", ") + name;
        if (!names.empty()) text += " (" + names + ")";
    }
    if (!signal.help.empty()) text = signal.help + (text.empty() ? "" : "\n" + text);
    return text.empty() ? "One number." : text;
}

std::string ObservationHelp(EditorNode const& node, schema::SignalCatalog const& signals)
{
    if (editor::ComputeInfo const* const info = editor::FindComputation(node.type)) return info->help;
    schema::SignalSpec const* const signal = signals.Find(SignalOf(node));
    return signal != nullptr ? SignalText(*signal) : std::string();
}

void ObservationPanel::Note(std::string const& item)
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    centers_[item] = ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

ImVec2 ObservationPanel::Center(std::string const& item) const
{
    auto const found = centers_.find(item);
    return found == centers_.end() ? selectPanel_.BoxCenter(item) : found->second;
}

std::optional<std::string> ObservationPanel::DrawText(char const* label, std::string const& item, std::string const& value)
{
    bool const mine = typing_ == item;
    std::array<char, 256> shown{};
    std::snprintf(shown.data(), shown.size(), "%s", value.c_str());
    std::array<char, 256>& buffer = mine ? text_ : shown;
    ImGui::InputText(label, buffer.data(), buffer.size(), ImGuiInputTextFlags_AutoSelectAll);
    Note(item);
    bool const applied = ImGui::IsItemDeactivatedAfterEdit();
    std::optional<std::string> const typed = applied ? std::optional<std::string>(buffer.data()) : std::nullopt;
    if (ImGui::IsItemActive() && !mine)
    {
        typing_ = item;
        text_ = shown;
    }
    else if (mine && !ImGui::IsItemActive())
    {
        typing_.clear();
    }
    return typed && *typed != value ? typed : std::nullopt;
}

std::optional<ObservationPanel::Edit> ObservationPanel::Draw(editor::GraphDocument const& document,
    editor::Validation const& validation, schema::TaskSchema const& game, EditorNode const& node)
{
    centers_.clear();
    ImGui::PushID(node.name.c_str());
    std::optional<Edit> edit;
    if (editor::IsGroup(node)) edit = DrawGroup(document, validation, game, node);
    else if (node.type == schema::ComputeTypeName(schema::ComputeType::Input)) edit = DrawSignal(document.Signals(), node);
    else if (node.type == schema::ComputeTypeName(schema::ComputeType::Policy)) edit = DrawPolicy(node);
    else if (node.type == schema::ComputeTypeName(schema::ComputeType::Select)) edit = DrawSelection(document, validation, node);
    else edit = DrawPorts(document, node);
    ImGui::PopID();
    return edit;
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawPolicy(EditorNode const& node)
{
    ImGui::TextWrapped("policies/%s/", PolicyModel(node).c_str());
    auto const every = node.parameters.find("every");
    auto const typed = DrawText("Every", "every", every == node.parameters.end() ? "1" : every->dump());
    ItemTooltip("In game steps. Between calls the outputs and memory stay unchanged. Each episode starts with a call.");
    auto const show = [](Json const& values) {
        if (!values.is_array())
        {
            if (values.is_number_unsigned()) ImGui::TextDisabled("%s values", values.dump().c_str());
            return;
        }
        std::string names;
        for (auto const& value : values)
            if (value.is_string()) names += (names.empty() ? "" : ", ") + value.get<std::string>();
        MutedWrapped(names.c_str());
    };
    auto const inputs = node.parameters.find("inputs");
    if (inputs != node.parameters.end() && inputs->is_object())
    {
        ImGui::SeparatorText("Input groups");
        for (auto const& [name, values] : inputs->items())
        {
            ImGui::TextUnformatted(name.c_str());
            show(values);
        }
    }
    auto const outputs = node.parameters.find("outputs");
    if (outputs != node.parameters.end())
    {
        ImGui::SeparatorText("Outputs");
        show(*outputs);
    }
    if (!typed) return std::nullopt;
    return Edit{"changed " + node.name, [name = node.name, steps = *typed](editor::GraphDocument& changed) {
        std::uint32_t count = 0;
        char const* const end = steps.data() + steps.size();
        auto const read = std::from_chars(steps.data(), end, count);
        if (read.ec != std::errc{} || read.ptr != end || count == 0)
            throw std::invalid_argument("Every: enter a whole number of game steps, at least 1");
        changed.SetParameter(editor::Network::Observation, name, "every", count);
    }};
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawSignal(schema::SignalCatalog const& signals, EditorNode const& node)
{
    std::optional<Edit> edit;
    std::string const current = SignalOf(node);
    if (ImGui::BeginCombo("Signal", current.empty() ? "(choose)" : current.c_str()))
    {
        for (schema::SignalSpec const& signal : signals.signals)
        {
            if (signal.kind == schema::SignalKind::Category) continue;
            if (ImGui::Selectable(signal.name.c_str(), signal.name == current) && signal.name != current)
            {
                edit = Edit{"changed " + node.name, [name = node.name, from = SignalPrefix + signal.name](editor::GraphDocument& document) {
                    document.SetParameter(editor::Network::Observation, name, "from", from);
                }};
            }
            ItemTooltip(SignalText(signal).c_str());
        }
        ImGui::EndCombo();
    }
    Note("signal");
    return edit;
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawPorts(editor::GraphDocument const& document, EditorNode const& node)
{
    std::optional<Edit> edit;
    std::optional<schema::ComputeType> const type = schema::ComputeTypeFromName(node.type);
    if (!type || !schema::TakesConstants(*type)) return edit;
    editor::NetworkDocument const& drawing = document.At(editor::Network::Observation);
    for (std::string const& port : schema::ComputeInputPorts(*type))
    {
        if (editor::EditorEdge const* const wire = WireOn(drawing, node.name, port))
        {
            ImGui::BeginDisabled();
            std::string source = wire->source;
            ImGui::InputText(port.c_str(), source.data(), source.size() + 1, ImGuiInputTextFlags_ReadOnly);
            ImGui::EndDisabled();
            Note(port);
            continue;
        }
        std::optional<std::string> const typed = DrawText(port.c_str(), port, editor::ConstantText(node, port));
        ItemTooltip("A number, or one per value separated by commas. Or wire a block to this port.");
        if (!typed) continue;
        bool const nothing = typed->find_first_not_of(" \t") == std::string::npos;
        std::optional<Json> const constants = nothing ? std::optional<Json>(Json()) : editor::ParseConstants(*typed);
        edit = Edit{"changed " + node.name, [name = node.name, port, constants](editor::GraphDocument& changed) {
            if (!constants) throw std::invalid_argument(port + ": write a number, or numbers separated by commas, such as 60, 480");
            changed.SetParameter(editor::Network::Observation, name, port, *constants);
        }};
    }
    auto const written = node.parameters.find("precision");
    bool const single = written != node.parameters.end() && *written == Json("float");
    if (ImGui::BeginCombo("Precision", single ? "float" : "double"))
    {
        for (bool const choice : {false, true})
        {
            if (!ImGui::Selectable(choice ? "float" : "double", choice == single) || choice == single) continue;
            edit = Edit{"changed " + node.name, [name = node.name, choice](editor::GraphDocument& changed) {
                changed.SetParameter(editor::Network::Observation, name, "precision", choice ? Json("float") : Json());
            }};
        }
        ImGui::EndCombo();
    }
    Note("precision");
    ItemTooltip("Double computes with 15 digits. Float gives the same numbers as a C++ game that computes in float.");
    return edit;
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawSelection(editor::GraphDocument const& document,
    editor::Validation const& validation, EditorNode const& node)
{
    editor::EditorEdge const* const wire = WireOn(document.At(editor::Network::Observation), node.name, "value");
    std::vector<editor::FeatureName> names;
    if (wire != nullptr)
    {
        auto const values = validation.observationValues.find(wire->source);
        if (values != validation.observationValues.end())
            for (std::size_t value = 0; value < values->second.size(); ++value)
                names.push_back({values->second[value].empty() ? "value " + std::to_string(value) : values->second[value], false});
    }
    if (names.empty())
    {
        MutedWrapped("Wire a vector to it, then choose its values here.");
        return std::nullopt;
    }
    std::optional<std::vector<std::size_t>> const chosen =
        selectPanel_.Draw(node.name, names, editor::SelectedIndices(node).value_or(std::vector<std::size_t>{}));
    if (!chosen) return std::nullopt;
    return Edit{"changed " + node.name, [name = node.name, indices = *chosen](editor::GraphDocument& changed) {
        changed.SetParameter(editor::Network::Observation, name, "indices", indices);
    }};
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawGroup(editor::GraphDocument const& document,
    editor::Validation const& validation, schema::TaskSchema const& game, EditorNode const& node)
{
    std::optional<Edit> edit;
    std::string const group = editor::GroupName(node.name);
    auto const move = [&](char const* id, ImGuiDir direction, bool later) {
        if (ImGui::ArrowButton(id, direction))
        {
            edit = Edit{"moved " + group, [name = node.name, later](editor::GraphDocument& changed) { changed.MoveGroup(name, later); }};
        }
        Note(id);
    };
    // A team reads what the game writes, in its order.
    ImGui::BeginDisabled(game.maximumAgents > 1);
    move("earlier", ImGuiDir_Up, false);
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    move("later", ImGuiDir_Down, true);
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Place in the observation");

    schema::ObservationGroup const* const written = GroupOfGame(game, node);
    if (written != nullptr)
    {
        bool computed = node.type == editor::ComputedGroupType;
        bool const possible = computed || (!written->isSet && game.maximumAgents == 1 && !document.Signals().signals.empty());
        ImGui::BeginDisabled(!possible);
        if (ImGui::Checkbox("Computed here", &computed))
        {
            edit = Edit{(computed ? "computes " : "gave back ") + group,
                [name = node.name, computed, game](editor::GraphDocument& changed) { changed.ComputeGroup(name, computed, game); }};
        }
        Note("compute");
        ImGui::EndDisabled();
        ItemTooltip(possible ? "Off: the game writes these values itself."
                : written->isSet ? "A set of entities is written by the game in this version."
                : game.maximumAgents > 1 ? "The observation of a team is written by the game in this version."
                                         : "The game describes no signals to compute from.");
    }
    ImGui::Spacing();
    std::vector<std::string> const names = node.type == editor::ComputedGroupType ? editor::FieldsOf(node)
        : written != nullptr                                                       ? written->featureNames
                                                                                   : std::vector<std::string>();
    ImGui::SeparatorText(Count(names.empty() && written != nullptr ? written->features : names.size(), "value", "values").c_str());
    if (node.type == editor::GameGroupType)
    {
        for (std::string const& name : names) ImGui::TextUnformatted(name.c_str());
        return edit;
    }
    std::optional<Edit> const field = DrawFields(document, validation, node);
    return field ? field : edit;
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawFields(editor::GraphDocument const& document,
    editor::Validation const& validation, EditorNode const& node)
{
    std::optional<Edit> edit;
    editor::NetworkDocument const& drawing = document.At(editor::Network::Observation);
    std::vector<std::string> const fields = editor::FieldsOf(node);
    bool const named = !editor::Replaces(node);
    float const spacing = ImGui::GetStyle().ItemInnerSpacing.x;
    float const button = ImGui::GetFrameHeight();
    for (std::size_t place = 0; place < fields.size(); ++place)
    {
        std::string const& field = fields[place];
        ImGui::PushID(field.c_str());
        if (named)
        {
            ImGui::SetNextItemWidth(std::max(button, ImGui::GetContentRegionAvail().x - 3.F * (button + spacing)));
            if (std::optional<std::string> const typed = DrawText("##name", "name " + field, field))
            {
                edit = Edit{"renamed " + field + " to " + *typed, [name = node.name, field, to = *typed](editor::GraphDocument& changed) {
                    changed.RenameField(name, field, to);
                }};
            }
            auto const move = [&](char const* id, ImGuiDir direction, bool possible, std::size_t to) {
                ImGui::SameLine(0.F, spacing);
                ImGui::BeginDisabled(!possible);
                if (ImGui::ArrowButton(id, direction))
                {
                    edit = Edit{"moved " + field,
                        [name = node.name, place, to](editor::GraphDocument& changed) { changed.MoveField(name, place, to); }};
                }
                ImGui::EndDisabled();
                Note(std::string(id) + " " + field);
            };
            move("up", ImGuiDir_Up, place > 0, place - 1);
            move("down", ImGuiDir_Down, place + 1 < fields.size(), place + 1);
            ImGui::SameLine(0.F, spacing);
            if (ImGui::Button("\xC3\x97###remove", ImVec2(button, 0.F)))
            {
                edit = Edit{"removed " + field, [name = node.name, field](editor::GraphDocument& changed) { changed.RemoveField(name, field); }};
            }
            Note("remove " + field);
        }
        else
        {
            ImGui::TextUnformatted(field.c_str());
        }
        editor::EditorEdge const* const wire = WireOn(drawing, node.name, field);
        if (!named) ImGui::SameLine();
        if (wire == nullptr) ImGui::TextColored(HealthColor(editor::Health::Watch), "reads nothing");
        else ImGui::TextColored(MutedText, "%s", SourceText(*wire, validation).c_str());
        ImGui::PopID();
    }
    return edit;
}

} // namespace ppokit::studio
