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
#include <limits>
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

/** @brief The signal an input reads, or an empty text. One that is not a signal of now says so: "after.speed", "action.push". */
std::string SignalOf(EditorNode const& node)
{
    auto const from = node.parameters.find("from");
    std::string const written = from != node.parameters.end() && from->is_string() ? from->get<std::string>() : std::string();
    return written.rfind(SignalPrefix, 0) == 0 ? written.substr(sizeof SignalPrefix - 1) : written;
}

schema::RewardChannel const* RewardOfGame(schema::TaskSchema const& game, EditorNode const& node)
{
    std::string const name = editor::GroupName(node.name);
    auto const found = std::find_if(game.rewards.begin(), game.rewards.end(),
        [&name](schema::RewardChannel const& reward) { return reward.name == name; });
    return found == game.rewards.end() ? nullptr : &*found;
}

/** @brief The continuous action a node stands for, or null. */
schema::ActionGroup const* ActionOfGame(schema::TaskSchema const& game, EditorNode const& node)
{
    std::string const name = editor::GroupName(node.name);
    auto const found = std::find_if(game.actions.begin(), game.actions.end(), [&name](schema::ActionGroup const& group) {
        return group.head == schema::ActionHead::Gaussian
            && std::find(group.componentNames.begin(), group.componentNames.end(), name) != group.componentNames.end();
    });
    return found == game.actions.end() ? nullptr : &*found;
}

/** @brief A weight in a few characters. */
std::string NumberText(double number)
{
    char text[32];
    std::snprintf(text, sizeof text, "%g", number);
    return text;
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
std::string SourceText(editor::EditorEdge const& wire, std::map<std::string, std::vector<std::string>> const& known)
{
    if (!wire.column.empty()) return wire.source + ", " + wire.column;
    if (!wire.value) return wire.source;
    auto const values = known.find(wire.source);
    bool const named = values != known.end() && *wire.value < values->second.size() && !values->second[*wire.value].empty();
    return wire.source + ", " + (named ? values->second[*wire.value] : "value " + std::to_string(*wire.value));
}

} // namespace

std::string ObservationTitle(EditorNode const& node)
{
    if (node.type == editor::GameGroupType) return "Written by the game";
    if (node.type == editor::ComputedGroupType) return "Computed group";
    if (node.type == editor::GameRewardType) return "Given by the game";
    if (node.type == editor::ComputedRewardType) return "Reward";
    if (node.type == editor::GameCommandType) return "Sent as decided";
    if (node.type == editor::ComputedCommandType) return "Computed action";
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
    if (editor::IsReward(node))
    {
        schema::RewardChannel const* const written = RewardOfGame(game, node);
        bool const owned = node.type == editor::GameRewardType || editor::Replaces(node);
        if (owned) return written != nullptr ? "weight " + NumberText(written->weight) : std::string();
        std::string const weight = editor::ConstantText(node, "weight");
        return "weight " + (weight.empty() ? "1" : editor::ShortConstantText(node, "weight"));
    }
    if (editor::IsCommand(node))
    {
        schema::ActionGroup const* const action = ActionOfGame(game, node);
        return action != nullptr ? NumberText(action->lowerBound) + " to " + NumberText(action->upperBound) : "not an action of the game";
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
    if (signal.kind == schema::SignalKind::Set)
    {
        std::string names;
        for (std::string const& name : signal.names) names += (names.empty() ? "" : ", ") + name;
        text = "Up to " + Count(signal.capacity, "entity", "entities") + ", each with " + names + (text.empty() ? "" : " (" + text + ")");
    }
    else if (signal.size > 1)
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
    editor::Validation const& validation, schema::TaskSchema const& game, EditorNode const& node, editor::Network network)
{
    network_ = network;
    centers_.clear();
    ImGui::PushID(node.name.c_str());
    std::optional<Edit> edit;
    if (editor::IsReward(node)) edit = DrawReward(document, validation, game, node);
    else if (editor::IsCommand(node)) edit = DrawCommand(document, validation, game, node);
    else if (editor::IsGroup(node)) edit = DrawGroup(document, validation, game, node);
    else if (node.type == schema::ComputeTypeName(schema::ComputeType::Input)) edit = DrawSignal(document, node);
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

std::optional<ObservationPanel::Edit> ObservationPanel::DrawSignal(editor::GraphDocument const& document, EditorNode const& node)
{
    std::optional<Edit> edit;
    std::string const current = SignalOf(node);
    if (ImGui::BeginCombo("Signal", current.empty() ? "(choose)" : current.c_str()))
    {
        for (schema::SignalSpec const& signal : document.InputsOf(network_).signals)
        {
            if (signal.kind == schema::SignalKind::Category) continue;
            if (ImGui::Selectable(signal.name.c_str(), signal.name == current) && signal.name != current)
            {
                edit = Edit{"changed " + node.name, [network = network_, name = node.name, from = document.InputSource(signal.name, network_)](editor::GraphDocument& changed) {
                    changed.SetParameter(network, name, "from", from);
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
    if (!type) return edit;
    struct Setting final
    {
        char const* key;
        char const* label;
        char const* help;
        char const* example;
    };
    for (Setting const& setting : {Setting{"otherwise", "Otherwise", "What it gives when there is nobody.", "100"},
             Setting{"steps", "Steps", "How many steps of the game it goes back.", "3"},
             Setting{"keep", "Keep", "The part of its last result it keeps, from 0 to less than 1: the larger, the smoother and the later.", "0.9"}})
    {
        if (!node.parameters.contains(setting.key)) continue;
        std::optional<std::string> const typed = DrawText(setting.label, setting.key, editor::ConstantText(node, setting.key));
        ItemTooltip(setting.help);
        if (typed)
            edit = Edit{"changed " + node.name, [network = network_, name = node.name, typed = *typed, setting](editor::GraphDocument& changed) {
                std::optional<Json> const number = editor::ParseConstants(typed);
                if (!number || !number->is_number())
                    throw std::invalid_argument(std::string(setting.key) + ": write one number, such as " + setting.example);
                changed.SetParameter(network, name, setting.key, *number);
            }};
    }
    if (!schema::TakesConstants(*type)) return edit;
    editor::NetworkDocument const& drawing = document.At(network_);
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
        edit = Edit{"changed " + node.name, [network = network_, name = node.name, port, constants](editor::GraphDocument& changed) {
            if (!constants) throw std::invalid_argument(port + ": write a number, or numbers separated by commas, such as 60, 480");
            changed.SetParameter(network, name, port, *constants);
        }};
    }
    auto const written = node.parameters.find("precision");
    bool const single = written != node.parameters.end() && *written == Json("float");
    if (ImGui::BeginCombo("Precision", single ? "float" : "double"))
    {
        for (bool const choice : {false, true})
        {
            if (!ImGui::Selectable(choice ? "float" : "double", choice == single) || choice == single) continue;
            edit = Edit{"changed " + node.name, [network = network_, name = node.name, choice](editor::GraphDocument& changed) {
                changed.SetParameter(network, name, "precision", choice ? Json("float") : Json());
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
    editor::EditorEdge const* const wire = WireOn(document.At(network_), node.name, "value");
    std::vector<editor::FeatureName> names;
    if (wire != nullptr)
    {
        auto const& known = validation.ValuesOf(network_);
        auto const values = known.find(wire->source);
        if (values != known.end())
            for (std::size_t value = 0; value < values->second.size(); ++value)
                names.push_back({values->second[value].empty() ? "value " + std::to_string(value) : values->second[value], false});
    }
    if (names.empty())
    {
        MutedWrapped("Wire a vector to it, then choose its values here.");
        return std::nullopt;
    }
    std::vector<std::string> received;
    for (editor::FeatureName const& name : names) received.push_back(name.name);
    std::optional<std::vector<std::size_t>> const chosen =
        selectPanel_.Draw(node.name, names, editor::KeptValues(node, received).value_or(std::vector<std::size_t>{}));
    if (!chosen) return std::nullopt;
    return Edit{"changed " + node.name, [network = network_, name = node.name, indices = *chosen](editor::GraphDocument& changed) {
        changed.SetParameters(network, name, Json{{"indices", indices}, {"names", nullptr}});
    }};
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawReward(editor::GraphDocument const& document,
    editor::Validation const& validation, schema::TaskSchema const& game, EditorNode const& node)
{
    std::optional<Edit> edit;
    std::string const reward = editor::GroupName(node.name);
    schema::RewardChannel const* const written = RewardOfGame(game, node);
    bool const owned = document.OwnedByGame(node);
    if (written != nullptr)
    {
        bool computed = node.type == editor::ComputedRewardType;
        std::string const refusal = computed ? std::string() : document.ComputationRefusal();
        ImGui::BeginDisabled(!refusal.empty());
        if (ImGui::Checkbox("Computed here", &computed))
        {
            edit = Edit{(computed ? "computes " : "gave back ") + reward,
                [name = node.name, computed](editor::GraphDocument& changed) { changed.ComputeReward(name, computed); }};
        }
        Note("compute");
        ImGui::EndDisabled();
        ItemTooltip(refusal.empty() ? "Off: the game gives these points itself." : refusal.c_str());
    }
    ImGui::BeginDisabled(owned);
    auto const text = [&node](char const* key) {
        auto const found = node.parameters.find(key);
        return found != node.parameters.end() && found->is_string() ? found->get<std::string>() : std::string();
    };
    auto const set = [&node, &edit](char const* key, std::function<Json()> value) {
        edit = Edit{"changed " + editor::GroupName(node.name), [name = node.name, key = std::string(key), value = std::move(value)](editor::GraphDocument& changed) {
            changed.SetParameter(editor::Network::Rewards, name, key, value());
        }};
    };
    if (std::optional<std::string> const typed = DrawText("Label", "label", owned && written != nullptr ? written->label : text("label")))
        set("label", [typed = *typed] { return typed.find_first_not_of(" \t") == std::string::npos ? Json() : Json(typed); });
    std::string const constant = editor::ConstantText(node, "weight");
    std::string const weight = owned && written != nullptr ? NumberText(written->weight) : constant.empty() ? "1" : constant;
    if (std::optional<std::string> const typed = DrawText("Weight", "weight", weight))
    {
        set("weight", [typed = *typed] {
            std::optional<Json> const number = editor::ParseConstants(typed);
            if (!number || !number->is_number()) throw std::invalid_argument("weight: write one number, such as 0.5");
            return *number;
        });
    }
    bool potential = owned && written != nullptr ? written->potential : node.parameters.value("potential", Json(false)) == Json(true);
    if (ImGui::Checkbox("Potential", &potential)) set("potential", [potential] { return potential ? Json(true) : Json(); });
    Note("potential");
    ImGui::EndDisabled();
    ItemTooltip(owned ? "Written in task.json." : "Its points guide the agent: the training gives what they gain from one step to the next.");
    if (node.type == editor::GameRewardType) return edit;
    ImGui::Spacing();
    editor::EditorEdge const* const wire = WireOn(document.At(network_), node.name, editor::PointsPort);
    if (wire == nullptr) ImGui::TextColored(HealthColor(editor::Health::Watch), "reads nothing");
    else ImGui::TextColored(MutedText, "%s", SourceText(*wire, validation.rewardValues).c_str());
    return edit;
}

std::optional<ObservationPanel::Edit> ObservationPanel::DrawCommand(editor::GraphDocument const& document,
    editor::Validation const& validation, schema::TaskSchema const& game, EditorNode const& node)
{
    std::optional<Edit> edit;
    std::string const action = editor::GroupName(node.name);
    bool computed = node.type == editor::ComputedCommandType;
    if (ImGui::Checkbox("Computed here", &computed))
    {
        edit = Edit{(computed ? "computes " : "gave back ") + action,
            [name = node.name, computed](editor::GraphDocument& changed) { changed.ComputeCommand(name, computed); }};
    }
    Note("compute");
    ItemTooltip("Off: the game receives what the policy decides.");
    if (schema::ActionGroup const* const written = ActionOfGame(game, node))
    {
        ImGui::TextColored(MutedText, "Between %s and %s", NumberText(written->lowerBound).c_str(), NumberText(written->upperBound).c_str());
        ItemTooltip(written->mapping == schema::ActionMapping::None ? "The bounds of task.json. A value beyond them goes to the game as it is."
                                                                    : "The bounds of task.json: a value beyond them is brought back.");
    }
    if (node.type == editor::GameCommandType) return edit;
    ImGui::Spacing();
    editor::EditorEdge const* const wire = WireOn(document.At(network_), node.name, editor::CommandPort);
    if (wire == nullptr) ImGui::TextColored(HealthColor(editor::Health::Watch), "reads nothing");
    else ImGui::TextColored(MutedText, "%s", SourceText(*wire, validation.actionValues).c_str());
    return edit;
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
    move("earlier", ImGuiDir_Up, false);
    ImGui::SameLine(0.F, ImGui::GetStyle().ItemInnerSpacing.x);
    move("later", ImGuiDir_Down, true);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Place in the observation");

    schema::ObservationGroup const* const written = GroupOfGame(game, node);
    if (written != nullptr)
    {
        bool computed = node.type == editor::ComputedGroupType;
        bool const possible = computed || !document.Signals().signals.empty();
        ImGui::BeginDisabled(!possible);
        if (ImGui::Checkbox("Computed here", &computed))
        {
            edit = Edit{(computed ? "computes " : "gave back ") + group,
                [name = node.name, computed, game](editor::GraphDocument& changed) { changed.ComputeGroup(name, computed, game); }};
        }
        Note("compute");
        ImGui::EndDisabled();
        ItemTooltip(possible ? "Off: the game writes these values itself."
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
        else if (validation.observationSets.count(wire->source) != 0)
        {
            // Which value of each entity, or whether there is one.
            std::vector<std::string> columns = validation.observationValues.at(wire->source);
            bool const alone = columns.size() == 1;
            std::string const read = wire->value && *wire->value < columns.size() ? columns[*wire->value]
                : wire->column.empty() && alone                                  ? columns.front()
                                                                                 : wire->column;
            columns.emplace_back(editor::PresentColumn);
            ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
            if (ImGui::BeginCombo("##column", (wire->source + ", " + read).c_str()))
            {
                for (std::string const& column : columns)
                {
                    if (!ImGui::Selectable(column.c_str(), column == read) || column == read) continue;
                    std::string const written = alone && column != editor::PresentColumn ? std::string() : column;
                    edit = Edit{"changed " + field, [name = node.name, field, written](editor::GraphDocument& changed) {
                        changed.ChooseColumn(name, field, written);
                    }};
                }
                ImGui::EndCombo();
            }
            Note("column " + field);
            ItemTooltip("Which value of each entity, or \"present\": 1 where there is one.");
        }
        else ImGui::TextColored(MutedText, "%s", SourceText(*wire, validation.observationValues).c_str());
        ImGui::PopID();
    }
    return edit;
}

} // namespace ppokit::studio
