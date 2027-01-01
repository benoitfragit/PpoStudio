// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The settings of a block, field by field (documented in the header).
 */
#include "block_settings.hpp"

#include "graph_blocks.hpp"
#include "panel_rows.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <sstream>
#include <string_view>
#include <utility>

namespace ppokit::studio {
namespace {

using editor::Network;

/** @brief Longest index accepted in a select block (guards the integer conversion). */
constexpr std::size_t MaximumIndexDigits = 6;
/** @brief Sizes a count field applies: a typing mistake cannot ask for gigabytes of weights. */
constexpr int MinimumCount = 1;
constexpr int MaximumCount = 4096;
/** @brief Largest value of the count fields that have no bound of their own (layers and width of a layer). */
constexpr int UnboundedCount = std::numeric_limits<int>::max();
/** @brief Steps of the - / + buttons of the count fields (click, Ctrl + click). */
constexpr int SizeStep = 1;
constexpr int SizeFastStep = 4;
constexpr int LayerStep = 1;
constexpr int WidthStep = 8;
constexpr int WidthFastStep = 32;
/** @brief How the real-number fields show their value. */
constexpr char const* MaskFillFormat = "%.10g";
constexpr char const* LogStdFormat = "%.3f";
constexpr char const* RangeScaleFormat = "%.10g";
/** @brief After the scale of a dynamic range: the project does not say which unit it is. */
constexpr char const* ScaleUnit = "input unit";
/** @brief Text of the epsilon of a layer normalization, e.g. 1.0e-05. */
constexpr char const* EpsilonFormat = "%.1e";
/** @brief Longest text of a number shown by a field (a float written with "%.3f" has at most 43 characters). */
constexpr std::size_t NumberTextSize = 64;
/** @brief The value of an absent entity before a maximum or the scores, when none is written. */
constexpr double DefaultMaskFill = -1.0e9;
/** @brief Default clamp of a state-dependent log-std, as the schema documents it. */
constexpr float DefaultLogStdMinimum = -20.F;
constexpr float DefaultLogStdMaximum = 2.F;


/**
 * @brief A text setting of `node`: true once it is left (Enter, Tab, a click elsewhere), as a number is; Escape gives
 *        up. The same field of another node is another widget: it never takes over the text being typed.
 */
bool TextSetting(char const* label, char* text, std::size_t size, editor::EditorNode const& node)
{
    ImGui::PushID(node.name.c_str());
    ImGui::InputText(label, text, size);
    bool const left = ImGui::IsItemDeactivatedAfterEdit();
    ImGui::PopID();
    return left;
}

/** @brief A number parameter such as "log_std_min"; `fallback` when absent or not a number. */
float NumberParameter(editor::EditorNode const& node, char const* key, float fallback)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_number() ? found->get<float>() : fallback;
}

/** @brief A whole-number parameter such as "kernel"; `fallback` when absent or not an integer. */
int CountParameter(editor::EditorNode const& node, char const* key, int fallback)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_number_integer() ? found->get<int>() : fallback;
}

/** @brief A text parameter such as "share"; `fallback` when absent or not a string. */
std::string TextParameter(editor::EditorNode const& node, char const* key, char const* fallback)
{
    auto const found = node.parameters.find(key);
    return found != node.parameters.end() && found->is_string() ? found->get<std::string>() : std::string(fallback);
}

/** @brief Why a count typed in the field `label` cannot be applied, or nothing when it can. */
std::string CountRefusal(char const* label, int count, int maximum)
{
    if (count < MinimumCount)
    {
        return std::string(label) + ": at least " + std::to_string(MinimumCount);
    }
    if (count > maximum)
    {
        return std::string(label) + ": at most " + std::to_string(maximum);
    }
    return {};
}

/**
 * @brief Whether two values read the same in a field of printf format `format`. Typing back
 *        what a field shows is not an edit: Escape does it, and the field may show fewer
 *        digits than the node holds.
 */
bool ShowsTheSame(char const* format, double first, double second)
{
    std::array<char, NumberTextSize> firstText{};
    std::array<char, NumberTextSize> secondText{};
    std::snprintf(firstText.data(), firstText.size(), format, first);
    std::snprintf(secondText.data(), secondText.size(), format, second);
    return std::strcmp(firstText.data(), secondText.data()) == 0;
}

/** @brief Parses "0, 1, 3" into indices; nullopt when a token is not a non-negative integer. */
std::optional<nlohmann::ordered_json> ParseIndices(char const* text)
{
    nlohmann::ordered_json indices = nlohmann::ordered_json::array();
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ','))
    {
        token.erase(0, token.find_first_not_of(" \t"));
        token.erase(token.find_last_not_of(" \t") + 1);
        if (token.empty() || token.size() > MaximumIndexDigits
            || token.find_first_not_of("0123456789") != std::string::npos)
        {
            return std::nullopt;
        }
        indices.push_back(std::stoul(token));
    }
    if (indices.empty())
    {
        return std::nullopt;
    }
    return indices;
}

std::string FormatIndices(nlohmann::ordered_json const& indices)
{
    std::string text;
    if (!indices.is_array())
    {
        return text;
    }
    for (auto const& index : indices)
    {
        text += (text.empty() ? "" : ", ") + index.dump();
    }
    return text;
}

template<std::size_t Size>
void CopyToBuffer(std::array<char, Size>& buffer, std::string const& text)
{
    std::snprintf(buffer.data(), buffer.size(), "%s", text.c_str());
}

/** @brief A choice of a setting, as network.json writes it, what it does, and its name when it has another one. */
struct Choice final
{
    char const* value;
    char const* help;
    char const* label = nullptr;
};

constexpr Choice ActivationChoices[] = {
    {"tanh", "Bounded and smooth: the usual choice for control."},
    {"relu", "Zero below zero, unbounded above. A unit that only receives negative values stops learning."},
    {"identity", "No activation: the layer stays linear."},
    {"elu", "A relu that bends smoothly towards -1 below zero."},
    {"leaky_relu", "A relu with a small slope (0.01) below zero: every unit keeps learning."},
    {"gelu", "A smooth relu, common in attention networks."},
    {"sigmoid", "Between 0 and 1, for a gate or a proportion. It saturates: avoid several in a row."},
};
constexpr Choice MaskedPoolChoices[] = {
    {"mean", "The average of the entities."},
    {"max", "The most extreme entity on each feature."},
};
constexpr Choice GridPoolChoices[] = {
    {"mean", "The average of each window: smoother."},
    {"max", "The strongest value of each window: is the pattern there?"},
};
constexpr Choice ConvPaddingChoices[] = {
    {"none", "Nothing beyond the ends: the output is kernel - 1 positions shorter."},
    {"zero", "Zeros beyond the ends: the length is kept at stride 1."},
    {"circular", "The other end, for a ring such as a lidar over 360 degrees: the length is kept at stride 1."},
};
constexpr Choice GridPaddingChoices[] = {
    {"none", "Nothing beyond the sides: the output loses kernel - 1 rows and columns."},
    {"zero", "Zeros beyond the sides: the size is kept at stride 1."},
    {"circular_width", "The first and last columns are joined (a lidar over 360 degrees), zeros above and below."},
};
constexpr Choice RangeChoices[] = {
    {"relative", "(value - minimum) / (maximum - minimum): 0 at the minimum, 1 at the maximum, beyond them outside the limits.",
        RelativeRangeLabel},
    {"centered", "0 in the middle, -1 at the minimum, 1 at the maximum, beyond them outside the limits.", CenteredRangeLabel},
    {"margins", "Two values: (value - minimum) / scale, then (maximum - value) / scale. Negative once a limit is passed.",
        MarginsRangeLabel},
};
constexpr Choice LogStdChoices[] = {
    {"parameter", "One learned log-std per action, the same in every state."},
    {"state", "A dense layer gives it from the input of the head, kept between min and max."},
};

/** @brief A list of choices; each says what it does in its tooltip. @return The one chosen when it is another one. */
template<std::size_t Count>
char const* ChoiceField(char const* id, std::string const& shown, Choice const (&choices)[Count])
{
    char const* chosen = nullptr;
    auto const nameOf = [](Choice const& choice) { return choice.label != nullptr ? choice.label : choice.value; };
    auto const current = std::find_if(std::begin(choices), std::end(choices),
        [&shown](Choice const& choice) { return shown == choice.value; });
    if (!ImGui::BeginCombo(id, current != std::end(choices) ? nameOf(*current) : shown.c_str())) return nullptr;
    for (Choice const& choice : choices)
    {
        if (ImGui::Selectable(nameOf(choice), shown == choice.value) && shown != choice.value) chosen = choice.value;
        ItemTooltip(choice.help);
    }
    ImGui::EndCombo();
    return chosen;
}

} // namespace

void BlockSettings::Set(std::string const& block, char const* key, nlohmann::ordered_json const& value)
{
    edits_.Apply("changed " + block,
        [&](editor::GraphDocument& graph) { graph.SetParameter(edits_.ShownNetwork(), block, key, value); });
}

void BlockSettings::SetTogether(std::string const& block, nlohmann::ordered_json const& changes)
{
    edits_.Apply("changed " + block,
        [&](editor::GraphDocument& graph) { graph.SetParameters(edits_.ShownNetwork(), block, changes); });
}

void BlockSettings::Draw(std::string const& name)
{
    // Showing another block leaves the number field being typed: its value is applied, as when the field is left.
    if (pendingNumber_ && (pendingNumber_->network != edits_.ShownNetwork() || pendingNumber_->node != name))
    {
        CommitPendingNumber();
    }
    typing_ = false;
    editor::EditorNode const* const node = FindNode(edits_.Document(), edits_.ShownNetwork(), name);
    if (node == nullptr) return;
    // Read only: the settings are shown, not editable.
    ImGui::BeginDisabled(edits_.ReadOnly());
    // A block that has just taken another name is drawn under it at the next frame.
    if (!DrawName(*node))
    {
        DrawOutput(*node);
        DrawParameters(*node);
    }
    ImGui::EndDisabled();
}

bool BlockSettings::DrawName(editor::EditorNode const& node)
{
    if (std::string(renameBuffer_.data()) != node.name && !ImGui::IsAnyItemActive())
    {
        CopyToBuffer(renameBuffer_, node.name);
    }
    PanelName("Name", "Used in network.json and in the messages about this block.");
    bool const left = TextSetting("##Name", renameBuffer_.data(), renameBuffer_.size(), node);
    std::string const typed = renameBuffer_.data();
    typing_ = typing_ || typed != node.name;
    if (!left || typed == node.name) return false;
    std::string const oldName = node.name;
    edits_.Rename(oldName, typed);
    return true;
}

void BlockSettings::DrawOutput(editor::EditorNode const& node)
{
    std::string const shape = OutputText(edits_.LastValidation(), edits_.ShownNetwork(), node);
    PanelValue("Output", shape.empty() ? "not known yet" : shape,
        shape.empty() ? "Known once the network has no problem." : nullptr);
    std::string const layout = LayoutText(edits_.LastValidation(), edits_.ShownNetwork(), node.name);
    if (layout.empty()) return;
    if (node.type == schema::BlockTypeName(schema::BlockType::Lstm)) // block of blocks_extra.hpp
    {
        PanelValue("State", layout, "What the block remembers from one step to the next: its output and a cell of the same size.\n"
                                    "How many steps it learns through is the setting sequence_length of the training.");
        return;
    }
    if (node.type == schema::BlockTypeName(schema::BlockType::Gru))
    {
        PanelValue("State", layout, "What the block remembers from one step to the next: its output.\n"
                                    "How many steps it learns through is the setting sequence_length of the training.");
        return;
    }
    bool const pooled = node.type == schema::BlockTypeName(schema::BlockType::Pool2d);
    PanelValue("Layout", layout, pooled ? "How to read the output: the channels one after the other, each row after row.\n"
                                          "A Conv 2D or a Pool 2D after this block takes these channels, height and width."
                                        : "How to read the output: the filters one after the other, one value per position.\n"
                                          "A convolution after this block takes as many channels as there are filters here.");
}

void BlockSettings::DrawParameters(editor::EditorNode const& node)
{
    editor::BlockInfo const* const info = editor::FindBlock(node.type);
    if (info == nullptr && node.type.rfind("component:", 0) == 0)
    {
        DrawComponentParameters(node);
        return;
    }
    if (info == nullptr)
    {
        ImGui::TextColored(FaultText(), "Unknown block type: remove this block.");
        return;
    }
    schema::BlockType const type = info->type;
    bool const hasWidth = type == schema::BlockType::Dense || type == schema::BlockType::Mlp || type == schema::BlockType::EntityEncoder;
    if (type == schema::BlockType::Input) DrawInputGroup(node);
    if (type == schema::BlockType::Mlp)
    {
        DrawWholeNumber(node, "Layers", "layers", 0, {LayerStep, LayerStep, UnboundedCount}, "Dense layers in a row.");
    }
    if (hasWidth)
    {
        DrawWholeNumber(node, "Width", "width", 0, {WidthStep, WidthFastStep, UnboundedCount},
            type == schema::BlockType::EntityEncoder ? "Outputs of the layer, for each entity." : "Outputs of each layer.");
        DrawActivation(node);
    }
    if (type == schema::BlockType::Conv1d || type == schema::BlockType::Conv2d)
    {
        DrawConvolution(node, type == schema::BlockType::Conv2d);
        DrawActivation(node);
    }
    if (type == schema::BlockType::Gru)
    {
        DrawCount(node, "Width", "width", 0,
            "Size of the memory, which is also the output: 16 to 64 is usual. A larger one holds more of the past and "
            "costs more at every step.");
    }
    DrawExtraParameters(node, type); // the blocks of ppokit/graph/blocks_extra.hpp
    if (type == schema::BlockType::MaskedPool)
    {
        PanelName("Mode", "How the entities become one vector.");
        if (char const* const mode = ChoiceField("##Mode", node.parameters.value("mode", "mean"), MaskedPoolChoices))
        {
            nlohmann::ordered_json changes{{"mode", mode}};
            // Only a maximum has a value for the absent entities.
            if (std::string_view(mode) != "max") changes["mask_fill"] = nullptr;
            SetTogether(node.name, changes);
            return;
        }
    }
    if (type == schema::BlockType::Select) DrawSelection(node);
    if (type == schema::BlockType::MaskedAttention) DrawAttentionKeys(node);
    DrawMaskParameters(node, type);
    if (type == schema::BlockType::GaussianHead) DrawLogStd(node);
    DrawHeadActions(type);
    if (edits_.ShownNetwork() == Network::Critic && hasWidth) DrawShare(node);
}

void BlockSettings::DrawInputGroup(editor::EditorNode const& node)
{
    std::string const from = node.parameters.value("from", "");
    bool const action = edits_.ShownNetwork() == Network::Critic && from.rfind("action", 0) == 0;
    PanelName("Group", action ? "What this input reads: the action judged, for SAC only."
                              : "The group of observations this input reads. A set gives its entities and which ones are present.");
    if (!ImGui::BeginCombo("##Group", from.empty() ? "(choose)" : from.c_str())) return;
    std::string chosen = from;
    for (std::string const& choice : editor::InputChoices(edits_.Task(), edits_.ShownNetwork()))
    {
        if (ImGui::Selectable(choice.c_str(), choice == from)) chosen = choice;
    }
    ImGui::EndCombo();
    if (chosen != from) Set(node.name, "from", chosen);
}

bool BlockSettings::DrawSwitch(editor::EditorNode const& node, char const* label, char const* key, char const* help)
{
    std::string const name = node.name;
    bool on = FlagParameter(node, key);
    PanelName(label, help);
    if (!ImGui::Checkbox(("##" + std::string(label)).c_str(), &on)) return false;
    Set(name, key, on ? nlohmann::ordered_json(true) : nlohmann::ordered_json());
    return true;
}

void BlockSettings::DrawSelection(editor::EditorNode const& node)
{
    std::string const name = node.name;
    auto const setIndices = [&](nlohmann::ordered_json const& indices) {
        Set(name, "indices", indices);
    };
    std::vector<editor::FeatureName> const names =
        editor::InputFeatureNames(edits_.Document(), edits_.Task(), edits_.ShownNetwork(), name);
    std::optional<std::vector<std::size_t>> const kept = editor::SelectedIndices(node);
    if (!names.empty() && kept)
    {
        std::optional<std::vector<std::size_t>> const chosen = selectPanel_.Draw(name, names, *kept);
        if (chosen) setIndices(*chosen);
        return;
    }
    // Nothing names the values: they are chosen by number.
    std::string const current = FormatIndices(node.parameters.value("indices", nlohmann::ordered_json::array()));
    if (std::string(indicesBuffer_.data()) != current && !ImGui::IsAnyItemActive())
    {
        CopyToBuffer(indicesBuffer_, current);
    }
    PanelName("Indices", "Values kept from the input, in the order of the output, e.g. 0, 3, 4. Of a set: its columns.");
    bool const left = TextSetting("##Indices", indicesBuffer_.data(), indicesBuffer_.size(), node);
    typing_ = typing_ || indicesBuffer_.data() != current;
    if (left && indicesBuffer_.data() != current)
    {
        std::optional<nlohmann::ordered_json> const indices = ParseIndices(indicesBuffer_.data());
        if (indices)
        {
            setIndices(*indices);
        }
        else
        {
            edits_.Refuse("Indices: write non-negative integers separated by commas, e.g. 0, 3, 4");
        }
    }
}

void BlockSettings::DrawActivation(editor::EditorNode const& node)
{
    PanelName("Activation", "What bends the output of the layer. tanh is the usual choice for control.");
    char const* const chosen = ChoiceField("##Activation", node.parameters.value("activation", "tanh"), ActivationChoices);
    if (chosen != nullptr) Set(node.name, "activation", chosen);
}

void BlockSettings::DrawExtraParameters(editor::EditorNode const& node, schema::BlockType type)
{
    if (type == schema::BlockType::LayerNorm) DrawEpsilon(node);
    if (type == schema::BlockType::Embedding)
    {
        DrawCount(node, "Categories", "categories", 0,
            "How many categories a feature can take: the input holds whole numbers from 0 to this one less 1.");
        DrawCount(node, "Width", "width", 0,
            "Size of the vector learned for a category: 4 to 16 is usual. The output has features x Width values.");
    }
    if (type == schema::BlockType::SetAttention)
    {
        DrawSwitch(node, "Residual", "residual",
            "On: an entity keeps its values and adds what it takes from the others. Off: only what it takes.\n"
            "A new block has it on; a network.json that does not write it means off.");
    }
    if (type == schema::BlockType::Lstm)
    {
        DrawCount(node, "Width", "width", 0,
            "Size of the output and of the cell: 16 to 64 is usual. A larger one holds more of the past and costs more "
            "at every step.");
    }
    if (type == schema::BlockType::Pool2d) DrawGridPool(node);
    if (type == schema::BlockType::DynamicRange) DrawDynamicRange(node);
}

void BlockSettings::DrawEpsilon(editor::EditorNode const& node)
{
    float const shown = NumberParameter(node, "epsilon", graph::DefaultLayerNormEpsilon);
    if (!AdvancedFold(node, shown != graph::DefaultLayerNormEpsilon)) return;
    nlohmann::ordered_json const* const held = HeldNumber(node, "epsilon");
    float epsilon = held != nullptr ? held->get<float>() : shown;
    PanelName("Epsilon", "Added to the variance: a constant input does not divide by zero. There is rarely a reason to change it.");
    BeginNumberField(node);
    if (ImGui::InputFloat("##Epsilon", &epsilon, 0.F, 0.F, EpsilonFormat))
    {
        bool const positive = std::isfinite(epsilon) && epsilon > 0.F;
        HoldNumber(node, "epsilon", shown, ShowsTheSame(EpsilonFormat, epsilon, shown) ? shown : epsilon,
            positive ? std::string() : std::string("Epsilon: a positive number, e.g. 1e-5"));
    }
    EndNumberField();
}

void BlockSettings::DrawGridPool(editor::EditorNode const& node)
{
    PanelName("Mode", "What is kept of each window.");
    if (char const* const mode = ChoiceField("##Mode", TextParameter(node, "mode", "max"), GridPoolChoices))
    {
        Set(node.name, "mode", mode);
        return;
    }
    DrawCount(node, "Channels", "channels", 1, "Grids in the input, one after the other: the Filters of the Conv 2D before.");
    DrawCount(node, "Height", "height", 0,
        "Rows of each grid of the input. Channels x Height x Width must be the width of the input.");
    DrawCount(node, "Width", "width", 0, "Columns of each grid of the input.");
    DrawCount(node, "Kernel", "kernel", 0, "Side of the square window an output reads: 2 is usual.");
    DrawCount(node, "Stride", "stride", CountParameter(node, "kernel", 1),
        "Rows and columns between two windows. As large as Kernel, they are side by side; smaller, they overlap.");
}

void BlockSettings::DrawDynamicRange(editor::EditorNode const& node)
{
    std::string const shown = RangeModeOf(node);
    PanelName("Mode", editor::FindBlock(node.type)->help);
    if (char const* const mode = ChoiceField("##Mode", shown, RangeChoices))
    {
        // The margins need a scale, 1 changes nothing; the other modes refuse one.
        bool const margins = std::string_view(mode) == "margins";
        SetTogether(node.name, {{"mode", mode}, {"scale", margins ? nlohmann::ordered_json(1) : nlohmann::ordered_json()}});
        return;
    }
    if (shown == "margins") DrawRangeScale(node);
}

void BlockSettings::DrawRangeScale(editor::EditorNode const& node)
{
    auto const written = node.parameters.find("scale");
    bool const known = written != node.parameters.end() && written->is_number();
    // A scale that is missing or not a number is shown as 0, which is refused too: it is to be typed.
    double const shown = known ? written->get<double>() : 0.0;
    nlohmann::ordered_json const stored = written != node.parameters.end() ? *written : nlohmann::ordered_json();
    nlohmann::ordered_json const* const held = HeldNumber(node, "scale");
    double scale = held != nullptr && held->is_number() ? held->get<double>() : shown;
    PanelName("Scale", "Both margins are divided by it: 1 leaves them as they are. A positive number, in the unit of the input.");
    float const gap = ImGui::GetStyle().ItemInnerSpacing.x;
    ImGui::SetNextItemWidth(-(ImGui::CalcTextSize(ScaleUnit).x + gap));
    BeginNumberField(node);
    if (ImGui::InputDouble("##Scale", &scale, 0.0, 0.0, RangeScaleFormat))
    {
        // A scale of zero or below is kept: the block says what is wrong with it until it is corrected.
        HoldNumber(node, "scale", stored, ShowsTheSame(RangeScaleFormat, scale, shown) ? stored : nlohmann::ordered_json(scale),
            std::isfinite(scale) ? std::string() : std::string("Scale: a positive finite number, e.g. 100"));
    }
    EndNumberField();
    ImGui::SameLine(0.F, gap);
    ImGui::TextDisabled("%s", ScaleUnit);
}

void BlockSettings::DrawWholeNumber(editor::EditorNode const& node, char const* label, char const* key, int fallback,
    CountRange const& range, char const* help)
{
    int const shown = CountParameter(node, key, fallback);
    nlohmann::ordered_json const* const held = HeldNumber(node, key);
    int count = held != nullptr ? held->get<int>() : shown;
    PanelName(label, help);
    BeginNumberField(node);
    // InputInt returns true when a digit is typed or a step button fires: the value is held, not applied yet.
    if (ImGui::InputInt(("##" + std::string(label)).c_str(), &count, range.step, range.fastStep))
    {
        HoldNumber(node, key, shown, count, CountRefusal(label, count, range.maximum));
    }
    EndNumberField();
}

void BlockSettings::DrawCount(editor::EditorNode const& node, char const* label, char const* key, int fallback,
    char const* help)
{
    DrawWholeNumber(node, label, key, fallback, {SizeStep, SizeFastStep, MaximumCount}, help);
}

void BlockSettings::DrawLogStdBound(editor::EditorNode const& node, char const* label, char const* key,
    float fallback, char const* help)
{
    float const shown = NumberParameter(node, key, fallback);
    nlohmann::ordered_json const* const held = HeldNumber(node, key);
    float bound = held != nullptr ? held->get<float>() : shown;
    PanelName(label, help);
    BeginNumberField(node);
    if (ImGui::InputFloat(("##" + std::string(label)).c_str(), &bound, 0.F, 0.F, LogStdFormat))
    {
        // The text the field already shows (Escape puts it back) keeps the bound as the node holds it.
        HoldNumber(node, key, shown, ShowsTheSame(LogStdFormat, bound, shown) ? shown : bound, {});
    }
    EndNumberField();
}

nlohmann::ordered_json const* BlockSettings::HeldNumber(editor::EditorNode const& node, char const* key) const
{
    bool const held = pendingNumber_ && pendingNumber_->network == edits_.ShownNetwork()
        && pendingNumber_->node == node.name && pendingNumber_->key == key;
    return held ? &pendingNumber_->value : nullptr;
}

void BlockSettings::BeginNumberField(editor::EditorNode const& node)
{
    ImGui::PushID(NetworkIndex(edits_.ShownNetwork()));
    ImGui::PushID(node.name.c_str());
}

void BlockSettings::HoldNumber(editor::EditorNode const& node, char const* key, nlohmann::ordered_json shown,
    nlohmann::ordered_json value, std::string refusal)
{
    pendingNumber_ =
        PendingNumber{edits_.ShownNetwork(), node.name, key, std::move(shown), std::move(value), std::move(refusal)};
}

void BlockSettings::EndNumberField()
{
    // The field was left (Enter, Tab, a click elsewhere) or a step button was released: one change, one undo step.
    // Dear ImGui reports it here; its number inputs do not accept "Enter returns true".
    if (ImGui::IsItemDeactivatedAfterEdit())
    {
        CommitPendingNumber();
    }
    ImGui::PopID();
    ImGui::PopID();
}

bool BlockSettings::AdvancedFold(editor::EditorNode const& node, bool changed)
{
    ImGui::PushID(NetworkIndex(edits_.ShownNetwork()));
    ImGui::PushID(node.name.c_str());
    bool const open = Fold("Advanced settings", "1", changed);
    ImGui::PopID();
    ImGui::PopID();
    return open;
}

void BlockSettings::CommitPendingNumber()
{
    if (!pendingNumber_)
    {
        return;
    }
    PendingNumber const pending = *pendingNumber_;
    pendingNumber_.reset();
    editor::NetworkDocument const& network = edits_.Document().At(pending.network);
    bool const exists = std::any_of(network.nodes.begin(), network.nodes.end(),
        [&pending](editor::EditorNode const& candidate) { return candidate.name == pending.node; });
    if (!exists || pending.value == pending.shown)
    {
        return; // The node was removed meanwhile, or the value typed is the one it had (e.g. after Escape).
    }
    if (!pending.refusal.empty())
    {
        edits_.Refuse(pending.refusal);
        return;
    }
    edits_.Apply("changed " + pending.node,
        [&](editor::GraphDocument& graph) { graph.SetParameter(pending.network, pending.node, pending.key, pending.value); });
}

void BlockSettings::DrawConvolution(editor::EditorNode const& node, bool grid)
{
    DrawCount(node, "Channels", "channels", 1,
        "Channels of the input, one after the other: 1 for the ranges of a lidar, or the filters of the convolution before.");
    if (grid)
    {
        DrawCount(node, "Height", "height", 0,
            "Rows of each channel of the input. Channels x Height x Width must be the width of the input.");
        DrawCount(node, "Width", "width", 0, "Columns of each channel of the input, laid row after row.");
    }
    DrawCount(node, "Filters", "filters", 0,
        "Local patterns the block looks for: each gives one line of the output (one grid for a Conv 2D). 8 is a usual start.");
    DrawCount(node, "Kernel", "kernel", 0,
        grid ? "Rows and columns a filter reads at once: 3 is usual." : "Positions a filter reads at once: 3 or 5 are usual.");
    DrawCount(node, "Stride", "stride", 1,
        "Positions between two outputs: 1 gives one output per position, 2 halves the output.");
    PanelName("Padding", grid ? "What a filter reads beyond the sides of the grid." : "What a filter reads beyond the two ends.");
    std::string const shown = TextParameter(node, "padding", "none");
    char const* const padding = grid ? ChoiceField("##Padding", shown, GridPaddingChoices)
                                     : ChoiceField("##Padding", shown, ConvPaddingChoices);
    if (padding != nullptr) Set(node.name, "padding", padding);
}

void BlockSettings::DrawMaskParameters(editor::EditorNode const& node, schema::BlockType type)
{
    bool const encoder = type == schema::BlockType::EntityEncoder;
    bool const supportsFill = type == schema::BlockType::MaskedAttention
        || (type == schema::BlockType::MaskedPool && node.parameters.value("mode", "mean") == "max");
    if (!encoder && !supportsFill) return;
    bool const custom = node.parameters.contains("mask_fill");
    if (!AdvancedFold(node, custom || FlagParameter(node, "encode_absent"))) return;
    if (encoder)
    {
        DrawSwitch(node, "Absent", "encode_absent", "On: the absent entities go through the encoder too, before they are masked.");
        return;
    }
    bool fill = custom;
    PanelName("Own mask", "On: you choose the value an absent entity has before the maximum or the scores. Off: -1e9.");
    if (ImGui::Checkbox("##Own mask", &fill))
    {
        Set(node.name, "mask_fill", fill ? nlohmann::ordered_json(DefaultMaskFill) : nlohmann::ordered_json());
        return;
    }
    if (custom) DrawMaskFill(node);
}

void BlockSettings::DrawMaskFill(editor::EditorNode const& node)
{
    double const shown = node.parameters.value("mask_fill", DefaultMaskFill);
    nlohmann::ordered_json const* const held = HeldNumber(node, "mask_fill");
    double fill = held != nullptr ? held->get<double>() : shown;
    PanelName("Mask fill", "The value of an absent entity: far below every real one.");
    BeginNumberField(node);
    if (ImGui::InputDouble("##Mask fill", &fill, 0.0, 0.0, MaskFillFormat))
    {
        // The text the field already shows (Escape puts it back) keeps the fill as the node holds it.
        HoldNumber(node, "mask_fill", shown, ShowsTheSame(MaskFillFormat, fill, shown) ? shown : fill,
            std::isfinite(fill) ? std::string() : std::string("Mask fill must be finite."));
    }
    EndNumberField();
}

void BlockSettings::DrawAttentionKeys(editor::EditorNode const& node)
{
    DrawSwitch(node, "Own keys", "keys",
        "On: a port \"keys\" takes a second set of the same shape, which the query is compared with. Off: the set is its own keys.");
}

void BlockSettings::DrawHeadActions(schema::BlockType head)
{
    std::vector<std::string> const lines = editor::HeadActionLines(edits_.Task(), head);
    if (lines.empty() || !Fold("Actions", std::to_string(lines.size()).c_str(), true)) return;
    ItemTooltip("The actions of the environment this head gives; its size follows them.");
    for (std::string const& line : lines)
    {
        ImGui::Indent();
        MutedWrapped(line.c_str());
        ImGui::Unindent();
    }
}

void BlockSettings::DrawLogStd(editor::EditorNode const& node)
{
    std::string const name = node.name;
    std::string const mode = TextParameter(node, "log_std", "parameter");
    PanelName("Log-std", "Where the spread of the actions comes from.");
    if (char const* const chosen = ChoiceField("##Log-std", mode, LogStdChoices))
    {
        bool const state = std::string_view(chosen) == "state";
        nlohmann::ordered_json changes;
        changes["log_std"] = state ? nlohmann::ordered_json("state") : nlohmann::ordered_json();
        changes["log_std_min"] = state ? nlohmann::ordered_json(DefaultLogStdMinimum) : nlohmann::ordered_json();
        changes["log_std_max"] = state ? nlohmann::ordered_json(DefaultLogStdMaximum) : nlohmann::ordered_json();
        SetTogether(name, changes);
        return;
    }
    if (mode != "state") return;
    DrawLogStdBound(node, "Log-std min", "log_std_min", DefaultLogStdMinimum, "The smallest log-std the layer may give.");
    editor::EditorNode const* const after = FindNode(edits_.Document(), edits_.ShownNetwork(), name);
    if (after == nullptr) return;
    DrawLogStdBound(*after, "Log-std max", "log_std_max", DefaultLogStdMaximum,
        "The largest log-std the layer may give, above the smallest.");
}

void BlockSettings::DrawShare(editor::EditorNode const& node)
{
    std::string const name = node.name;
    std::string const share = TextParameter(node, "share", "");
    PanelName("Share", "Uses the parameters of a layer of the actor with the same type, sizes, activation and inputs.\n"
                       "The actor and the critic then learn at the learning rate of the actor.");
    if (!ImGui::BeginCombo("##Share", share.empty() ? "(own parameters)" : share.c_str())) return;
    std::optional<std::string> chosen;
    if (ImGui::Selectable("(own parameters)", share.empty())) chosen = std::string();
    for (editor::EditorNode const& candidate : edits_.Document().At(Network::Actor).nodes)
    {
        if (candidate.type == node.type && ImGui::Selectable(candidate.name.c_str(), candidate.name == share))
        {
            chosen = candidate.name;
        }
    }
    ImGui::EndCombo();
    if (chosen && *chosen != share)
    {
        Set(name, "share", chosen->empty() ? nlohmann::ordered_json() : nlohmann::ordered_json(*chosen));
    }
}

void BlockSettings::DrawComponentParameters(editor::EditorNode const& node)
{
    component::ComponentRef const* const component = edits_.FindComponent(node.type);
    if (component == nullptr)
    {
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextColored(FaultText(), "No library of this graph provides %s: add its library in the Blocks panel.",
            node.type.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    std::string const name = node.name;
    nlohmann::ordered_json config = node.parameters.value("config", nlohmann::ordered_json::object());
    for (component::SettingSpec const& setting : component->manifest->config)
    {
        ImGui::PushID(setting.name.c_str());
        bool changed = false;
        char range[160];
        std::snprintf(range, sizeof range, "%s: %g by default, from %g to %g.", setting.name.c_str(), setting.defaultValue,
            setting.minimum, setting.maximum);
        PanelName(setting.name.c_str(), range);
        if (setting.type == component::SettingSpec::Type::Bool)
        {
            bool value = config.value(setting.name, setting.defaultValue != 0.0);
            changed = ImGui::Checkbox("##value", &value);
            config[setting.name] = value;
        }
        else
        {
            double value = config.value(setting.name, setting.defaultValue);
            char const* const format = setting.type == component::SettingSpec::Type::Int ? "%.0f" : "%.6g";
            ImGui::InputScalar("##value", ImGuiDataType_Double, &value, nullptr, nullptr, format);
            // Written once the field is left (Enter, Tab or a click elsewhere), not at every keystroke.
            changed = ImGui::IsItemDeactivatedAfterEdit();
            value = std::clamp(value, setting.minimum, setting.maximum);
            if (setting.type == component::SettingSpec::Type::Int)
            {
                value = std::round(value);
            }
            config[setting.name] = value;
        }
        if (changed)
        {
            Set(name, "config", config);
        }
        ImGui::PopID();
    }
    if (component->manifest->config.empty())
    {
        FaintLine("This block has no setting.");
    }
}

} // namespace ppokit::studio
