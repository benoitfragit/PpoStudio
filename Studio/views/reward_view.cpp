// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the rewards, of their estimates and of the metrics.
 */
#include "reward_view.hpp"

#include "page_keys.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace ppokit::studio {
namespace {

using editor::TaskSection;

/** @brief Width of a weight, in font sizes. */
constexpr float WeightInEms = 6.F;
/** @brief Width of the bar of an estimate and of its number, in font sizes. */
constexpr float BarInEms = 7.F;
constexpr float NumberInEms = 4.F;
/** @brief A page narrower than this, in font sizes, shows the numbers without their bars. */
constexpr float BarPageInEms = 32.F;
/** @brief A reward given once of which less than this is left at its start is shown in amber. */
constexpr double FadedShare = 0.1;
/** @brief Shown in place of an estimate that is not known yet. */
constexpr char NoEstimate[] = "\xE2\x80\x94";
constexpr char NotPlayedYet[] = "Known once the game was played at random.";
constexpr char NotPlayable[] = "The game could not be played at random: Check environment says why.";

/** @brief The rewards over the longest episode, as random play lets them be seen. */
struct Estimates final
{
    /** @brief One per reward of the task; empty while they are not known. */
    std::vector<editor::RewardEstimate> rewards;
    /** @brief The largest of them, whose bar is full. */
    double largest = 0.0;
    std::size_t steps = 1;

    bool Known() const noexcept { return !rewards.empty(); }
};

/** @brief The weight of a reward: the one being typed, else the one of the task. */
double WeightOf(schema::RewardChannel const& channel, RewardViewState const& typed)
{
    return typed.typed == channel.name ? typed.weight : channel.weight;
}

/** @brief Nothing without a measure of every reward of this very task, in its order. */
Estimates EstimatesOf(std::vector<schema::RewardChannel> const& channels, RewardModel const& model, RewardViewState const& typed)
{
    Estimates estimates;
    estimates.steps = static_cast<std::size_t>(std::max(1.0, typed.longestEpisode));
    if (model.probe == nullptr
        || !std::equal(model.probe->channels.begin(), model.probe->channels.end(), channels.begin(), channels.end(),
            [](editor::RewardSample const& sample, schema::RewardChannel const& channel) { return sample.name == channel.name; }))
        return estimates;
    for (std::size_t index = 0; index < channels.size(); ++index)
    {
        estimates.rewards.push_back(
            editor::EstimateReward(model.probe->channels[index], WeightOf(channels[index], typed), model.gamma, estimates.steps));
        if (!channels[index].potential) estimates.largest = std::max(estimates.largest, std::abs(estimates.rewards.back().fromStart));
    }
    return estimates;
}

/** @brief When a reward was given, for its tooltip. */
char const* TimingText(editor::RewardTiming timing) noexcept
{
    switch (timing)
    {
    case editor::RewardTiming::EveryStep: return "at every step";
    case editor::RewardTiming::Sometimes: return "now and then, as often as in random play";
    case editor::RewardTiming::Once: return "once, here at the last step";
    case editor::RewardTiming::AtTheEnd: return "when the episode ends, here at its last step";
    case editor::RewardTiming::NeverSeen: break;
    }
    return "never";
}

/** @brief A reward given once, of which nearly nothing is left at the start of the episode. */
bool Faded(editor::RewardEstimate const& estimate) noexcept
{
    bool const once = estimate.timing == editor::RewardTiming::AtTheEnd || estimate.timing == editor::RewardTiming::Once;
    return once && estimate.sum != 0.0 && estimate.fromStart / estimate.sum < FadedShare;
}

/** @brief What an estimate is made of, for its tooltip. */
std::string EstimateHelp(editor::RewardEstimate const& estimate, editor::RewardSample const& sample, RewardModel const& model, std::size_t steps)
{
    char range[96] = "";
    // A mean hides what it is made of: gains and losses, or a small cost and a crash.
    if (estimate.most - estimate.least > 0.01 * std::max(std::abs(estimate.least), std::abs(estimate.most)))
        std::snprintf(range, sizeof range, " on average, from %+.3g to %+.3g", estimate.least, estimate.most);
    std::size_t const played = model.probe->episodes;
    char help[640];
    std::snprintf(help, sizeof help,
        "%s%+.3g%s %s.\nOver %zu steps: %+.3g in all, %+.3g seen from the first step (gamma %g).\n"
        "Given in %.3g %% of %zu episodes played at random.",
        Faded(estimate) ? "Hardly visible from the start of the episode.\n" : "", estimate.each, range, TimingText(estimate.timing), steps,
        estimate.sum, estimate.fromStart, model.gamma,
        100.0 * static_cast<double>(sample.episodes) / static_cast<double>(std::max<std::size_t>(1, played)), played);
    return help;
}

/** @brief The points of an estimate as they are shown: more figures for a small one. */
std::string PointsText(double value)
{
    if (std::abs(value) < 0.0005) return value == 0.0 ? "0" : "~0";
    char text[32];
    std::snprintf(text, sizeof text, "%+.*f", std::abs(value) < 0.095 ? 3 : 2, value);
    return text;
}

/** @brief Whether the page is wide enough for the bars. */
bool HasBars()
{
    return ImGui::GetContentRegionAvail().x >= BarPageInEms * ImGui::GetFontSize();
}

/** @brief A bar from the middle, to the right for points won and to the left for points lost. */
void DrawBar(double value, double largest, ImVec4 const& color)
{
    float const width = ImGui::GetFontSize() * BarInEms;
    float const height = ImGui::GetFrameHeight();
    ImVec2 const origin = ImGui::GetCursorScreenPos();
    float const middle = origin.x + width / 2.F;
    ImDrawList& draw = *ImGui::GetWindowDrawList();
    float const share = largest > 0.0 ? static_cast<float>(value / largest) : 0.F;
    // Never thinner than a line: a reward that nearly vanished is still one.
    float const length = std::copysign(std::max(std::abs(share) * (width / 2.F), 1.5F), share);
    if (value != 0.0)
    {
        draw.AddRectFilled({std::min(middle, middle + length), origin.y + height * 0.32F},
            {std::max(middle, middle + length), origin.y + height * 0.68F}, ImGui::GetColorU32(color), 2.F);
    }
    draw.AddLine({middle, origin.y + height * 0.18F}, {middle, origin.y + height * 0.82F}, ImGui::GetColorU32(FrameOutline));
    ImGui::Dummy({width, height});
    ImGui::SameLine(0.F, 0.F);
}

/** @brief What stands in the column of the estimates: the bar and its number, or a word when there is no number. */
void DrawEstimate(schema::RewardChannel const& channel, std::size_t index, RewardModel const& model, Estimates const& estimates, bool bars)
{
    auto const word = [](char const* text, ImVec4 color, char const* help) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(color, "%s", text);
        ItemTooltip(help);
    };
    if (model.refused) return word("not played", HealthColor(editor::Health::Watch), NotPlayable);
    if (!estimates.Known()) return word(NoEstimate, FaintText, NotPlayedYet);
    editor::RewardEstimate const& estimate = estimates.rewards[index];
    editor::RewardSample const& sample = model.probe->channels[index];
    if (sample.notFinite != 0)
        return word("not a number", HealthColor(editor::Health::Watch),
            "The game gave a value that is not a finite number (a division by zero?): fix it before training.");
    if (channel.potential)
        return word("guides only", FaintText, "A potential: it guides the agent and adds almost nothing over an episode.");
    if (estimate.timing == editor::RewardTiming::NeverSeen)
        return word("not seen", FaintText, "Random play never got this reward: its points are not known yet.");
    ImVec4 const color = Faded(estimate) ? HealthColor(editor::Health::Watch) : estimate.fromStart < 0.0 ? FaintText : PrimaryAccent;
    ImGui::BeginGroup();
    if (bars) DrawBar(estimate.fromStart, estimates.largest, color);
    std::string const points = PointsText(estimate.fromStart);
    PushMonoFont();
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, ImGui::GetFontSize() * NumberInEms - ImGui::CalcTextSize(points.c_str()).x));
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(color, "%s", points.c_str());
    PopMonoFont();
    ImGui::EndGroup();
    ItemTooltip(EstimateHelp(estimate, sample, model, estimates.steps).c_str());
}

/** @brief The field of a weight; it is written when the field is left. */
void DrawWeight(schema::RewardChannel const& channel, TaskModel const& model, RewardModel const& rewards, RewardViewState& typed, RewardClick& click)
{
    constexpr char Help[] = "Multiplies the points the game gives. A negative number takes points away.";
    if (!rewards.editable)
    {
        char weight[32];
        std::snprintf(weight, sizeof weight, "%g", channel.weight);
        ImGui::AlignTextToFramePadding();
        MonoText(weight, ImGui::GetStyleColorVec4(ImGuiCol_Text));
        ItemTooltip(Help);
        return;
    }
    ImGui::PushID(channel.name.c_str());
    double weight = WeightOf(channel, typed);
    ImGui::BeginDisabled(model.locked);
    ImGui::SetNextItemWidth(-1.F);
    if (NumberField("##weight", weight, "%g"))
    {
        typed.typed = channel.name;
        typed.weight = weight;
    }
    click.entered = click.entered || ImGui::IsItemActivated();
    click.left = click.left || ImGui::IsItemDeactivated();
    // Enter on the value already there asks for it too, when the training keeps another one.
    bool const enter = ImGui::IsItemDeactivated() && (ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter));
    if (ImGui::IsItemDeactivatedAfterEdit() || enter)
    {
        click.changed = channel.name;
        typed.weight = weight;
    }
    ImGui::EndDisabled();
    ImGui::PopID();
    ItemTooltip(model.locked ? "Stop the running program first. During a training, the weights are on the Progress page." : Help);
}

/** @brief The columns of the rewards and of the line under them: a field is under the other ones. */
void SetupColumns(bool measures, bool bars)
{
    float const em = ImGui::GetFontSize();
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, TaskNameWidth());
    ImGui::TableSetupColumn("Weight", ImGuiTableColumnFlags_WidthFixed, em * WeightInEms);
    if (measures) ImGui::TableSetupColumn("Estimate", ImGuiTableColumnFlags_WidthFixed, em * (NumberInEms + (bars ? BarInEms : 0.F)));
    ImGui::TableSetupColumn("Room", ImGuiTableColumnFlags_WidthStretch);
}

/** @brief The names of the columns. */
void DrawTitles(bool measures, bool bars, double gamma)
{
    ImGui::TableNextColumn();
    FaintLine("Name");
    ImGui::TableNextColumn();
    FaintLine("Weight");
    if (!measures) return;
    char help[160];
    std::snprintf(help, sizeof help, "Seen from the start: the points of the longest episode, as they count at its first step with gamma %g. An estimate.", gamma);
    ImGui::TableNextColumn();
    FaintLine(bars ? "Seen from the start" : "Points");
    HelpMark(help);
}

/** @brief "Longest episode": the length the estimates are made for. */
void DrawLongestEpisode(RewardModel const& rewards, Estimates const& estimates, RewardViewState& typed, RewardClick& click)
{
    bool const known = estimates.Known();
    std::size_t const played = known ? rewards.probe->longestEpisode : estimates.steps;
    bool const measured = estimates.steps == played;
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Longest episode");
    ImGui::TableNextColumn();
    ImGui::BeginDisabled(!known);
    ImGui::SetNextItemWidth(-1.F);
    double steps = typed.longestEpisode;
    // Before the game was played the field is there, without a number.
    if (NumberField("##longest-episode", steps, known ? "%.0f" : "")) typed.longestEpisode = std::clamp(std::round(steps), 1.0, 1e7);
    bool const entered = ImGui::IsItemDeactivatedAfterEdit();
    ImGui::EndDisabled();
    ItemTooltip(rewards.refused ? NotPlayable
            : !known ? NotPlayedYet
            : !measured ? "The length you typed. It changes the estimates, not the game."
            : rewards.probe->reachedTimeLimit
            ? "The time limit of the game, seen in random play. Another value changes the estimates, not the game."
            : "The longest episode of random play, which never reached the time limit of the game: type that limit. "
              "It changes the estimates, not the game.");
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    FaintLine("steps");
    if (!measured && !entered)
    {
        ImGui::SameLine();
        if (ImGui::TextLink("Reset###reset-longest-episode"))
        {
            typed.longestEpisode = static_cast<double>(played);
            click.keepLongest = true;
        }
        ItemTooltip(("Back to " + std::to_string(played) + ", the longest episode of random play.").c_str());
    }
    click.keepLongest = click.keepLongest || entered;
}

/** @brief The title of the card: how many rewards, or what the next Train does with the weights changed since. */
void DrawTitle(std::size_t count, std::string pending)
{
    BeginCard("rewards", nullptr);
    TitleText("It is rewarded for");
    ImGui::SameLine();
    std::replace(pending.begin(), pending.end(), '\n', ' ');
    std::string const subtitle = pending.empty() ? editor::CountText(count, "reward") : pending;
    // The button that adds a reward is at the end of this line.
    float const room = ImGui::GetContentRegionAvail().x - IconLabelButtonWidth("Add") - ImGui::GetStyle().ItemSpacing.x;
    TrimmedText(subtitle.c_str(), std::max(room, 1.F), pending.empty() ? FaintText : MutedText);
    ImGui::Spacing();
}

/** @brief The link to the weights of the training that runs, at the right end of the last line of the card. */
void DrawProgressLink(RewardClick& click)
{
    constexpr char Label[] = "Open progress";
    ImGui::TableNextColumn();
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.F, ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(Label).x));
    ImGui::AlignTextToFramePadding();
    click.progress = ImGui::TextLink(Label);
    ItemTooltip("The weights can be changed there while a training runs.");
}

void DrawRewardCard(TaskModel const& model, TaskViewState& state, RewardModel const& rewards, RewardViewState& typed, RewardClick& click)
{
    std::vector<schema::RewardChannel> const& channels = model.task->rewards;
    // Only ppokit-run plays the game at random: another program has no estimate to wait for.
    bool const measures = rewards.editable;
    Estimates const estimates = EstimatesOf(channels, rewards, typed);
    // Ctrl+S leaves the field, and a weight is written when its field is left.
    (void)SavePressed();
    DrawTitle(channels.size(), rewards.pending);
    DrawTaskAdd(model, TaskSection::Reward, click.edit);
    bool const bars = HasBars();
    if (BeginTaskEntries("rewards", measures ? 5 : 4))
    {
        SetupColumns(measures, bars);
        SetupTaskControls();
        DrawTitles(measures, bars, rewards.gamma);
        for (std::size_t index = 0; index < channels.size(); ++index)
        {
            schema::RewardChannel const& channel = channels[index];
            TaskEntryName(channel.label, channel.label == channel.name ? std::string() : "Named " + channel.name + " in the game.");
            ImGui::TableNextColumn();
            DrawWeight(channel, model, rewards, typed, click);
            if (measures)
            {
                ImGui::TableNextColumn();
                DrawEstimate(channel, index, rewards, estimates, bars);
            }
            ImGui::TableNextColumn();
            DrawTaskControls(model, state, TaskSection::Reward, channel.name, channels.size() == 1, click.edit);
        }
        EndTaskEntries();
    }
    bool const elsewhere = !rewards.editable || rewards.running;
    if ((measures || elsewhere) && BeginTaskEntries("episode", measures ? 4 : 3))
    {
        SetupColumns(measures, bars);
        if (measures) DrawLongestEpisode(rewards, estimates, typed, click);
        else
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TableNextColumn();
        }
        if (elsewhere) DrawProgressLink(click);
        EndTaskEntries();
    }
    EndCard();
}

/** @brief The metrics of an episode: how each one is counted, and its name in the suites behind it. */
void DrawMetrics(std::vector<schema::EpisodeMetric> const& metrics, RewardClick& click)
{
    constexpr char OpenEvaluation[] = "Open evaluation";
    if (metrics.empty()) return;
    BeginCard("metrics", "It is judged on");
    ImVec2 const content = ImGui::GetCursorScreenPos();
    CardTitleEnd(ImGui::CalcTextSize(OpenEvaluation));
    click.evaluation = ImGui::TextLink(OpenEvaluation);
    ItemTooltip("Where the values to reach are set.");
    ImGui::SetCursorScreenPos(content);
    if (BeginTaskEntries("metrics", 2))
    {
        ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthFixed, TaskNameWidth());
        ImGui::TableSetupColumn("Counted", ImGuiTableColumnFlags_WidthStretch);
        for (schema::EpisodeMetric const& metric : metrics)
        {
            bool const flag = metric.kind == schema::MetricKind::Flag;
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            TrimmedText((metric.label.empty() ? metric.name : metric.label).c_str(), ImGui::GetContentRegionAvail().x,
                ImGui::GetStyleColorVec4(ImGuiCol_Text));
            ItemTooltip(("Named " + metric.name + (flag ? ".rate" : ".mean") + " in the suites.").c_str());
            ImGui::TableNextColumn();
            std::string const counted = flag ? "share of the episodes" : "mean of the episodes" + (metric.unit.empty() ? "" : ", in " + metric.unit);
            FaintLine(counted.c_str());
        }
        EndTaskEntries();
    }
    EndCard();
}

} // namespace

RewardClick DrawRewards(TaskModel const& model, TaskViewState& state, RewardModel const& rewards, RewardViewState& typed)
{
    RewardClick click;
    if (BeginViewColumn("task"))
    {
        click.header = DrawTaskHeader("Rewards", "What the agent earns points for: it learns to get the most of them.", model.header);
        if (model.task)
        {
            DrawRewardCard(model, state, rewards, typed, click);
            DrawMetrics(model.task->metrics, click);
        }
    }
    EndViewColumn();
    ShowSavedEntry(state);
    return click;
}

} // namespace ppokit::studio
