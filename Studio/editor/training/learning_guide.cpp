// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/learning_guide.cpp
 * @brief Texts of "How it learns" (PPO, MAPPO) and the time shares of a run.
 */
#include "ppokit/editor/learning_guide.hpp"

#include "ppokit/editor/number_text.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>

namespace ppokit::editor {
namespace {

/** @brief Share of the time above which one part dominates on its own. */
constexpr double DominantShare = 0.5;
/** @brief Share above which the largest part is still worth naming. */
constexpr double LargestShare = 0.35;
/** @brief Significant digits of a setting quoted by the guide (those of printf's "%g"). */
constexpr int QuotedDigits = 6;

/** @brief A number as the guide quotes it ("0.99", "3e-04"). */
std::string Number(double value)
{
    return GeneralText(value, QuotedDigits);
}

std::string Whole(std::size_t value)
{
    return std::to_string(value);
}

/** @brief A setting of a journal start event, or nothing. */
std::optional<double> SettingOf(runtime::NamedValues const& settings, char const* wanted)
{
    for (auto const& [name, value] : settings)
    {
        if (name == wanted)
        {
            return value;
        }
    }
    return std::nullopt;
}

/** @brief A whole setting of a journal start event, or nothing when absent or not positive. */
std::optional<std::size_t> WholeOf(runtime::NamedValues const& settings, char const* wanted)
{
    std::optional<double> const value = SettingOf(settings, wanted);
    if (!value || !std::isfinite(*value) || *value < 1.0)
    {
        return std::nullopt;
    }
    return static_cast<std::size_t>(*value);
}

/** @brief A value of the "timing" block of an update, or 0. */
double TimingOf(runtime::UpdateRecord const& update, char const* wanted)
{
    std::optional<double> const value = SettingOf(update.timing, wanted);
    return value && std::isfinite(*value) && *value > 0.0 ? *value : 0.0;
}

/** @brief Joins two parts of a caption with a middle dot; an empty part is left out. */
std::string Joined(std::string const& first, std::string const& second)
{
    if (first.empty())
    {
        return second;
    }
    return second.empty() ? first : first + " \xC2\xB7 " + second;
}

GuideBox CollectBox(LearningNumbers const& numbers, bool team)
{
    GuideBox box;
    box.title = "Collect experience";
    box.caption = numbers.rolloutSteps ? Whole(*numbers.rolloutSteps) + " steps" : "with the current policy";
    if (numbers.environments && *numbers.environments > 1)
    {
        box.caption = Joined(box.caption, Whole(*numbers.environments) + " environments");
    }
    box.explanation = "The current policy plays. At each step it sees an observation, picks an action (with some "
                      "randomness, to explore) and the environment answers with a reward. Nothing is learned "
                      "yet: the steps are stored.";
    if (team)
    {
        box.explanation += " Every teammate acts with the same policy on its own observation: each teammate's step "
                           "is one more sample for it.";
    }
    if (numbers.rolloutSteps)
    {
        box.explanation += " Here each update collects " + Whole(*numbers.rolloutSteps) + " steps";
        if (numbers.environments && *numbers.environments > 1)
        {
            box.explanation += ", shared by " + Whole(*numbers.environments) + " environments ("
                + Whole(*numbers.rolloutSteps / *numbers.environments) + " steps each)";
        }
        box.explanation += ".";
    }
    return box;
}

GuideBox AdvantageBox(LearningNumbers const& numbers)
{
    GuideBox box;
    box.title = "Compute advantages";
    box.caption = "GAE";
    if (numbers.gamma)
    {
        box.caption = Joined(box.caption, "gamma " + Number(*numbers.gamma));
    }
    if (numbers.lambda)
    {
        box.caption = Joined(box.caption, "lambda " + Number(*numbers.lambda));
    }
    box.explanation = "An advantage says how much better an action turned out than the critic expected in that "
                      "situation: positive, the policy should do it more often; negative, less often. GAE "
                      "(generalized advantage estimation) compares the rewards that followed each step with the "
                      "critic's predictions.";
    if (numbers.gamma)
    {
        box.explanation += " Gamma " + Number(*numbers.gamma) + " sets how far ahead rewards count";
        if (*numbers.gamma < 1.0)
        {
            box.explanation += ": about " + Whole(static_cast<std::size_t>(std::lround(1.0 / (1.0 - *numbers.gamma))))
                + " steps";
        }
        box.explanation += ".";
    }
    else
    {
        box.explanation += " Gamma sets how far ahead rewards count.";
    }
    box.explanation += " Lambda" + (numbers.lambda ? " " + Number(*numbers.lambda) : std::string())
        + " trades noise for bias: near 1 it trusts the rewards actually received, near 0 the critic's estimate.";
    return box;
}

GuideBox PolicyBox(LearningNumbers const& numbers)
{
    GuideBox box;
    box.title = "Update the policy";
    box.caption = numbers.clip ? "clipped at " + Number(*numbers.clip) : "clipped";
    if (numbers.epochs)
    {
        box.caption = Joined(box.caption, Whole(*numbers.epochs) + " epochs");
    }
    box.explanation = "The policy (the actor) is nudged towards the actions with a positive advantage and away from "
                      "the others";
    if (numbers.minibatch)
    {
        box.explanation += ", " + Whole(*numbers.minibatch) + " samples at a time";
    }
    if (numbers.epochs)
    {
        box.explanation += ", in " + Whole(*numbers.epochs) + " passes over the data";
    }
    box.explanation += ". The data was collected by the policy before the update: it says little about a policy that "
                       "moved far from it. So PPO clips each change of an action's probability";
    if (numbers.clip)
    {
        box.explanation += " to \xC2\xB1" + Number(*numbers.clip * 100.0) + " %";
    }
    box.explanation += ": a sample whose action already moved that far the way its advantage favours stops "
                       "pushing further (one that moved the wrong way keeps its full pull back).";
    if (numbers.targetKl && *numbers.targetKl > 0.0)
    {
        box.explanation += " The target KL (" + Number(*numbers.targetKl)
            + ") also skips the steps that would move the policy too far.";
    }
    box.explanation += " Many small, safe steps rather than one jump that could undo what was learned.";
    return box;
}

GuideBox CriticBox(LearningNumbers const& numbers, bool team)
{
    GuideBox box;
    box.title = "Update the critic";
    box.caption = team ? "reads the team state" : "predicts the return";
    box.explanation = "The critic (the value network) learns to predict the return from each situation: a regression "
                      "on the value targets of the collection, the GAE(lambda) returns: the rewards received, "
                      "discounted, completed by the critic's own estimate of what follows";
    if (numbers.epochs && numbers.minibatch)
    {
        box.explanation += ", over the same " + Whole(*numbers.epochs) + " passes and minibatches of "
            + Whole(*numbers.minibatch);
    }
    box.explanation += ". A better critic gives better advantages at the next update. On Run, Learning asks "
                       "\"Does the critic track changes in its targets?\" to follow it.";
    if (team)
    {
        box.explanation += " In a team it reads the team state, which only training uses.";
    }
    return box;
}

GuideBox RepeatBox(LearningNumbers const& numbers, bool team)
{
    GuideBox box;
    box.title = "Repeat";
    box.caption = "fresh data each time";
    box.explanation = "The collected steps are thrown away and the updated policy collects new ones: PPO is "
                      "on-policy, it learns only from what its current policy did. One update is one point on the "
                      "curves of Run; a training is many updates.";
    std::string const sentence = UpdateSentence(numbers, team);
    if (!sentence.empty())
    {
        box.explanation += " " + sentence;
    }
    return box;
}

/** @brief A setting of an algorithm of the catalog, by its name in training.json. */
double OwnSetting(AlgorithmEntry const& algorithm, std::vector<double> const& values, std::string_view wanted)
{
    for (std::size_t index = 0; index < algorithm.count; ++index)
    {
        if (wanted == algorithm.specs[index].name)
        {
            return values.at(index);
        }
    }
    return 0.0;
}

/** @brief The copy of a teacher: what it shows, what the network answers, and the check on what it did not see. */
std::vector<GuideBox> ImitationPipeline(AlgorithmEntry const& algorithm, std::vector<double> const& values)
{
    auto const whole = [&](std::string_view name) { return Whole(static_cast<std::size_t>(OwnSetting(algorithm, values, name))); };
    bool const checked = OwnSetting(algorithm, values, "validation_every") >= 1.0;
    return {
        {"The teacher shows", "demonstrations",
            "A teacher plays episodes: a controller you already have, a rule, a person. Each decision is recorded: what the "
            "agent would have seen, and what the teacher did. These recordings are the demonstrations. The agent plays "
            "nothing while it learns."},
        {"The agent answers", whole("minibatch") + " decisions at a time",
            "Decisions of the teacher are drawn at random. The network is shown the same situations and says what it would do."},
        {"Correct the difference", whole("gradient_steps") + " times per update",
            "The network is corrected towards what the teacher did. This is supervised learning: the right answer is known, "
            "so no reward is needed."},
        {"Check the copy", checked ? "1 episode in " + whole("validation_every") + " kept aside" : "nothing kept aside",
            checked ? "The copy is compared with its teacher on episodes it did not learn from. That tells a copy that understood "
                      "from one that learned by heart. The tests of the project then make it play for real."
                    : "Every episode is learned from. Only the tests of the project, where the copy plays for real, say whether it "
                      "holds elsewhere."},
        {"Repeat", "the same demonstrations",
            "One update is one point on the curves of Progress. " + ReplaySentence(algorithm, values)},
    };
}

bool TrainsAPolicyApart(AlgorithmEntry const& algorithm)
{
    return std::string_view(algorithm.name) == "sac";
}

} // namespace

std::vector<GuideBox> ReplayPipeline(AlgorithmEntry const& algorithm, std::vector<double> const& values)
{
    if (CopiesATeacher(&algorithm)) return ImitationPipeline(algorithm, values);
    auto const number = [&](std::string_view name) { return OwnSetting(algorithm, values, name); };
    auto const whole = [&](std::string_view name) { return Whole(static_cast<std::size_t>(number(name))); };
    bool const sac = TrainsAPolicyApart(algorithm);
    LearningNumbers collected;
    collected.rolloutSteps = static_cast<std::size_t>(number("rollout_steps"));
    collected.environments = static_cast<std::size_t>(number("environments"));
    std::vector<GuideBox> boxes{CollectBox(collected, false)};
    if (sac && number("random_steps") >= 1.0)
    {
        boxes[0].explanation += " The first " + whole("random_steps") + " steps of a training are played at random.";
    }
    boxes.push_back({"Remember", whole("replay_steps") + " steps",
        "The new steps join a replay memory that keeps the last " + whole("replay_steps") + ". The agent learns from "
        "each step many times, not once: it needs fewer steps than PPO, and more computation for each."});
    std::string const drawn = "Each of the " + whole("gradient_steps") + " optimizer steps draws " + whole("minibatch")
        + " past steps at random: a minibatch. ";
    std::string const ahead = "the reward received plus what the next situation is worth, times gamma ("
        + Number(number("gamma")) + ")";
    if (sac)
    {
        boxes.push_back({"Update the critics", whole("gradient_steps") + " batches of " + whole("minibatch") + " steps",
            drawn + "The critics are two networks that score: how good is this action in this situation? The goal of "
            "the score is " + ahead + ". The lower of the two scores is kept, so that one lucky guess misleads "
            "nobody. The worth of the next situation comes from slow copies of the critics: the goal then stays "
            "steady."});
        boxes.push_back({"Update the policy", "reward and variety",
            "The policy is the behaviour of the agent; the network that plays it is called the actor. It moves towards the actions the "
            "critics score better, and it is paid a little for trying different ones. How random its actions are is "
            "called entropy; what it is paid for that is the temperature. SAC adjusts the temperature by itself: up "
            "when the agent always does the same thing, down when it tries enough."});
    }
    else
    {
        boxes.push_back({"Update the values", whole("gradient_steps") + " batches of " + whole("minibatch") + " steps",
            drawn + "The network learns what each choice is worth: " + ahead + ". An older copy of the network gives "
            "the worth of the next situation, which keeps the target steady. The policy is the choice worth the most."});
    }
    boxes.push_back({"Repeat", "the memory stays",
        "The next steps are played with the updated " + std::string(sac ? "policy" : "network") + ". The old ones are "
        "kept, even those an older version of the agent played (this is called off-policy). One update is one point on the curves of "
        "Progress. " + ReplaySentence(algorithm, values)});
    return boxes;
}

std::string ReplaySentence(AlgorithmEntry const& algorithm, std::vector<double> const& values)
{
    auto const whole = [&](std::string_view name) {
        return Whole(static_cast<std::size_t>(OwnSetting(algorithm, values, name)));
    };
    if (CopiesATeacher(&algorithm))
    {
        return "Each update corrects the network " + whole("gradient_steps") + " times, each time on " + whole("minibatch")
            + " decisions of the teacher.";
    }
    return "Each update collects " + whole("rollout_steps") + " steps, then makes " + whole("gradient_steps")
        + " optimizer steps on " + whole("minibatch") + " past steps each.";
}

LearningNumbers NumbersOf(core::PpoParameterValues const& values)
{
    using core::PpoParameter;
    core::PpoSettings const settings = values.Settings();
    LearningNumbers numbers;
    numbers.rolloutSteps = values.RolloutSteps();
    numbers.environments = values.Environments();
    numbers.epochs = settings.epochs;
    numbers.minibatch = settings.minibatch;
    numbers.clip = values[PpoParameter::Clip];
    numbers.gamma = values[PpoParameter::Gamma];
    numbers.lambda = values[PpoParameter::Lambda];
    numbers.targetKl = values[PpoParameter::TargetKl];
    return numbers;
}

LearningNumbers NumbersOf(runtime::RunLog const& log)
{
    runtime::NamedValues const& settings = log.header.settings;
    LearningNumbers numbers;
    numbers.epochs = WholeOf(settings, "epochs");
    numbers.minibatch = WholeOf(settings, "minibatch");
    numbers.clip = SettingOf(settings, "clip");
    numbers.gamma = SettingOf(settings, "gamma");
    numbers.lambda = SettingOf(settings, "lambda");
    numbers.targetKl = SettingOf(settings, "target_kl");
    return numbers;
}

bool IsTeamProject(std::size_t maximumAgents, bool criticInput, nlohmann::ordered_json const* teamCritic)
{
    if (maximumAgents < 2 || !criticInput)
    {
        return false;
    }
    return teamCritic == nullptr || teamCritic->is_object();
}

std::vector<GuideBox> LearningPipeline(LearningNumbers const& numbers, bool team)
{
    return {CollectBox(numbers, team), AdvantageBox(numbers), PolicyBox(numbers), CriticBox(numbers, team),
        RepeatBox(numbers, team)};
}

std::string UpdateSentence(LearningNumbers const& numbers, bool team)
{
    if (!numbers.rolloutSteps || !numbers.epochs || !numbers.minibatch || *numbers.minibatch == 0)
    {
        return {};
    }
    std::string sentence = "Each update collects " + Whole(*numbers.rolloutSteps) + " steps, then makes "
        + Whole(*numbers.epochs) + (*numbers.epochs == 1 ? " pass" : " passes") + " over them in minibatches of "
        + Whole(*numbers.minibatch);
    if (team)
    {
        // A team trains on one row per teammate that acted: the number of rows is not known from the settings.
        return sentence + ".";
    }
    // The last minibatch of a pass may be partial: the engine trains on it too.
    std::size_t const perEpoch = (*numbers.rolloutSteps + *numbers.minibatch - 1) / *numbers.minibatch;
    return sentence + ": " + Whole(perEpoch * *numbers.epochs) + " optimizer steps.";
}

std::vector<GuideBox> TeamDiagram(std::size_t agents)
{
    std::string const count = Whole(agents);
    return {
        {"Agents 1 to " + count, "each its own observation",
            "Each teammate sees the world from its own point of view (the observation of task.json). Up to " + count
                + " agents act at every step."},
        {"Shared policy", "one actor for all",
            "One actor network chooses the action of every teammate, each from its own observation. What one "
            "teammate learns, all of them know, and the team can have fewer or more members without another "
            "network."},
        {"Team state", "training only",
            "The critic input of task.json: what the whole team sees and knows. It is read during training only."},
        {"Centralized critic", "judges the team",
            "One critic network predicts the return of the team from the team state, to compute the advantages. At "
            "play time (evaluation, inference, an exported policy) it does not run: only the shared policy does, "
            "each agent on its own observation."},
    };
}

std::string TeamSummary(std::size_t agents)
{
    return "This is a team project, trained with MAPPO (multi-agent PPO). One shared policy acts for every "
           "teammate (up to " + Whole(agents) + "), each on its own observation. One centralized critic sees the "
           "team state, during training only, to judge how well the team does. At play time only the policy runs: "
           "each agent decides from what it sees itself.";
}

char const* TimePartLabel(TimePart part) noexcept
{
    switch (part)
    {
    case TimePart::Decide:
        return "Decisions";
    case TimePart::Environment:
        return "Environment";
    case TimePart::Record:
        return "Record";
    case TimePart::OtherCollection:
        return "Other collection";
    case TimePart::Update:
        return "Update";
    }
    return "";
}

char const* TimePartMetric(TimePart part) noexcept
{
    switch (part)
    {
    case TimePart::Decide:
        return "decide_seconds";
    case TimePart::Environment:
        return "environment_seconds";
    case TimePart::Record:
        return "record_seconds";
    case TimePart::OtherCollection:
        return "collection_seconds";
    case TimePart::Update:
        return "update_seconds";
    }
    return "";
}

HelpEntry const* TimePartHelp(TimePart part) noexcept
{
    static constexpr HelpEntry otherCollection{"", "Other collection work",
        "Collection time not spent deciding, stepping the environment or recording: the curriculum, the "
        "observers and the viewer.",
        "A few percent of the time.",
        "Large: an observer or the viewer slows the collection down."};
    if (part == TimePart::OtherCollection)
    {
        return &otherCollection;
    }
    return FindHelp(TimePartMetric(part));
}

double TimeShares::Total() const noexcept
{
    double total = 0.0;
    for (double const part : seconds)
    {
        total += part;
    }
    return total;
}

double TimeShares::Share(TimePart part) const noexcept
{
    double const total = Total();
    return total > 0.0 ? Seconds(part) / total : 0.0;
}

TimePart TimeShares::Largest() const noexcept
{
    TimePart largest = TimeParts.front();
    for (TimePart const part : TimeParts)
    {
        if (Seconds(part) > Seconds(largest))
        {
            largest = part;
        }
    }
    return largest;
}

std::optional<TimeShares> TimeSharesOf(runtime::UpdateRecord const& update)
{
    if (update.timing.empty())
    {
        return std::nullopt;
    }
    TimeShares shares;
    double const decide = TimingOf(update, "decide_seconds");
    double const environment = TimingOf(update, "environment_seconds");
    double const record = TimingOf(update, "record_seconds");
    double const collection = TimingOf(update, "collection_seconds");
    shares.seconds[static_cast<std::size_t>(TimePart::Decide)] = decide;
    shares.seconds[static_cast<std::size_t>(TimePart::Environment)] = environment;
    shares.seconds[static_cast<std::size_t>(TimePart::Record)] = record;
    shares.seconds[static_cast<std::size_t>(TimePart::OtherCollection)]
        = std::max(0.0, collection - decide - environment - record);
    shares.seconds[static_cast<std::size_t>(TimePart::Update)] = TimingOf(update, "update_seconds");
    double const total = shares.Total();
    if (!std::isfinite(total) || total <= 0.0)
    {
        return std::nullopt;
    }
    return shares;
}

std::optional<TimeShares> RunTimeShares(runtime::RunLog const& log)
{
    std::optional<TimeShares> run;
    for (runtime::UpdateRecord const& update : log.updates)
    {
        std::optional<TimeShares> const shares = TimeSharesOf(update);
        if (!shares)
        {
            continue;
        }
        if (!run)
        {
            run = TimeShares{};
        }
        for (std::size_t part = 0; part < TimePartCount; ++part)
        {
            run->seconds[part] += shares->seconds[part];
        }
    }
    return run;
}

Series StepsPerSecondSeries(runtime::RunLog const& log)
{
    Series series;
    series.name = "environment_steps_per_second";
    series.label = "Environment steps per second";
    for (runtime::UpdateRecord const& update : log.updates)
    {
        std::optional<double> const value = SettingOf(update.timing, "environment_steps_per_second");
        if (value && std::isfinite(*value))
        {
            series.updates.push_back(static_cast<double>(update.update));
            series.values.push_back(*value);
        }
    }
    return series;
}

std::string ShareText(double share)
{
    return Whole(static_cast<std::size_t>(std::lround(std::clamp(share, 0.0, 1.0) * 100.0))) + " %";
}

LearnerKind LearnerOf(runtime::RunLog const& log)
{
    if (log.updates.empty())
    {
        return LearnerKind::Unknown;
    }
    for (auto const& [name, value] : log.updates.back().ppo)
    {
        if (name == "learnable_rows")
        {
            return LearnerKind::Team;
        }
        if (name == "agreement")
        {
            return LearnerKind::Copy;
        }
        if (name == "action_value_mean")
        {
            return LearnerKind::Replay;
        }
    }
    return LearnerKind::SingleAgent;
}

std::string SpeedHint(TimeShares const& shares, LearnerKind learner)
{
    TimePart const largest = shares.Largest();
    double const share = shares.Share(largest);
    if (share < LargestShare)
    {
        return "No part dominates: speeding one of them up gains little. More environments on more collection "
               "threads usually help most.";
    }
    std::string const amount = (share >= DominantShare ? "most of the time (" : "the largest part of the time (")
        + ShareText(share) + ")";
    switch (largest)
    {
    case TimePart::Environment:
        return "The environments take " + amount + ": step several at once. Raise Collection threads (launch "
               "settings, --threads) together with Environments in Training, if the environment allows parallel "
               "instances.";
    case TimePart::Update:
        if (learner == LearnerKind::Replay)
        {
            return "The update takes " + amount + ", as usual with a replay memory: fewer optimizer steps per update "
                   "or a smaller network make it faster. More collection threads would not help.";
        }
        if (learner == LearnerKind::Copy)
        {
            return "The update takes " + amount + ", as it should: nothing is played while the agent copies its teacher. "
                   "A smaller network or fewer corrections per update make it faster.";
        }
        return "The PPO update takes " + amount + ": fewer epochs or larger minibatches make it faster, a smaller "
               "network too. More collection threads would not help.";
    case TimePart::Decide:
        return "Choosing actions takes " + amount + ": the network is large for this environment. More "
               "environments let one decision serve a larger batch.";
    case TimePart::Record:
        if (learner == LearnerKind::Team)
        {
            return "Recording the steps takes " + amount + ". The team (MAPPO) learner optimizes there, at the last "
                   "step of the rollout: fewer epochs or larger minibatches help, as for an update.";
        }
        if (learner == LearnerKind::SingleAgent || learner == LearnerKind::Replay)
        {
            return "Recording the steps takes " + amount + ": the observations are very large.";
        }
        return "Recording the steps takes " + amount + ". A team (MAPPO) learner optimizes there, at the last step "
               "of the rollout: then fewer epochs or larger minibatches help, as for an update. For a single agent, "
               "the observations are very large.";
    case TimePart::OtherCollection:
        return "The rest of the collection takes " + amount + ": the curriculum, the observers or the live viewer. "
               "Close the viewer when speed matters.";
    }
    return {};
}

} // namespace ppokit::editor
