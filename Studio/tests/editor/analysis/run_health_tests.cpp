/**
 * @file tests/run_health_tests.cpp
 * @brief Health cards of a run journal: verdicts, trends, missing data, durations; the
 *        summary line of a run and the questions its PPO statistics answer.
 */
#include "ppokit/editor/run_health.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief A journal of `updates` updates where `metric(update)` gives each PPO value. */
template<typename Metric>
runtime::RunLog Journal(std::size_t updates, Metric metric, double targetKl = 0.02)
{
    runtime::RunLog log;
    log.header.task = "health";
    log.header.settings = {{"target_kl", targetKl}};
    for (std::size_t update = 1; update <= updates; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.rewards.episodes = 3;
        metric(update, record);
        log.updates.push_back(record);
    }
    return log;
}

editor::HealthCard const* Card(std::vector<editor::HealthCard> const& cards, std::string const& title)
{
    for (editor::HealthCard const& card : cards)
    {
        if (card.title == title)
        {
            return &card;
        }
    }
    return nullptr;
}

void HealthyRun()
{
    auto const log = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.8}, {"approx_kl", 0.01}, {"clip_fraction", 0.1},
            {"actor_kl_skips", 0.0}};
    });
    auto const cards = editor::RunHealth(log);
    Check(cards.size() == 5, "a run with every statistic has five cards");
    editor::HealthCard const* const reward = Card(cards, "Episode return");
    Check(reward != nullptr && reward->trend == editor::Trend::Up && reward->health == editor::Health::Good,
        "a rising return is good");
    Check(reward != nullptr && reward->value == "28", "the return shown is the mean of the last 5 updates");
    Check(editor::OverallHealth(cards) == editor::Health::Good, "a healthy run is good overall");
    editor::HealthCard const* const kl = Card(cards, "Policy change");
    Check(kl != nullptr && kl->message.find("target KL (0.02)") != std::string::npos, "the KL verdict names the target");
}

void ProblemRun()
{
    auto const log = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 100.0 - static_cast<double>(update);
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45},
            {"actor_kl_skips", 3.0}};
    });
    auto const cards = editor::RunHealth(log);
    Check(Card(cards, "Episode return")->health == editor::Health::Watch, "a falling return is worth a look");
    Check(Card(cards, "Critic fit")->health == editor::Health::Problem,
        "a negative explained variance is a problem");
    Check(Card(cards, "Policy change")->health == editor::Health::Problem, "a KL above twice the target is a problem");
    Check(Card(cards, "Clipped samples")->health == editor::Health::Watch, "heavy clipping is worth a look");
    Check(Card(cards, "Skipped actor steps")->health == editor::Health::Watch, "skipped actor steps are worth a look");
    Check(editor::OverallHealth(cards) == editor::Health::Problem, "the worst card decides overall");
}

/**
 * @brief A passing run is not flagged on noise: a return measured on one or two episodes per
 *        update (Pong) that dips is no fall, nor is a skipped step now and then (team).
 */
void NoiseIsNotAWarning()
{
    // Pong: the mean of 1-2 episodes swings between 0 and 5; the last updates happen to be low.
    auto const pong = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 1 + update % 2;
        record.rewards.episodeReturnMean = update > 25 ? 1.0 + static_cast<double>(update % 3) : 5.0 - static_cast<double>(update % 5);
    });
    std::vector<editor::HealthCard> const pongCards = editor::RunHealth(pong);
    editor::HealthCard const* const noisy = Card(pongCards, "Episode return");
    Check(noisy != nullptr && noisy->health == editor::Health::Good && noisy->trend == editor::Trend::Flat
            && noisy->message.find("no clear fall") != std::string::npos,
        "a dip measured on a few episodes per update is no fall: " + (noisy ? noisy->message : std::string()));

    // Many episodes, but update means spread wider than the dip: still within the noise.
    auto const spread = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 40;
        record.rewards.episodeReturnMean = (update % 2 == 0 ? 10.0 : 2.0) - (update > 25 ? 0.8 : 0.0);
    });
    Check(Card(editor::RunHealth(spread), "Episode return")->health == editor::Health::Good,
        "a dip within the spread of the update means is no fall");

    // Team: one skipped step out of 48 in the last update is normal.
    auto const team = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"actor_kl_skips", update == 30 ? 1.0 : 0.0}, {"learnable_rows", 3072.0}};
    });
    auto teamLog = team;
    teamLog.header.settings.push_back({"epochs", 4.0});
    teamLog.header.settings.push_back({"minibatch", 256.0});
    std::vector<editor::HealthCard> const teamCards = editor::RunHealth(teamLog);
    editor::HealthCard const* const few = Card(teamCards, "Skipped actor steps");
    Check(few != nullptr && few->health == editor::Health::Good && few->message.find("a few actor steps") != std::string::npos,
        "a few skipped actor steps are not worth a look: " + (few ? few->message : std::string()));
    Check(editor::SummariseRun(editor::RunHealth(teamLog)).headline == "Going well.",
        "a passing team run is not headlined 'Worth a look'");
    for (runtime::UpdateRecord& record : teamLog.updates)
    {
        record.ppo = {{"actor_kl_skips", 20.0}, {"learnable_rows", 3072.0}};
    }
    std::vector<editor::HealthCard> const skippingCards = editor::RunHealth(teamLog);
    editor::HealthCard const* const many = Card(skippingCards, "Skipped actor steps");
    Check(many != nullptr && many->health == editor::Health::Watch && many->message.find("42 %") != std::string::npos,
        "skipping 20 of 48 actor steps is worth a look, with its share: " + (many ? many->message : std::string()));
}

void EdgeCases()
{
    Check(editor::RunHealth(runtime::RunLog{}).empty(), "no update: no card");

    auto noEpisodes = Journal(8, [](std::size_t, runtime::UpdateRecord& record) {
        record.rewards.episodes = 0;
        record.ppo = {{"max_approx_kl", 0.001}};
    });
    auto const cards = editor::RunHealth(noEpisodes);
    Check(cards.size() == 2, "only the quantities the run journals get a card");
    Check(Card(cards, "Episode return")->health == editor::Health::Watch, "no finished episode is worth a look");
    Check(Card(cards, "Policy change") != nullptr && Card(cards, "Policy change")->metric == "max_approx_kl",
        "Flight's largest KL stands in for the mean KL");

    auto const young = Journal(4, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
    });
    Check(editor::RunHealth(young).front().trend == editor::Trend::Unknown, "a trend needs enough updates");

    auto const diverged = Journal(6, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"explained_variance", std::numeric_limits<double>::quiet_NaN()}};
    });
    Check(Card(editor::RunHealth(diverged), "Critic fit")->health == editor::Health::Problem,
        "a non-finite value is a problem");

    auto const noTarget = Journal(6, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"approx_kl", 0.04}};
    }, 0.0);
    Check(Card(editor::RunHealth(noTarget), "Policy change")->health == editor::Health::Good,
        "without a target, 0.05 is the reference");
}

editor::LearningQuestion const* Question(std::vector<editor::LearningQuestion> const& questions, std::string const& start)
{
    for (editor::LearningQuestion const& question : questions)
    {
        if (question.question.find(start) == 0)
        {
            return &question;
        }
    }
    return nullptr;
}

/** @brief The summary line: green with nothing to do, the cards to look at, or too early. */
void Summaries()
{
    auto const healthy = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.8}, {"approx_kl", 0.01}, {"clip_fraction", 0.1}};
    });
    editor::RunSummary const good = editor::SummariseRun(editor::RunHealth(healthy));
    Check(good.health == editor::Health::Good && good.headline == "Going well."
            && good.sentence == "The return keeps rising and every check is green. Nothing to change.",
        "a healthy run goes well, with nothing to change: " + good.headline + " " + good.sentence);

    auto const plateau = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 12.0;
        record.ppo = {{"approx_kl", 0.01}};
    });
    editor::RunSummary const flat = editor::SummariseRun(editor::RunHealth(plateau));
    Check(flat.health == editor::Health::Good && flat.sentence.find("The return is stable") == 0,
        "a stable return goes well too, and the sentence says it is a plateau");

    auto const troubled = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45}};
    });
    auto const cards = editor::RunHealth(troubled);
    editor::RunSummary const bad = editor::SummariseRun(cards);
    Check(bad.health == editor::Health::Problem && bad.headline == "Needs attention: critic fit, policy change."
            && bad.sentence == Card(cards, "Critic fit")->message,
        "the worst cards are named and the first one speaks: " + bad.headline);

    auto const clipped = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"approx_kl", 0.01}, {"clip_fraction", 0.45}};
    });
    editor::RunSummary const watch = editor::SummariseRun(editor::RunHealth(clipped));
    Check(watch.health == editor::Health::Watch && watch.headline == "Worth a look: clipped samples.",
        "a card worth a look is named: " + watch.headline);

    auto const young = Journal(4, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
    });
    editor::RunSummary const early = editor::SummariseRun(editor::RunHealth(young));
    Check(early.health == editor::Health::Unknown && early.headline == "Too early to say."
            && early.sentence.find("15 updates") != std::string::npos,
        "a run without a trend yet says it is too early");
    editor::RunSummary const none = editor::SummariseRun({});
    Check(none.health == editor::Health::Unknown && none.headline == "Too early to say.", "no card: too early");
}

/** @brief The three questions of Learning: verdict first, the value with its meaning, the setting to change. */
void Questions()
{
    auto const healthy = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.82}, {"approx_kl", 0.009}, {"clip_fraction", 0.12}, {"entropy", 1.4},
            {"value_loss", 0.5}, {"policy_loss", -0.01}};
    });
    auto const questions = editor::LearningQuestions(healthy);
    Check(questions.size() == 3, "a run with every statistic answers three questions");
    editor::LearningQuestion const* const pace = Question(questions, "Is the policy changing");
    Check(pace != nullptr && pace->health == editor::Health::Good && pace->verdict == "Within target."
            && pace->setting.empty() && pace->technical == "approximate KL, clip fraction",
        "a KL under the target is within target, with nothing to change");
    Check(pace != nullptr && pace->figures.size() == 2 && pace->figures[0].metric == "approx_kl"
            && pace->figures[0].text == "0.009 \xC2\xB7 within target 0.02" && pace->figures[0].reference == 0.02
            && pace->figures[0].referenceLabel == "target KL"
            && pace->figures[1].text == "12 % \xC2\xB7 under 30 %" && pace->figures[1].reference == 0.3,
        "every number comes with its meaning and its threshold");
    editor::LearningQuestion const* const exploring = Question(questions, "Is it still exploring");
    Check(exploring != nullptr && exploring->health == editor::Health::Unknown && exploring->setting.empty()
            && exploring->verdict == "Average policy entropy changed little. This alone cannot confirm exploration. Check sampled actions."
            && exploring->figures[0].text == "1.4 \xC2\xB7 steady over the last 10 updates",
        "steady positive entropy describes a trend without certifying exploration");
    editor::LearningQuestion const* const critic = Question(questions, "Does the critic");
    Check(critic != nullptr && critic->health == editor::Health::Good
            && critic->verdict == "It tracks some variation. Check for a consistent offset."
            && critic->figures.size() == 2
            && critic->figures[0].text == "0.82 \xC2\xB7 82 % of target variance" && critic->figures[0].reference == 0.0
            && critic->figures[1].metric == "value_loss",
        "explained variance measures variation, not absolute accuracy");

    auto const troubled = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 50.0;
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45},
            {"entropy", 3.0 - 0.1 * static_cast<double>(update)}};
    });
    auto const bad = editor::LearningQuestions(troubled);
    Check(Question(bad, "Is the policy changing")->health == editor::Health::Problem
            && Question(bad, "Is the policy changing")->verdict == "Too large: lower the learning rate."
            && Question(bad, "Is the policy changing")->setting == "actor_learning_rate"
            && Question(bad, "Is the policy changing")->figures[0].text == "0.09 \xC2\xB7 above target 0.02",
        "a KL above twice the target is too large, and the verdict names the setting to lower");
    Check(Question(bad, "Is it still exploring")->health == editor::Health::Watch
            && Question(bad, "Is it still exploring")->setting.empty()
            && Question(bad, "Is it still exploring")->verdict.find("independent evaluation") != std::string::npos,
        "falling entropy and stable observed returns ask for independent evaluation, not a settings change");
    Check(Question(bad, "Does the critic")->health == editor::Health::Problem
            && Question(bad, "Does the critic")->setting.empty()
            && Question(bad, "Does the critic")->figures[0].text == "-0.5 \xC2\xB7 worse than a constant",
        "negative explained variance alone cannot identify a learning rate issue");

    auto const negative = Journal(1, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"explained_variance", -0.5}};
    });
    auto const diagnostic = editor::LearningQuestions(negative);
    auto const cards = editor::RunHealth(negative);
    auto const* const fit = Card(cards, "Critic fit");
    Check(fit != nullptr && diagnostic.size() == 1 && diagnostic.front().setting.empty()
            && fit->message == diagnostic.front().verdict && fit->message.find("learning rate") == std::string::npos,
        "the report and dashboard avoid diagnosing a learning rate from explained variance alone");

    auto const offset = Journal(1, [](std::size_t, runtime::UpdateRecord& record) {
        // Predictions shifted by a constant can explain all the variance despite a large error.
        record.ppo = {{"explained_variance", 1.0}, {"value_loss", 50.0}};
    });
    auto const biased = editor::LearningQuestions(offset);
    Check(biased.size() == 1 && biased.front().verdict.find("offset") != std::string::npos,
        "an explained variance of one cannot certify absolute accuracy");

    auto const narrowing = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"entropy", 3.0 - 0.1 * static_cast<double>(update)}};
    });
    auto const sure = editor::LearningQuestions(narrowing);
    Check(sure.size() == 1 && sure[0].health == editor::Health::Good && sure[0].setting.empty()
            && sure[0].verdict.find("observed episode return rises") != std::string::npos,
        "entropy falling as the return rises is the normal course; only the journaled statistics get a question");

    auto const slightly = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"max_approx_kl", 0.03}, {"clip_fraction", 0.1}};
    });
    auto const little = editor::LearningQuestions(slightly);
    Check(little.size() == 1 && little[0].health == editor::Health::Watch && little[0].figures[0].metric == "max_approx_kl"
            && little[0].verdict == "A little large: lower the learning rate if it lasts.",
        "a KL a little above the target is worth a look; Flight's largest KL stands in for the mean");

    auto const clipped = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"approx_kl", 0.04}, {"clip_fraction", 0.45}};
    }, 0.0);
    auto const many = editor::LearningQuestions(clipped);
    Check(many[0].health == editor::Health::Watch && many[0].verdict == "Many samples are clipped: lower the learning rate."
            && many[0].figures[0].text == "0.04 \xC2\xB7 within the usual limit 0.05"
            && many[0].figures[1].text == "45 % \xC2\xB7 above 30 %",
        "without a target 0.05 is the limit, and heavy clipping alone is worth a look");

    auto const young = Journal(4, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"entropy", 1.0}, {"explained_variance", 0.1}};
    });
    auto const early = editor::LearningQuestions(young);
    Check(Question(early, "Is it still exploring")->health == editor::Health::Unknown
            && Question(early, "Does the critic")->health == editor::Health::Watch
            && Question(early, "Does the critic")->verdict == "Little variation explained. Check whether targets vary.",
        "a young run: no trend for the entropy yet, a critic still learning");

    auto const diverged = Journal(6, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"approx_kl", std::numeric_limits<double>::quiet_NaN()}};
    });
    Check(editor::LearningQuestions(diverged)[0].health == editor::Health::Problem
            && editor::LearningQuestions(diverged)[0].verdict.find("Diverged") == 0,
        "a non-finite statistic says the training diverged");
    Check(editor::LearningQuestions(runtime::RunLog{}).empty(), "no update: no question");
}

void ExplorationEvidence()
{
    auto const aligned = Journal(15, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 1.0;
        record.ppo = {{"entropy", update <= 5 ? 1.0 : 0.5}};
    });
    auto const expect = [](runtime::RunLog const& log, editor::Health health, char const* reason) {
        auto const questions = editor::LearningQuestions(log);
        auto const* const q = Question(questions, "Is it still exploring");
        Check(q != nullptr && q->health == health && q->setting.empty(), reason);
    };

    // A categorical policy with only one legal action has zero entropy at every update.
    auto const forced = Journal(15, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"entropy", 0.0}};
    });
    expect(forced, editor::Health::Unknown, "a forced action cannot establish exploration");

    auto missing = aligned;
    for (std::size_t i = 10; i < missing.updates.size(); ++i)
    {
        missing.updates[i].rewards.episodes = 0;
    }
    expect(missing, editor::Health::Unknown, "no recent episode is not a flat or falling return");
    auto sparse = aligned;
    --sparse.updates.back().rewards.episodes;
    expect(sparse, editor::Health::Unknown, "14 recent episodes do not meet the existing comparison floor");
    auto badReturn = aligned;
    badReturn.updates.front().rewards.episodeReturnMean = std::numeric_limits<double>::quiet_NaN();
    expect(badReturn, editor::Health::Unknown, "a non-finite completed return cannot support the comparison");

    auto gap = aligned;
    ++gap.updates.front().update;
    expect(gap, editor::Health::Unknown, "a duplicated/missing update ID cannot silently shift the comparison");
    gap = aligned;
    auto const first = gap.updates.front();
    gap.updates.insert(gap.updates.begin(), first);
    expect(gap, editor::Health::Unknown, "a second copy of the first window ID is not a comparable update");
    auto entropyGap = aligned;
    entropyGap.updates.front().ppo.clear();
    expect(entropyGap, editor::Health::Unknown, "a missing entropy sample inside a compared window is not a trend");
    entropyGap = aligned;
    entropyGap.updates[7].ppo.clear();
    expect(entropyGap, editor::Health::Watch, "the middle interval does not contribute to either entropy window");
    entropyGap = aligned;
    entropyGap.updates.erase(entropyGap.updates.begin() + 7);
    expect(entropyGap, editor::Health::Unknown, "a missing update row may hide a change between complete windows");
    entropyGap = aligned;
    --entropyGap.updates[7].update;
    expect(entropyGap, editor::Health::Unknown, "a duplicate middle update may hide a change between windows");
    entropyGap = aligned;
    entropyGap.updates.front().ppo[0].second = std::numeric_limits<double>::quiet_NaN();
    expect(entropyGap, editor::Health::Unknown, "past non-finite entropy does not look like steady exploration");

    auto changed = aligned;
    changed.updates.back().stage = "new stage";
    expect(changed, editor::Health::Unknown, "different curriculum stages make the returns incomparable");
    changed = aligned;
    changed.updates[7].stage = "intermediate stage";
    expect(changed, editor::Health::Unknown, "a known stage change between windows makes returns incomparable");
    changed = aligned;
    changed.weightChanges.push_back({6, {}, {}});
    expect(changed, editor::Health::Unknown, "a reward-weight change between windows makes returns incomparable");
    changed = aligned;
    changed.weightChanges.push_back({1, {1.0, 1.0}, {1.0, 0.5}});
    expect(changed, editor::Health::Unknown, "an episode spanning a weight change at the first anchor can mix regimes");

    auto weighted = aligned;
    for (auto& update : weighted.updates)
    {
        update.rewards.episodeReturnMean = 0.0;
        if (update.update >= 11)
        {
            update.rewards.episodes = update.update == 15 ? 12 : 2;
            update.rewards.episodeReturnMean = update.update == 15 ? 1.0 : -1.0;
        }
    }
    expect(weighted, editor::Health::Good, "episode-weighted returns rise even when the average update return falls");
}

void Durations()
{
    Check(editor::FormatDuration(42.4) == "42 s", "seconds");
    Check(editor::FormatDuration(125.0) == "2 min", "minutes");
    Check(editor::FormatDuration(3.0 * 3600.0 + 5.0 * 60.0) == "3 h 05", "hours and minutes");
    Check(editor::FormatDuration(2.0 * 86400.0 + 4.0 * 3600.0) == "2 d 4 h", "days and hours");
    Check(editor::FormatDuration(-1.0) == "-", "a negative duration is not shown");
}

/** @brief Only a run that diverges has a stability card: a non-finite statistic, or a value loss that explodes. */
void Stability()
{
    auto const healthy = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"value_loss", 0.5 + 0.01 * static_cast<double>(update)}, {"policy_loss", -0.01}};
    });
    Check(Card(editor::RunHealth(healthy), "Numerical stability") == nullptr, "a steady run has no stability card");

    auto const nan = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        double const bad = update == 30 ? std::numeric_limits<double>::quiet_NaN() : -0.01;
        record.ppo = {{"policy_loss", bad}, {"value_loss", update == 30 ? std::numeric_limits<double>::infinity() : 0.5}};
    });
    std::vector<editor::HealthCard> const diverged = editor::RunHealth(nan);
    editor::HealthCard const* const card = Card(diverged, "Numerical stability");
    Check(card != nullptr && card->health == editor::Health::Problem && card->metric == "policy_loss"
            && card->message.find("policy_loss, value_loss are not finite at update 30") == 0,
        "a non-finite statistic names itself and its update: " + (card != nullptr ? card->message : std::string("none")));
    editor::RunSummary const summary = editor::SummariseRun(diverged);
    Check(summary.health == editor::Health::Problem && summary.headline.find("numerical stability") != std::string::npos,
        "the summary line says the run needs attention: " + summary.headline);

    auto const exploding = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 1.0;
        record.ppo = {{"value_loss", update > 20 ? 5000.0 : 0.5}};
    });
    // The cards outlive the look-up: Card points into them.
    std::vector<editor::HealthCard> const explodingCards = editor::RunHealth(exploding);
    editor::HealthCard const* const explosion = Card(explodingCards, "Numerical stability");
    Check(explosion != nullptr && explosion->health == editor::Health::Watch && explosion->metric == "value_loss"
            && explosion->message.find("thousandfold in " + std::to_string(editor::TrendDistance) + " updates")
                != std::string::npos,
        "a value loss that grows a thousandfold is worth a look, over the distance of the trend");

    // Sparse rewards: the critic has nothing to predict until the first reward, then a small loss.
    auto const sparse = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 1.0;
        record.ppo = {{"value_loss", update > 20 ? 0.01 : 0.0}};
    });
    Check(Card(editor::RunHealth(sparse), "Numerical stability") == nullptr,
        "a value loss that leaves zero for a small value is not a divergence");
    auto const tiny = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 1.0;
        record.ppo = {{"value_loss", update > 20 ? 0.5 : 1e-7}};
    });
    Check(Card(editor::RunHealth(tiny), "Numerical stability") == nullptr,
        "a growth measured from a negligible value loss says nothing");

    // A learner behind the ABI may never compute a statistic: null from the first update on is "not reported".
    auto const unreported = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"value_loss", 0.5}, {"actor_gradient_norm", std::numeric_limits<double>::quiet_NaN()}};
    });
    Check(Card(editor::RunHealth(unreported), "Numerical stability") == nullptr,
        "a statistic that was never finite is not reported, not diverged");
    auto const firstUpdate = Journal(1, [](std::size_t, runtime::UpdateRecord& record) {
        record.ppo = {{"value_loss", std::numeric_limits<double>::quiet_NaN()}};
    });
    Check(Card(editor::RunHealth(firstUpdate), "Numerical stability") == nullptr,
        "a single update cannot tell a statistic that was lost from one never reported");
}

bool HasWord(std::string const& text, std::string const& word)
{
    for (std::size_t at = text.find(word); at != std::string::npos; at = text.find(word, at + 1))
    {
        bool const startsWord = at == 0 || std::isalpha(static_cast<unsigned char>(text[at - 1])) == 0;
        std::size_t const end = at + word.size();
        bool const endsWord = end == text.size() || std::isalpha(static_cast<unsigned char>(text[end])) == 0;
        if (startsWord && endsWord)
        {
            return true;
        }
    }
    return false;
}

/** @brief What a card or a figure shows never reads "nan" nor "inf". */
void NoRawNonFiniteText()
{
    auto const diverged = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        double const lost = update > 27 ? std::numeric_limits<double>::quiet_NaN() : 0.01;
        double const blown = update > 27 ? std::numeric_limits<double>::infinity() : 0.5;
        record.rewards.episodeReturnMean = update > 27 ? lost : 1.0;
        record.ppo = {{"approx_kl", lost}, {"clip_fraction", lost}, {"entropy", lost}, {"explained_variance", lost},
            {"value_loss", blown}, {"actor_kl_skips", lost}};
    });
    std::string shown;
    for (editor::HealthCard const& card : editor::RunHealth(diverged))
    {
        shown += card.value + " | " + card.message + " | ";
    }
    std::vector<editor::LearningQuestion> const questions = editor::LearningQuestions(diverged);
    for (editor::LearningQuestion const& question : questions)
    {
        shown += question.verdict + " | ";
        for (editor::LearningFigure const& figure : question.figures)
        {
            shown += figure.text + " | ";
        }
    }
    Check(!HasWord(shown, "nan") && !HasWord(shown, "inf"), "no card nor figure shows a raw nan or inf: " + shown);
    Check(questions.size() == 3 && questions[0].figures.size() == 2 && questions[0].figures[0].text == "not a number"
            && questions[0].figures[0].reference == 0.02,
        "a figure that is not finite says so and keeps the level its curve is compared with");
}

} // namespace

int main()
{
    HealthyRun();
    ProblemRun();
    NoiseIsNotAWarning();
    EdgeCases();
    Summaries();
    Questions();
    ExplorationEvidence();
    Durations();
    Stability();
    NoRawNonFiniteText();
    if (failures != 0)
    {
        std::cerr << failures << " run health check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "run health checks passed\n";
    return EXIT_SUCCESS;
}
