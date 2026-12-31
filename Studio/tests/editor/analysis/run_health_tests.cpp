// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Health cards of a run journal: verdicts, trends, missing data, durations; the
 *        summary line of a run and the questions its PPO statistics answer.
 */
#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_health.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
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
        record.rewards.steps = 300;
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
    editor::HealthCard const* const reward = Card(cards, "Return per episode");
    Check(reward != nullptr && reward->trend == editor::Trend::Up && reward->health == editor::Health::Good,
        "a rising return is good");
    Check(reward != nullptr && reward->value == "28", "the return shown is the mean of the last 5 updates");
    Check(editor::OverallHealth(cards) == editor::Health::Good, "a healthy run is good overall");
    editor::HealthCard const* const kl = Card(cards, "Policy change");
    Check(kl != nullptr && kl->message.find("target KL (0.02)") != std::string::npos, "the KL verdict names the target");

    // Under a twentieth of its target the actor hardly moves: the Learning assistant may say that this is too little.
    auto const still = [](double change) {
        return Journal(30, [&](std::size_t, runtime::UpdateRecord& record) { record.ppo = {{"approx_kl", change}}; });
    };
    Check(Card(editor::RunHealth(still(0.0005)), "Policy change")->message == "Below the target KL (0.02).",
        "a policy that hardly moves is not said to move by a healthy amount");
    Check(Card(editor::RunHealth(still(0.002)), "Policy change")->message
            == "Updates move the policy by a healthy amount (below the target KL (0.02)).",
        "a tenth of the target is a healthy amount");
}

void ProblemRun()
{
    auto const log = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 100.0 - static_cast<double>(update);
        record.ppo = {{"explained_variance", -0.5}, {"approx_kl", 0.09}, {"clip_fraction", 0.45},
            {"actor_kl_skips", 3.0}};
    });
    auto const cards = editor::RunHealth(log);
    Check(Card(cards, "Return per episode")->health == editor::Health::Watch, "a falling return is worth a look");
    Check(Card(cards, "Critic fit")->health == editor::Health::Problem,
        "a negative explained variance is a problem");
    Check(Card(cards, "Policy change")->health == editor::Health::Problem, "a KL above twice the target is a problem");
    Check(Card(cards, "Clipped samples")->health == editor::Health::Watch
            && Card(cards, "Clipped samples")->message
                == "Many samples hit the clip range: the policy outruns its data. Lower the learning rate or the epochs.",
        "heavy clipping is worth a look, and names the settings as the Training page does");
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
    editor::HealthCard const* const noisy = Card(pongCards, "Return per episode");
    Check(noisy != nullptr && noisy->health == editor::Health::Good && noisy->trend == editor::Trend::Flat
            && noisy->message.find("no clear fall") != std::string::npos,
        "a dip measured on a few episodes per update is no fall: " + (noisy ? noisy->message : std::string()));

    // Many episodes, but update means spread wider than the dip: still within the noise.
    auto const spread = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 40;
        record.rewards.episodeReturnMean = (update % 2 == 0 ? 10.0 : 2.0) - (update > 25 ? 0.8 : 0.0);
    });
    Check(Card(editor::RunHealth(spread), "Return per episode")->health == editor::Health::Good,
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

/** @brief Share of 1,000 runs said to rise: a game won with a chance that goes from `from` to `to` in 30 updates. */
double SaidRising(double from, double to, int episodes)
{
    std::mt19937_64 random(7);
    int rising = 0;
    for (int run = 0; run < 1000; ++run)
    {
        auto const log = Journal(30, [&](std::size_t update, runtime::UpdateRecord& record) {
            double const chance = from + (to - from) * static_cast<double>(update - 1) / 29.0;
            int won = 0;
            // The engine alone draws the same numbers with every standard library.
            for (int episode = 0; episode < episodes; ++episode) won += std::ldexp(static_cast<double>(random() >> 11), -53) < chance;
            record.rewards.episodes = static_cast<std::size_t>(episodes);
            record.rewards.episodeReturnMean = 2.0 * won / episodes - 1.0;
        });
        rising += editor::RunHealth(log).front().trend == editor::Trend::Up;
    }
    return rising / 1000.0;
}

/** @brief A return that only varies is not said to rise, nor is a run told to go on for that; a real rise still is. */
void NoiseIsNotARise()
{
    for (double const chance : {0.5, 0.9})
        for (int const episodes : {1, 4, 40})
        {
            double const share = SaidRising(chance, chance, episodes);
            Check(share < 0.1, "a game always won " + std::to_string(chance) + " of the time, " + std::to_string(episodes)
                    + " episodes per update, is said to rise too often: " + std::to_string(share));
        }
    Check(SaidRising(0.3, 0.7, 50) > 0.9 && SaidRising(0.1, 0.9, 10) > 0.9, "a game that is learned is still said to rise: "
            + std::to_string(SaidRising(0.3, 0.7, 50)) + ", " + std::to_string(SaidRising(0.1, 0.9, 10)));

    // The update means swing between 2 and 10: 0.8 more over the last updates says nothing.
    auto spread = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 40;
        record.rewards.episodeReturnMean = (update % 2 == 0 ? 10.0 : 2.0) + (update > 25 ? 0.8 : 0.0);
    });
    std::vector<editor::HealthCard> const cards = editor::RunHealth(spread);
    Check(cards.front().trend == editor::Trend::Flat && cards.front().health == editor::Health::Good
            && cards.front().message.find("no clear rise") != std::string::npos,
        "a rise within the spread of the update means is no rise: " + cards.front().message);
    editor::RunSummary const said = editor::SummariseRun(cards);
    Check(said.health == editor::Health::Unknown && said.headline == "No clear trend yet."
            && said.sentence == "The return varies from update to update; the learning is healthy.",
        "nor is it a plateau or a run that goes well, and the summary says what the card says: " + said.headline + " " + said.sentence);
    spread.evaluations.resize(1);
    spread.evaluations.front().update = 30;
    spread.evaluations.front().suite = "validation";
    spread.evaluations.front().gates = {{"success.rate", ">=", 0.95, 0.4, false}};
    std::string const ended = editor::SummariseEndedRun(cards, spread, false).sentence;
    Check(ended == "'validation' at 40 % of 95 %, and the return has no clear rise: train longer, or check that the rewards "
                   "pay for the goal.",
        "a run that ended there is not told that it was rising: " + ended);
    std::string const completed = editor::SummariseEndedRun(cards, spread, false, {{}, true}).sentence;
    Check(completed == "'validation' at 40 % of 95 %, and the return has no clear rise: check that the rewards pay for the goal.",
        "a completed curriculum trains nothing more, however long: " + completed);

    // One episode per update is enough when every one of them pays more.
    auto const few = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 1;
        record.rewards.episodeReturnMean = (update > 20 ? 10.0 : 2.0) + static_cast<double>(update % 2);
    });
    Check(editor::RunHealth(few).front().trend == editor::Trend::Up, "a clear rise of a few long episodes is a rise");
}

/** @brief The card and the question about exploration do not say the contrary of each other on the same returns. */
void OneVerdictOnTheReturn()
{
    for (double const gain : {0.8, 80.0})
    {
        auto const log = Journal(30, [&](std::size_t update, runtime::UpdateRecord& record) {
            record.rewards.episodes = 40;
            record.rewards.episodeReturnMean = (update % 2 == 0 ? 10.0 : 2.0) + (update > 25 ? gain : 0.0);
            record.ppo = {{"entropy", update > 25 ? 1.0 : 2.0}};
        });
        bool const rises = editor::RunHealth(log).front().trend == editor::Trend::Up;
        editor::LearningQuestion const question = editor::LearningQuestions(log).front();
        Check(rises == (gain > 1.0) && rises == (question.health == editor::Health::Good)
                && rises == (question.verdict == "Lower entropy, while the observed return per episode rises."),
            "a return " + std::to_string(gain) + " higher: " + editor::RunHealth(log).front().message + " / " + question.verdict);
    }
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
    Check(Card(cards, "Return per episode")->health == editor::Health::Watch, "no finished episode is worth a look");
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

/** @brief Whether a text of the health of a run speaks of a curriculum or of a stage. */
bool NamesCurriculum(std::string const& text)
{
    return text.find("curriculum") != std::string::npos || text.find("stage") != std::string::npos;
}

/** @brief The sentence of the card `title` of a run; empty when the run has no such card. */
std::string Message(runtime::RunLog const& log, std::string const& title)
{
    std::vector<editor::HealthCard> const cards = editor::RunHealth(log);
    editor::HealthCard const* const card = Card(cards, title);
    return card != nullptr ? card->message : std::string();
}

/**
 * @brief A run without curriculum is never told about one; a run with one is told its stage.
 * @param plateau A journal of 30 updates with a stable return and no curriculum.
 */
void CurriculumIsNamedOnlyWhenTheRunHasOne(runtime::RunLog const& plateau)
{
    // Without a curriculum: a stable return, a falling one and a value loss that explodes.
    runtime::RunLog falling = plateau;
    runtime::RunLog exploding = plateau;
    for (std::size_t index = 0; index < falling.updates.size(); ++index)
    {
        falling.updates[index].rewards.episodes = 40;
        falling.updates[index].rewards.episodeReturnMean = 30.0 - static_cast<double>(index);
        exploding.updates[index].ppo.emplace_back("value_loss", index < 20 ? 0.5 : 5000.0);
    }
    for (runtime::RunLog const& log : {plateau, falling, exploding})
    {
        std::vector<editor::HealthCard> const cards = editor::RunHealth(log);
        bool named = NamesCurriculum(editor::SummariseRun(cards).sentence);
        for (editor::HealthCard const& card : cards) named = named || NamesCurriculum(card.message);
        Check(!named && !cards.empty() && cards.front().stage.empty(), "a run without curriculum is never told about one");
    }
    std::string const fall = "Falling over the last 10 updates: a weight change, or updates that are too large (see the "
                             "policy change).";
    Check(Message(falling, "Return per episode") == fall, "a fall without curriculum: " + Message(falling, "Return per episode"));
    Check(Message(exploding, "Numerical stability").find("the rewards changed scale (a weight change) or the critic is diverging")
            != std::string::npos, "an exploding value loss without curriculum: " + Message(exploding, "Numerical stability"));
    runtime::RunLog dqn = exploding;
    for (runtime::UpdateRecord& update : dqn.updates) update.ppo.emplace_back("exploration", 0.05);
    Check(Message(dqn, "Numerical stability").find("set loss to squared") != std::string::npos
            && Message(dqn, "Numerical stability").find("critic") == std::string::npos,
        "the advice for DQN names its own settings: " + Message(dqn, "Numerical stability"));

    // The same journals of a run that trains the stage 'trio', reached at update 21.
    auto const staged = [](runtime::RunLog log) {
        for (std::size_t index = 0; index < log.updates.size(); ++index) log.updates[index].stage = index < 20 ? "pair" : "trio";
        return log;
    };
    std::vector<editor::HealthCard> const cards = editor::RunHealth(staged(plateau));
    Check(cards.front().stage == "trio"
            && cards.front().message == "Stable over the last 10 updates, at stage 'trio' of the curriculum."
            && editor::SummariseRun(cards).sentence == "The return is stable at stage 'trio' of the curriculum and the learning is healthy.",
        "a stable run with a curriculum names its stage: " + cards.front().message + " " + editor::SummariseRun(cards).sentence);
    Check(Message(staged(falling), "Return per episode").find("Falling over the last 10 updates: the curriculum changed stage (now "
            "'trio'), a weight change, or") == 0, "a fall after a change of stage says so: " + Message(staged(falling), "Return per episode"));
    Check(Message(staged(exploding), "Numerical stability").find("(the curriculum changed stage, a weight change)") != std::string::npos,
        "an exploding value loss after a change of stage says so: " + Message(staged(exploding), "Numerical stability"));
    // The stage did not change within the updates compared: it explains no fall.
    runtime::RunLog settled = falling;
    for (runtime::UpdateRecord& update : settled.updates) update.stage = "trio";
    Check(Message(settled, "Return per episode") == fall,
        "a fall within one stage is not put on the curriculum: " + Message(settled, "Return per episode"));
}

/** @brief Returns counted with other weights, or at another stage, are not the progress of the agent. */
void ReturnsOfAnotherScaleAreNoTrend()
{
    // The agent does the same all along: from update 21 its points count double.
    auto doubled = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 40;
        record.rewards.episodeReturnMean = update < 21 ? 5.0 : 10.0;
    });
    doubled.header.channels = {{"hit", "Hit", 1.0}};
    auto const summary = [](runtime::RunLog const& log) { return editor::SummariseRun(editor::RunHealth(log)); };
    Check(summary(doubled).headline == "Going well.", "a return that doubles by itself is progress");

    runtime::RunLog weighted = doubled;
    weighted.weightChanges = {{21, {1.0}, {2.0}}};
    editor::HealthCard const card = editor::RunHealth(weighted).front();
    Check(card.trend == editor::Trend::Unknown && card.health == editor::Health::Unknown && !card.tooEarly
            && card.message.find("weights changed") != std::string::npos && summary(weighted).headline == "Inconclusive.",
        "a return that rises with its weight is not progress: " + card.message);
    // A stable return may hide a fall that the new weight makes up for.
    for (runtime::UpdateRecord& update : weighted.updates) update.rewards.episodeReturnMean = 5.0;
    Check(editor::RunHealth(weighted).front().trend == editor::Trend::Unknown, "nor is it a plateau");

    // From the first compared update on, all the returns have the new weights; a change that changes nothing is none.
    for (std::uint64_t const from : {std::uint64_t{16}, std::uint64_t{5}, std::uint64_t{31}})
    {
        weighted = doubled;
        weighted.weightChanges = {{from, {1.0}, {2.0}}};
        Check(summary(weighted).headline == "Going well.", "a change at update " + std::to_string(from) + " is outside the comparison");
    }
    weighted.weightChanges = {{17, {2.0}, {2.0}}};
    Check(summary(weighted).headline == "Going well.", "the same weights again are no change");
    weighted.weightChanges = {{17, {1.0}, {2.0}}};
    Check(summary(weighted).headline == "Inconclusive.", "a change after the first compared update counts");

    runtime::RunLog staged = doubled;
    for (std::size_t index = 0; index < staged.updates.size(); ++index) staged.updates[index].stage = index < 20 ? "hard" : "easy";
    editor::HealthCard const moved = editor::RunHealth(staged).front();
    Check(moved.trend == editor::Trend::Unknown && moved.message.find("'easy'") != std::string::npos
            && summary(staged).headline == "Inconclusive.",
        "a return that rises with the stage is not progress: " + moved.message);
    for (runtime::UpdateRecord& update : staged.updates) update.stage = "easy";
    Check(summary(staged).headline == "Going well.", "within one stage it is");
}

/** @brief With rehearsals the return is the one of the stage being learned: the others pay on another scale. */
void RehearsalsAreLeftOut()
{
    // "easy" pays 100 and comes back at every other update from the 11th on; "hard" pays `pays(n)` at its n-th update.
    auto const rehearsed = [](std::size_t updates, auto pays) {
        return Journal(updates, [&](std::size_t update, runtime::UpdateRecord& record) {
            bool const hard = update > 10 && update % 2 == 1;
            record.stage = hard ? "hard" : "easy";
            record.rewards.episodeReturnMean = hard ? pays((update - 9) / 2) : 100.0;
        });
    };
    using Pays = double (*)(std::size_t);
    struct Case final
    {
        Pays pays;
        editor::Trend trend;
        std::string value;
        std::string message;
    };
    std::vector<Case> const cases = {
        {[](std::size_t n) { return static_cast<double>(n); }, editor::Trend::Up, "18", "Rising over the last 10 updates of stage 'hard'."},
        {[](std::size_t) { return 3.0; }, editor::Trend::Flat, "3", "Stable over the last 10 updates, at stage 'hard' of the curriculum."},
        {[](std::size_t n) { return 50.0 - static_cast<double>(n); }, editor::Trend::Down, "32",
            "Falling over the last 10 updates of stage 'hard': a weight change, or updates that are too large."},
        {[](std::size_t n) { return (n % 2 == 0 ? 10.0 : 2.0) + (n > 15 ? 0.8 : 0.0); }, editor::Trend::Flat, "7.6",
            "Varies from update to update, with no clear rise over the last 10 updates of stage 'hard': too few episodes per update, "
            "or a rise within the noise."}};
    for (Case const& one : cases)
        for (std::size_t const updates : {std::size_t{50}, std::size_t{49}})
        {
            editor::HealthCard const card = editor::RunHealth(rehearsed(updates, one.pays)).front();
            Check(card.trend == one.trend && card.stage == "hard" && card.message == one.message && card.value == one.value,
                "at update " + std::to_string(updates) + " the stage being learned is judged: " + card.value + " " + card.message);
        }
    editor::HealthCard const early = editor::RunHealth(rehearsed(30, cases[0].pays)).front();
    Check(early.trend == editor::Trend::Unknown && early.tooEarly
            && early.message == "Needs about 15 updates of stage 'hard' to show a trend.",
        "ten updates of the stage are too few: " + early.message);
}

/** @brief What is said of a run whose stages are given, one letter for each update: only the return of `rising` rises. */
std::string SaidOfStages(std::string const& stages, char rising)
{
    auto const log = Journal(stages.size(), [&](std::size_t update, runtime::UpdateRecord& record) {
        char const stage = stages[update - 1];
        record.stage = stage;
        record.rewards.episodeReturnMean = stage == rising ? static_cast<double>(update) : 10.0 * stage;
    });
    return editor::RunHealth(log).front().message + " / " + editor::AssistantText(log, {}, nullptr, "").back();
}

/** @brief The stage that appeared last is judged as long as it comes back, not once another one is being learned. */
void AStageLeftIsNotJudged()
{
    auto const repeated = [](std::string const& stages, int times) {
        std::string all;
        for (; times > 0; --times) all += stages;
        return all;
    };
    // The stages of a real run: slow, mid, fast, with a rehearsal at every third update.
    std::string const learned = "ssssssmmsmms" + repeated("ffsffm", 6) + "ff";
    Check(SaidOfStages(learned, 'f').find("Rising over the last 10 updates of stage 'f'.") == 0, "\"f\" is being learned");
    // "f" is then taken off the curriculum: the training starts again at "s", with the same journal.
    std::string const again = learned + "ssssss" + repeated("mms", 18);
    for (std::size_t updates = learned.size() + 4; updates <= again.size(); ++updates)
    {
        std::string const said = SaidOfStages(again.substr(0, updates), 'f');
        Check(said.find("of stage 'f'") == std::string::npos, "a stage taken off, after " + std::to_string(updates) + " updates: " + said);
    }
    // Another run started at "f" (--curriculum-stage): "m" appears after it, for its rehearsals only.
    std::string const late = repeated("ffsffm", 16);
    for (std::size_t updates = 1; updates <= late.size(); ++updates)
    {
        std::string const said = SaidOfStages(late.substr(0, updates), 'm');
        Check(said.find("of stage 'm'") == std::string::npos, "a rehearsal, after " + std::to_string(updates) + " updates: " + said);
    }

    // One block out of four is enough for the stage being learned: the other blocks rehearse fourteen stages in turn.
    std::string const former = "abcdefghijklmn";
    std::string many = former;
    for (std::size_t block = 0, next = 0; block < 60; ++block)
        many += std::string(2, block % 4 == 0 ? 'z' : former[next++ % former.size()]);
    for (std::size_t updates = many.size() - 40; updates <= many.size(); ++updates)
    {
        std::string const said = SaidOfStages(many.substr(0, updates), 'z');
        Check(said.find("Rising over the last 10 updates of stage 'z'.") == 0, "after " + std::to_string(updates) + " updates: " + said);
    }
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
            && good.sentence == "The return keeps rising and the learning is healthy. Nothing to change.",
        "a healthy run goes well, with nothing to change: " + good.headline + " " + good.sentence);

    auto const plateau = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 12.0;
        record.ppo = {{"approx_kl", 0.01}};
    });
    editor::RunSummary const flat = editor::SummariseRun(editor::RunHealth(plateau));
    Check(flat.health == editor::Health::Good && flat.headline == "Stable."
            && flat.sentence == "The return is stable and the learning is healthy: a plateau.",
        "a stable return is no trouble, but nothing says that it is high enough to go well: " + flat.headline + " " + flat.sentence);
    CurriculumIsNamedOnlyWhenTheRunHasOne(plateau);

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
/** @brief Every critic starts by explaining little: it is no warning while the page asks for more updates. */
void CriticsAreJudgedWhenTheyHadTime()
{
    auto const run = [](std::size_t updates, double fit) {
        return Journal(updates, [fit](std::size_t update, runtime::UpdateRecord& record) {
            record.rewards.episodeReturnMean = static_cast<double>(update);
            record.ppo = {{"explained_variance", fit}};
        });
    };
    for (double const fit : {-0.5, 0.1})
    {
        for (std::size_t const updates : {std::size_t{2}, std::size_t{14}})
        {
            auto const log = run(updates, fit);
            auto const cards = editor::RunHealth(log);
            auto const questions = editor::LearningQuestions(log);
            editor::RunSummary const summary = editor::SummariseRun(cards);
            Check(Card(cards, "Critic fit")->health == editor::Health::Unknown && Card(cards, "Critic fit")->tooEarly
                    && Question(questions, "Does the critic")->health == editor::Health::Unknown
                    && Question(questions, "Does the critic")->tooEarly,
                "no verdict on a critic of " + std::to_string(updates) + " updates: " + Card(cards, "Critic fit")->message);
            Check(summary.headline == "Too early to say." && summary.sentence == "Needs about 15 updates to show a trend.",
                "and the run has no warning about it: " + summary.headline + " " + summary.sentence);
        }
        auto const cards = editor::RunHealth(run(15, fit));
        Check(Card(cards, "Critic fit")->health == (fit < 0.0 ? editor::Health::Problem : editor::Health::Watch)
                && Card(cards, "Critic fit")->message.find(fit < 0.0 ? "Worse than a constant." : "Little variation explained.") == 0,
            "after 15 updates the critic is judged: " + Card(cards, "Critic fit")->message);
    }
    Check(Card(editor::RunHealth(run(2, 0.8)), "Critic fit")->health == editor::Health::Good, "a critic that tracks its targets is said to at once");
}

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
            && sure[0].verdict.find("observed return per episode rises") != std::string::npos,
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
            && Question(early, "Does the critic")->health == editor::Health::Unknown,
        "a young run: no trend for the entropy yet, a critic still learning");
    CriticsAreJudgedWhenTheyHadTime();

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

    // Four recent updates at -1, one at 1 that ended most of the episodes.
    auto const weighted = [&](std::size_t few, std::size_t many) {
        auto log = aligned;
        for (auto& update : log.updates)
        {
            update.rewards.episodeReturnMean = 0.0;
            if (update.update >= 11)
            {
                update.rewards.episodes = update.update == 15 ? many : few;
                update.rewards.episodeReturnMean = update.update == 15 ? 1.0 : -1.0;
            }
        }
        return log;
    };
    expect(weighted(1, 100), editor::Health::Good, "episode-weighted returns rise even when the average update return falls");
    expect(weighted(2, 12), editor::Health::Watch, "a weighted mean of 0.2 between -1 and 1 is no clear rise");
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

/** @brief A campaign of `suite` on the policy of `update`, with one condition. */
runtime::EvaluationRecord Campaign(std::string const& suite, std::uint64_t update, runtime::EvaluationGate const& condition)
{
    runtime::EvaluationRecord campaign;
    campaign.suite = suite;
    campaign.update = update;
    campaign.gates = {condition};
    campaign.passed = condition.passed;
    return campaign;
}

/**
 * @brief A training that ends short of its test says which test and how far; its summary no
 *        longer says "Going well."; one that passed it says so; one that never evaluated its last update keeps its own.
 */
void GoalNotReached()
{
    auto const healthy = [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"explained_variance", 0.8}, {"approx_kl", 0.01}, {"clip_fraction", 0.1}};
    };
    runtime::RunLog log = Journal(30, healthy);
    Check(editor::GoalShortfall(log).empty(), "a run that evaluated nothing ended short of nothing");
    log.evaluations.push_back(Campaign("pong_validation", 20, {"success.rate", ">=", 1.0, 0.2, false}));
    Check(editor::GoalShortfall(log).empty(),
        "a campaign older than the last update is not the end of the run: " + editor::GoalShortfall(log));
    log.evaluations.push_back(Campaign("pong_validation", 30, {"success.rate", ">=", 1.0, 0.4, false}));
    Check(editor::GoalShortfall(log) == "'pong_validation' at 40 % of 100 %",
        "the test missed and how far, a rate as a percentage: " + editor::GoalShortfall(log));
    Check(editor::GoalShortfall(log, "pong_validation") == "'pong_validation' at 40 % of 100 %"
            && editor::GoalShortfall(log, "other").empty(),
        "the suite the training had to pass is the one read");

    auto const cards = editor::RunHealth(log);
    Check(editor::SummariseRun(cards).headline == "Going well.", "while it trains, a run whose checks are green goes well");
    editor::RunSummary const ended = editor::SummariseEndedRun(cards, log, false);
    Check(ended.health == editor::Health::Watch && ended.headline == "Goal not reached."
            && ended.sentence == "'pong_validation' at 40 % of 100 %. The return was still rising: train longer.",
        "once ended short of its test it does not go well, and says what to do: " + ended.headline + " " + ended.sentence);
    editor::RunSummary const completed = editor::SummariseEndedRun(cards, log, false, {{}, true});
    Check(completed.sentence == "'pong_validation' at 40 % of 100 %. The return was still rising: add a stage to the curriculum, "
                                "or switch it off, to train longer.",
        "a completed curriculum trains nothing more: the advice says what does: " + completed.sentence);

    runtime::RunLog flat = Journal(30, [](std::size_t, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = 12.0;
        record.ppo = {{"approx_kl", 0.01}};
    });
    flat.evaluations = log.evaluations;
    editor::RunSummary const plateau = editor::SummariseEndedRun(editor::RunHealth(flat), flat, true);
    Check(plateau.headline == "Goal not reached."
            && plateau.sentence == "'pong_validation' at 40 % of 100 %, and the return no longer rises: the Learning assistant "
                                   "gives possible reasons.",
        "a plateau short of the test sends to the assistant when it has something to say: " + plateau.sentence);
    // Without a lead the assistant itself sends back to the evaluations: no loop, the next thing to check is said here.
    editor::RunSummary const alone = editor::SummariseEndedRun(editor::RunHealth(flat), flat, false);
    Check(alone.headline == "Goal not reached."
            && alone.sentence == "'pong_validation' at 40 % of 100 %, and the return no longer rises: check that the rewards "
                                 "pay for the goal.",
        "a plateau the assistant has nothing to say about does not send to it: " + alone.sentence);
    // The assistant cannot judge the last updates: its reason is the one said here, not a cause nobody looked for.
    runtime::RunLog sparse = flat;
    sparse.updates[20].rewards.episodes = 0;
    runtime::RunLog staged = flat;
    for (std::size_t index = 0; index < staged.updates.size(); ++index) staged.updates[index].stage = index < 20 ? "pair" : "trio";
    runtime::RunLog idle = flat;
    for (runtime::UpdateRecord& update : idle.updates) update.ppo.emplace_back("learnable_rows", update.update == 20 ? 0.0 : 300.0);
    std::string const still = editor::SummariseEndedRun(editor::RunHealth(idle), idle, false).sentence;
    Check(still == "'pong_validation' at 40 % of 100 %. No agent could act during some of the last 15 updates: train longer.",
        "a team that could not act in one update has not diverged: " + still);
    for (runtime::RunLog const& log : {sparse, staged, idle})
    {
        std::string const ended = editor::SummariseEndedRun(editor::RunHealth(log), log, false).sentence;
        std::string const judged = editor::AssistantText(log, {}, nullptr, "").back();
        std::string const cannot = "Cannot judge this run yet. ";
        Check(judged.find(cannot) == 0 && ended == "'pong_validation' at 40 % of 100 %. " + judged.substr(cannot.size()),
            "the end of the run and the Learning assistant give one advice: " + ended + " / " + judged);
    }

    runtime::RunLog passed = Journal(30, healthy);
    passed.evaluations.push_back(Campaign("pong_validation", 30, {"success.rate", ">=", 0.95, 1.0, true}));
    editor::RunSummary const won = editor::SummariseEndedRun(editor::RunHealth(passed), passed, false);
    Check(editor::GoalShortfall(passed).empty() && won.health == editor::Health::Good && won.headline == "Goal reached."
            && won.sentence == "'pong_validation' passed at the last update.",
        "a run that ended on a passed test reached its goal: " + won.headline + " " + won.sentence);
    // How the return moves says nothing against it: at its best it only varies.
    runtime::RunLog best = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodes = 40;
        record.rewards.episodeReturnMean = update % 2 == 0 ? 10.0 : 9.0;
        record.ppo = {{"approx_kl", 0.01}, {"clip_fraction", update > 20 ? 0.45 : 0.1}};
    });
    best.evaluations = passed.evaluations;
    editor::RunSummary const varied = editor::SummariseEndedRun(editor::RunHealth(best), best, false);
    Check(varied.headline == "Goal reached." && varied.sentence.find("Worth a look: clipped samples.") != std::string::npos,
        "and what the checks found is still said: " + varied.headline + " " + varied.sentence);
    best.evaluations.back().update = 20;
    Check(editor::SummariseEndedRun(editor::RunHealth(best), best, false).headline == "Worth a look: clipped samples.",
        "a test passed ten updates ago is not the end of the run");
    std::optional<editor::GoalStanding> const reached = editor::StandingOnGoal(passed);
    Check(reached && reached->reached && reached->name == "Success" && reached->value == "100 %" && reached->target == "goal 95 %"
            && reached->suite == "pong_validation" && reached->update == 30,
        "the standing on the goal: what is measured, its value and its target");
    Check(!editor::StandingOnGoal(Journal(30, healthy)), "a run that was never tested stands nowhere");
    // The test missed is the one to read, on the condition that is missed.
    passed.evaluations.push_back(Campaign("speed", 30, {"mean_length", "<=", 200.0, 251.5, false}));
    std::optional<editor::GoalStanding> const slow = editor::StandingOnGoal(passed);
    Check(slow && !slow->reached && slow->name == "Mean episode length" && slow->value == "251.5" && slow->target == "goal at most 200",
        "a limit is not to be exceeded: " + (slow ? slow->name + " " + slow->value + " " + slow->target : std::string("none")));
    passed.evaluations.pop_back();
    // The metrics every evaluation has are named as on its page: an episode that ended may have been lost.
    for (auto const& [metric, title] : {std::pair{"success_rate", "Termination rate"}, std::pair{"mean_return", "Return per episode"}})
    {
        runtime::RunLog tested = Journal(30, healthy);
        tested.evaluations.push_back(Campaign("pong_validation", 30, {metric, ">=", 0.95, 0.5, false}));
        std::optional<editor::GoalStanding> const standing = editor::StandingOnGoal(tested);
        Check(standing && standing->name == title, std::string(metric) + " is called " + (standing ? standing->name : std::string("nothing")));
    }
    // A test passed in the first stage of a curriculum is not its end.
    runtime::RunLog stopped = passed;
    for (runtime::UpdateRecord& update : stopped.updates) update.stage = "near";
    Check(editor::SummariseEndedRun(editor::RunHealth(stopped), stopped, false).headline != "Goal reached.",
        "a run stopped before the last stages has not reached its goal");
    Check(editor::SummariseEndedRun(editor::RunHealth(stopped), stopped, false, {{}, true}).headline == "Goal reached.",
        "one that completed its curriculum has");
    // A run told to stop at a suite is over when it passes, in any stage.
    Check(editor::SummariseEndedRun(editor::RunHealth(stopped), stopped, false, {"pong_validation"}).headline == "Goal reached.",
        "and one that was to stop at this suite too");
    // Another suite does not decide, unless the one named was never tested in this run.
    stopped.evaluations.push_back(Campaign("speed", 30, {"mean_length", "<=", 200.0, 251.5, false}));
    std::optional<editor::GoalStanding> const own = editor::StandingOnGoal(stopped, "pong_validation");
    Check(editor::SummariseEndedRun(editor::RunHealth(stopped), stopped, false, {"pong_validation"}).headline == "Goal reached." && own
            && own->suite == "pong_validation" && own->reached,
        "a test missed by another suite does not hide it");
    std::optional<editor::GoalStanding> const any = editor::StandingOnGoal(stopped, "other");
    Check(editor::SummariseEndedRun(editor::RunHealth(stopped), stopped, false, {"other"}).headline == "Goal not reached." && any && any->suite == "speed",
        "a goal of another run leaves every suite to count");
    // The further conditions of the goal count too, and name their metric among several.
    passed.evaluations.back().goal = {{"mean_return", ">=", 5.0, 4.25, false}};
    Check(editor::GoalShortfall(passed) == "'pong_validation' at 4.25 of 5 (mean_return)",
        "a goal condition that does not hold is quoted with its metric: " + editor::GoalShortfall(passed));

    runtime::RunLog limits = Journal(30, healthy);
    limits.evaluations.push_back(Campaign("safety", 30, {"crash.rate", "<=", 0.1, 0.3, false}));
    Check(editor::GoalShortfall(limits) == "'safety' at 30 %, over the limit of 10 %",
        "a limit exceeded reads as one: " + editor::GoalShortfall(limits));
    auto const shortOf = [&](runtime::EvaluationGate const& condition, std::string const& expected, std::string const& what) {
        limits.evaluations.back().gates = {condition};
        std::string const said = editor::GoalShortfall(limits);
        Check(said == expected, what + ": " + said);
    };
    // A value short of its threshold never reads as reaching it, and a whole number has no ".0".
    shortOf({"success.rate", ">=", 0.95, 0.946, false}, "'safety' at 94.6 % of 95 %",
        "a near miss never reads as reached");
    shortOf({"success.rate", ">=", 0.95, 0.9496, false}, "'safety' at 94.96 % of 95 %",
        "nor when one decimal would round it to the threshold");
    shortOf({"success.rate", ">=", 0.95, 0.949999, false}, "'safety' at 94.9 % of 95 %",
        "a value a hair under is cut, not rounded up to its threshold");
    shortOf({"crash.rate", "<=", 0.1, 0.100001, false}, "'safety' at 10.1 %, over the limit of 10 %",
        "a value a hair over its limit is not shown at the limit");
    shortOf({"success.rate", ">=", 0.995, 0.4, false}, "'safety' at 40 % of 99.5 %",
        "a threshold keeps the decimals it has");
    shortOf({"success.rate", ">=", 0.95, std::numeric_limits<double>::quiet_NaN(), false}, "'safety' at n/a of 95 %",
        "a metric that never applied is not a number to show");
    // Large values are written whole, never with an exponent.
    shortOf({"mean_length", ">=", 1e9, 12.5, false}, "'safety' at 12.5 of 1000000000",
        "a large threshold has no exponent");
    shortOf({"score.mean", ">=", 25000.0, 12345.678, false}, "'safety' at 12346 of 25000",
        "a large value has no exponent");
    shortOf({"score.mean", ">=", 12000.0, 11999.6, false}, "'safety' at 11999.6 of 12000",
        "nor is it rounded to its threshold");
    shortOf({"score.mean", ">=", 0.002, 0.00123456, false}, "'safety' at 0.001235 of 0.002",
        "a small value keeps its digits");
    shortOf({"success.rate", ">=", 1.5, 0.4, false}, "'safety' at 0.4 of 1.5",
        "a threshold no rate can reach is shown as it was written, not as a percentage");

    // The goal is said first whenever it is missed: what the checks found follows it, and the cards keep the detail.
    runtime::RunLog troubled = Journal(30, [](std::size_t update, runtime::UpdateRecord& record) {
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.ppo = {{"approx_kl", 0.01}, {"clip_fraction", 0.45}};
    });
    troubled.evaluations = log.evaluations;
    editor::RunSummary const diagnosed = editor::SummariseEndedRun(editor::RunHealth(troubled), troubled, true);
    Check(editor::SummariseRun(editor::RunHealth(troubled)).headline == "Worth a look: clipped samples."
            && diagnosed.health == editor::Health::Watch && diagnosed.headline == "Goal not reached."
            && diagnosed.sentence == "'pong_validation' at 40 % of 100 %. Worth a look: clipped samples.",
        "a card worth a look follows the goal, it does not replace it: " + diagnosed.headline + " " + diagnosed.sentence);
    // A run too short to show a trend missed its goal all the same.
    runtime::RunLog brief = Journal(4, healthy);
    brief.evaluations.push_back(Campaign("pong_validation", 4, {"success.rate", ">=", 0.95, 0.0, false}));
    editor::RunSummary const early = editor::SummariseEndedRun(editor::RunHealth(brief), brief, false);
    Check(editor::SummariseRun(editor::RunHealth(brief)).headline == "Too early to say." && early.headline == "Goal not reached."
            && early.health == editor::Health::Watch
            && early.sentence == "'pong_validation' at 0 % of 95 %. Needs about 15 updates to show a trend.",
        "a short run that missed its goal says so first: " + early.headline + " " + early.sentence);
}

int main()
{
    GoalNotReached();
    HealthyRun();
    ProblemRun();
    NoiseIsNotAWarning();
    NoiseIsNotARise();
    OneVerdictOnTheReturn();
    EdgeCases();
    Summaries();
    ReturnsOfAnotherScaleAreNoTrend();
    RehearsalsAreLeftOut();
    AStageLeftIsNotJudged();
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
