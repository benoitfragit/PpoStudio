// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/sac_run_tests.cpp
 * @brief The journal of a SAC run: its cards and questions (no verdict of PPO), the temperature held at one
 *        end, action values beyond what the rewards add up to, the assistant and the report.
 */
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/editor/run_report.hpp"

#include <algorithm>
#include <iostream>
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

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief A SAC journal: rewards of at most 1 a step, gamma 0.9, so that action values reach about 10. */
runtime::RunLog Journal(std::size_t updates, double temperature, double actionValueSlope)
{
    runtime::RunLog log;
    log.header.task = "tanks";
    log.header.channels = {{"Error", "Error", 1.0}};
    log.header.settings = {{"gamma", 0.9}, {"random_steps", 1000.0}, {"temperature", 1.0}};
    for (std::size_t update = 1; update <= updates; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.rewards.steps = 256;
        record.rewards.episodes = 3;
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.rewards.analyzed = true;
        runtime::ChannelSummary channel;
        channel.stepMinimum = -1.0;
        channel.stepMaximum = 1.0;
        record.rewards.channels = {channel};
        // A learner of PPO never journals these two together with a temperature: they must stay unread.
        record.ppo = {{"temperature", temperature}, {"entropy", 0.2}, {"actor_loss", -1.0}, {"critic_loss", 0.1},
            {"action_value_mean", actionValueSlope * static_cast<double>(update)}, {"approx_kl", 0.5},
            {"clip_fraction", 0.9}, {"explained_variance", -1.0}};
        log.updates.push_back(record);
    }
    return log;
}

editor::HealthCard const* Card(std::vector<editor::HealthCard> const& cards, std::string const& metric)
{
    for (editor::HealthCard const& card : cards)
    {
        if (card.metric == metric) return &card;
    }
    return nullptr;
}

void Healthy()
{
    auto const log = Journal(30, 0.1, 0.1);
    auto const cards = editor::RunHealth(log);
    Check(Card(cards, "approx_kl") == nullptr && Card(cards, "clip_fraction") == nullptr
            && Card(cards, "explained_variance") == nullptr,
        "no verdict of PPO on a SAC run");
    auto const* const temperature = Card(cards, "temperature");
    auto const* const values = Card(cards, "action_value_mean");
    Check(temperature != nullptr && temperature->health == editor::Health::Good, "a temperature in range is good");
    Check(values != nullptr && values->health == editor::Health::Good, "action values within the rewards are good");
    Check(editor::OverallHealth(cards) == editor::Health::Good, "a healthy SAC run is good overall");
    auto const questions = editor::LearningQuestions(log);
    Check(questions.size() == 2 && Contains(questions[0].question, "exploring") && Contains(questions[1].question, "critics"),
        "two questions: exploration and the critics");
}

void StillFillingItsMemory()
{
    auto log = Journal(30, 0.1, 0.0);
    for (runtime::UpdateRecord& update : log.updates)
        for (auto& [name, value] : update.ppo)
            if (name == "critic_loss") value = 0.0;
    auto const cards = editor::RunHealth(log);
    auto const summary = editor::SummariseRun(cards);
    Check(editor::LearningQuestions(log).empty(), "and there is nothing to judge yet");
    Check(cards.size() == 1 && cards.front().tooEarly && summary.health == editor::Health::Unknown
            && Contains(summary.headline, "Too early") && Contains(summary.sentence, "does not learn yet"),
        "a rising return before any gradient step is not a healthy learning: " + summary.headline + " " + summary.sentence);
}

void FallingWithoutThePolicyCard()
{
    auto log = Journal(60, 0.1, 0.1);
    for (runtime::UpdateRecord& update : log.updates)
    {
        update.rewards.episodeReturnMean = -static_cast<double>(update.update);
        update.ppo = {{"temperature", 0.1}, {"critic_loss", 0.1}, {"action_value_mean", 0.1}};
    }
    auto const cards = editor::RunHealth(log);
    Check(Contains(cards.front().message, "Falling") && !Contains(cards.front().message, "policy change"),
        "no card is named that SAC does not have: " + cards.front().message);
}

void Problems()
{
    auto const gone = editor::RunHealth(Journal(30, 1e-5, 0.1));
    Check(Card(gone, "temperature")->health == editor::Health::Watch, "a temperature that vanished is worth a look");
    auto const huge = editor::RunHealth(Journal(30, 500.0, 0.1));
    Check(Card(huge, "temperature")->health == editor::Health::Watch, "a temperature that outweighs the rewards too");
    auto fixed = Journal(30, 1e-5, 0.1);
    fixed.header.settings.back().second = 0.0;
    Check(Card(editor::RunHealth(fixed), "temperature")->health == editor::Health::Good, "a fixed temperature is a choice");

    // gamma 0.9 and rewards of at most 1: about 10 can be reached; 30 updates of 10 each go far beyond.
    auto const away = Journal(30, 0.1, 10.0);
    auto const cards = editor::RunHealth(away);
    auto const* const values = Card(cards, "action_value_mean");
    Check(values != nullptr && values->health == editor::Health::Problem && Contains(values->message, "diverge"),
        "action values growing beyond the rewards are a problem");
    auto const questions = editor::LearningQuestions(away);
    Check(questions.back().setting == "critic_learning_rate", "with the setting to change");
    auto unmeasured = away;
    for (auto& update : unmeasured.updates) update.rewards.analyzed = false;
    Check(Card(editor::RunHealth(unmeasured), "action_value_mean")->health == editor::Health::Unknown,
        "without reward statistics nothing is judged");
}

void AssistantAndReport()
{
    auto const log = Journal(30, 0.1, 0.1);
    auto const cards = editor::RunHealth(log);
    auto const findings = editor::LearningAssistant(log, cards, editor::LearningQuestions(log));
    Check(std::none_of(findings.begin(), findings.end(), [](std::string const& finding) {
        return Contains(finding, "entropy") || Contains(finding, "KL") || Contains(finding, "clip");
    }),
        "the assistant gives no lead of PPO");
    std::string const html = editor::RunReportHtml(log, {});
    Check(Contains(html, "A SAC run") && Contains(html, "Temperature") && Contains(html, "Critic loss"),
        "the report tells what SAC does and charts its statistics");
    Check(!Contains(html, "Is the policy changing at a safe pace?"), "without the question of the KL");
    for (char const* name : {"temperature", "entropy", "actor_loss", "critic_loss", "action_value_mean"})
        Check(editor::FindHelp(name) != nullptr, std::string("help for ") + name);
}

} // namespace

int main()
{
    Healthy();
    StillFillingItsMemory();
    FallingWithoutThePolicyCard();
    Problems();
    AssistantAndReport();
    return failures == 0 ? 0 : 1;
}
