// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The HTML report of a run journal: sections, escaping, golden bytes whatever the
 *        locale, isolated points, non-finite values, team journals, optional sections and the
 *        reduction of long curves.
 */
#include "ppokit/editor/run_report.hpp"

#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_health.hpp"

#include <cctype>
#include <clocale>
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

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

std::size_t CountOf(std::string const& text, std::string const& part)
{
    std::size_t count = 0;
    for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + part.size()))
    {
        ++count;
    }
    return count;
}

/** @brief A journal of `updates` updates with two channels, PPO statistics and, optionally, timings. */
runtime::RunLog Journal(std::size_t updates, bool timing)
{
    runtime::RunLog log;
    log.header.task = "reach";
    log.header.channels = {{"progress", "Progress", 1.0}, {"evil", "<script>alert(1)</script>", 2.0}};
    log.header.settings = {{"target_kl", 0.02}};
    for (std::size_t update = 1; update <= updates; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.elapsedSeconds = 2.0 * static_cast<double>(update);
        record.rewards.steps = 100;
        record.rewards.episodes = update % 4 == 0 ? 0 : 2;
        record.rewards.episodeReturnMean = static_cast<double>(update);
        record.rewards.channels.resize(2);
        record.rewards.channels[0].episodeMean = 0.5 * static_cast<double>(update);
        record.rewards.channels[1].episodeMean = -1.0;
        record.ppo = {{"approx_kl", 0.01}, {"clip_fraction", 0.1}, {"entropy", 1.0 / static_cast<double>(update)},
            {"explained_variance", 0.6}, {"value_loss", 3.0}, {"actor_kl_skips", 0.0}};
        if (timing)
        {
            record.timing = {{"decide_seconds", 0.2}, {"environment_seconds", 0.5}, {"record_seconds", 0.1},
                {"collection_seconds", 0.9}, {"update_seconds", 0.3}, {"environment_steps_per_second", 83.0}};
        }
        record.stage = update <= updates / 2 ? "easy" : "hard";
        log.updates.push_back(record);
    }
    runtime::EvaluationRecord evaluation;
    evaluation.update = updates;
    evaluation.suite = "campaign";
    evaluation.episodes = 6;
    evaluation.passed = true;
    evaluation.promoted = true;
    evaluation.metrics = {{"reached.rate", 0.83}};
    evaluation.gates = {{"reached.rate", ">=", 0.5, 0.83, true}};
    log.evaluations.push_back(evaluation);
    return log;
}

void SectionsInOrder()
{
    editor::RunReportOptions options;
    options.projectName = "reach_project";
    std::string const html = editor::RunReportHtml(Journal(30, true), options);
    Check(html.rfind("<!DOCTYPE html>", 0) == 0, "the report is an HTML document");
    Check(Contains(html, "reach_project") && Contains(html, "<strong>reach</strong>"), "the header names project and task");
    Check(Contains(html, "<dd>30</dd>") && Contains(html, "<dd>3000</dd>") && Contains(html, "<dd>46</dd>"),
        "the header gives updates, steps and episodes");
    Check(Contains(html, "<dd>1 min</dd>"), "the header gives the training time");
    std::size_t const verdict = html.find("id=\"verdict\"");
    std::size_t const curves = html.find("id=\"curves\"");
    std::size_t const time = html.find("id=\"time\"");
    std::size_t const evaluations = html.find("id=\"evaluations\"");
    std::size_t const footer = html.find("<footer>");
    Check(verdict != std::string::npos && verdict < curves && curves < time && time < evaluations
            && evaluations < footer,
        "verdict, curves, time, evaluations and footer come in order");
    Check(Contains(html, "Going well.") && Contains(html, "Return per episode") && Contains(html, "Critic fit"),
        "the verdict shows the run headline and the health cards");
    Check(Contains(html, "Is the policy changing at a safe pace?"), "the verdict shows the learning questions");
    Check(Contains(html, "not enough comparable returns per episode in the same update windows")
            && !Contains(html, "raise the exploration"),
        "the report uses the same uncertain exploration diagnostic for sparse returns");
    Check(Contains(html, "Is it still exploring?<span class=\"badge unknown\">Inconclusive</span>"),
        "incomparable evidence after 30 updates is not necessarily an early run");
    Check(Contains(html, "How far an update moved the policy"), "a curve carries its help text");
    Check(Contains(html, "target KL (0.02)"), "the KL chart draws the target");
    Check(CountOf(html, "<svg") == 9, "return, five statistics, two channels and the time bar are drawn");
    Check(Contains(html, "<strong>83</strong>") && Contains(html, "16.7 %") && Contains(html, "Other collection work"),
        "the time section gives the shares and the environment steps per second");
    Check(Contains(html, "promoted to BEST") && Contains(html, "reached.rate &gt;= 0.5 (0.83)"),
        "the evaluation table shows metrics, gates and promotion");
    Check(Contains(html, "<td class=\"num\">16</td><td>hard</td>"), "the stage changes are listed");
    Check(Contains(html, "Generated by ppokit-run report") && Contains(html, editor::PpoStudioVersion()),
        "the footer names the command and the version");
    Check(!Contains(html, "<script") && !Contains(html, "http://") && !Contains(html, "https://"),
        "the report has no script and no external resource");
}

void TextIsEscaped()
{
    editor::RunReportOptions options;
    options.projectName = "a & \"b\"";
    std::string const html = editor::RunReportHtml(Journal(12, true), options);
    Check(Contains(html, "&lt;script&gt;alert(1)&lt;/script&gt;"), "a channel name is escaped");
    Check(Contains(html, "a &amp; &quot;b&quot;"), "the project name is escaped");
    Check(editor::EscapeHtml("<a href='x'>&</a>") == "&lt;a href=&#39;x&#39;&gt;&amp;&lt;/a&gt;", "five characters are escaped");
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

/** @brief The text between the first `open` at or after `from` and the `close` that follows it, both included. */
std::string Slice(std::string const& text, std::string const& open, std::string const& close, std::size_t from = 0)
{
    std::size_t const begin = text.find(open, from);
    if (begin == std::string::npos)
    {
        return {};
    }
    std::size_t const end = text.find(close, begin);
    return end == std::string::npos ? std::string() : text.substr(begin, end + close.size() - begin);
}

/** @brief Feed each counterexample to the Studio model and the exported verdict. */
void DiagnosticCorpus()
{
    using editor::Health;
    auto const check = [](runtime::RunLog const& log, std::string const& name, Health health,
                           std::string const& badge, std::string const& advice) {
        auto const questions = editor::LearningQuestions(log);
        Check(questions.size() == 1, name + ": one Learning question");
        if (questions.size() != 1)
        {
            return;
        }
        auto const& question = questions.front();
        Check(question.health == health && Contains(question.verdict, advice)
                && !Contains(question.verdict, "Yes") && question.setting.empty(),
            name + ": Studio verdict: " + question.verdict);
        auto const html = editor::RunReportHtml(log);
        if (health == Health::Unknown)
        {
            bool const young = badge == "Too early";
            Check(question.tooEarly == young && !question.figures.empty()
                    && Contains(question.figures.front().text, "too early") == young
                    && (young || !Contains(html, "too early for a trend")),
                name + ": figure and verdict agree about missing evidence");
        }
        auto const card = Slice(html, "<h3>" + editor::EscapeHtml(question.question), "</div>");
        Check(Contains(card, ">" + badge + "</span>") && Contains(card, editor::EscapeHtml(question.verdict))
                && !Contains(card, "Setting to change"),
            name + ": same evidence and advice in the report");
    };

    runtime::RunLog log;
    for (std::size_t i = 1; i <= 15; ++i)
    {
        runtime::UpdateRecord update;
        update.update = i;
        update.rewards.episodes = 3;
        update.ppo = {{"entropy", 0.0}};
        log.updates.push_back(update);
    }
    check(log, "zero entropy without action type", Health::Unknown, "Inconclusive", "action");
    for (auto& update : log.updates)
    {
        update.ppo.emplace_back("action_std_mean", 0.0);
    }
    check(log, "one legal action", Health::Unknown, "Inconclusive", "legal actions");
    auto emptyActor = log;
    emptyActor.updates.back().ppo.emplace_back("learnable_rows", 0.0);
    check(emptyActor, "no actor sample", Health::Unknown, "Inconclusive", "comparable");
    auto gaussian = log;
    for (auto& update : gaussian.updates)
    {
        // A Gaussian with this positive deviation has zero differential entropy.
        update.ppo.back().second = 1.0 / std::sqrt(2.0 * std::acos(-1.0) * std::exp(1.0));
    }
    check(gaussian, "Gaussian entropy zero", Health::Unknown, "Inconclusive", "action deviation");
    for (auto& update : log.updates)
    {
        update.ppo.front().second = update.update <= 5 ? 0.0 : 1e-10;
    }
    check(log, "tiny relative rise", Health::Unknown, "Inconclusive", "legal actions");
    for (auto& update : log.updates)
    {
        update.ppo.front().second = 0.6;
    }
    check(log, "sustained entropy", Health::Unknown, "Inconclusive", "sampled actions");
    auto falling = log;
    for (auto& update : falling.updates)
    {
        update.ppo = {{"entropy", update.update <= 5 ? 0.6 : 0.0}};
        update.rewards.episodeReturnMean = static_cast<double>(update.update);
    }
    check(falling, "zero entropy despite rising returns", Health::Unknown, "Inconclusive", "legal actions");
    for (auto& update : falling.updates)
    {
        update.ppo.front().second = update.update <= 5 ? 0.6 : 0.001;
        update.rewards.episodeReturnMean = 1.0;
    }
    check(falling, "entropy drop with flat returns", Health::Watch, "Worth a look", "legal actions");
    falling.updates.back().rewards.episodes = 0;
    check(falling, "entropy drop without comparable returns", Health::Unknown, "Inconclusive", "comparable");

    auto resumed = log;
    resumed.updates.resize(5);
    for (auto& update : resumed.updates)
        update.update += 199;
    auto const summary = editor::SummariseRun(editor::RunHealth(resumed));
    auto const card = Slice(editor::RunReportHtml(resumed), "<h3>Return per episode", "</div>");
    Check(summary.headline == "Inconclusive." && Contains(summary.sentence, "journal"),
        "a short resumed journal lacks history even when all updates have episodes");
    Check(Contains(card, "Inconclusive") && Contains(card, "(inconclusive trend)") && !Contains(card, "no trend yet"),
        "an inconclusive return card does not imply a young run");
    log.updates[7].stage = "other";
    check(log, "change between windows", Health::Unknown, "Inconclusive", "comparable");
    log.updates[7].stage.clear();
    auto sparse = log;
    for (auto& update : sparse.updates)
    {
        update.rewards.episodes = update.update == 15 ? 3 : 0;
    }
    Check(editor::SummariseRun(editor::RunHealth(sparse)).headline == "Inconclusive."
            && Contains(editor::RunReportHtml(sparse), "Return per episode<span class=\"badge unknown\">Inconclusive"),
        "sparse returns after fifteen updates do not imply a young run");
    log.updates.resize(14);
    check(log, "fourteen updates", Health::Unknown, "Too early", "15 updates");
    Check(editor::SummariseRun(editor::RunHealth(log)).headline == "Too early to say."
            && Contains(editor::RunReportHtml(log), "Return per episode<span class=\"badge unknown\">Too early"),
        "a partial first window cannot establish a return trend");
    log.updates.resize(4);
    check(log, "four updates", Health::Unknown, "Too early", "15 updates");
    for (auto& update : log.updates)
    {
        // A constant offset of ten leaves explained variance at one.
        update.ppo = {{"explained_variance", 1.0}, {"value_loss", 50.0}};
    }
    check(log, "biased critic", Health::Good, "Good", "offset");
}

/** @brief A journal of three updates with one statistic and a timing: small enough to check by hand. */
runtime::RunLog SmallJournal()
{
    runtime::RunLog log;
    log.header.task = "small";
    for (std::size_t update = 1; update <= 3; ++update)
    {
        runtime::UpdateRecord record;
        record.update = update;
        record.elapsedSeconds = 1.5 * static_cast<double>(update);
        record.rewards.steps = 64;
        record.rewards.episodes = 1;
        record.rewards.episodeReturnMean = 0.25 * static_cast<double>(update * update);
        record.ppo = {{"entropy", 1.0 / static_cast<double>(update)}};
        record.timing = {{"decide_seconds", 0.125}, {"environment_seconds", 0.25}, {"record_seconds", 0.125},
            {"collection_seconds", 0.5}, {"update_seconds", 0.5}, {"environment_steps_per_second", 64.0}};
        log.updates.push_back(record);
    }
    return log;
}

/**
 * @brief The bytes of a report are fixed: a chart and the time table against golden text
 *        worked out by hand (x from 72 to 704, y from 184 down to 14), and the same bytes
 *        under a locale whose decimal separator is a comma.
 */
void Deterministic()
{
    std::string const html = editor::RunReportHtml(SmallJournal());
    // Returns 0.25, 1, 2.25 at updates 1, 2, 3: y = 184 - (value - 0.25) / 2 * 170.
    std::string const chart = Slice(html, "<svg", "</svg>");
    Check(chart == "<svg viewBox=\"0 0 720.0 220.0\" role=\"img\" aria-label=\"Return per episode by update\">"
                   "<path class=\"axis\" d=\"M72.0 14.0 L72.0 184.0 L704.0 184.0\"/>"
                   "<text x=\"66.0\" y=\"18.0\" text-anchor=\"end\">2.25</text>"
                   "<text x=\"66.0\" y=\"188.0\" text-anchor=\"end\">0.25</text>"
                   "<text x=\"72.0\" y=\"202.0\" text-anchor=\"start\">update 1</text>"
                   "<text x=\"704.0\" y=\"202.0\" text-anchor=\"end\">update 3</text>"
                   "<path class=\"curve\" d=\"M72.0 184.0 L388.0 120.2 L704.0 14.0\"/></svg>",
        "the return chart is the expected SVG: " + chart);
    Check(Contains(html, "<p class=\"muted\">Last 2.25 (update 3) &middot; min 0.25 (update 1) &middot; max 2.25 (update 3)</p>"),
        "the line under a chart gives last, minimum and maximum");
    Check(Contains(html, "<td class=\"num\">0.375 s</td><td class=\"num\">12.5 %</td>")
            && Contains(html, "<td class=\"num\">1.5 s</td><td class=\"num\">50.0 %</td>")
            && Contains(html, "<strong>64</strong>"),
        "the time table gives seconds, shares and the rate");

    // printf would write "2,25" under such a locale; the report must not.
    char const* const commaLocales[] = {"de_DE.UTF-8", "fr_FR.UTF-8", "de_DE", "fr_FR", "German", "French"};
    std::string const before = std::setlocale(LC_NUMERIC, nullptr);
    for (char const* const name : commaLocales)
    {
        if (std::setlocale(LC_NUMERIC, name) != nullptr)
        {
            std::string const localized = editor::RunReportHtml(SmallJournal());
            Check(localized == html, std::string("the report is the same bytes under the locale ") + name);
            break;
        }
    }
    std::setlocale(LC_NUMERIC, before.c_str());
}

/** @brief A point between two gaps is drawn as a dot: a path of one point shows nothing. */
void IsolatedPoints()
{
    std::string const single = editor::RunReportHtml(Journal(1, true));
    std::string const chart = Slice(single, "<svg", "</svg>");
    Check(CountOf(chart, "<circle class=\"point\"") == 1 && !Contains(chart, "class=\"curve\""),
        "a journal of one update draws its point as a dot: " + chart);
    Check(Contains(chart, "cx=\"388.0\""), "the dot of a single update sits in the middle of the chart");

    // Episodes end every other update: every return is alone between two gaps.
    runtime::RunLog gaps = Journal(9, false);
    for (runtime::UpdateRecord& record : gaps.updates)
    {
        record.rewards.episodes = record.update % 2 == 1 ? 2 : 0;
    }
    std::string const returns = Slice(editor::RunReportHtml(gaps), "<svg", "</svg>");
    Check(CountOf(returns, "<circle class=\"point\"") == 5 && !Contains(returns, "class=\"curve\""),
        "returns every other update are five dots: " + returns);

    // A run of points keeps its line; only the lone one gets a dot.
    runtime::RunLog mixed = Journal(9, false);
    for (runtime::UpdateRecord& record : mixed.updates)
    {
        record.rewards.episodes = record.update == 7 || record.update == 9 ? 0 : 2;
    }
    std::string const both = Slice(editor::RunReportHtml(mixed), "<svg", "</svg>");
    Check(CountOf(both, "<circle class=\"point\"") == 1 && CountOf(both, "class=\"curve\"") == 1
            && CountOf(Slice(both, "class=\"curve\"", "/>"), "M") == 1,
        "six points in a row are one line, the eighth a dot: " + both);
}

/** @brief Statistics that are not finite never reach the text as "nan" or "inf". */
void NoRawNonFiniteText()
{
    runtime::RunLog log = Journal(30, true);
    double const nan = std::numeric_limits<double>::quiet_NaN();
    double const infinity = std::numeric_limits<double>::infinity();
    for (runtime::UpdateRecord& record : log.updates)
    {
        if (record.update > 26)
        {
            record.ppo = {{"approx_kl", nan}, {"clip_fraction", nan}, {"entropy", nan}, {"explained_variance", nan},
                {"value_loss", infinity}, {"actor_kl_skips", nan}};
            record.rewards.episodeReturnMean = nan;
            record.rewards.channels[0].episodeMean = -infinity;
            record.timing[1].second = nan;
        }
    }
    log.evaluations[0].metrics[0].second = nan;
    log.evaluations[0].gates[0].value = infinity;
    std::string const html = editor::RunReportHtml(log);
    std::string const body = html.substr(html.find("<body>"));
    Check(!HasWord(body, "nan") && !HasWord(body, "inf") && !HasWord(body, "NaN") && !HasWord(body, "Infinity"),
        "a report of a diverged run has no raw nan nor inf");
    Check(Contains(body, "Approximate KL: not a number") && Contains(body, "Numerical stability"),
        "a diverged statistic reads as not a number, and the run as diverged");
    Check(Contains(body, "reached.rate = n/a"), "a metric that is not finite reads n/a");
}

void DqnHasNoCritic()
{
    auto log = Journal(editor::TrendDistance + editor::HealthWindow, false);
    auto const critic = [&log] {
        for (auto const& card : editor::RunHealth(log))
            if (card.metric == "explained_variance") return true;
        for (auto const& question : editor::LearningQuestions(log))
            if (Contains(question.question, "critic")) return true;
        return false;
    };
    for (auto& update : log.updates)
        update.ppo = {{"value_loss", 0.1}, {"explained_variance", -0.5}};
    Check(critic(), "the critic of a PPO run is judged");
    for (auto& update : log.updates)
        update.ppo.push_back({"exploration", 0.02});
    Check(!critic(), "a DQN run has no critic to judge");
}

void CriticInvestigation()
{
    auto log = Journal(editor::TrendDistance + editor::HealthWindow, false);
    for (auto& update : log.updates)
    {
        update.stage = "steady";
        update.rewards.episodes = 8;
        update.rewards.episodeReturnMean = update.update <= editor::HealthWindow ? 10.0 : 1.0;
        update.ppo = {{"explained_variance", -0.5}};
    }
    auto const last = log.updates.back().update;
    runtime::BlockProbe block;
    block.block = "<hidden>";
    block.type = "dense tanh";
    block.samples = 100;
    block.hasGradient = true;
    block.gradientNorm = 1.0;
    block.minimum = -1.0;
    block.maximum = 1.0;
    block.deviation = 0.9;
    block.saturatedShare = 0.8;
    auto const absent = [](runtime::RunLog const& candidate, std::string const& reason) {
        Check(!Contains(editor::RunReportHtml(candidate), "Investigating a return drop"), reason);
    };
    absent(log, "no probes");
    log.probes.push_back({last, "actor", {block}});
    absent(log, "actor remarks do not describe the critic");
    log.probes.push_back({last, "critic", {block}});
    auto const html = editor::RunReportHtml(log);
    Check(Contains(html, "Investigating a return drop") && Contains(html, "Critic probe at update 15")
            && Contains(html, "80 %") && Contains(html, "&lt;hidden&gt;") && !Contains(html, "<hidden>")
            && Contains(html, "does not establish a cause"),
        "falling return, poor fit and an escaped critic observation with its update and limits");

    auto changed = log;
    // A periodic probe can precede the stop. Keep the actual probe date in the heading.
    changed.probes.back().update = last - 3;
    Check(Contains(editor::RunReportHtml(changed), "Critic probe at update 12</h3>"),
        "a periodic critic measurement survives three unprobed updates");
    changed.probes.back().update = last - (editor::HealthWindow - 1);
    Check(Contains(editor::RunReportHtml(changed), "Critic probe at update 11</h3>"),
        "the first update of the recent window is included");
    changed.probes.back().update = last - editor::HealthWindow;
    absent(changed, "probe just outside the recent window");
    changed.probes.back().update = last + 1;
    absent(changed, "future probe");
    changed = log;
    changed.probes.back().blocks.front().mean = std::numeric_limits<double>::quiet_NaN();
    absent(changed, "incomplete probe");
    changed = log;
    changed.updates[2].update += 1;
    absent(changed, "gap in the comparison");
    changed = log;
    changed.updates.insert(changed.updates.begin(), log.updates.front());
    absent(changed, "duplicate at the comparison boundary");
    changed = log;
    changed.probes.back().blocks.front().samples = 0;
    absent(changed, "unsampled block");
    changed = log;
    changed.updates.front().stage = "easier";
    absent(changed, "curriculum change");
    changed = log;
    changed.weightChanges.push_back({last, {1, 2}, {2, 1}});
    absent(changed, "reward weight change");
    changed.weightChanges.front().fromUpdate = log.updates.front().update;
    absent(changed, "reward weight change at the comparison boundary");
    changed = log;
    changed.updates.back().ppo.clear();
    absent(changed, "stale fit");
    changed = log;
    changed.updates.back().rewards.episodes = 0;
    absent(changed, "incomplete return history");
    changed = log;
    changed.updates.back().ppo.front().second = std::numeric_limits<double>::quiet_NaN();
    absent(changed, "invalid fit");
    changed = log;
    changed.updates.back().ppo.front().second = -std::numeric_limits<double>::max();
    changed.updates[changed.updates.size() - 2].ppo.front().second = -std::numeric_limits<double>::max();
    absent(changed, "overflowing fit window");
    changed = log;
    changed.probes.back().blocks.front().saturatedShare = 0.0;
    absent(changed, "no critic remark");
    changed = log;
    for (auto& update : changed.updates)
    {
        update.ppo.front().second = 0.5;
    }
    absent(changed, "healthy fit");
    for (auto& update : log.updates)
    {
        update.rewards.episodeReturnMean = 1.0;
    }
    absent(log, "flat return");
}

/**
 * @brief A team (MAPPO) journal counts one step per agent: the header says agent steps, and
 *        the speed is the journal's rate (environments), not the agent steps over the time.
 */
void TeamJournal()
{
    constexpr std::size_t agents = 3;
    runtime::RunLog log = Journal(30, true);
    for (runtime::UpdateRecord& record : log.updates)
    {
        record.rewards.steps *= agents;
        record.ppo.emplace_back("learnable_rows", 300.0);
        record.ppo.emplace_back("critic_rows", 300.0);
    }
    std::string const html = editor::RunReportHtml(log);
    Check(Contains(html, "<dt>Agent steps</dt><dd>9000</dd>") && !Contains(html, "<dt>Environment steps</dt>"),
        "a team journal counts agent steps and says so");
    Check(Contains(html, "<strong>83</strong>") && !Contains(html, "<strong>250</strong>"),
        "the speed of a team run is in steps of the environments");

    // The rate is weighted by time: 100 steps/s during 1 s and 400 steps/s during 3 s make 325.
    runtime::RunLog uneven = Journal(2, true);
    uneven.updates[0].timing = {{"collection_seconds", 0.75}, {"update_seconds", 0.25}, {"environment_steps_per_second", 100.0}};
    uneven.updates[1].timing = {{"collection_seconds", 2.5}, {"update_seconds", 0.5}, {"environment_steps_per_second", 400.0}};
    Check(Contains(editor::RunReportHtml(uneven), "<strong>325</strong>"), "the rate of a run weights each update by its time");
    Check(Contains(editor::RunReportHtml(Journal(30, true)), "<dt>Environment steps</dt><dd>3000</dd>"),
        "a single-agent journal counts environment steps");
}

void OptionalSections()
{
    runtime::RunLog log = Journal(20, false);
    log.evaluations.clear();
    for (runtime::UpdateRecord& record : log.updates)
    {
        record.stage.clear();
    }
    std::string const html = editor::RunReportHtml(log);
    Check(!Contains(html, "id=\"time\""), "a journal without timing has no time section");
    Check(!Contains(html, "id=\"evaluations\""), "a journal without evaluation nor stage has no evaluation section");
    Check(Contains(html, "<title>Training report: reach</title>"), "without a project name the task titles the page");

    runtime::RunLog empty;
    empty.header.task = "fresh";
    std::string const started = editor::RunReportHtml(empty);
    Check(Contains(started, "no update yet") && !Contains(started, "id=\"curves\""), "a journal without updates says so");
    Check(Contains(started, "Too early to say."), "a journal without updates is too early to judge");
}

/**
 * @brief The report of a run that ended short of its test says so, as Progress does in the
 *        Studio; made while the run trains, it keeps the verdict of its checks.
 */
void EndedShortOfItsGoal()
{
    runtime::RunLog log = Journal(30, true);
    log.evaluations.back().passed = false;
    log.evaluations.back().gates = {{"reached.rate", ">=", 0.95, 0.16, false}};
    editor::RunReportOptions options;
    std::string const training = Slice(editor::RunReportHtml(log, options), "<section id=\"verdict\">", "<p class=\"muted\">");
    Check(Contains(training, "Going well.") && !Contains(training, "Goal not reached"),
        "while the run trains, a test not passed yet is no verdict: " + training);
    options.ended = true;
    std::string const ended = Slice(editor::RunReportHtml(log, options), "<section id=\"verdict\">", "<p class=\"muted\">");
    auto const cards = editor::RunHealth(log);
    editor::RunSummary const summary = editor::SummariseEndedRun(cards, log,
        !editor::LearningAssistant(log, cards, editor::LearningQuestions(log)).empty());
    Check(summary.headline == "Goal not reached." && Contains(ended, "class=\"card watch\"")
            && Contains(ended, "Goal not reached.") && Contains(ended, editor::EscapeHtml(summary.sentence))
            && Contains(ended, "at 16 % of 95 %") && !Contains(ended, "Going well."),
        "once ended, the report gives the summary Progress gives: " + ended);
    log.evaluations.back().passed = true;
    log.evaluations.back().gates = {{"reached.rate", ">=", 0.5, 0.83, true}};
    Check(!Contains(editor::RunReportHtml(log, options), "Goal reached."), "a test passed in a stage is not the goal: the curriculum is not finished");
    options.goal.curriculumCompleted = true;
    Check(Contains(editor::RunReportHtml(log, options), "Goal reached."), "an ended run that passed its test reached its goal");
}

void LongCurvesAreReduced()
{
    std::vector<double> values(10000);
    for (std::size_t index = 0; index < values.size(); ++index)
    {
        values[index] = std::sin(static_cast<double>(index));
    }
    values[5000] = 100.0;
    values[7000] = std::numeric_limits<double>::quiet_NaN();
    auto const kept = editor::DownsampleIndices(values, editor::ReportMaxPoints);
    Check(kept.size() <= editor::ReportMaxPoints, "a long curve keeps at most the limit");
    Check(kept.front() == 0 && kept.back() == values.size() - 1, "the first and last points are kept");
    bool increasing = true;
    bool spike = false;
    for (std::size_t index = 0; index < kept.size(); ++index)
    {
        increasing = increasing && (index == 0 || kept[index] > kept[index - 1]);
        spike = spike || kept[index] == 5000;
    }
    Check(increasing, "the kept indices increase");
    Check(spike, "a spike survives the reduction");
    Check(editor::DownsampleIndices(std::vector<double>(5, 1.0), 600).size() == 5, "a short curve is kept whole");

    std::string const html = editor::RunReportHtml(Journal(3000, true));
    std::size_t const curve = html.find("class=\"curve\" d=\"");
    std::size_t const end = html.find('"', curve + 17);
    std::string const path = html.substr(curve, end - curve);
    Check(CountOf(path, "L") + CountOf(path, "M") <= editor::ReportMaxPoints, "a chart draws at most the limit");
}

} // namespace

int main()
{
    SectionsInOrder();
    DiagnosticCorpus();
    TextIsEscaped();
    Deterministic();
    IsolatedPoints();
    NoRawNonFiniteText();
    DqnHasNoCritic();
    CriticInvestigation();
    TeamJournal();
    OptionalSections();
    EndedShortOfItsGoal();
    LongCurvesAreReduced();
    if (failures != 0)
    {
        std::cerr << failures << " run report test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "run report tests passed\n";
    return EXIT_SUCCESS;
}
