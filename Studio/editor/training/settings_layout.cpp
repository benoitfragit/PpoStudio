// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/settings_layout.cpp
 * @brief Layout of a settings object as a form, and the curriculum progress in sentences
 *        (documented in the header).
 */
#include "ppokit/editor/settings_layout.hpp"

#include "ppokit/schema/json_count.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace ppokit::editor {
namespace {
using schema::detail::CountOr;

/** @brief Fields that name a record, by preference. */
constexpr std::string_view NamingFields[] = {"name", "id"};
/** @brief Keyed records must share at least this share of their fields to form a table. */
constexpr double SharedFieldShare = 0.5;
/** @brief Shown for null, an empty text, an empty list and an empty object. */
constexpr char Nothing[] = "-";

bool IsUpper(char character) noexcept { return std::isupper(static_cast<unsigned char>(character)) != 0; }
bool IsLower(char character) noexcept { return std::islower(static_cast<unsigned char>(character)) != 0; }
bool IsDigit(char character) noexcept { return std::isdigit(static_cast<unsigned char>(character)) != 0; }

/** @brief A number as a person writes it: 7000 rather than 7000.0, 0.92 rather than 0.9200000001. */
std::string NumberText(SettingsJson const& value)
{
    if (value.is_number_float())
    {
        double const number = value.get<double>();
        if (!std::isfinite(number))
        {
            return value.dump();
        }
        char text[40];
        std::snprintf(text, sizeof(text), "%.10g", number);
        return text;
    }
    return value.dump();
}

/** @brief True for an array holding only plain values. */
bool IsPlainList(SettingsJson const& value) noexcept
{
    return value.is_array()
        && std::all_of(value.begin(), value.end(), [](SettingsJson const& item) { return IsPlainValue(item); });
}

/** @brief True for a non-empty array of objects. */
bool IsObjectList(SettingsJson const& value) noexcept
{
    return value.is_array() && !value.empty()
        && std::all_of(value.begin(), value.end(), [](SettingsJson const& item) { return item.is_object(); });
}

/** @brief Field keys of the records, in first-appearance order. */
std::vector<std::string> FieldsOf(SettingsJson const& collection)
{
    std::vector<std::string> fields;
    for (SettingsJson const& record : collection)
    {
        for (auto const& member : record.items())
        {
            if (std::find(fields.begin(), fields.end(), member.key()) == fields.end())
            {
                fields.push_back(member.key());
            }
        }
    }
    return fields;
}

/** @brief True when every record has the field. */
bool IsShared(SettingsJson const& collection, std::string const& field)
{
    return std::all_of(collection.begin(), collection.end(),
        [&field](SettingsJson const& record) { return record.contains(field); });
}

/** @brief The fields every record has, in the order of `fields`. */
std::vector<std::string> SharedFields(SettingsJson const& collection, std::vector<std::string> const& fields)
{
    std::vector<std::string> shared;
    for (std::string const& field : fields)
    {
        if (IsShared(collection, field))
        {
            shared.push_back(field);
        }
    }
    return shared;
}

/**
 * @brief Columns of a collection of records: every field when they fit, else the shared ones.
 * @return Nothing when no set of columns suits a table.
 */
std::optional<std::vector<std::string>> ColumnsOf(SettingsJson const& collection)
{
    std::vector<std::string> fields = FieldsOf(collection);
    if (fields.size() <= MaximumRecordColumns)
    {
        return fields;
    }
    std::vector<std::string> shared = SharedFields(collection, fields);
    if (shared.empty() || shared.size() > MaximumRecordColumns)
    {
        return std::nullopt;
    }
    return shared;
}

/** @brief True for an object whose members are objects with mostly the same fields. */
bool IsKeyedRecords(SettingsJson const& value)
{
    if (!value.is_object() || value.size() < 2
        || !std::all_of(value.begin(), value.end(),
            [](SettingsJson const& member) { return member.is_object() && !member.empty(); }))
    {
        return false;
    }
    std::vector<std::string> const fields = FieldsOf(value);
    return static_cast<double>(SharedFields(value, fields).size())
        >= SharedFieldShare * static_cast<double>(fields.size());
}

/** @brief The naming field the first record has, if any. */
std::optional<std::string> NamingField(SettingsJson const& collection)
{
    if (collection.empty())
    {
        return std::nullopt;
    }
    SettingsJson const& first = *collection.begin();
    for (std::string_view const field : NamingFields)
    {
        if (first.is_object() && first.contains(std::string(field)) && first.at(std::string(field)).is_string())
        {
            return std::string(field);
        }
    }
    return std::nullopt;
}

/** @brief "80" for a share of 0.8: the number of a percentage, as the file gives it (92.5 for 0.925). */
std::string PercentNumber(double share)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.10g", share * 100.0);
    return text;
}

/** @brief "80 %" for a share of 0.8. */
std::string Percent(double share)
{
    return PercentNumber(share) + " %";
}

/** @brief "71 %" for a measured share of 0.7097: rounded to a whole percentage. */
std::string RoundedPercent(double share)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%.0f %%", share * 100.0);
    return text;
}

/** @brief "4 h", "30 min" or "45 s". */
std::string Duration(double seconds)
{
    constexpr double SecondsPerMinute = 60.0;
    constexpr double SecondsPerHour = 3600.0;
    char text[48];
    if (seconds >= SecondsPerHour)
    {
        std::snprintf(text, sizeof(text), "%.3g h", seconds / SecondsPerHour);
    }
    else if (seconds >= SecondsPerMinute)
    {
        std::snprintf(text, sizeof(text), "%.3g min", seconds / SecondsPerMinute);
    }
    else
    {
        std::snprintf(text, sizeof(text), "%.3g s", seconds);
    }
    return text;
}

/** @brief A promotion criterion, from a status or from a stage of a plan. */
struct Criterion final
{
    std::string source;
    /** @brief The threshold as a number, and as the file writes it (an evaluation compares a metric with it). */
    double threshold = 1.0;
    std::string thresholdText = "1";
    std::size_t window = 1;
    std::uint64_t updates = 0;
    std::string suite;
    std::string metric;
    bool autoAdvance = true;
    double maximumSeconds = 0.0;
};

/** @brief The criterion a status writes ("criterion"). */
Criterion CriterionOf(SettingsJson const& criterion)
{
    Criterion read;
    read.source = criterion.value("source", std::string());
    read.threshold = criterion.value("threshold", 1.0);
    read.thresholdText = NumberText(criterion.value("threshold", SettingsJson(1.0)));
    read.window = CountOr(criterion, "window", std::size_t{1});
    read.updates = CountOr(criterion, "updates", std::uint64_t{});
    read.suite = criterion.value("suite", std::string());
    read.metric = criterion.value("metric", std::string());
    read.autoAdvance = criterion.value("auto_advance", true);
    read.maximumSeconds = criterion.value("max_seconds", 0.0);
    return read;
}

/** @brief The criterion of a stage of a plan. */
Criterion CriterionOf(runtime::OrchestrationStage const& stage)
{
    Criterion read;
    read.source = "episode";
    if (stage.promotion.source == runtime::PromotionSource::Evaluation)
    {
        read.source = "evaluation";
    }
    else if (stage.promotion.source == runtime::PromotionSource::Updates)
    {
        read.source = "updates";
    }
    read.threshold = stage.promotion.threshold;
    read.thresholdText = NumberText(SettingsJson(stage.promotion.threshold));
    read.window = stage.promotion.window;
    read.updates = stage.promotion.updates;
    read.suite = stage.promotion.suite;
    read.metric = stage.promotion.metric;
    read.autoAdvance = stage.autoAdvance;
    read.maximumSeconds = stage.maximumSeconds;
    return read;
}

/**
 * @brief The rule of a criterion, cut around its numbers.
 * @param last True for the last stage of its curriculum: nothing follows it, passing it completes the curriculum.
 */
PromotionSentence SentenceOf(Criterion const& criterion, bool last)
{
    PromotionSentence sentence;
    std::string const start = last ? "The curriculum is completed" : "Moves on";
    if (criterion.source == "episode")
    {
        sentence.words = {start + " when", "% of", "episodes succeed."};
        sentence.fields = {"threshold", "window"};
        sentence.values = {PercentNumber(criterion.threshold), std::to_string(criterion.window)};
        sentence.percent = true;
    }
    else if (criterion.source == "evaluation")
    {
        std::string const where = criterion.suite.empty() ? "." : " in the '" + criterion.suite + "' evaluation.";
        if (criterion.metric.empty())
        {
            sentence.words = {start + " when the evaluation passes" + where};
        }
        else
        {
            sentence.words = {start + " when " + criterion.metric + " reaches", where.substr(where.front() == ' ' ? 1 : 0)};
            sentence.fields = {"threshold"};
            sentence.values = {criterion.thresholdText};
        }
    }
    else if (criterion.source == "updates")
    {
        sentence.words = {start + " after", "updates."};
        sentence.fields = {"updates"};
        sentence.values = {std::to_string(criterion.updates)};
    }
    if (!criterion.autoAdvance)
    {
        sentence.notes = "Automatic promotion is off: the training stays at this stage.";
    }
    if (criterion.maximumSeconds > 0.0)
    {
        sentence.notes += (sentence.notes.empty() ? "" : " ") + ("Time limit: " + Duration(criterion.maximumSeconds) + ".");
    }
    return sentence;
}

/** @brief The words and the numbers of a sentence, in one text. */
std::string TextOf(PromotionSentence const& sentence)
{
    std::string text;
    for (std::size_t index = 0; index < sentence.words.size(); ++index)
    {
        // A lone full stop closes the sentence without a space before it.
        bool const glued = text.empty() || sentence.words[index] == ".";
        text += (glued ? "" : " ") + sentence.words[index];
        if (index < sentence.values.size())
        {
            text += " " + sentence.values[index];
        }
    }
    if (!sentence.notes.empty())
    {
        text += (text.empty() ? "" : " ") + sentence.notes;
    }
    return text;
}

/**
 * @brief What passes a stage, to end a line that names it: "moves on at 80 %",
 *        "completes after 200 updates" for the last stage, which is not passed yet; a stage
 *        that is never passed "stays here: automatic promotion is off".
 * @param counted True when the line already gives the share of episodes that succeed: the threshold alone is then enough.
 */
std::string GoalOf(Criterion const& criterion, bool last, bool counted)
{
    if (!criterion.autoAdvance)
    {
        return "stays here: automatic promotion is off";
    }
    std::string const start = last ? "completes" : "moves on";
    if (criterion.source == "episode")
    {
        std::string const threshold = Percent(criterion.threshold);
        return counted ? start + " at " + threshold
                       : start + " at " + threshold + " success over " + std::to_string(criterion.window) + " episodes";
    }
    // "Moves on after 200 updates." without its first words and its full stop.
    PromotionSentence sentence = SentenceOf(criterion, last);
    sentence.notes.clear();
    std::string const rule = TextOf(sentence);
    std::size_t const from = last ? std::string("The curriculum is completed").size() : std::string("Moves on").size();
    return rule.size() > from + 1 ? start + rule.substr(from, rule.size() - from - 1) : std::string();
}

} // namespace

std::string FieldCaption(std::string_view key)
{
    std::string caption;
    caption.reserve(key.size() + 4);
    for (std::size_t index = 0; index < key.size(); ++index)
    {
        char const character = key[index];
        if (character == '_' || character == '-')
        {
            if (!caption.empty() && caption.back() != ' ')
            {
                caption += ' ';
            }
            continue;
        }
        char const previous = index > 0 ? key[index - 1] : '\0';
        char const next = index + 1 < key.size() ? key[index + 1] : '\0';
        // A capital starts a word after a small letter or a digit, and at the end of an acronym ("KLLimit").
        bool const startsWord = IsUpper(character)
            && (IsLower(previous) || IsDigit(previous) || (IsUpper(previous) && IsLower(next)));
        if (startsWord && !caption.empty() && caption.back() != ' ')
        {
            caption += ' ';
        }
        // A word that started with a capital is written small; an acronym (a capital not followed
        // by a small letter) keeps its capitals.
        bool const acronym = !IsLower(next);
        caption += (startsWord && !acronym)
            ? static_cast<char>(std::tolower(static_cast<unsigned char>(character))) : character;
    }
    if (!caption.empty())
    {
        caption.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(caption.front())));
    }
    return caption;
}

std::string ShortenText(std::string_view text, std::size_t limit, bool counted)
{
    if (text.size() <= limit)
    {
        return std::string(text);
    }
    // Bytes 10xxxxxx continue a UTF-8 character: the cut moves back to the start of one.
    constexpr unsigned char ContinuationMask = 0xC0;
    constexpr unsigned char ContinuationBits = 0x80;
    std::size_t cut = limit;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & ContinuationMask) == ContinuationBits)
    {
        --cut;
    }
    std::string const shortened = std::string(text.substr(0, cut)) + "...";
    return counted ? shortened + " (" + std::to_string(text.size()) + " characters)" : shortened;
}

bool IsPlainValue(SettingsJson const& value) noexcept
{
    return !value.is_structured();
}

std::string CompactValue(SettingsJson const& value)
{
    if (value.is_null())
    {
        return Nothing;
    }
    if (value.is_boolean())
    {
        return value.get<bool>() ? "yes" : "no";
    }
    if (value.is_number())
    {
        return NumberText(value);
    }
    if (value.is_string())
    {
        std::string const& text = value.get_ref<std::string const&>();
        return text.empty() ? Nothing : text;
    }
    if (value.empty())
    {
        return Nothing;
    }
    if (value.is_array())
    {
        if (!IsPlainList(value))
        {
            return std::to_string(value.size()) + (value.size() == 1 ? " entry" : " entries");
        }
        std::string text = "[";
        for (SettingsJson const& item : value)
        {
            text += (text.size() > 1 ? ", " : "") + CompactValue(item);
        }
        return text + "]";
    }
    std::string text;
    for (auto const& member : value.items())
    {
        text += text.empty() ? "" : ", ";
        bool const nested = member.value().is_object() && !member.value().empty();
        text += member.key() + " " + (nested ? "(" : "") + CompactValue(member.value()) + (nested ? ")" : "");
    }
    return text;
}

bool SummaryIsComplete(SettingsJson const& value)
{
    if (!value.is_structured())
    {
        return true;
    }
    if (value.is_array())
    {
        return IsPlainList(value);
    }
    return std::all_of(value.begin(), value.end(), [](SettingsJson const& member) { return SummaryIsComplete(member); });
}

SettingsKind KindOf(SettingsJson const& value)
{
    if (!value.is_structured() || value.empty())
    {
        return SettingsKind::Field;
    }
    if (value.is_array() && IsPlainList(value))
    {
        return SettingsKind::Field;
    }
    if (IsObjectList(value) || IsKeyedRecords(value))
    {
        return ColumnsOf(value) ? SettingsKind::Records : SettingsKind::Group;
    }
    return SettingsKind::Group;
}

RecordTable LayOutRecords(SettingsJson const& collection)
{
    if (KindOf(collection) != SettingsKind::Records)
    {
        throw std::invalid_argument("PPOKit settings layout: the value is not a collection of records");
    }
    RecordTable table;
    table.keyed = collection.is_object();
    table.columns = *ColumnsOf(collection);
    table.others = table.columns.size() != FieldsOf(collection).size();
    if (!table.keyed)
    {
        if (std::optional<std::string> const naming = NamingField(collection))
        {
            // The first record has the naming field, but with shared columns only the others may lack it.
            auto const position = std::find(table.columns.begin(), table.columns.end(), *naming);
            if (position != table.columns.end())
            {
                std::rotate(table.columns.begin(), position, position + 1);
            }
        }
    }
    std::size_t index = 0;
    for (auto const& record : collection.items())
    {
        table.rows.push_back(table.keyed ? record.key() : std::to_string(index));
        ++index;
    }
    return table;
}

std::string OtherFields(SettingsJson const& record, RecordTable const& table)
{
    std::string text;
    for (auto const& field : record.items())
    {
        if (std::find(table.columns.begin(), table.columns.end(), field.key()) != table.columns.end())
        {
            continue;
        }
        bool const nested = field.value().is_object() && !field.value().empty();
        text += text.empty() ? "" : ", ";
        text += FieldCaption(field.key()) + " " + (nested ? "(" : "") + CompactValue(field.value()) + (nested ? ")" : "");
    }
    return text.empty() ? Nothing : text;
}

std::optional<std::size_t> RecordNamed(SettingsJson const& collection, std::string_view name)
{
    if (KindOf(collection) != SettingsKind::Records)
    {
        return std::nullopt;
    }
    std::size_t index = 0;
    for (auto const& record : collection.items())
    {
        if (collection.is_object() && record.key() == name)
        {
            return index;
        }
        for (std::string_view const field : NamingFields)
        {
            auto const found = record.value().find(std::string(field));
            if (found != record.value().end() && found->is_string() && found->get_ref<std::string const&>() == name)
            {
                return index;
            }
        }
        ++index;
    }
    return std::nullopt;
}

std::optional<CurriculumProgress> ReadCurriculumProgress(SettingsJson const& status)
{
    try
    {
        if (!status.is_object() || status.value("schema", std::string()) != "ppokit.curriculum-status/1")
        {
            return std::nullopt;
        }
        CurriculumProgress progress;
        progress.stage = status.value("stage", std::string());
        progress.index = CountOr(status, "index", std::size_t{});
        progress.count = CountOr(status, "count", std::size_t{});
        progress.completed = status.value("completed", false);
        progress.reason = status.value("reason", std::string());
        auto const updates = status.find("updates");
        if (updates != status.end() && updates->is_object())
        {
            progress.update = CountOr(*updates, "last", std::uint64_t{});
        }
        if (progress.completed)
        {
            progress.position = progress.count == 1 ? std::string("Completed: its stage is passed")
                : "Completed: all " + std::to_string(progress.count) + " stages passed";
            progress.summary = "Curriculum completed: " + (progress.count == 1 ? std::string("its stage is passed")
                : "all " + std::to_string(progress.count) + " stages passed");
            return progress;
        }
        progress.position = StagePosition(progress.index, progress.count, progress.stage);
        progress.summary = progress.position;
        std::string const active = status.value("active_stage", progress.stage);
        if (active != progress.stage)
        {
            progress.position += " (now rehearsing " + active + ")";
        }
        SettingsJson const read = status.value("criterion", SettingsJson::object());
        if (!read.is_object())
        {
            return progress;
        }
        Criterion const criterion = CriterionOf(read);
        bool const last = progress.count != 0 && progress.index + 1 == progress.count;
        progress.rule = TextOf(SentenceOf(criterion, last));
        progress.countsEpisodes = criterion.source == "episode";
        std::string success;
        auto const window = status.find("window");
        if (progress.countsEpisodes && window != status.end() && window->is_object())
        {
            std::size_t const successes = CountOr(*window, "successes", std::size_t{});
            std::size_t const episodes = CountOr(*window, "episodes", std::size_t{});
            if (episodes != 0)
            {
                success = RoundedPercent(static_cast<double>(successes) / static_cast<double>(episodes)) + " success";
                progress.window = success + " over " + std::to_string(episodes) + " of " + std::to_string(criterion.window)
                    + " episodes";
            }
        }
        // One short line: the share that succeeds and the share to reach; the window is on the Curriculum page.
        std::string const goal = GoalOf(criterion, last, !success.empty());
        if (!success.empty())
        {
            progress.summary += " \xC2\xB7 " + success + (goal.empty() ? "" : ", " + goal);
        }
        else if (!goal.empty())
        {
            progress.summary += " \xC2\xB7 " + goal;
        }
        return progress;
    }
    catch (SettingsJson::exception const&)
    {
        // A field of another type: the file is not the status this reader knows.
        return std::nullopt;
    }
}

std::string StagePosition(std::size_t index, std::size_t count, std::string const& name)
{
    return "Stage " + std::to_string(index + 1) + " of " + std::to_string(count) + (name.empty() ? "" : ": " + name);
}

PromotionSentence PromotionWords(runtime::OrchestrationStage const& stage, bool last)
{
    return SentenceOf(CriterionOf(stage), last);
}

std::string PromotionRule(runtime::OrchestrationStage const& stage, bool last)
{
    return TextOf(PromotionWords(stage, last));
}

} // namespace ppokit::editor
