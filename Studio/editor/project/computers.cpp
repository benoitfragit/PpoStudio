// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file editor/project/computers.cpp
 * @brief Reading what ppokit-run says of the other computers, and wording it (ppokit/editor/computers.hpp).
 */
#include "ppokit/editor/computers.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::json;

/** @brief Time between two looks at checkpoints/computers.json. */
constexpr auto LookPeriod = std::chrono::seconds(1);
/** @brief Part of an update a computer must spend waiting for the slowest one to be worth a word. */
constexpr double WorthwhileWait = 0.15;

struct StateWord final
{
    ComputerState state;
    std::string_view word;
    ComputerDot dot;
    char const* text;
};
constexpr StateWord StateWords[] = {
    {ComputerState::Ready, "ready", ComputerDot::Green, "Ready to help."},
    {ComputerState::Busy, "busy", ComputerDot::Orange, "Busy: it helps another program now."},
    {ComputerState::Offline, "offline", ComputerDot::Red, "Not there: it is off, or ppokit-worker is not started on it."},
    {ComputerState::NotAdded, "not_added", ComputerDot::Grey, "Found on the network. Type its code to add it."},
    {ComputerState::CodeChanged, "code_changed", ComputerDot::Red, "Its code changed: add it again."},
    {ComputerState::OtherVersion, "other_version", ComputerDot::Red, "It has another version of PPOStudio."},
    {ComputerState::OtherVariant, "other_variant", ComputerDot::Red, "Its PPOStudio is for another system."},
    {ComputerState::Unknown, "", ComputerDot::Grey, "Not known yet."},
};

StateWord const& WordOf(ComputerState state) noexcept
{
    return *std::find_if(std::begin(StateWords), std::end(StateWords), [&](StateWord const& word) { return word.state == state; });
}

ComputerState StateOf(std::string const& word) noexcept
{
    auto const found = std::find_if(std::begin(StateWords), std::end(StateWords), [&](StateWord const& known) { return known.word == word; });
    return found == std::end(StateWords) ? ComputerState::Unknown : found->state;
}

/** @brief The object of `text` when it has `schema`; null otherwise. */
Json ObjectOf(std::string_view text, char const* schema)
{
    Json root = Json::parse(text, nullptr, false);
    if (!root.is_object() || !root.contains("schema") || root.at("schema") != schema) return nullptr;
    return root;
}

/** @brief The value of a key, or `otherwise` when it is missing or of another type: ppokit-run may be another version. */
template<typename Value>
Value ValueOf(Json const& object, char const* key, Value otherwise)
{
    auto const found = object.find(key);
    if (found == object.end()) return otherwise;
    if constexpr (std::is_same_v<Value, bool>)
        return found->is_boolean() ? found->get<bool>() : otherwise;
    else if constexpr (std::is_same_v<Value, std::string>)
        return found->is_string() ? found->get<std::string>() : otherwise;
    else if constexpr (std::is_floating_point_v<Value>)
        return found->is_number() ? found->get<Value>() : otherwise;
    else
        return found->is_number_unsigned() ? found->get<Value>() : otherwise;
}

std::string TextOf(Json const& object, char const* key) { return ValueOf(object, key, std::string()); }

/** @brief The objects of a list; none when the key is missing. */
std::vector<Json> ObjectsOf(Json const& object, char const* key)
{
    std::vector<Json> objects;
    auto const list = object.find(key);
    if (list == object.end() || !list->is_array()) return objects;
    std::copy_if(list->begin(), list->end(), std::back_inserter(objects), [](Json const& entry) { return entry.is_object(); });
    return objects;
}

ComputerPart PartOf(Json const& object)
{
    return {TextOf(object, "id"), TextOf(object, "name"), ValueOf<std::size_t>(object, "environments", 0)};
}

/** @brief "PC-Salon", "PC-Salon and PC-Bureau", "3 other computers". */
std::string Together(std::vector<std::string> const& names)
{
    if (names.size() > 2) return std::to_string(names.size()) + " other computers";
    return names.size() == 2 ? names[0] + " and " + names[1] : names.empty() ? std::string() : names[0];
}

/** @brief Where the first sentence of a text ends: "about 1.6x faster. Why." counts its first dot for nothing. */
std::size_t FirstSentenceLength(std::string const& text) noexcept
{
    std::size_t const end = text.find(". ");
    return end == std::string::npos ? text.size() : end + 1;
}

std::string AfterFirstSentence(std::string const& text)
{
    std::size_t const start = text.find_first_not_of(' ', FirstSentenceLength(text));
    return start == std::string::npos ? std::string() : text.substr(start);
}

std::string OneDecimal(double value, char const* unit)
{
    char text[32];
    std::snprintf(text, sizeof text, "%.1f%s", value, unit);
    return text;
}

} // namespace

std::size_t Computer::UsedThreads() const noexcept
{
    return threads == 0 || offeredThreads == 0 ? offeredThreads : std::min(threads, offeredThreads);
}

ComputerDot Computer::Dot() const noexcept { return WordOf(state).dot; }

std::string Computer::StateText() const
{
    std::string const text = WordOf(state).text;
    return advice.empty() ? text : text + "\n" + advice;
}

std::vector<Computer> ComputersSeen::Added() const
{
    std::vector<Computer> added;
    std::copy_if(computers.begin(), computers.end(), std::back_inserter(added), [](Computer const& computer) { return computer.added; });
    return added;
}

std::string ComputersSeen::Summary() const
{
    std::vector<std::string> names;
    for (Computer const& computer : computers)
        if (computer.added && computer.enabled) names.push_back(computer.name);
    if (names.empty()) return "This computer";
    return "This computer and " + (names.size() == 1 ? names[0] : std::to_string(names.size()) + " others");
}

std::optional<ComputersSeen> ParseComputersSeen(std::string_view line)
{
    Json const root = ObjectOf(line, "ppokit.computers/1");
    if (root.is_null() || TextOf(root, "event") != "state") return std::nullopt;
    ComputersSeen seen;
    for (Json const& entry : ObjectsOf(root, "computers"))
    {
        Computer computer;
        computer.id = TextOf(entry, "id");
        computer.name = TextOf(entry, "name");
        computer.state = StateOf(TextOf(entry, "state"));
        computer.advice = TextOf(entry, "advice");
        computer.added = ValueOf(entry, "added", false);
        computer.enabled = ValueOf(entry, "enabled", false);
        computer.threads = ValueOf<std::size_t>(entry, "threads", 0);
        computer.offeredThreads = ValueOf<std::size_t>(entry, "offered_threads", 0);
        computer.address = TextOf(entry, "address");
        computer.variant = TextOf(entry, "variant");
        computer.version = TextOf(entry, "version");
        seen.computers.push_back(std::move(computer));
    }
    if (auto const addresses = root.find("addresses"); addresses != root.end() && addresses->is_array())
        for (Json const& address : *addresses)
            if (address.is_string()) seen.addresses.push_back(address.get<std::string>());
    seen.problem = TextOf(root, "problem");
    return seen;
}

std::optional<ComputersEstimate> ParseComputersEstimate(std::string_view line)
{
    Json const root = ObjectOf(line, "ppokit.computers-estimate/1");
    if (root.is_null()) return std::nullopt;
    ComputersEstimate estimate;
    estimate.speedup = ValueOf(root, "speedup", 0.0);
    estimate.sentence = TextOf(root, "sentence");
    estimate.needsRandomKey = ValueOf(root, "needs_random_key", false);
    estimate.refused = TextOf(root, "refused");
    for (Json const& entry : ObjectsOf(root, "computers")) estimate.parts.push_back(PartOf(entry));
    return estimate;
}

std::optional<ComputersStatus> ParseComputersStatus(std::string_view text)
{
    Json const root = ObjectOf(text, "ppokit.computers-status/1");
    if (root.is_null()) return std::nullopt;
    ComputersStatus status;
    status.update = ValueOf<std::uint64_t>(root, "update", 0);
    status.speedup = ValueOf(root, "speedup", 0.0);
    status.message = TextOf(root, "message");
    for (Json const& entry : ObjectsOf(root, "computers"))
    {
        std::string const state = TextOf(entry, "state");
        status.computers.push_back({PartOf(entry), ValueOf(entry, "this", false), state == "working", state == "lost",
            ValueOf(entry, "collect_seconds", 0.0), ValueOf(entry, "network_seconds", 0.0), ValueOf(entry, "wait_seconds", 0.0)});
    }
    return status;
}

std::string ComputersEstimate::Headline() const { return Text().substr(0, FirstSentenceLength(Text())); }

std::string ComputersEstimate::Reasons() const { return AfterFirstSentence(Text()); }

bool ComputersEstimate::Counts(std::string const& id) const noexcept
{
    return std::any_of(parts.begin(), parts.end(), [&](ComputerPart const& part) { return part.id == id; });
}

std::string ComputersStatus::Event() const { return message.substr(0, FirstSentenceLength(message)); }

std::string ComputersStatus::EventDetail() const { return AfterFirstSentence(message); }

std::string ComputersStatus::Headline() const
{
    std::vector<std::string> others;
    for (ComputerAtWork const& computer : computers)
        if (computer.working && !computer.here) others.push_back(computer.part.name);
    if (others.empty())
    {
        bool const spare = std::any_of(computers.begin(), computers.end(), [](ComputerAtWork const& computer) { return !computer.here && !computer.lost; });
        return spare ? "This computer trains alone: another one would bring nothing here." : "This computer trains alone.";
    }
    if (speedup <= 0.0) return "Training with " + Together(others) + ".";
    if (speedup < WorthwhileSpeedup) return "No faster with " + Together(others) + ".";
    return OneDecimal(speedup, "x faster with ") + Together(others) + ".";
}

std::string ComputersStatus::Parts() const
{
    std::vector<ComputerPart> parts;
    for (ComputerAtWork const& computer : computers) parts.push_back(computer.part);
    std::vector<int> const percentages = Percentages(parts);
    std::string text;
    for (std::size_t index = 0; index < parts.size(); ++index)
        if (percentages[index] != 0 && percentages[index] != 100) text += (text.empty() ? "" : ", ") + parts[index].name + " " + std::to_string(percentages[index]) + " %";
    if (ComputerAtWork const* const slowest = Slowest())
        text += (text.empty() ? "" : ". ") + std::string("The others wait for ") + (slowest->here ? "this computer" : slowest->part.name) + ".";
    return text;
}

std::string ComputersStatus::Times() const
{
    std::string text;
    for (ComputerAtWork const& computer : computers)
    {
        text += (text.empty() ? "" : "\n") + computer.part.name + ": ";
        if (computer.lost) text += "lost";
        else if (!computer.working) text += "brings nothing here";
        else
            text += "plays " + OneDecimal(computer.collectSeconds, " s") + ", network " + OneDecimal(computer.networkSeconds, " s") + ", waits "
                + OneDecimal(computer.waitSeconds, " s");
    }
    return text;
}

ComputerAtWork const* ComputersStatus::Slowest() const noexcept
{
    ComputerAtWork const* slowest = nullptr;
    bool waits = false;
    std::size_t working = 0;
    for (ComputerAtWork const& computer : computers)
    {
        if (!computer.working) continue;
        ++working;
        if (slowest == nullptr || computer.waitSeconds < slowest->waitSeconds) slowest = &computer;
        waits = waits || computer.waitSeconds > WorthwhileWait * (computer.collectSeconds + computer.networkSeconds + computer.waitSeconds);
    }
    return working > 1 && waits ? slowest : nullptr;
}

ComputersStatusFile::ComputersStatusFile(std::filesystem::path const& checkpoints) : file_(checkpoints / "computers.json") {}

ComputersStatus const* ComputersStatusFile::Read()
{
    auto const now = std::chrono::steady_clock::now();
    if (!lookedAt_ || now - *lookedAt_ >= LookPeriod)
    {
        lookedAt_ = now;
        std::error_code error;
        auto const written = std::filesystem::last_write_time(file_, error);
        if (error)
        {
            status_.reset();
            written_.reset();
        }
        else if (written_ != written)
        {
            std::ifstream in(file_, std::ios::binary);
            std::string const text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
            if (std::optional<ComputersStatus> status = ParseComputersStatus(text))
            {
                status_ = std::move(status);
                written_ = written;
            }
        }
    }
    return status_ ? &*status_ : nullptr;
}

std::vector<int> Percentages(std::vector<ComputerPart> const& parts)
{
    std::size_t total = 0;
    for (ComputerPart const& part : parts) total += part.environments;
    std::vector<int> percentages;
    // Each bound is rounded, not each part: 6 and 10 of 16 are 38 % and 62 %, not 101 % together.
    std::size_t before = 0;
    int shown = 0;
    for (ComputerPart const& part : parts)
    {
        before += part.environments;
        int const bound = total == 0 ? 0 : static_cast<int>(std::lround(100.0 * static_cast<double>(before) / static_cast<double>(total)));
        percentages.push_back(bound - shown);
        shown = bound;
    }
    return percentages;
}

std::string TypedCode(std::string_view typed)
{
    std::string code;
    for (char const character : typed)
    {
        if (character == ' ' || character == '-' || character == '\t' || character == '\r' || character == '\n') continue;
        code += character >= 'a' && character <= 'z' ? static_cast<char>(character - 'a' + 'A') : character;
    }
    return code;
}

ComputersUse UseOfComputers(std::string_view command, bool enabled, bool trainingReady) noexcept
{
    bool const shared = command == "eval" || command == "tune" || command == "sweep";
    if (!enabled || (!shared && command != "train")) return ComputersUse::Alone;
    return shared || trainingReady ? ComputersUse::Shared : ComputersUse::TrainingNotReady;
}

} // namespace ppokit::editor
