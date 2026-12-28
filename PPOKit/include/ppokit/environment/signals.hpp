// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file ppokit/environment/signals.hpp
 * @brief The raw signals of a game: described once, written after each reset and each step.
 * @details Header-only, C++17. The game gives names to the values it knows, in their own units. It does not
 * scale them, and does not say what reads them: the project chooses and computes that.
 *
 * @code
 * static void Describe(ppokit::signals::Catalog& signals)
 * {
 *     signals.Number("speed", "m/s").Help("Air speed");
 *     signals.Vector("velocity", 3, "m/s").Names({"north", "east", "up"});
 *     signals.Flag("gear_down");
 *     signals.Category("phase", {"taxi", "climb", "cruise"});
 * }
 * void Write(ppokit::signals::Writer& out) const
 * {
 *     out.Number("speed", speed_);
 *     out.Vector("velocity", velocity_, 3);
 *     out.Flag("gear_down", gear_);
 *     out.Category("phase", phase_);
 * }
 * @endcode
 *
 * Things whose number changes are a set: a room for the most there can be, and the same named values for each.
 *
 * @code
 * signals.Set("rocks", 12, {"x", "y"});
 *
 * auto rocks = out.Set("rocks");
 * for (Rock const& rock : rocks_) rocks.Add({rock.x, rock.y});
 * @endcode
 *
 * Write repeats the names: an unknown name, another kind or another size stops the first step that meets it,
 * read or not. A signal that is read and that Write leaves out stops the step too, and is named.
 *
 * A team (Agents) writes the same signals for one agent at a time, and once those it shares:
 *
 * @code
 * signals.Number("clock", "s").Team();
 * signals.Number("fuel", "kg");
 *
 * void WriteTeam(ppokit::signals::Writer& out) const { out.Number("clock", clock_); }
 * void Write(std::size_t agent, ppokit::signals::Writer& out) const { out.Number("fuel", planes_[agent].fuel); }
 * @endcode
 */
#pragma once

#include "ppokit/environment/environment_abi.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ppokit::signals {

/** @brief What a signal holds. Images, series and texts will follow; no game can describe one yet. */
enum class Kind : std::uint8_t
{
    Number,
    Vector,
    Flag,
    Category,
    Set
};

/** @brief The word of a kind, in the description and in the messages. */
inline char const* KindName(Kind kind) noexcept
{
    switch (kind)
    {
    case Kind::Number:
        return "number";
    case Kind::Vector:
        return "vector";
    case Kind::Flag:
        return "flag";
    case Kind::Set:
        return "set";
    case Kind::Category:
        break;
    }
    return "category";
}

/** @brief One signal, and what can be said about it; all of it is optional. */
class Entry final
{
public:
    Entry(std::string name, Kind kind, std::size_t size, std::string unit)
        : name_(std::move(name)), unit_(std::move(unit)), size_(size), kind_(kind)
    {
    }

    Entry& Help(std::string text)
    {
        help_ = std::move(text);
        return *this;
    }
    /** @brief The same value for the whole team: WriteTeam writes it, once for all its agents. */
    Entry& Team()
    {
        team_ = true;
        return *this;
    }
    /** @brief The names of the values of a vector, in order: one for each. */
    Entry& Names(std::initializer_list<char const*> values)
    {
        if (kind_ != Kind::Vector || values.size() != size_)
            throw std::invalid_argument("signal '" + name_ + "': Names gives one name to each value of a vector");
        names_.assign(values.begin(), values.end());
        return *this;
    }

private:
    friend class Catalog;
    friend class SetWriter;
    friend class Writer;
    std::string name_;
    std::string unit_;
    std::string help_;
    std::vector<std::string> names_;
    std::size_t size_;
    Kind kind_;
    bool team_ = false;
};

/** @brief Filled by `static void Describe(Catalog&)`. The order of the calls is the order of the signals. */
class Catalog final
{
public:
    /** @brief One value, a `double`. */
    Entry& Number(char const* name, char const* unit = "") { return Add(name, Kind::Number, 1, unit); }
    /** @brief `size` values, all `double`. */
    Entry& Vector(char const* name, std::size_t size, char const* unit = "")
    {
        if (size == 0) throw std::invalid_argument(std::string("signal '") + name + "': a vector has at least one value");
        return Add(name, Kind::Vector, size, unit);
    }
    /** @brief True or false. */
    Entry& Flag(char const* name) { return Add(name, Kind::Flag, 1, ""); }
    /** @brief One of `values`, written as its index. */
    Entry& Category(char const* name, std::initializer_list<char const*> values)
    {
        if (values.size() == 0) throw std::invalid_argument(std::string("signal '") + name + "': a category has at least one value");
        Entry& entry = Add(name, Kind::Category, 1, "");
        entry.names_.assign(values.begin(), values.end());
        return entry;
    }
    /** @brief At most `most` things, from none; each has one value, a `double`, for each name. */
    Entry& Set(char const* name, std::size_t most, std::initializer_list<char const*> values)
    {
        if (most == 0 || values.size() == 0)
            throw std::invalid_argument(std::string("signal '") + name + "': a set has room for one entity at least, and one value for each");
        Entry& entry = Add(name, Kind::Set, most, "");
        entry.names_.assign(values.begin(), values.end());
        return entry;
    }

    std::size_t Size() const noexcept { return entries_.size(); }

    /** @brief For the SDK, when the class has no Agents. @throws std::invalid_argument naming a signal of a team. */
    void RequireOneAgent() const
    {
        for (Entry const& entry : entries_)
            if (entry.team_) throw std::invalid_argument("signal '" + entry.name_ + "' is for a team, and the class has no Agents: remove Team()");
    }

    /** @brief The description "ppokit.signals/1"; empty without a signal. */
    std::string Json(bool beginStep) const
    {
        if (entries_.empty()) return {};
        std::string text = "{\"schema\":\"ppokit.signals/1\"";
        if (beginStep) text += ",\"begin_step\":true";
        text += ",\"signals\":[";
        for (std::size_t index = 0; index < entries_.size(); ++index)
        {
            Entry const& entry = entries_[index];
            text += index == 0 ? "\n" : ",\n";
            text += "{\"name\":" + Quoted(entry.name_) + ",\"kind\":\"" + KindName(entry.kind_) + "\"";
            if (entry.kind_ == Kind::Vector) text += ",\"size\":" + std::to_string(entry.size_);
            if (entry.kind_ == Kind::Set) text += ",\"max\":" + std::to_string(entry.size_);
            if (!entry.names_.empty())
            {
                text += ",\"names\":[";
                for (std::size_t value = 0; value < entry.names_.size(); ++value)
                    text += (value == 0 ? "" : ",") + Quoted(entry.names_[value]);
                text += "]";
            }
            if (entry.team_) text += ",\"team\":true";
            if (!entry.unit_.empty()) text += ",\"unit\":" + Quoted(entry.unit_);
            if (!entry.help_.empty()) text += ",\"help\":" + Quoted(entry.help_);
            text += "}";
        }
        return text + "\n]}";
    }

private:
    friend class SetWriter;
    friend class Writer;

    Entry& Add(char const* name, Kind kind, std::size_t size, char const* unit)
    {
        for (Entry const& entry : entries_)
            if (entry.name_ == name) throw std::invalid_argument(std::string("signal '") + name + "' is described twice");
        return entries_.emplace_back(name, kind, size, unit);
    }

    static std::string Quoted(std::string const& text)
    {
        std::string quoted = "\"";
        for (char const c : text)
        {
            if (c == '"' || c == '\\')
            {
                quoted += '\\';
                quoted += c;
            }
            else if (static_cast<unsigned char>(c) < 0x20)
            {
                char code[8];
                std::snprintf(code, sizeof code, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                quoted += code;
            }
            else
            {
                quoted += c;
            }
        }
        return quoted + '"';
    }

    /** @brief A deque: the Entry& a game keeps stays valid when it describes the next signal. */
    std::deque<Entry> entries_;
};

class Writer;

/** @brief The entities of one set, written in the order of their places. */
class SetWriter final
{
public:
    /** @brief One more entity, at the next place: its values in the order of the names, checked. */
    void Add(std::initializer_list<double> values) { At(next_, values); }
    /**
     * @brief An entity that keeps its own place: those left out before it stay empty.
     * @param place From 0, after the places already written.
     */
    void At(std::size_t place, std::initializer_list<double> values);

private:
    friend class Writer;
    SetWriter(Writer const& writer, std::size_t signal, double* values, std::uint8_t* present)
        : writer_(writer), signal_(signal), values_(values), present_(present)
    {
    }

    Writer const& writer_;
    std::size_t signal_;
    double* values_;
    std::uint8_t* present_;
    std::size_t next_ = 0;
};

/** @brief Given to Write, and to WriteTeam. Writing a signal nobody reads costs its name and nothing else. */
class Writer final
{
public:
    /** @brief For the SDK: the signals described, and which of them are read. */
    Writer(Catalog catalog, std::uint8_t const* wanted, std::size_t count) : catalog_(std::move(catalog))
    {
        RequireCount(count);
        wanted_.assign(wanted, wanted + count);
        written_.assign(count, 0);
        for (std::size_t index = 0; index < count; ++index) index_.emplace(catalog_.entries_[index].name_, index);
    }
    Writer(Writer const&) = delete;
    Writer& operator=(Writer const&) = delete;

    /** @brief False when nobody reads this signal: to ask before a value that costs much to compute. */
    bool Wants(char const* name) { return wanted_[Find(name)] != 0; }

    void Number(char const* name, double value)
    {
        if (void* const place = Place(name, Kind::Number)) *static_cast<double*>(place) = value;
    }
    /** @param size The size described, checked. */
    void Vector(char const* name, double const* values, std::size_t size)
    {
        void* const place = Place(name, Kind::Vector);
        std::size_t const described = catalog_.entries_[last_].size_;
        if (size != described)
            Fail(name, "is written with " + std::to_string(size) + " values and described with " + std::to_string(described));
        if (place == nullptr) return;
        for (std::size_t index = 0; index < size; ++index) static_cast<double*>(place)[index] = values[index];
    }
    void Flag(char const* name, bool value)
    {
        if (void* const place = Place(name, Kind::Flag)) *static_cast<std::uint8_t*>(place) = value ? 1 : 0;
    }
    /** @param value The index of the value among those described, checked. */
    void Category(char const* name, std::int32_t value)
    {
        void* const place = Place(name, Kind::Category);
        std::size_t const values = catalog_.entries_[last_].names_.size();
        if (value < 0 || static_cast<std::size_t>(value) >= values)
            Fail(name, "is written with " + std::to_string(value) + ": its " + std::to_string(values) + " values are numbered from 0");
        if (place != nullptr) *static_cast<std::int32_t*>(place) = value;
    }

    /** @brief Empties the set, then takes its entities: `auto rocks = out.Set("rocks"); rocks.Add({x, y});` */
    SetWriter Set(char const* name)
    {
        void* const place = Place(name, Kind::Set);
        PpokitSignalBufferV1 const& buffer = buffers_[last_];
        std::uint8_t* const present = place == nullptr ? nullptr : buffer.present + agent_ * buffer.presentStride;
        for (std::size_t entity = 0; present != nullptr && entity < catalog_.entries_[last_].size_; ++entity) present[entity] = 0;
        return SetWriter(*this, last_, static_cast<double*>(place), present);
    }

    /** @brief For the SDK: nothing is written yet, and here is where to. One agent writes all its signals from here to End. */
    void Begin(PpokitSignalBufferV1 const* buffers, std::size_t count)
    {
        RequireCount(count);
        for (std::size_t index = 0; index < count; ++index)
        {
            if ((buffers[index].values != nullptr) != (wanted_[index] != 0))
                Fail(catalog_.entries_[index].name_.c_str(), "is read without being selected, or selected without being read");
        }
        buffers_ = buffers;
        Start(Part::One, 0);
    }
    /** @brief For the SDK, after Begin: what comes until End is common to the team, then is that of one agent. */
    void StartTeam() { Start(Part::Team, 0); }
    void StartAgent(std::size_t agent) { Start(Part::Agent, agent); }
    /** @brief For the SDK: every signal that is read has a value of this step. @throws std::logic_error naming the first without. */
    void End() const
    {
        for (std::size_t index = 0; index < written_.size(); ++index)
            if (wanted_[index] != 0 && written_[index] == 0 && IsHere(catalog_.entries_[index]))
                Fail(catalog_.entries_[index].name_.c_str(),
                    std::string("is described and read, but ") + (part_ == Part::Team ? "WriteTeam" : "Write") + " did not write it");
    }

private:
    friend class SetWriter;

    /** @brief Whose signals are being written. */
    enum class Part : std::uint8_t
    {
        One,
        Team,
        Agent
    };

    void Start(Part part, std::size_t agent)
    {
        part_ = part;
        agent_ = agent;
        last_ = written_.size() - 1;
        for (std::uint8_t& written : written_) written = 0;
    }
    bool IsHere(Entry const& entry) const noexcept { return part_ == Part::One || entry.team_ == (part_ == Part::Team); }

    [[noreturn]] void Fail(char const* name, std::string const& what) const
    {
        throw std::logic_error(std::string("signal '") + name + "' " + (part_ == Part::Agent ? "of agent " + std::to_string(agent_) + " " : "") + what);
    }
    void RequireCount(std::size_t count) const
    {
        if (count != catalog_.Size() || count == 0)
            throw std::logic_error("the environment describes " + std::to_string(catalog_.Size()) + " signals, not " + std::to_string(count));
    }
    /** @brief The place of a name; games write in the order they describe, so the next one is tried first. */
    std::size_t Find(char const* name) const
    {
        std::size_t const next = last_ + 1 < wanted_.size() ? last_ + 1 : 0;
        if (catalog_.entries_[next].name_ == name) return next;
        auto const found = index_.find(std::string_view(name));
        if (found == index_.end()) Fail(name, "is written but Describe does not name it");
        return found->second;
    }
    void* Place(char const* name, Kind kind)
    {
        std::size_t const index = Find(name);
        Kind const described = catalog_.entries_[index].kind_;
        if (described != kind) Fail(name, std::string("is written as a ") + KindName(kind) + " and described as a " + KindName(described));
        if (!IsHere(catalog_.entries_[index]))
            Fail(name, part_ == Part::Team ? "is one of each agent: write it in Write(agent, out), or describe it with Team()"
                                           : "is common to the team: write it in WriteTeam(out)");
        last_ = index;
        written_[index] = 1;
        PpokitSignalBufferV1 const& buffer = buffers_[index];
        return buffer.values == nullptr ? nullptr : static_cast<unsigned char*>(buffer.values) + agent_ * buffer.rowBytes;
    }

    Catalog catalog_;
    /** @brief The names are those of catalog_, which never moves its entries. */
    std::unordered_map<std::string_view, std::size_t> index_;
    std::vector<std::uint8_t> wanted_;
    std::vector<std::uint8_t> written_;
    PpokitSignalBufferV1 const* buffers_ = nullptr;
    std::size_t last_ = 0;
    std::size_t agent_ = 0;
    Part part_ = Part::One;
};

inline void SetWriter::At(std::size_t place, std::initializer_list<double> values)
{
    Entry const& entry = writer_.catalog_.entries_[signal_];
    if (place >= entry.size_)
        writer_.Fail(entry.name_.c_str(), "is described for " + std::to_string(entry.size_) + " entities at most: one more is written");
    if (place < next_) writer_.Fail(entry.name_.c_str(), "is written at place " + std::to_string(place) + " after a later one, or twice");
    if (values.size() != entry.names_.size())
        writer_.Fail(entry.name_.c_str(),
            "is written with " + std::to_string(values.size()) + " values for an entity and described with " + std::to_string(entry.names_.size()));
    next_ = place + 1;
    if (values_ == nullptr) return;
    double* to = values_ + place * values.size();
    for (double const value : values) *to++ = value;
    present_[place] = 1;
}

} // namespace ppokit::signals
