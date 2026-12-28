// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/schema/json_validation.cpp
 * @brief Implementation of the private JSON validation helpers (documented in the header).
 */
#include "json_validation.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <vector>

namespace ppokit::schema::detail {
namespace {

/** @brief True for an ASCII letter or '_', the characters that may start an identifier. */
bool IsIdentifierStart(char character) noexcept
{
    return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') || character == '_';
}

/** @brief True for a character allowed after the first one of an identifier. */
bool IsIdentifierCharacter(char character) noexcept
{
    return IsIdentifierStart(character) || (character >= '0' && character <= '9');
}

/**
 * @brief Follows the parser through a document: the path of the value being read, and the keys
 *        its object already gave.
 * @details The parser keeps the last of two equal keys without a word, so they are only visible here.
 */
class DocumentPosition final
{
public:
    /** @brief Records one step of the parser. @return False for a key its object already has. */
    bool Follow(Json::parse_event_t event, Json const& value)
    {
        switch (event)
        {
        case Json::parse_event_t::key:
            levels_.back().key = value.get<std::string>();
            return levels_.back().keys.insert(levels_.back().key).second;
        case Json::parse_event_t::object_start:
        case Json::parse_event_t::array_start:
            CountItem();
            levels_.emplace_back();
            levels_.back().array = event == Json::parse_event_t::array_start;
            break;
        case Json::parse_event_t::object_end:
        case Json::parse_event_t::array_end:
            levels_.pop_back();
            break;
        case Json::parse_event_t::value:
            CountItem();
            break;
        }
        return true;
    }

    /** @brief Dotted path of the last key, e.g. "best[1].metric". */
    std::string Path() const
    {
        std::string path;
        for (Level const& level : levels_)
        {
            if (level.array)
            {
                path += level.items == 0 ? std::string() : "[" + std::to_string(level.items - 1) + "]";
            }
            else if (!level.key.empty())
            {
                path = ChildPath(path, level.key);
            }
        }
        return path;
    }

private:
    struct Level final
    {
        bool array = false;
        std::size_t items = 0;
        std::string key;
        std::set<std::string> keys;
    };

    void CountItem()
    {
        if (!levels_.empty())
        {
            ++levels_.back().items;
        }
    }

    std::vector<Level> levels_;
};

} // namespace

bool IsIdentifier(std::string const& text) noexcept
{
    if (text.empty() || !IsIdentifierStart(text.front()))
    {
        return false;
    }
    for (char const character : text)
    {
        if (!IsIdentifierCharacter(character))
        {
            return false;
        }
    }
    return true;
}

std::string ChildPath(std::string const& path, std::string const& key)
{
    if (path.empty())
    {
        return key;
    }
    return path + "." + key;
}

bool IsQualifiedName(std::string const& text)
{
    std::size_t begin = 0;
    while (true)
    {
        std::size_t const separator = text.find("::", begin);
        std::string const part = text.substr(begin, separator - begin);
        if (!IsIdentifier(part))
        {
            return false;
        }
        if (separator == std::string::npos)
        {
            return true;
        }
        begin = separator + 2;
    }
}

void RequireKnownKeys(Json const& object, std::set<std::string> const& allowed, std::string const& path,
    ErrorReporter const& errors)
{
    for (auto const& item : object.items())
    {
        if (allowed.count(item.key()) == 0)
        {
            std::string accepted;
            for (auto const& key : allowed)
            {
                accepted += accepted.empty() ? key : ", " + key;
            }
            errors.Fail(ChildPath(path, item.key()), "unknown key (accepted: " + accepted + ")");
        }
    }
}

void RequireObject(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    if (!value.is_object())
    {
        errors.Fail(path, "expected an object { ... }");
    }
}

std::string RequireIdentifier(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    if (!value.is_string() || !IsIdentifier(value.get<std::string>()))
    {
        errors.Fail(path, "expected an identifier (letters, digits and '_', not starting with a digit)");
    }
    return value.get<std::string>();
}

std::size_t RequirePositiveInteger(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    // Read in 64 bits: in a 32-bit program, 4294967297 would become 1.
    std::uint64_t const number = value.is_number_unsigned() ? value.get<std::uint64_t>() : 0;
    if (number == 0)
    {
        errors.Fail(path, "expected a positive integer");
    }
    if (number > std::numeric_limits<std::size_t>::max())
    {
        errors.Fail(path, "at most " + std::to_string(std::numeric_limits<std::size_t>::max()));
    }
    return value.get<std::size_t>();
}

std::size_t RequireSize(Json const& value, std::string const& path, std::size_t largest, ErrorReporter const& errors)
{
    if (value.is_number_unsigned() && value.get<std::uint64_t>() > largest)
    {
        errors.Fail(path, "at most " + std::to_string(largest));
    }
    return RequirePositiveInteger(value, path, errors);
}

double RequireFiniteNumber(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    if (!value.is_number() || !std::isfinite(value.get<double>()))
    {
        errors.Fail(path, "expected a finite number");
    }
    return value.get<double>();
}

Json ParseRootObject(std::string_view text, ErrorReporter const& errors)
{
    Json root;
    DocumentPosition position;
    try
    {
        root = Json::parse(text, [&](int, Json::parse_event_t event, Json& value) {
            if (!position.Follow(event, value))
            {
                errors.Fail(position.Path(), "this key is written twice in the same object: keep only one");
            }
            return true;
        });
    }
    catch (Json::parse_error const& error)
    {
        errors.Fail("", std::string("invalid JSON: ") + error.what());
    }
    catch (Json::out_of_range const&)
    {
        position.Follow(Json::parse_event_t::value, Json());
        errors.Fail(position.Path(), "the number is too large");
    }
    RequireObject(root, "", errors);
    return root;
}

Json ParseReportObject(std::string_view text, ErrorReporter const& errors)
{
    Json root;
    try
    {
        root = Json::parse(text);
    }
    catch (Json::exception const& error)
    {
        errors.Fail("", std::string("invalid JSON: ") + error.what());
    }
    RequireObject(root, "", errors);
    return root;
}

std::string RequireString(Json const& value, std::string const& path, ErrorReporter const& errors)
{
    if (!value.is_string())
    {
        errors.Fail(path, "expected a text between quotes");
    }
    return value.get<std::string>();
}

std::string ReadTextFile(std::filesystem::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    if (!stream)
    {
        throw SchemaError(path.string() + ": cannot open the file");
    }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

} // namespace ppokit::schema::detail
