// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/schema/code_writer.hpp
 * @brief Private helpers that format generated C++ code.
 */
#pragma once

#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cstddef>
#include <locale>
#include <set>
#include <sstream>
#include <string>

namespace ppokit::schema::detail {

/** @brief Accumulates indented lines of generated code. */
class CodeWriter final
{
public:
    void Line(std::string const& text = {})
    {
        if (!text.empty())
        {
            text_.append(static_cast<std::size_t>(indent_) * 4, ' ');
            text_ += text;
        }
        text_ += '\n';
    }
    void Open(std::string const& text)
    {
        Line(text);
        Line("{");
        ++indent_;
    }
    void Close(std::string const& suffix = {})
    {
        --indent_;
        Line("}" + suffix);
    }
    std::string const& Text() const noexcept { return text_; }

private:
    std::string text_;
    int indent_ = 0;
};

/** @brief Shortest decimal text that reads back as the same double. */
inline std::string DoubleLiteral(double value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text.precision(17);
    text << value;
    std::string literal = text.str();
    if (literal.find_first_of(".eE") == std::string::npos)
    {
        literal += ".0";
    }
    return literal;
}

/** @brief C++ string literal of `text`: quotes, backslashes and control characters are escaped. */
inline std::string Quoted(std::string const& text)
{
    std::string quoted = "\"";
    for (char const character : text)
    {
        auto const code = static_cast<unsigned char>(character);
        if (code < 0x20 || code == 0x7f)
        {
            // Three octal digits: a digit that follows in the text is never read with them.
            quoted += '\\';
            for (int shift = 6; shift >= 0; shift -= 3)
            {
                quoted += static_cast<char>('0' + ((code >> shift) & 7));
            }
            continue;
        }
        if (character == '"' || character == '\\')
        {
            quoted += '\\';
        }
        quoted += character;
    }
    return quoted + "\"";
}

/** @brief True for a word C++17 keeps for itself, alternative operators included. */
inline bool IsCppKeyword(std::string const& word)
{
    static std::set<std::string> const keywords{"alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
        "bool", "break", "case", "catch", "char", "char16_t", "char32_t", "class", "compl", "const", "const_cast",
        "constexpr", "continue", "decltype", "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
        "explicit", "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline", "int", "long",
        "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
        "protected", "public", "register", "reinterpret_cast", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true", "try",
        "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while",
        "xor", "xor_eq"};
    return keywords.count(word) != 0;
}

/** @brief Fails when a part of the namespace "a::b" of a generated header is a C++ keyword. */
inline void RequireCppNamespace(std::string const& name)
{
    for (std::size_t begin = 0; begin < name.size();)
    {
        std::size_t const end = std::min(name.find("::", begin), name.size());
        std::string const part = name.substr(begin, end - begin);
        if (IsCppKeyword(part))
        {
            throw SchemaError("namespace: '" + part + "' is a C++ keyword, choose another \"namespace\"");
        }
        begin = end + 2;
    }
}

} // namespace ppokit::schema::detail
