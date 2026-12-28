// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/damage.hpp
 * @brief Damages a content: bits, pieces lost, repeated or taken from another one, and values put in the place of others.
 */
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::fuzz {

/** @brief Damages contents with the words and numbers of the sound ones. */
class Damage final
{
public:
    /**
     * @param sound The contents to damage.
     * @param pieces More contents to take pieces and words from.
     * @param gentle Most of the time, only puts one word in the place of another of its kind: the content is often still accepted.
     */
    Damage(std::vector<std::string> sound, std::vector<std::string> const& pieces, bool gentle)
        : sound_(std::move(sound)), sources_(sound_), gentle_(gentle)
    {
        sources_.insert(sources_.end(), pieces.begin(), pieces.end());
        for (std::string const& seed : sources_)
            for (auto const& [begin, end] : Words(seed)) words_.push_back(seed.substr(begin, end - begin));
        std::sort(words_.begin(), words_.end());
        words_.erase(std::unique(words_.begin(), words_.end()), words_.end());
        for (char const* extreme : {"-1", "0", "1e999", "NaN", "4294967296", "18446744073709551615", "-9223372036854775808", "1e-400",
                 "null", "\"\"", "[]", "{}", "true", "2147483648", "0.5"})
            extremes_.push_back(extreme);
    }

    std::vector<std::string> const& Sound() const noexcept { return sound_; }

    /** @brief One to four accidents. The same number gives the same damage to the same contents. */
    void operator()(std::string& content, std::uint32_t number) const
    {
        std::mt19937 draw(number);
        if (gentle_ && draw() % 8 != 0) return Swap(content, draw);
        for (std::uint32_t left = 1 + draw() % 4; left != 0; --left) Once(content, draw);
    }

private:
    static std::size_t Below(std::mt19937& draw, std::size_t count) { return count == 0 ? 0 : draw() % count; }

    /** @brief The numbers, the names and the quoted texts of a content: where each begins and ends. */
    static std::vector<std::pair<std::size_t, std::size_t>> Words(std::string const& text)
    {
        auto const inWord = [](char letter) { return std::isalnum(static_cast<unsigned char>(letter)) != 0 || letter == '.' || letter == '-' || letter == '_'; };
        std::vector<std::pair<std::size_t, std::size_t>> words;
        for (std::size_t at = 0; at < text.size();)
        {
            std::size_t end = at;
            if (text[at] == '"')
            {
                end = text.find_first_of("\"\n", at + 1);
                end = end == std::string::npos ? text.size() : end + 1;
            }
            else
                while (end < text.size() && inWord(text[end])) ++end;
            if (end > at) words.emplace_back(at, end);
            at = std::max(end, at + 1);
        }
        return words;
    }

    /** @brief A text becomes another text, or a number another number, of the sound contents. */
    void Swap(std::string& content, std::mt19937& draw) const
    {
        auto const found = Words(content);
        if (found.empty() || words_.empty()) return;
        auto const [begin, end] = found[Below(draw, found.size())];
        // Drawn until it is of the same kind; a few times are enough, and it always ends.
        for (int left = 20; left != 0; --left)
        {
            std::string const& word = words_[Below(draw, words_.size())];
            if ((word.front() == '"') != (content[begin] == '"')) continue;
            content.replace(begin, end - begin, word);
            return;
        }
    }

    void Once(std::string& content, std::mt19937& draw) const
    {
        std::size_t const place = Below(draw, content.size());
        std::size_t const sizes[] = {1, 2, 8, 64, 512};
        std::size_t const size = sizes[draw() % 5];
        switch (draw() % 10)
        {
        case 0:
            if (!content.empty()) content[place] = static_cast<char>(content[place] ^ (1 << draw() % 8));
            return;
        case 1:
            if (!content.empty()) content[place] = static_cast<char>(draw() % 256);
            return;
        case 2: content.erase(place, size); return;
        case 3: content.insert(place, content.substr(Below(draw, content.size()), size)); return;
        case 4: content.resize(place); return;
        case 5:
        {
            // The start of this one and the end of another.
            std::string const& other = sources_[Below(draw, sources_.size())];
            content = content.substr(0, place) + other.substr(Below(draw, other.size()));
            return;
        }
        case 6:
            // A size or a count of a binary file.
            for (std::size_t byte = 0; byte < 4 && place + byte < content.size(); ++byte)
                content[place + byte] = static_cast<char>(draw() % 3 == 0 ? 255 : 0);
            return;
        default:
        {
            auto const found = Words(content);
            if (found.empty()) return;
            auto const [begin, end] = found[Below(draw, found.size())];
            auto const& values = draw() % 2 == 0 || words_.empty() ? extremes_ : words_;
            content.replace(begin, end - begin, values[Below(draw, values.size())]);
            return;
        }
        }
    }

    std::vector<std::string> sound_;
    std::vector<std::string> sources_;
    std::vector<std::string> words_;
    std::vector<std::string> extremes_;
    bool gentle_;
};

} // namespace ppokit::fuzz
