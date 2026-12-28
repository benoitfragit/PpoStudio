// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file PPOKit/tests/environment/media_tests.cpp
 *  @brief Decoded images, per-episode frame stacks and UTF-8 in the public C++ SDK.
 */
#include "ppokit/environment/media.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using namespace ppokit::media;
constexpr std::size_t Largest = (std::numeric_limits<std::size_t>::max)();

void Check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

template<typename Call>
void Reject(Call call)
{
    try
    {
        call();
    }
    catch (std::invalid_argument const&)
    {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

void Images()
{
    std::uint8_t const pixels[]{255, 0, 0, 0, 255, 0, 42, 42, 0, 0, 255, 0, 127, 0};
    ImageView const rgb{pixels, sizeof pixels, 2, 2, 3, 8};
    std::array<float, 12> row{};
    WriteImage(rgb, row.data(), row.size());
    Check(row == std::array<float, 12>{1, 0, 0, 0, 0, 1, 0, 127.F / 255.F, 0, 0, 1, 0}, "RGB planes and pitch");
    auto const before = row;
    Reject([&] { WriteImage(rgb, row.data(), 11); });
    Reject([&] { WriteImage<float>(rgb, nullptr, 12); });
    Reject([&] { WriteImage({nullptr, 12, 4, 3}, row.data(), 12); });
    Reject([&] { WriteImage({pixels, 12, 3, 2, 2}, row.data(), 12); });
    Reject([&] { WriteImage({pixels, 13, 2, 2, 3, 8}, row.data(), 12); });
    Reject([&] { WriteImage({pixels, 12, 2, 2, 3, 5}, row.data(), 12); });
    Reject([&] { WriteImage({pixels, 12, 2, 2, 3, Largest}, row.data(), 12); });
    Reject([&] { WriteImage({pixels, 12, Largest, 2, 3}, row.data(), 12); });
    Check(before == row, "bad image changed its output");
}

void Frames()
{
    std::uint8_t const pixels[]{0, 255, 255, 0, 255, 255};
    ImageView const a{pixels, 2, 2, 1};
    ImageView const b{pixels + 2, 2, 2, 1};
    ImageView const c{pixels + 4, 2, 2, 1};
    Reject([] { FrameStack<double> stack(0, 2, 1); });
    Reject([] { FrameStack<double> stack(Largest, 2, 1); });
    FrameStack<double> stack(3, 2, 1);
    Reject([&] { stack.Push(a); });
    stack.Reset(a);
    auto const* const storage = stack.Values().data();
    Check(stack.Values() == std::vector<double>{0, 1, 0, 1, 0, 1}, "first frame repeated");
    stack.Push(b);
    stack.Push(c);
    Reject([&] { stack.Push({pixels, 2, 1, 2}); });
    Reject([&] { stack.Push({pixels, 1, 2, 1}); });
    Check(stack.Values() == std::vector<double>{0, 1, 1, 0, 1, 1}, "chronology and failure atomicity");
    stack.Push(a);
    Check(stack.Values() == std::vector<double>{1, 0, 1, 1, 0, 1}, "evict oldest");
    stack.Reset(b);
    Check(stack.Values() == std::vector<double>{1, 0, 1, 0, 1, 0}, "no previous episode");
    Check(storage == stack.Values().data(), "stack storage reused");
    FrameStack<float> one(1, 2, 1);
    one.Reset(a);
    one.Push(b);
    Check(one.Values() == std::vector<float>{1, 0}, "single frame");
}

void Text()
{
    std::array<double, 5> tokens{};
    auto encode = [&](std::string_view text) { return WriteText(text, tokens.data(), tokens.size()); };
    Check(TextCategories == 257 && encode(std::string_view("A\0\xC3\xA9", 4)) == 4, "UTF-8 byte count");
    Check(tokens == std::array<double, 5>{66, 1, 196, 170, 0}, "signed bytes, embedded NUL and padding");
    Check(encode("A\xF0\x9F\x9A\x80") == 5, "four-byte character fits exactly");
    Check(encode("AB\xF0\x9F\x9A\x80") == 2, "do not split a character");
    Check(tokens == std::array<double, 5>{66, 67, 0, 0, 0}, "unused tail cleared");
    auto const before = tokens;
    for (auto const* invalid : {"\xC0\x80", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xE2\x82", "abcdef\x80"})
        Reject([&] { encode(invalid); });
    Check(tokens == before, "invalid UTF-8 changed its output");
    Check(encode("") == 0 && tokens == std::array<double, 5>{}, "empty text");
    float first[1]{};
    Check(WriteText("abc", first, 1) == 1 && first[0] == 98.F, "native observation");
    Reject([&] { WriteText("", first, 0); });
    Reject([&] { WriteText("", first, Largest); });
}

} // namespace

int main()
{
    try
    {
        Images();
        Frames();
        Text();
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "Media test failed: " << error.what() << '\n';
        return 1;
    }
}
