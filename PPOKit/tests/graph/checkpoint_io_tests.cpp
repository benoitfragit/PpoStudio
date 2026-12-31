// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/tests/graph/checkpoint_io_tests.cpp
 * @brief The numbers of a checkpoint: their text, the same as that of a stream with 9 digits, gives back the same floats.
 */
#include "ppokit/graph/checkpoint_io.hpp"

#include "support/exact_values.hpp"

#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace ppokit::graph;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string Written(std::vector<std::vector<float>> const& tensors)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    checkpoint::WriteMoments(out, "first", tensors);
    return out.str();
}

/** @brief What a stream writes, as the first checkpoints were. */
std::string FromAStream(std::vector<std::vector<float>> const& tensors)
{
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "first " << tensors.size() << '\n' << std::setprecision(9);
    for (std::vector<float> const& tensor : tensors)
    {
        out << tensor.size();
        for (float const value : tensor) out << ' ' << value;
        out << '\n';
    }
    return out.str();
}

void NumbersOfEveryKind()
{
    using Limits = std::numeric_limits<float>;
    std::vector<std::vector<float>> const tensors{
        {0.F, -0.F, 1.F, -0.1F, 0.0001F, 0.00001F, 123456789.F, 1e9F, 1e10F}, {},
        {Limits::denorm_min(), -Limits::min(), Limits::max(), Limits::infinity(), -Limits::infinity()},
        // Halfway between two texts of 9 digits: the even one.
        {6.103515625e-05F, 1000000.125F, 1000000.375F}};
    Check(Written(tensors) == "first 4\n"
            "9 0 -0 1 -0.100000001 9.99999975e-05 9.99999975e-06 123456792 1e+09 1e+10\n"
            "0\n"
            "5 1.40129846e-45 -1.17549435e-38 3.40282347e+38 inf -inf\n"
            "3 6.10351562e-05 1000000.12 1000000.38\n",
        "each number is written with 9 digits at most: " + Written(tensors));
}

void AnyNumber()
{
    std::mt19937 random(7);
    std::vector<std::vector<float>> tensors{ppokit::tests::ExactValues(20000, random, ppokit::tests::Extremes::Finite)};
    // Any 32 bits, but for the infinities and what is not a number.
    std::vector<float>& any = tensors.emplace_back(200000);
    for (float& value : any)
    {
        do
        {
            auto const bits = static_cast<std::uint32_t>(random());
            std::memcpy(&value, &bits, sizeof(value));
        } while (!std::isfinite(value));
    }
    std::string const text = Written(tensors);
    Check(text == FromAStream(tensors), "a checkpoint has the bytes that a stream would write");

    std::istringstream in(text);
    in.imbue(std::locale::classic());
    auto const read = checkpoint::ReadTensors(in, "first", {tensors[0].size(), any.size()}, "test");
    Check(ppokit::tests::SameValues(read[0], tensors[0]) && ppokit::tests::SameValues(read[1], any), "and gives back the same floats");
}

} // namespace

int main()
{
    NumbersOfEveryKind();
    AnyNumber();
    if (failures != 0)
    {
        std::cerr << failures << " check(s) of the checkpoint texts failed\n";
        return 1;
    }
    std::cout << "PPOKit checkpoint text tests passed\n";
    return 0;
}
