// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Dynamic range block: its values, the rows it refuses and its gradients.
 */
#include "ppokit/graph/dynamic_range_node.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ppokit::graph {

namespace {

/** @brief A gradient as a float: that of an interval of almost no width is held at the largest one. */
float ToGradient(double value) noexcept
{
    constexpr double largest = static_cast<double>(std::numeric_limits<float>::max());
    return static_cast<float>(std::clamp(value, -largest, largest));
}

} // namespace

DynamicRangeNode::DynamicRangeNode(DynamicRangeMode mode, float scale, std::string name)
    : mode_(mode), scale_(static_cast<double>(scale)), name_(std::move(name)), width_(DynamicRangeWidth(mode)),
      output_(width_, 0.F)
{
    if (!std::isfinite(scale) || !(scale > 0.F))
    {
        throw std::invalid_argument("PPOKit dynamic range: the scale of the margins must be finite and positive");
    }
}

DynamicRangeNode::Row DynamicRangeNode::ReadRow(Signal const* inputs, std::size_t row) noexcept
{
    return {static_cast<double>(inputs[0].values[row]), static_cast<double>(inputs[1].values[row]),
        static_cast<double>(inputs[2].values[row])};
}

bool DynamicRangeNode::Write(Row const& read, float* output) const noexcept
{
    // A float difference is exact or correctly rounded in double, and never 0 when the two floats differ:
    // the narrowest interval is still divided by its own width.
    double const fromMinimum = read.value - read.minimum;
    double first = 0.0;
    double second = 0.0;
    switch (mode_)
    {
    case DynamicRangeMode::Relative:
        first = fromMinimum / (read.maximum - read.minimum);
        break;
    case DynamicRangeMode::Centered:
        first = 2.0 * (fromMinimum / (read.maximum - read.minimum)) - 1.0;
        break;
    case DynamicRangeMode::Margins:
        first = fromMinimum / scale_;
        second = (read.maximum - read.value) / scale_;
        break;
    }
    // Compared before the conversion, which has no defined result past the largest float.
    constexpr double largest = static_cast<double>(std::numeric_limits<float>::max());
    if (!(std::abs(first) <= largest) || !(std::abs(second) <= largest))
    {
        return false;
    }
    output[0] = static_cast<float>(first);
    if (width_ == 2)
    {
        output[1] = static_cast<float>(second);
    }
    return true;
}

Signal DynamicRangeNode::Forward(Signal const* inputs, std::size_t rows)
{
    std::copy_n(inputs, inputs_.size(), inputs_.begin());
    for (std::size_t row = 0; row < rows; ++row)
    {
        Row const read = ReadRow(inputs, row);
        if (!std::isfinite(read.value) || !std::isfinite(read.minimum) || !std::isfinite(read.maximum))
        {
            Refuse(row, rows, read, "the value and its limits must be finite");
        }
        if (!(read.minimum < read.maximum))
        {
            Refuse(row, rows, read, "the minimum must be below the maximum");
        }
        if (!Write(read, &output_[row * width_]))
        {
            Refuse(row, rows, read, "the result is too large for a float");
        }
    }
    return {output_.data(), nullptr};
}

void DynamicRangeNode::Refuse(std::size_t row, std::size_t rows, Row const& read, char const* reason)
{
    // Nothing of this pass nor of the one before can be read by mistake.
    std::fill(output_.begin(), output_.end(), 0.F);
    std::ostringstream reading;
    reading.imbue(std::locale::classic());
    reading << std::setprecision(std::numeric_limits<float>::max_digits10) << "reads value " << read.value
            << ", minimum " << read.minimum << ", maximum " << read.maximum << ": " << reason
            << ". Check what writes these fields: the environment, or the demonstrations of an imitation";
    throw RefusedRow(row, "PPOKit dynamic range" + (name_.empty() ? std::string() : " '" + name_ + "'"),
        "row " + std::to_string(row) + " of a batch of " + std::to_string(rows), reading.str());
}

void DynamicRangeNode::Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows)
{
    for (std::size_t row = 0; row < rows; ++row)
    {
        float const* const gradient = outputGradient + row * width_;
        if (mode_ == DynamicRangeMode::Margins)
        {
            inputGradients[0][row] += ToGradient((static_cast<double>(gradient[0]) - gradient[1]) / scale_);
            inputGradients[1][row] -= ToGradient(gradient[0] / scale_);
            inputGradients[2][row] += ToGradient(gradient[1] / scale_);
            continue;
        }
        Row const read = ReadRow(inputs_.data(), row);
        double const width = read.maximum - read.minimum;
        double const relative = (read.value - read.minimum) / width;
        double const slope = (mode_ == DynamicRangeMode::Centered ? 2.0 : 1.0) * gradient[0] / width;
        inputGradients[0][row] += ToGradient(slope);
        inputGradients[1][row] += ToGradient(slope * (relative - 1.0));
        inputGradients[2][row] -= ToGradient(slope * relative);
    }
}

} // namespace ppokit::graph
