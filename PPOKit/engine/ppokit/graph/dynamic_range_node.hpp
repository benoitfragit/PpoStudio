// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Dynamic range block: where a measure stands between two limits that move with it.
 * @details With x the measure, a the minimum and b the maximum of the same row, all three in
 * the same unit:
 *
 * - relative: (x - a) / (b - a), one value: 0 at the minimum, 1 at the maximum;
 * - centered: 2 (x - a) / (b - a) - 1, one value: -1 at the minimum, 1 at the maximum;
 * - margins: (x - a) / S, (b - x) / S, two values: how far each limit is, in units of S.
 *
 * Nothing is clipped: a measure outside its limits gives a value outside [0, 1] or [-1, 1],
 * or a negative margin. The computation is in double, then rounded once to a float. The block
 * has no parameter and no memory.
 *
 * @code
 * graph.AddNode("speed", std::make_unique<DynamicRangeNode>(DynamicRangeMode::Margins, 100.F, "speed"),
 *     {speed, minimum, maximum});
 * @endcode
 */
#pragma once

#include "ppokit/graph/graph.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::graph {

/** @brief What a dynamic range block writes of a measure and its two limits. */
enum class DynamicRangeMode : std::uint8_t
{
    /** @brief One value, 0 at the minimum and 1 at the maximum. */
    Relative,
    /** @brief One value, -1 at the minimum and 1 at the maximum. */
    Centered,
    /** @brief Two values: the distance to the minimum, then to the maximum, divided by the scale. */
    Margins,
};

/** @brief Values a dynamic range block gives per row: 2 for the margins, 1 otherwise. */
constexpr std::size_t DynamicRangeWidth(DynamicRangeMode mode) noexcept
{
    return mode == DynamicRangeMode::Margins ? 2 : 1;
}

/**
 * @brief A row that a dynamic range refuses.
 * @details The block knows the place of the row in the batch it computes. Who composed the batch knows whose
 * row it is, and says it with At(): a user looks for an agent or an environment, not for a place in a batch.
 */
class RefusedRow final : public std::invalid_argument
{
public:
    /** @brief The message reads "<block>: <place> <reading>". */
    RefusedRow(std::size_t row, std::string block, std::string const& place, std::string reading)
        : std::invalid_argument(block + ": " + place + " " + reading), row_(row), block_(std::move(block)),
          reading_(std::move(reading)) {}

    std::size_t Row() const noexcept { return row_; }
    /** @brief The same refusal, of the row that the caller knows as `row` and calls `place`. */
    RefusedRow At(std::size_t row, std::string const& place) const { return {row, block_, place, reading_}; }

private:
    std::size_t row_;
    std::string block_;
    std::string reading_;
};

/** @brief Place of a measure between a minimum and a maximum given by the same row (see the file comment). */
class DynamicRangeNode final : public Node
{
public:
    /** @brief The input ports, in order: the measure, then its limits. */
    static constexpr std::array<char const*, 3> Ports{"value", "minimum", "maximum"};

    /**
     * @param mode What the block writes.
     * @param scale Margins only: what a margin is divided by, in the unit of the inputs.
     * @param name Name of the node, for the message of a row it refuses (may be empty).
     * @throws std::invalid_argument for a scale that is not finite and positive.
     */
    explicit DynamicRangeNode(DynamicRangeMode mode, float scale = 1.F, std::string name = {});

    char const* Type() const noexcept override { return "dynamic_range"; }
    std::vector<std::string> InputPorts() const override { return {Ports.begin(), Ports.end()}; }
    std::vector<Shape> InputShapes() const override { return {Ports.size(), Shape::Vector(1)}; }
    Shape OutputShape() const override { return Shape::Vector(width_); }

    void Reserve(std::size_t rows) override { output_.assign(rows * width_, 0.F); }
    /**
     * @brief The outputs of `rows` rows.
     * @throws RefusedRow when a row holds a value that is not finite, a minimum that
     *         is not below its maximum, or gives a result that a float cannot hold. The message
     *         names the block, the row and what it read, and no output of the pass is left.
     */
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;

private:
    /** @brief The measure of a row and its limits. */
    struct Row final
    {
        double value = 0.0;
        double minimum = 0.0;
        double maximum = 0.0;
    };

    static Row ReadRow(Signal const* inputs, std::size_t row) noexcept;
    /** @brief Writes the outputs of a row whose limits are in order; false when a float cannot hold one. */
    bool Write(Row const& read, float* output) const noexcept;
    [[noreturn]] void Refuse(std::size_t row, std::size_t rows, Row const& read, char const* reason);

    DynamicRangeMode mode_;
    double scale_;
    std::string name_;
    std::size_t width_;
    std::vector<float> output_;
    /** @brief The inputs of the last Forward, which stay valid until its Backward (see Graph). */
    std::array<Signal, Ports.size()> inputs_{};
};

} // namespace ppokit::graph
