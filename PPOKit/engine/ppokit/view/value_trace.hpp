// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file PPOKit/engine/ppokit/view/value_trace.hpp
 * @brief The signals of a game and the values of the blocks of compute.json, step by step ("ppokit.values/1").
 * @details ppokit-run writes this file beside the decision X-ray of a project that computes from signals: record i of
 * both is the state replay frame i shows. An X-ray without this file, from a project that computes nothing or an older
 * version, reads as before.
 *
 * @verbatim
 * "PPKS"  version:u16  reserved:u16  headerBytes:u32  header JSON (headerBytes bytes)
 * per record: episode:u32  step:u32, then one f64 per value of each column
 * @endverbatim
 *
 * Numbers are in the byte order of the machine, like the X-rays. The blocks of the rewards hold NaN in the terminal
 * record of an episode: no step follows it.
 */
#pragma once

#include "ppokit/compute/block_values.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace ppokit::view {

/** @brief The file that goes with a replay: same folder and name, extension ".values". */
std::filesystem::path ValueTracePathFor(std::filesystem::path replay);

class ValueTraceWriter final
{
public:
    /** @throws std::runtime_error when the file cannot be created. */
    ValueTraceWriter(std::filesystem::path const& file, std::vector<compute::ValueColumn> const& columns);

    /** @brief Appends one record: a value per column value. @throws std::runtime_error when the file cannot be written. */
    void Write(std::uint32_t episode, std::uint32_t step, std::vector<double> const& row);
    /** @throws std::runtime_error when the file could not be written. */
    void Finish();

private:
    std::string name_;
    std::ofstream stream_;
    std::size_t size_ = 0;
};

struct ValueTraceRecord final
{
    std::uint32_t episode = 0;
    std::uint32_t step = 0;
    std::vector<double> row;
};

class ValueTraceReader final
{
public:
    /** @throws std::runtime_error naming the file: missing, of another version, damaged, or cut. */
    explicit ValueTraceReader(std::filesystem::path const& file);

    std::vector<compute::ValueColumn> const& Columns() const noexcept { return columns_; }
    std::size_t Records() const noexcept { return records_; }
    /** @brief Reads one record with one seek. @throws std::out_of_range, std::runtime_error. */
    void Read(std::size_t index, ValueTraceRecord& record);

private:
    std::string name_;
    std::ifstream stream_;
    std::vector<compute::ValueColumn> columns_;
    std::size_t size_ = 0;
    std::size_t first_ = 0;
    std::size_t records_ = 0;
};

} // namespace ppokit::view
