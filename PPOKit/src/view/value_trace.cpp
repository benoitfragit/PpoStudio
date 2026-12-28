// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/view/value_trace.cpp
 * @brief Implementation of ppokit/view/value_trace.hpp.
 */
#include "ppokit/view/value_trace.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <system_error>

namespace ppokit::view {
namespace {

using Json = nlohmann::ordered_json;
using compute::ValueColumn;
using compute::ValueKind;

constexpr char Magic[4] = {'P', 'P', 'K', 'S'};
constexpr std::uint16_t Version = 1;
constexpr char Schema[] = "ppokit.values/1";
constexpr std::size_t PreambleBytes = 12;
constexpr std::size_t PrefixBytes = 8;
/** @brief A header or a row beyond these sizes means a damaged file. */
constexpr std::uint32_t LargestHeader = 1U << 24;
constexpr std::size_t LargestRow = std::size_t{1} << 20;
constexpr std::array<char const*, 4> KindNames{"signal", "observation", "command", "reward"};

template<typename Value>
void Put(std::ostream& stream, Value value)
{
    stream.write(reinterpret_cast<char const*>(&value), sizeof value);
}

template<typename Value>
Value Get(std::istream& stream)
{
    Value value{};
    stream.read(reinterpret_cast<char*>(&value), sizeof value);
    return value;
}

std::string HeaderText(std::vector<ValueColumn> const& columns)
{
    Json list = Json::array();
    for (ValueColumn const& column : columns)
        list.push_back({{"kind", KindNames[static_cast<std::size_t>(column.kind)]}, {"name", column.name}, {"size", column.size},
            {"names", column.names}, {"unit", column.unit}});
    return Json{{"schema", Schema}, {"columns", std::move(list)}}.dump();
}

/** @throws std::runtime_error or a JSON exception. */
std::vector<ValueColumn> ReadHeader(std::string const& text)
{
    Json const header = Json::parse(text);
    if (header.at("schema") != Schema) throw std::runtime_error("schema is not " + std::string(Schema));
    std::vector<ValueColumn> columns;
    std::size_t values = 0;
    for (Json const& entry : header.at("columns"))
    {
        ValueColumn column;
        auto const kind = std::find(KindNames.begin(), KindNames.end(), entry.at("kind").get<std::string>());
        if (kind == KindNames.end()) throw std::runtime_error("unknown kind of column");
        column.kind = static_cast<ValueKind>(kind - KindNames.begin());
        column.name = entry.at("name").get<std::string>();
        if (!entry.at("size").is_number_unsigned()) throw std::runtime_error("a size is not a count");
        column.size = entry.at("size").get<std::size_t>();
        column.names = entry.at("names").get<std::vector<std::string>>();
        column.unit = entry.at("unit").get<std::string>();
        if (column.size == 0 || column.size > LargestRow - values || (!column.names.empty() && column.names.size() != column.size))
            throw std::runtime_error("column '" + column.name + "' has a wrong size");
        values += column.size;
        columns.push_back(std::move(column));
    }
    if (columns.empty()) throw std::runtime_error("no column");
    return columns;
}

std::size_t SizeOf(std::vector<ValueColumn> const& columns)
{
    std::size_t size = 0;
    for (ValueColumn const& column : columns) size += column.size;
    return size;
}

} // namespace

std::filesystem::path ValueTracePathFor(std::filesystem::path replay)
{
    return replay.replace_extension(".values");
}

ValueTraceWriter::ValueTraceWriter(std::filesystem::path const& file, std::vector<ValueColumn> const& columns)
    : name_(file.u8string()), stream_(file, std::ios::binary | std::ios::trunc), size_(SizeOf(columns))
{
    if (!stream_) throw std::runtime_error("cannot create " + name_);
    std::string const header = HeaderText(columns);
    stream_.write(Magic, sizeof Magic);
    Put(stream_, Version);
    Put(stream_, std::uint16_t{0});
    Put(stream_, static_cast<std::uint32_t>(header.size()));
    stream_.write(header.data(), static_cast<std::streamsize>(header.size()));
}

void ValueTraceWriter::Write(std::uint32_t episode, std::uint32_t step, std::vector<double> const& row)
{
    if (row.size() != size_) throw std::invalid_argument(name_ + ": a record holds " + std::to_string(size_) + " values");
    Put(stream_, episode);
    Put(stream_, step);
    stream_.write(reinterpret_cast<char const*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(double)));
    if (!stream_) throw std::runtime_error(name_ + " can no longer be written");
}

void ValueTraceWriter::Finish()
{
    stream_.flush();
    if (!stream_) throw std::runtime_error(name_ + " can no longer be written");
}

ValueTraceReader::ValueTraceReader(std::filesystem::path const& file) : name_(file.u8string()), stream_(file, std::ios::binary)
{
    std::error_code failure;
    std::uintmax_t const bytes = std::filesystem::file_size(file, failure);
    if (!stream_ || failure) throw std::runtime_error("cannot open " + name_);
    std::array<char, 4> magic{};
    stream_.read(magic.data(), magic.size());
    auto const version = Get<std::uint16_t>(stream_);
    auto const reserved = Get<std::uint16_t>(stream_);
    auto const headerBytes = Get<std::uint32_t>(stream_);
    if (!stream_ || !std::equal(magic.begin(), magic.end(), Magic)) throw std::runtime_error(name_ + " holds no recorded values");
    if (version != Version || reserved != 0) throw std::runtime_error(name_ + " is of version " + std::to_string(version) + ", this program reads version 1");
    if (headerBytes > LargestHeader || headerBytes > bytes - PreambleBytes) throw std::runtime_error(name_ + " is cut in its header");
    std::string text(headerBytes, '\0');
    stream_.read(text.data(), static_cast<std::streamsize>(text.size()));
    try
    {
        columns_ = ReadHeader(text);
    }
    catch (std::exception const& error)
    {
        throw std::runtime_error(name_ + " is damaged: " + error.what());
    }
    size_ = SizeOf(columns_);
    first_ = PreambleBytes + headerBytes;
    std::size_t const recordBytes = PrefixBytes + size_ * sizeof(double);
    if ((bytes - first_) % recordBytes != 0) throw std::runtime_error(name_ + " is cut in a record");
    records_ = static_cast<std::size_t>((bytes - first_) / recordBytes);
}

void ValueTraceReader::Read(std::size_t index, ValueTraceRecord& record)
{
    if (index >= records_) throw std::out_of_range(name_ + " has no record " + std::to_string(index));
    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(first_ + index * (PrefixBytes + size_ * sizeof(double))));
    record.episode = Get<std::uint32_t>(stream_);
    record.step = Get<std::uint32_t>(stream_);
    record.row.resize(size_);
    stream_.read(reinterpret_cast<char*>(record.row.data()), static_cast<std::streamsize>(size_ * sizeof(double)));
    if (!stream_) throw std::runtime_error(name_ + ": record " + std::to_string(index) + " cannot be read");
}

} // namespace ppokit::view
