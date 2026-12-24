// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/xray_tests.cpp
 * @brief Decision X-ray files (ppokit.xray/1): round trip, one-seek records, refused damaged
 *        files, and the return-to-go and advantage curves against hand-computed values.
 */
#include "ppokit/view/xray.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

std::filesystem::path Folder()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_xray_tests";
    std::filesystem::create_directories(folder);
    return folder;
}

std::string BytesOf(std::filesystem::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void WriteBytes(std::filesystem::path const& file, std::string const& bytes)
{
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

/** @brief Two agents, the three head families, a set in the observation and a critic input. */
view::XrayHeader SampleHeader()
{
    view::XrayHeader header;
    header.taskContract = "sample/1";
    header.policySha256 = "00ff";
    header.update = 42;
    header.hasValue = true;
    header.gamma = 0.5;
    header.lambda = 0.5;
    header.agentCapacity = 2;
    header.observationGroups = {{"target", 0, 2, 1, {"dx", "dy"}}, {"tracks", 2, 2, 2, {}}};
    header.action = {"vx", "fire", "mode"};
    header.heads.gaussianAxes = {0};
    header.heads.bernoulliAxes = {1};
    header.heads.categorical = {{2, 3, std::nullopt}};
    header.rewardChannels = {"Progress", "Goal"};
    header.criticGroups = {{"own", 0, 2, 1, {}}};
    header.hasCriticInput = true;
    return header;
}

/** @brief One step of the sample file: where it is and how it ends. */
struct SampleStep final
{
    std::uint32_t episode;
    std::uint32_t step;
    std::uint32_t end;
    bool terminal;
};

/** @brief Episode 0: three steps, terminated. Episode 5: two steps, truncated. */
std::vector<SampleStep> SampleSteps()
{
    return {{0, 0, PPOKIT_STEP_RUNNING, false}, {0, 1, PPOKIT_STEP_RUNNING, false},
        {0, 2, PPOKIT_STEP_TERMINATED, false}, {0, 3, PPOKIT_STEP_TERMINATED, true},
        {5, 0, PPOKIT_STEP_RUNNING, false}, {5, 1, PPOKIT_STEP_TRUNCATED, false},
        {5, 2, PPOKIT_STEP_TRUNCATED, true}};
}

/** @brief The rows of record `index`: every float differs from every other of the file. */
std::vector<float> SampleRows(view::XrayLayout const& layout, std::size_t index)
{
    std::vector<float> rows(layout.RecordFloats());
    for (std::size_t value = 0; value < rows.size(); ++value)
    {
        rows[value] = static_cast<float>(index) + 0.001F * static_cast<float>(value + 1);
    }
    return rows;
}

std::filesystem::path WriteSample(std::string const& name, bool verified, std::size_t records = 7)
{
    std::filesystem::path const file = Folder() / name;
    view::XrayWriter writer(file, SampleHeader());
    std::vector<SampleStep> const steps = SampleSteps();
    for (std::size_t index = 0; index < records; ++index)
    {
        std::vector<float> const rows = SampleRows(writer.Layout(), index);
        Check(writer.Write(steps[index].episode, steps[index].step, steps[index].end, steps[index].terminal,
                  rows.data()),
            "writer: a record is written");
    }
    Check(writer.Finish(verified) && writer.Records() == records, "writer: the header is finished");
    return file;
}

/** @brief What reading `file` throws, or "" when it reads. */
std::string ReadError(std::filesystem::path const& file)
{
    try
    {
        (void)view::ReadXray(file);
    }
    catch (std::exception const& failure)
    {
        return failure.what();
    }
    return "";
}

void LayoutFollowsTheSpecification()
{
    view::XrayLayout const layout = view::XrayLayoutOf(SampleHeader());
    // available, obs[6], action[3], mean[1], log-std[1], logit[1], logits[3], value, reward, channels[2], critic[2].
    Check(layout.observationSize == 6 && layout.Action() == 7 && layout.GaussianMean() == 10
            && layout.GaussianLogStd() == 11 && layout.BernoulliLogit() == 12 && layout.CategoricalLogit() == 13
            && layout.Value() == 16 && layout.Reward() == 17 && layout.Channels() == 18
            && layout.CriticInput() == 20 && layout.RowFloats() == 22,
        "layout: the fields of a row follow the order of ppokit.xray/1");
    Check(layout.RecordBytes() == 16 + 2 * 22 * sizeof(float), "layout: a record is its prefix and one row per agent");
}

void RoundTrip()
{
    std::filesystem::path const file = WriteSample("round_trip.xray", true);
    view::Xray const xray = view::ReadXray(file);
    view::XrayHeader const expected = SampleHeader();
    Check(xray.header.taskContract == expected.taskContract && xray.header.policySha256 == expected.policySha256
            && xray.header.update == expected.update && xray.header.hasValue && xray.header.verified
            && xray.header.gamma == 0.5 && xray.header.lambda == 0.5 && xray.header.agentCapacity == 2
            && xray.header.action == expected.action && xray.header.rewardChannels == expected.rewardChannels
            && !xray.header.recurrent && xray.header.hasCriticInput,
        "round trip: the header comes back");
    Check(xray.header.observationGroups.size() == 2 && xray.header.observationGroups[0].featureNames[1] == "dy"
            && xray.header.observationGroups[1].capacity == 2 && xray.header.observationGroups[1].offset == 2
            && xray.header.criticGroups[0].name == "own" && xray.header.heads.gaussianAxes[0] == 0
            && xray.header.heads.bernoulliAxes[0] == 1 && xray.header.heads.categorical[0].categories == 3
            && !xray.header.heads.categorical[0].maskOffset,
        "round trip: groups and heads come back");
    std::vector<SampleStep> const steps = SampleSteps();
    bool same = xray.records.size() == steps.size();
    for (std::size_t index = 0; same && index < steps.size(); ++index)
    {
        view::XrayRecord const& record = xray.records[index];
        std::vector<float> const rows = SampleRows(xray.layout, index);
        same = record.episode == steps[index].episode && record.step == steps[index].step
            && record.end == steps[index].end && record.terminal == steps[index].terminal
            && std::memcmp(record.rows.data(), rows.data(), rows.size() * sizeof(float)) == 0;
    }
    Check(same, "round trip: every record comes back bit for bit, with its place and end");
    Check(xray.episodes.size() == 2 && xray.episodes[0].episode == 0 && xray.episodes[0].first == 0
            && xray.episodes[0].Steps() == 3 && xray.episodes[1].episode == 5 && xray.episodes[1].first == 4
            && xray.episodes[1].count == 3,
        "round trip: the episodes are indexed, one record per replay frame (steps + 1)");
    Check(xray.records[1].Row(xray.layout, 1)[xray.layout.Value()] == SampleRows(xray.layout, 1)[22 + 16],
        "round trip: a field of the second agent is read at its offset");
    Check(!view::ReadXray(WriteSample("unverified.xray", false)).header.verified,
        "round trip: a file finished unverified says so");
    Check(view::XrayPathFor("replays/smoke.ppkr") == std::filesystem::path("replays/smoke.xray"),
        "the X-ray of a replay has its name with the .xray extension");
}

void UnfinishedFileIsNotVerified()
{
    std::filesystem::path const file = Folder() / "unfinished.xray";
    {
        view::XrayWriter writer(file, SampleHeader());
        std::vector<float> const rows = SampleRows(writer.Layout(), 0);
        (void)writer.Write(0, 0, PPOKIT_STEP_TERMINATED, false, rows.data());
        (void)writer.Write(0, 1, PPOKIT_STEP_TERMINATED, true, rows.data());
    }
    Check(!view::ReadXray(file).header.verified, "a file whose writer never finished is not verified");
}

void RecordsAreReadInOneSeek()
{
    std::filesystem::path const file = WriteSample("seek.xray", true);
    view::XrayReader reader(file);
    Check(reader.Records() == 7, "reader: the record count comes from the file size");
    std::uint32_t headerBytes = 0;
    std::memcpy(&headerBytes, BytesOf(file).data() + 8, sizeof(headerBytes));
    Check(std::filesystem::file_size(file) == view::XrayPreambleBytes + headerBytes + 7 * reader.Layout().RecordBytes(),
        "reader: the file is its preamble, its header and records of one size");
    view::XrayRecord record;
    bool same = true;
    for (std::size_t const index : {std::size_t{6}, std::size_t{0}, std::size_t{3}, std::size_t{3}, std::size_t{5}})
    {
        reader.Read(index, record);
        std::vector<float> const rows = SampleRows(reader.Layout(), index);
        same = same && record.step == SampleSteps()[index].step && record.terminal == SampleSteps()[index].terminal
            && std::memcmp(record.rows.data(), rows.data(), rows.size() * sizeof(float)) == 0;
    }
    Check(same, "reader: any record is read directly, in any order");
    bool refused = false;
    try
    {
        reader.Read(7, record);
    }
    catch (std::out_of_range const&)
    {
        refused = true;
    }
    Check(refused, "reader: a record past the end is refused");
}

void DamagedFilesAreRefused()
{
    std::filesystem::path const good = WriteSample("good.xray", true);
    std::string const bytes = BytesOf(good);
    std::filesystem::path const bad = Folder() / "bad.xray";
    std::size_t const recordBytes = view::XrayLayoutOf(SampleHeader()).RecordBytes();

    Check(Contains(ReadError(Folder() / "missing.xray"), "cannot open"), "a missing file is refused in words");
    WriteBytes(bad, bytes.substr(0, bytes.size() - 5));
    Check(Contains(ReadError(bad), "cut in record 6"), "a file cut inside a record is refused and names the record");
    WriteBytes(bad, bytes.substr(0, bytes.size() - recordBytes));
    Check(Contains(ReadError(bad), "cut before the end of episode 5"),
        "a file cut between two records of an episode is refused");
    WriteBytes(bad, bytes.substr(0, 40));
    Check(Contains(ReadError(bad), "cut in its header"), "a file cut inside its header is refused");
    WriteBytes(bad, bytes.substr(0, 6));
    Check(Contains(ReadError(bad), "not a PPOKit X-ray"), "a file shorter than its preamble is refused");

    std::string changed = bytes;
    changed[0] = 'Q';
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "not a PPOKit X-ray"), "another magic is refused");
    changed = bytes;
    changed[4] = 9;
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "version 9"), "another version is refused and named");
    changed = bytes;
    changed[view::XrayPreambleBytes] = '[';
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "not a JSON object"), "a header that is not JSON is refused");
    changed = bytes;
    changed.replace(changed.find("ppokit.xray/1"), 13, "ppokit.xray/7");
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "schema 'ppokit.xray/7'"), "another schema is refused and named");
    changed = bytes;
    changed.replace(changed.find("\"gamma\""), 7, "\"gamme\"");
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "gamma: missing"), "a missing key is named");
    changed = bytes;
    changed.replace(changed.find("\"agent_capacity\":2"), 18, "\"agent_capacity\":3");
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "cut in record"), "a header that describes other records does not fit the file");

    // The prefix of record 2: its agents, then its end.
    std::size_t const second = bytes.size() - 5 * recordBytes;
    changed = bytes;
    changed[second + 12] = 7;
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "damaged X-ray (record 2)"), "a record of another team size is refused");
    changed = bytes;
    changed[second + 8] = 3;
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "damaged X-ray (record 2)"), "an unknown step end is refused");
    changed = bytes;
    changed[second + 4] = 9;
    WriteBytes(bad, changed);
    Check(Contains(ReadError(bad), "not the next step"), "a step out of order is refused");
}

/** @brief What validating `header` throws, or "". */
std::string HeaderError(view::XrayHeader const& header)
{
    try
    {
        (void)view::ParseXrayHeader(view::XrayHeaderToJson(header));
    }
    catch (view::XrayError const& failure)
    {
        return failure.what();
    }
    return "";
}

void HeadersThatDescribeNoRowAreRefused()
{
    Check(HeaderError(SampleHeader()).empty(), "the sample header is valid");
    view::XrayHeader header = SampleHeader();
    header.heads.bernoulliAxes = {0};
    Check(Contains(HeaderError(header), "produced twice"), "an action component with two heads is refused");
    header = SampleHeader();
    header.heads.categorical.clear();
    Check(Contains(HeaderError(header), "no head"), "an action component without head is refused");
    header = SampleHeader();
    header.observationGroups[1].offset = 3;
    Check(Contains(HeaderError(header), "does not follow"), "groups that leave a hole are refused");
    header = SampleHeader();
    header.observationGroups[0].featureNames = {"dx"};
    Check(Contains(HeaderError(header), "names 1 features of 2"), "feature names of another count are refused");
    header = SampleHeader();
    header.heads.categorical[0].maskOffset = 5;
    Check(Contains(HeaderError(header), "past the observation"), "a mask outside the observation is refused");
    header = SampleHeader();
    // capacity x features wraps around to the sample's 2 x 2 = 4 values: refused before multiplying.
    constexpr std::size_t wrapping = (std::numeric_limits<std::size_t>::max() / 2) + 3;
    header.observationGroups[1].capacity = wrapping;
    Check(Contains(HeaderError(header), "group 'tracks'"), "a group whose size wraps around is refused");
    header = SampleHeader();
    header.gamma = 1.5;
    Check(Contains(HeaderError(header), "gamma"), "a discount outside [0, 1] is refused");
    bool refused = false;
    try
    {
        header = SampleHeader();
        header.agentCapacity = 0;
        view::XrayWriter writer(Folder() / "never.xray", header);
    }
    catch (view::XrayError const&)
    {
        refused = true;
    }
    Check(refused, "the writer refuses a header that describes no row");
}

void CurvesAgainstHandValues()
{
    // gamma = lambda = 0.5: every value below is exact in binary.
    view::XraySeries series;
    series.rewards = {1.0, 2.0, 3.0};
    series.values = {0.5, 1.0, 1.5};
    series.finalValue = 4.0;
    series.terminated = true;
    // G2 = 3; G1 = 2 + 0.5 * 3; G0 = 1 + 0.5 * 3.5.
    Check(view::ReturnsToGo(series, 0.5) == std::vector<double>({2.75, 3.5, 3.0}),
        "return-to-go of an episode that ended: the discounted rewards, no future");
    // d2 = 3 - 1.5 = 1.5; d1 = 2 + 0.5 - 1 = 1.5 ... written out:
    // A2 = 1.5; A1 = (2 + 0.5 * 1.5 - 1) + 0.25 * 1.5 = 2.125; A0 = (1 + 0.5 * 1 - 0.5) + 0.25 * 2.125.
    Check(view::Advantages(series, 0.5, 0.5) == std::vector<double>({1.53125, 2.125, 1.5}),
        "advantage of an episode that ended: the GAE with no value after the last step");

    series.terminated = false;
    // G2 = 3 + 0.5 * 4 = 5; G1 = 2 + 2.5; G0 = 1 + 2.25.
    Check(view::ReturnsToGo(series, 0.5) == std::vector<double>({3.25, 4.5, 5.0}),
        "return-to-go of a truncated episode: its future is the critic's value of the last state");
    // A2 = 3 + 0.5 * 4 - 1.5 = 3.5; A1 = 1.75 + 0.25 * 3.5 = 2.625; A0 = 1 + 0.25 * 2.625.
    Check(view::Advantages(series, 0.5, 0.5) == std::vector<double>({1.65625, 2.625, 3.5}),
        "advantage of a truncated episode: bootstrapped on the value of the last state");

    Check(view::ReturnsToGo(series, 0.0) == series.rewards, "with gamma 0 the return-to-go is the reward");
    Check(view::ReturnsToGo(view::XraySeries{}, 0.5).empty() && view::Advantages(view::XraySeries{}, 0.5, 0.5).empty(),
        "an episode without step has empty curves");
    bool refused = false;
    try
    {
        series.values.pop_back();
        (void)view::Advantages(series, 0.5, 0.5);
    }
    catch (std::invalid_argument const&)
    {
        refused = true;
    }
    Check(refused, "advantages need one value per reward");
}

void SeriesComeFromTheRecords()
{
    view::Xray const xray = view::ReadXray(WriteSample("series.xray", true));
    view::XraySeries const first = view::XraySeriesOf(xray, 0, 1);
    view::XrayLayout const& layout = xray.layout;
    std::size_t const agentOne = layout.RowFloats();
    Check(first.rewards.size() == 3 && first.values.size() == 3 && first.terminated
            && first.rewards[2] == static_cast<double>(SampleRows(layout, 2)[agentOne + layout.Reward()])
            && first.values[0] == static_cast<double>(SampleRows(layout, 0)[agentOne + layout.Value()]),
        "series: the rewards and values of an agent over the steps of an episode");
    view::XraySeries const second = view::XraySeriesOf(xray, 1, 0);
    Check(second.rewards.size() == 2 && !second.terminated
            && second.finalValue == static_cast<double>(SampleRows(layout, 6)[layout.Value()]),
        "series: a truncated episode keeps the value of its terminal record");
    bool refused = false;
    try
    {
        (void)view::XraySeriesOf(xray, 2, 0);
    }
    catch (std::out_of_range const&)
    {
        refused = true;
    }
    Check(refused, "series: an episode the file does not have is refused");
}

void CategoricalProbabilitiesSumToOne()
{
    float const logits[3] = {0.F, 0.F, 0.F};
    std::vector<double> const even = view::CategoricalProbabilities(logits, nullptr, 3);
    Check(even[0] == even[1] && even[1] == even[2] && std::abs(even[0] + even[1] + even[2] - 1.0) < 1e-15,
        "probabilities: equal logits give equal shares");
    float const mask[3] = {1.F, 0.F, 1.F};
    Check(view::CategoricalProbabilities(logits, mask, 3) == std::vector<double>({0.5, 0.0, 0.5}),
        "probabilities: a forbidden category has none");
    float const large[2] = {1000.F, 999.F};
    std::vector<double> const stable = view::CategoricalProbabilities(large, nullptr, 2);
    Check(std::isfinite(stable[0]) && std::abs(stable[0] + stable[1] - 1.0) < 1e-15 && stable[0] > stable[1],
        "probabilities: large logits do not overflow");
    float const none[2] = {0.F, 0.F};
    Check(view::CategoricalProbabilities(logits, none, 2) == std::vector<double>({0.0, 0.0}),
        "probabilities: a state that allows no category gives zeros");
}

} // namespace

int main()
{
    LayoutFollowsTheSpecification();
    RoundTrip();
    UnfinishedFileIsNotVerified();
    RecordsAreReadInOneSeek();
    DamagedFilesAreRefused();
    HeadersThatDescribeNoRowAreRefused();
    CurvesAgainstHandValues();
    SeriesComeFromTheRecords();
    CategoricalProbabilitiesSumToOne();
    std::filesystem::remove_all(Folder());
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit X-ray tests passed\n";
    return EXIT_SUCCESS;
}
