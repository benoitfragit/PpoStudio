// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/record_targets.cpp
 * @brief What the programs write and read back: journals, history, frames of the live view, replays and X-rays.
 */
#include "fuzz_target.hpp"

#include "ppokit/editor/run_assistant.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/runtime/history.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/view/frames.hpp"
#include "ppokit/view/replay.hpp"
#include "ppokit/view/xray.hpp"

#include <exception>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace ppokit::fuzz {
namespace {

/** @brief What Studio says of a journal is computed from whatever the journal holds. */
void ReadJournal(std::string const& content)
{
    runtime::RunLog const log = runtime::ParseRunLog(content, "metrics.jsonl");
    auto const cards = editor::RunHealth(log);
    (void)editor::LearningAssistant(log, cards, editor::LearningQuestions(log));
}

/**
 * @brief As Studio follows a training: each new line is read after the start event, the ones it cannot read left out.
 *        Every content is accepted.
 */
void FollowJournal(std::string const& content)
{
    std::istringstream lines(content);
    std::string start;
    std::getline(lines, start);
    for (std::string line; std::getline(lines, line);)
    {
        try
        {
            (void)runtime::ParseRunLog(start + '\n' + line + '\n', "metrics.jsonl");
        }
        catch (std::bad_alloc const&)
        {
            throw;
        }
        catch (std::exception const&)
        {
        }
    }
}

/** @brief An index that cannot be read is made again from the folders: every content is accepted. */
void ReadHistoryIndex(std::string const& content)
{
    std::filesystem::create_directories(Scratch() / "history");
    WriteFile(Scratch() / "history/index.json", content);
    (void)runtime::ReadHistory(Scratch());
}

void ReadLiveFrame(std::string const& content)
{
    std::optional<view::Frame> const frame = view::ReadFrame(reinterpret_cast<unsigned char const*>(content.data()), content.size());
    if (!frame) throw std::runtime_error("not a frame of the live view");
    for (view::Frame::Port const& port : frame->ports)
        if (port.values.size() != std::size_t{frame->agents} * port.size) Broken("an accepted frame holds the values it announces");
}

std::vector<std::string> LiveFrames()
{
    view::FrameWriter writer({{"world", 3}, {"reward", 1}}, 2);
    float const world[6] = {1.F, -2.F, 0.F, 4.F, 0.5F, 6.F};
    float const reward[2] = {0.5F, -1.F};
    float const* const values[2] = {world, reward};
    std::vector<std::string> frames;
    for (std::uint32_t agents : {0U, 1U, 2U})
    {
        std::size_t const size = writer.Write(7, agents, values);
        frames.emplace_back(reinterpret_cast<char const*>(writer.Data()), size);
    }
    return frames;
}

void ReadReplayFile(std::string const& content) { (void)view::ReadReplay(WriteFile(Scratch() / "seen.ppkr", content)); }

std::vector<std::string> Replays()
{
    std::filesystem::path const file = Scratch() / "seed.ppkr";
    {
        view::ReplayWriter writer(file, {{"ball", 2, 0}, {"paddle", 1, 2}}, 3, 1);
        for (std::uint32_t step = 0; step < 6; ++step)
        {
            float const row[3] = {0.1F * static_cast<float>(step), 0.F, -1.F};
            writer.Write(step / 3, step % 3, 1, row);
        }
    }
    return {ReadFile(file)};
}

/** @brief One agent with the three kinds of actions, two steps and the end of the episode. */
std::vector<std::string> Xrays()
{
    view::XrayHeader header;
    header.policySha256 = std::string(64, 'a');
    header.update = 12;
    header.hasValue = true;
    header.observationGroups = {{"plant", 0, 2, 1, {"level", "error"}}, {"mates", 2, 1, 2, {}}};
    header.action = {"pump", "valve", "mode"};
    header.heads.gaussianAxes = {0};
    header.heads.bernoulliAxes = {1};
    header.heads.categorical = {{2, 3, std::nullopt}};
    header.rewardChannels = {"Tracking", "Overflow"};
    std::filesystem::path const file = Scratch() / "seed.xray";
    {
        view::XrayWriter writer(file, header);
        std::vector<float> const row(writer.Layout().RecordFloats(), 0.25F);
        for (std::uint32_t step = 0; step < 3; ++step) writer.Write(0, step, step < 2 ? 0 : 1, step == 2, row.data());
        writer.Finish(true);
    }
    return {ReadFile(file)};
}

void ReadXrayFile(std::string const& content)
{
    auto const xray = view::ReadXray(WriteFile(Scratch() / "seen.xray", content));
    std::string const header = view::XrayHeaderToJson(xray.header);
    if (view::XrayHeaderToJson(view::ParseXrayHeader(header)) != header) Broken("the header of an X-ray is written as it was read");
}

} // namespace

std::vector<Target> RecordTargets()
{
    return {
        {"journal", ReadJournal, [] { return Seeds("journal"); }, 1500},
        {"journal_followed", FollowJournal, [] { return Seeds("journal"); }, 1500},
        {"history", ReadHistoryIndex, [] { return Seeds("history"); }, 1500},
        {"frame", ReadLiveFrame, LiveFrames, 20000},
        {"replay", ReadReplayFile, Replays, 1500},
        {"xray", ReadXrayFile, Xrays, 1500},
    };
}

} // namespace ppokit::fuzz
