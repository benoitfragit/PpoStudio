// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file shift_controller_tests.cpp
 * @brief Frame alignment and asynchronous decision shifts without a window or a policy file.
 */
#include "shift_controller.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace ppokit;
using namespace std::chrono_literals;
using viewer::ShiftController;
using viewer::ShiftKey;
using viewer::XrayPanelSection;

viewer::ShiftOptions const Options{"pong", "policy.ppokit", 1, 0.25F, -1.F, 1.F};

void Check(bool ok, char const* message)
{
    if (!ok) throw std::runtime_error(message);
}

view::Xray Recording()
{
    view::Xray xray;
    xray.header.verified = true;
    xray.header.policySha256 = std::string(64, 'a');
    xray.header.update = 17;
    xray.header.observationGroups = {{"state", 0, 2, 1, {"ball_x", "paddle_x"}}};
    xray.header.action = {"move"};
    xray.header.heads.categorical = {{0, 3, std::nullopt}};
    xray.layout = view::XrayLayoutOf(xray.header);
    std::vector<float> row(xray.layout.RecordFloats(), 0.F);
    row[view::XrayLayout::Available] = 1.F;
    row[xray.layout.Action()] = 1.F;
    row[xray.layout.CategoricalLogit() + 1] = 1.F;
    xray.records.push_back({7, 0, PPOKIT_STEP_RUNNING, false, row});
    row[view::XrayLayout::Observation + 1] = 1.F;
    xray.records.push_back({7, 1, PPOKIT_STEP_TERMINATED, false, row});
    xray.records.push_back({7, 2, PPOKIT_STEP_TERMINATED, true, row});
    xray.episodes = {{7, 0, 3}};
    return xray;
}

void Alignment(view::Xray const& xray)
{
    std::vector<view::ReplayFrame> frames{{7, 0, 0, {}}, {7, 1, 0, {}}, {7, 2, 0, {}}};
    viewer::ValidateShiftReplay(xray, frames, Options);
    auto candidate = xray;
    auto reject = [&](viewer::ShiftOptions const& options, char const* message) {
        try
        {
            viewer::ValidateShiftReplay(candidate, frames, options);
        }
        catch (std::invalid_argument const&)
        {
            return;
        }
        throw std::runtime_error(message);
    };
    auto outside = Options;
    outside.coordinate = xray.layout.observationSize;
    reject(outside, "coordinate past the observation");
    frames[1].episode = 8;
    reject(Options, "misaligned episode");
    frames[1].episode = 7;
    frames.back().step = 3;
    reject(Options, "misaligned terminal step");
    frames.pop_back();
    reject(Options, "replay shorter than X-ray");
    frames.push_back({7, 2, 0, {}});
    candidate.records.insert(candidate.records.end(), xray.records.begin(), xray.records.end());
    candidate.episodes.push_back({7, 3, 3});
    for (auto const& record : xray.records) frames.push_back({record.episode, record.step, 0, {}});
    reject(Options, "matching replay and X-ray with duplicate episode IDs");
    candidate.episodes.back().episode = 8;
    for (std::size_t i = 3; i < frames.size(); ++i)
    {
        candidate.records[i].episode = 8;
        frames[i].episode = 8;
    }
    viewer::ValidateShiftReplay(candidate, frames, Options);
}

tools::XrayShiftResult Measure(viewer::ShiftOptions const& options, view::XrayHeader const& header,
    view::XrayRecord const& record, float delta)
{
    tools::XrayShiftResult result;
    result.policySha256 = header.policySha256;
    result.episode = record.episode;
    result.step = record.step;
    result.before = record.rows.at(view::XrayLayout::Observation + options.coordinate);
    result.after = result.before + delta;
    result.originalAction = 1;
    result.shiftedAction = delta > 0.F ? 2 : 0;
    result.originalProbabilities = {0.2, 0.6, 0.2};
    result.shiftedProbabilities = delta > 0.F ? std::vector<double>{0.1, 0.2, 0.7}
                                             : std::vector<double>{0.7, 0.2, 0.1};
    return result;
}

bool Empty(XrayPanelSection const* section)
{
    return section && section->rows.empty();
}

XrayPanelSection const* Poll(ShiftController& controller, view::Xray const& xray)
{
    auto const limit = std::chrono::steady_clock::now() + 3s;
    do
    {
        auto const* section = controller.Update(xray, 0, true, ShiftKey::None);
        if (!controller.Busy()) return section;
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < limit);
    throw std::runtime_error("shift did not finish");
}

enum class Cancel { MoveAwayAndBack, Reset, Hide };

void DiscardPending(view::Xray const& xray, Cancel cancel)
{
    std::promise<void> entered;
    auto started = entered.get_future();
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<int> calls{0};
    ShiftController controller(Options, [&](auto const& options, auto const& header, auto const& row, float delta) {
        if (++calls == 1)
        {
            entered.set_value();
            Check(gate.wait_for(3s) == std::future_status::ready, "worker not released");
        }
        return Measure(options, header, row, delta);
    });
    Check(Empty(controller.Update(xray, 0, true, ShiftKey::None)), "idle panel");
    Check(Empty(controller.Update(xray, 0, true, ShiftKey::Increase)), "pending panel");
    Check(started.wait_for(3s) == std::future_status::ready && controller.Busy(), "worker started");
    Check(Empty(controller.Update(xray, 0, true, ShiftKey::Decrease)), "busy input");
    if (cancel == Cancel::MoveAwayAndBack)
    {
        Check(Empty(controller.Update(xray, 1, true, ShiftKey::None)), "new frame clears results");
    }
    else if (cancel == Cancel::Reset)
    {
        Check(Empty(controller.Update(xray, 0, true, ShiftKey::Reset)), "reset while busy");
    }
    else
    {
        Check(controller.Update(xray, 0, false, ShiftKey::None) == nullptr, "inactive panel");
    }
    Check(Empty(controller.Update(xray, 0, true, ShiftKey::None)) && controller.Busy(), "back before completion");
    release.set_value();
    Check(Empty(Poll(controller, xray)) && calls == 1, "discard stale result, including after returning to the frame");
}

void LateFailure(view::Xray const& xray)
{
    std::promise<void> first;
    auto ready = first.get_future().share();
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::atomic<int> calls{0};
    ShiftController controller(Options, [&](auto const& options, auto const& header, auto const& row, float delta) {
        if (++calls == 1)
        {
            Check(ready.wait_for(3s) == std::future_status::ready, "first worker not released");
            throw std::runtime_error("discarded error");
        }
        Check(gate.wait_for(3s) == std::future_status::ready, "worker not released");
        return Measure(options, header, row, delta);
    });
    controller.Update(xray, 0, true, ShiftKey::Increase);
    // Reset before polling so the first worker's error must be discarded.
    controller.Update(xray, 0, true, ShiftKey::Reset);
    first.set_value();
    auto const limit = std::chrono::steady_clock::now() + 3s;
    while (calls < 2 && std::chrono::steady_clock::now() < limit)
    {
        controller.Update(xray, 0, true, ShiftKey::Increase);
        Check(controller.Busy(), "a discarded exception cannot swallow a new key");
        std::this_thread::yield();
    }
    release.set_value();
    Check(calls == 2 && !Empty(Poll(controller, xray)), "retry after stale failure");
}

void SmallShift(view::Xray xray)
{
    auto options = Options;
    options.delta = 1e-7F;
    xray.records[0].rows[view::XrayLayout::Observation + 1] = 1.F;
    ShiftController controller(options, Measure);
    controller.Update(xray, 0, true, ShiftKey::Decrease);
    auto const& value = Poll(controller, xray)->rows.at(0).value;
    Check(value != "1 -> 1", "a representable input change remains visible");
}

void Decisions(view::Xray const& xray)
{
    std::atomic<int> calls{0};
    ShiftController controller(Options, [&](auto const& options, auto const& header, auto const& row, float delta) {
        if (++calls == 1) throw std::runtime_error("unavailable policy");
        return Measure(options, header, row, delta);
    });
    Check(controller.Update(xray, 0, false, ShiftKey::Increase) == nullptr, "inactive key ignored");
    Check(Empty(controller.Update(xray, 2, true, ShiftKey::Increase)) && !controller.Busy(), "terminal has no action");
    Check(Empty(controller.Update(xray, 1, true, ShiftKey::Increase)) && !controller.Busy() && calls == 0,
        "an out-of-bounds shift never starts a measurement");

    controller.Update(xray, 0, true, ShiftKey::Increase);
    auto const* error = Poll(controller, xray);
    Check(Empty(error) && calls == 1 && !error->title.empty(), "worker exception leaves no comparison");
    controller.Update(xray, 0, true, ShiftKey::Reset);
    controller.Update(xray, 0, true, ShiftKey::Increase);
    auto const* result = Poll(controller, xray);
    Check(result && result->rows.size() == 5 && calls == 2, "retry shows input, action and all three categories");
    Check(result->rows[0].label == "[1] paddle_x" && result->rows[0].value == "0 -> 0.25"
            && result->rows[1].value == "1 -> 2" && result->rows[4].value == "20.00% -> 70.00%"
            && result->rows[4].chosen && !result->rows[3].chosen && result->rows[4].fraction == 0.7F,
        "comparison shows the shifted input, both actions and the selected probability");
    Check(Empty(controller.Update(xray, 0, true, ShiftKey::Reset)), "reset clears the visible response");
    controller.Update(xray, 0, true, ShiftKey::Decrease);
    result = Poll(controller, xray);
    Check(result && result->rows.size() == 5 && result->rows[0].value.find("-0.25") != std::string::npos,
        "decrease starts again at the recorded input");
    Check(Empty(controller.Update(xray, 1, true, ShiftKey::None)), "frame change drops visible results");
    Check(Empty(controller.Update(xray, 0, true, ShiftKey::None)), "returning to the first frame keeps it idle");
}

} // namespace

int main()
{
    try
    {
        auto const xray = Recording();
        Alignment(xray);
        Decisions(xray);
        LateFailure(xray);
        SmallShift(xray);
        for (auto cancel : {Cancel::MoveAwayAndBack, Cancel::Reset, Cancel::Hide})
        {
            DiscardPending(xray, cancel);
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
