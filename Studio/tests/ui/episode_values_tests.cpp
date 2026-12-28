// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/tests/ui/episode_values_tests.cpp
 * @brief The values of a recorded episode: what is read beside a replay, what a drawing gives at a step, and the panel.
 */
#include "episode_values_panel.hpp"

#include "ppokit/schema/compute_schema.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using editor::EpisodeRecording;
using editor::ValueSection;

int failures = 0;

void Check(bool condition, std::string const& what)
{
    if (condition) return;
    std::cerr << "FAILED: " << what << '\n';
    ++failures;
}

std::string ReadText(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), {}};
}

schema::TaskSchema Game()
{
    return schema::LoadTaskSchema(fs::path(PPOKIT_COMPUTED_FIXTURE) / "task.json");
}

std::string Drawing()
{
    return ReadText(fs::path(PPOKIT_COMPUTED_FIXTURE) / "compute.json");
}

/** @brief The state `step` of the invented game: the cart is at `step`, the beacon at 9. */
std::vector<double> SignalsAt(std::size_t step)
{
    return {static_cast<double>(step), 9.0, 0.5 * static_cast<double>(step)};
}

/** @brief Two episodes, of 3 and 2 decisions, with their signals when `signals` is true. */
void Record(fs::path const& replay, bool signals)
{
    compute::BlockValues const blocks(schema::ParseCompute(Drawing(), "compute.json", Game()));
    view::XrayHeader header;
    header.hasValue = true;
    header.observationGroups = {{"clock", 0, 1, 1, {"elapsed"}}, {"motion", 1, 2, 1, {"gap", "drift"}}};
    header.action = {"push.force"};
    header.heads.gaussianAxes = {0};
    header.rewardChannels = {"Near"};
    view::XrayWriter xray(view::XrayPathFor(replay), header);
    std::optional<view::ValueTraceWriter> trace;
    fs::remove(view::ValueTracePathFor(replay));
    if (signals) trace.emplace(view::ValueTracePathFor(replay), blocks.Columns());
    view::XrayLayout const& layout = xray.Layout();
    std::uint32_t episode = 0;
    for (std::uint32_t const steps : {3U, 2U})
    {
        for (std::uint32_t step = 0; step <= steps; ++step)
        {
            std::vector<double> computed(blocks.Size());
            blocks.Observe(SignalsAt(step), computed.data());
            std::vector<float> row(layout.RecordFloats());
            row[view::XrayLayout::Available] = 1.F;
            row[view::XrayLayout::Observation] = 100.F + static_cast<float>(step);
            row[view::XrayLayout::Observation + 1] = static_cast<float>((9.0 - step) / 3.0);
            row[layout.Action()] = 0.25F;
            row[layout.Value()] = 7.F;
            row[layout.Reward()] = row[layout.Reward() + 1] = static_cast<float>(10 * episode + step);
            bool const last = step == steps;
            xray.Write(episode, step, last ? PPOKIT_STEP_TERMINATED : PPOKIT_STEP_RUNNING, last, row.data());
            if (trace) trace->Write(episode, step, computed);
        }
        ++episode;
    }
    xray.Finish(true);
    if (trace) trace->Finish();
}

double At(EpisodeRecording const& recording, std::vector<double> const& row, ValueSection section, std::string const& name, std::size_t value = 0)
{
    editor::RecordedColumn const* const column = recording.Find(section, name);
    Check(column != nullptr, "the recording holds " + name);
    return column == nullptr ? -12345.0 : row[column->first + value];
}

void WhatIsRead(fs::path const& work)
{
    fs::path const replay = work / "read.ppkr";
    Record(replay, true);
    EpisodeRecording recording(replay);
    Check(recording.HasSignals() && recording.Problem().empty(), "the signals are found beside the replay");
    Check(recording.Episodes().size() == 2 && recording.Episodes()[0].steps == 3 && recording.Episodes()[1].steps == 2 && recording.Agents() == 1,
        "the episodes and their steps");
    editor::EpisodeValues const rows = recording.Read(1, 0);
    Check(rows.size() == 3, "one row per state, the last one included");
    Check(At(recording, rows[1], ValueSection::Signal, "place") == 1.0 && At(recording, rows[1], ValueSection::Signal, "place", 1) == 9.0
            && At(recording, rows[1], ValueSection::Block, "distance") == 8.0 && At(recording, rows[1], ValueSection::Input, "clock") == 101.0
            && At(recording, rows[1], ValueSection::Action, "push.force") == 0.25 && At(recording, rows[1], ValueSection::Critic, "V(s)") == 7.0
            && At(recording, rows[1], ValueSection::Reward, "Total") == 11.0 && At(recording, rows[1], ValueSection::Reward, "Near") == 11.0,
        "the chain, from the signal to the points, at the same step");
    Check(std::isnan(At(recording, rows[2], ValueSection::Action, "push.force")) && std::isnan(At(recording, rows[2], ValueSection::Reward, "Total"))
            && std::isnan(At(recording, rows[2], ValueSection::Critic, "V(s)")) && At(recording, rows[2], ValueSection::Signal, "place") == 2.0,
        "after the last step there is a state, no action and no points");
    Check(recording.Find(ValueSection::Signal, "place")->Label(1) == "place.beacon" && recording.Find(ValueSection::Block, "distance")->Label(0) == "distance"
            && recording.Find(ValueSection::Input, "motion")->Label(0) == "motion.gap",
        "a value is named as in the drawing");

    fs::path const old = work / "old.ppkr";
    Record(old, false);
    EpisodeRecording before(old);
    Check(!before.HasSignals() && before.Problem().empty() && before.Read(0, 0).size() == 4, "a recording made before still opens");
    fs::copy_file(view::XrayPathFor(old), view::XrayPathFor(work / "bad.ppkr"));
    std::ofstream(view::ValueTracePathFor(work / "bad.ppkr")) << "nothing";
    EpisodeRecording damaged(work / "bad.ppkr");
    Check(!damaged.HasSignals() && !damaged.Problem().empty() && damaged.Read(0, 0).size() == 4, "damaged signals are said, the rest is shown");
}

std::string Replaced(std::string text, std::string const& from, std::string const& to)
{
    std::size_t const at = text.find(from);
    Check(at != std::string::npos, "the text holds " + from);
    return at == std::string::npos ? text : text.replace(at, from.size(), to);
}

void OnADrawing(fs::path const& work)
{
    fs::path const replay = work / "drawn.ppkr";
    Record(replay, true);
    EpisodeRecording recording(replay);
    std::vector<double> const row = recording.Read(0, 0)[1];
    editor::DrawingValues drawing;
    std::string problem;
    drawing.Follow(Drawing(), Game());
    auto values = drawing.At(recording, row, problem);
    Check(problem.empty() && values["place"] == std::vector<double>{1.0, 9.0} && values["cart"] == std::vector<double>{1.0}
            && values["distance"] == std::vector<double>{8.0} && values["gap"] == std::vector<double>{8.0 / 3.0},
        "each block has its value: " + problem);
    Check(values["observation.motion"].size() == 2 && std::abs(values["observation.motion"][0] - 8.0 / 3.0) < 1e-6
            && values["observation.clock"] == std::vector<double>{101.0},
        "a group has what the network reads, computed or written by the game");

    // The drawing changed since the recording: it shows what it would have given.
    drawing.Follow(Replaced(Drawing(), "\"b\": 3", "\"b\": 2"), Game());
    Check(drawing.At(recording, row, problem)["gap"] == std::vector<double>{4.0}, "a block changed since shows its new value");
    drawing.Follow(Replaced(Drawing(), "[\"distance\", \"gap.a\"], ", ""), Game());
    Check(drawing.At(recording, row, problem).empty() && problem.find("not finished") != std::string::npos, "an unfinished drawing has no value: " + problem);

    fs::path const old = work / "unsigned.ppkr";
    Record(old, false);
    EpisodeRecording before(old);
    drawing.Follow(Drawing(), Game());
    Check(drawing.At(before, before.Read(0, 0)[1], problem).empty() && problem.find("no signals") != std::string::npos, "without signals it says so: " + problem);
    drawing.Follow({}, Game());
    Check(drawing.At(before, before.Read(0, 0)[1], problem)["observation.clock"] == std::vector<double>{101.0} && problem.empty(),
        "a game that writes everything shows its groups");
}

std::string Frame(studio::EpisodeValuesPanel& panel, fs::path const& replay, bool& asked)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("values", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(9);
    asked = panel.Draw(replay, "update 10", true) || asked;
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

void Click(studio::EpisodeValuesPanel& panel, fs::path const& replay, ImVec2 point, bool& asked)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(panel, replay, asked);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(panel, replay, asked);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(panel, replay, asked);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(panel, replay, asked);
}

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

void Panel(fs::path const& work)
{
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1200.F, 900.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    fs::path const replay = work / "panel.ppkr";
    studio::EpisodeValuesPanel panel;
    bool asked = false;
    std::string text = Frame(panel, replay, asked);
    Check(Has(text, "made without its X-ray") && !panel.OnDrawing(), "without a recording it says what to do: " + text);
    Record(replay, true);
    panel.GoTo(1);
    Frame(panel, replay, asked);
    text = Frame(panel, replay, asked);
    Check(Has(text, "Signals of the game") && Has(text, "place.cart") && Has(text, "Points of the step") && Has(text, "step 1 of 3") && Has(text, "101"),
        "the values of the step are listed: " + text);
    Check(panel.Chosen() == "place.cart", "the first value has its curve");
    auto const line = panel.Rows().find("distance");
    Check(line != panel.Rows().end(), "a block has its line");
    if (line != panel.Rows().end()) Click(panel, replay, line->second, asked);
    Check(panel.Chosen() == "distance", "a click chooses the curve: " + panel.Chosen());
    Check(!asked && !panel.OnDrawing(), "nothing goes on the drawing unasked");
    Click(panel, replay, panel.ShowCenter(), asked);
    std::string problem;
    Check(asked && panel.OnDrawing() && panel.OfDrawing(Drawing(), Game(), problem)["distance"] == std::vector<double>{8.0}, "Show on the drawing gives the step");
    panel.GoTo(99);
    text = Frame(panel, replay, asked);
    Check(panel.Step() == 3 && Has(text, "end, after step 3"), "the step stays within the episode: " + text);
    Record(replay, false);
    fs::last_write_time(view::XrayPathFor(replay), fs::last_write_time(view::XrayPathFor(replay)) + std::chrono::seconds(2));
    text = Frame(panel, replay, asked);
    Check(Has(text, "holds no signals") && Has(text, "What the network reads"), "a recording made before shows the rest: " + text);
    Check(studio::ShortValues({0.25, -1.0, 3.0, 4.0, 5.0}) == "0.25  -1  3  4 ..." && studio::ShortValues({1.0 / 3.0}) == "0.333", "a block shows a few characters");
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
}

} // namespace

int main()
{
    fs::path const work = fs::temp_directory_path() / "ppokit_episode_values_tests";
    fs::remove_all(work);
    fs::create_directories(work);
    try
    {
        WhatIsRead(work);
        OnADrawing(work);
        Panel(work);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        ++failures;
    }
    fs::remove_all(work);
    std::cout << (failures == 0 ? "episode values: ok" : "episode values: failed") << '\n';
    return failures == 0 ? 0 : 1;
}
