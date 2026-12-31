// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The curves of the pages, run headless with the theme of the studio: the last label of the axis is whole, the
 *        pointer reads the update and the values under it, a level is named in the plot, and the axis follows a shorter run.
 */
#include "plot_curve.hpp"
#include "studio_theme.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <implot.h>
#include <implot_internal.h>

#include <cmath>
#include <functional>
#include <iostream>
#include <string>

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

bool Has(std::string const& text, char const* part)
{
    return text.find(part) != std::string::npos;
}

/** @brief A curve that rises by 1 at each of its updates, from `first`. */
editor::Series Rising(char const* name, int updates, double first = 1.0)
{
    editor::Series series;
    series.name = series.label = name;
    for (int update = 1; update <= updates; ++update)
    {
        series.updates.push_back(update);
        series.values.push_back(first + update - 1);
    }
    return series;
}

/** @brief Draws one frame of `content` in a page of this width. @return The text of the frame, as ImGui logs it. */
std::string Frame(std::function<void()> const& content, float width)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImVec2(width, ImGui::GetIO().DisplaySize.y));
    ImGui::Begin("page", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    content();
    std::string const text = ImGui::GetCurrentContext()->LogBuffer.c_str();
    ImGui::LogFinish();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief What a frame says of its plot. */
struct Seen final
{
    /** @brief The last update of the axis, and its place. */
    double last = 0.0;
    float end = 0.F;
    /** @brief The right side of the frame of the plot. */
    float frameEnd = 0.F;
    float frameHeight = 0.F;
    ImVec2 corner;
    ImVec2 size;
    std::string text;
};

/** @brief Draws curves until their axes have settled; the pointer is then at the height of the middle, over the update `read`, if any. */
Seen Draw(std::function<void()> const& curves, studio::CurvePlot const& plot = {}, double read = 0.0, float width = 700.F)
{
    Seen seen;
    ImVec2 pointer(-1.F, -1.F);
    auto const draw = [&]() {
        if (!studio::BeginCurvePlot("##curves", plot)) return;
        curves();
        seen.last = ImPlot::GetPlotLimits().X.Max;
        seen.end = ImPlot::PlotToPixels(seen.last, 0.0).x;
        seen.frameEnd = ImPlot::GetCurrentPlot()->FrameRect.Max.x;
        seen.frameHeight = ImPlot::GetCurrentPlot()->FrameRect.GetHeight();
        seen.corner = ImPlot::GetPlotPos();
        seen.size = ImPlot::GetPlotSize();
        if (read > 0.0) pointer = ImVec2(ImPlot::PlotToPixels(read, 0.0).x, seen.corner.y + 0.5F * seen.size.y);
        studio::EndCurvePlot();
    };
    for (int frame = 0; frame < 3; ++frame) seen.text = Frame(draw, width);
    if (read > 0.0)
    {
        ImGui::GetIO().AddMousePosEvent(pointer.x, pointer.y);
        for (int frame = 0; frame < 2; ++frame) seen.text = Frame(draw, width);
        ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
        std::string const text = seen.text;
        Frame(draw, width);
        seen.text = text;
    }
    return seen;
}

/** @brief The label of the last update is centred under the end of the curve: its half has its place in the frame. */
void TheLastLabelIsWhole()
{
    for (int const updates : {100, 1000, 20000})
    {
        for (float const width : {260.F, 700.F, 1300.F})
        {
            Seen const seen = Draw([&] { studio::PlotAccent(Rising("return", updates)); }, {}, 0.0, width);
            std::string const label = std::to_string(updates);
            float const half = 0.5F * ImGui::CalcTextSize(label.c_str()).x;
            Check(seen.last == updates && seen.end + half <= seen.frameEnd, "the label " + label + " is whole in a page of " + std::to_string(width)
                    + ": it ends at " + std::to_string(seen.end + half) + " of " + std::to_string(seen.frameEnd));
        }
    }
}

/** @brief The frame ends on a whole pixel, whatever the height asked for: its last line would else be cut. */
void TheFrameIsWhole()
{
    float const height = 6.5F * ImGui::GetFontSize();
    Check(height != std::floor(height), "the height asked for ends between two pixels");
    float const frame = Draw([] { studio::PlotAccent(Rising("return", 10)); }, {6.5F, false, false, false}).frameHeight;
    Check(frame == std::floor(height), "the frame is " + std::to_string(frame) + " pixels high for " + std::to_string(height));
}

void ThePointerReadsTheCurves()
{
    editor::Series const first = Rising("path", 100);
    editor::Series const second = Rising("crash", 100, 501.0);
    std::string const alone = Draw([&] { studio::PlotAccent(first); }, {}, 42.0).text;
    Check(Has(alone, "Update 42") && Has(alone, "42") && !Has(alone, "path"), "a curve alone: the update and its value: " + alone);
    std::string const both = Draw(
        [&] {
            studio::PlotCurve("path", first);
            studio::PlotCurve("crash", second);
        },
        {studio::CurvesHeightInEms, true, false, false}, 42.0)
                                 .text;
    Check(Has(both, "Update 42") && Has(both, "path") && Has(both, "crash") && Has(both, "542"), "several: each has its name and its value: " + both);
    editor::Series share = Rising("share", 10);
    for (double& value : share.values) value *= 0.05;
    std::string const percent = Draw([&] { studio::PlotAccent(share); }, {studio::CurveHeightInEms, false, false, true}, 5.0).text;
    Check(Has(percent, "Update 5") && Has(percent, "25 %"), "a fraction is read in percent: " + percent);
    Check(!Has(Draw([&] { studio::PlotAccent(first); }).text, "Update"), "nothing is read without the pointer");
}

/** @brief A level is named in the plot, and neither the name nor the line keeps the axis of a longer run that was there before. */
void ALevelIsNamedInThePlot()
{
    auto const draw = [](int updates) {
        return Draw([updates] {
            editor::Series const series = Rising("KL", updates);
            studio::PlotAccent(series);
            studio::PlotReference(&series, 3.0, "target KL");
        });
    };
    Seen const longer = draw(100);
    Check(Has(longer.text, "target KL") && longer.last == 100.0, "the level says what it is: " + longer.text);
    Seen const shorter = draw(30);
    Check(shorter.last == 30.0, "a run that starts again has its own axis: up to " + std::to_string(shorter.last));
}

/** @brief The colours of the curves of any plot are those of the studio. */
void TheCurvesHaveTheColoursOfTheStudio()
{
    bool own = true;
    for (std::size_t color = 0; color < studio::CurveColors.size(); ++color)
        own = own && ImGui::GetColorU32(ImPlot::GetColormapColor(static_cast<int>(color))) == ImGui::GetColorU32(studio::CurveColors[color]);
    Check(own, "each curve has its colour, the accent first");
    Check(ImPlot::GetColormapSize() == static_cast<int>(studio::CurveColors.size()), "every curve colour is in the colours of the plots");
}

int Run()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImNodes::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 900.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    studio::ApplyStudioTheme();

    TheLastLabelIsWhole();
    TheFrameIsWhole();
    ThePointerReadsTheCurves();
    ALevelIsNamedInThePlot();
    TheCurvesHaveTheColoursOfTheStudio();

    ImNodes::DestroyContext();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    return failures;
}

} // namespace

int main()
{
    if (Run() != 0)
    {
        std::cerr << failures << " curve check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio curve tests passed\n";
    return 0;
}
