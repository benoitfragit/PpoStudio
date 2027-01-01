// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The parts shared by the views, run headless: a header whose actions answer a click,
 *        a status line in plain words, settings that say "default" or offer Reset, the link
 *        to the advanced settings, a sentence with blanks that wraps in a narrow column, and keys
 *        that stay those of their window.
 */
#include "page_text.hpp"
#include "card.hpp"
#include "form_panel.hpp"
#include "page_keys.hpp"
#include "segments.hpp"
#include "step_field.hpp"
#include "studio_icons.hpp"
#include "stepper.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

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

bool Has(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

/** @brief How many times `part` occurs in `text`. */
int Occurrences(std::string const& text, std::string const& part)
{
    int count = 0;
    for (std::size_t found = text.find(part); found != std::string::npos; found = text.find(part, found + part.size())) ++count;
    return count;
}

/** @brief Middle of the item just drawn. */
ImVec2 ItemCenter()
{
    ImVec2 const minimum = ImGui::GetItemRectMin();
    ImVec2 const maximum = ImGui::GetItemRectMax();
    return ImVec2((minimum.x + maximum.x) * 0.5F, (minimum.y + maximum.y) * 0.5F);
}

/**
 * @brief Draws one frame of `content` in a window of the given width.
 * @return The text of the frame, as ImGui logs it.
 */
std::string Frame(std::function<void()> const& content, float width = 1000.F)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImVec2(width, ImGui::GetIO().DisplaySize.y));
    ImGui::Begin("view", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::LogToBuffer(4);
    content();
    std::string const text = EndLog();
    ImGui::End();
    ImGui::Render();
    return text;
}

/** @brief Vertices of `color` drawn by a frame of `content`. */
int Painted(std::function<void()> const& content, ImVec4 color)
{
    Frame(content);
    ImU32 const wanted = ImGui::ColorConvertFloat4ToU32(color);
    int count = 0;
    for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
        for (ImDrawVert const& vertex : list->VtxBuffer) count += vertex.col == wanted ? 1 : 0;
    return count;
}

/** @brief A main button that cannot be pressed has no fill: its outline still says that it is a button. */
void DimmedButtonsHaveAnOutline()
{
    auto const button = [](bool enabled, bool primary) {
        return Painted([=] { studio::IconLabelButton("Train", studio::StudioIcon::Train, "", enabled, primary); }, studio::FrameOutline);
    };
    Check(button(false, true) > 0 && button(false, true) == button(false, false), "a dimmed main button is outlined as another button");
    Check(button(true, true) == 0, "one that can be pressed is a plain block");
}

/** @brief The text of the frame drawn with the pointer at `point`, long enough for a tooltip that waits a little. */
std::string Hover(std::function<void()> const& content, ImVec2 point, float width = 1000.F)
{
    constexpr int LongerThanTheDelay = 40;
    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
    for (int frame = 0; frame < LongerThanTheDelay; ++frame) Frame(content, width);
    std::string const text = Frame(content, width);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(content, width);
    return text;
}

/** @brief A left click at `point`: the pointer moves, presses, then releases. */
void Click(std::function<void()> const& content, ImVec2 point, float width = 1000.F)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(content, width);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(content, width);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(content, width);
    io.AddMousePosEvent(-1.F, -1.F);
    Frame(content, width);
}

void HeaderSaysWhatTheViewIsFor()
{
    std::optional<std::size_t> clicked;
    ImVec2 revert{};
    ImVec2 save{};
    bool saveEnabled = true;
    auto const draw = [&]() {
        // The actions end at the right edge of the title line: Save is the last one, Revert before it.
        ImGuiStyle const& style = ImGui::GetStyle();
        float const saveWidth = ImGui::CalcTextSize("Save").x + style.FramePadding.x * 2.F;
        float const revertWidth = ImGui::CalcTextSize("Revert").x + style.FramePadding.x * 2.F;
        ImVec2 const lineStart = ImGui::GetCursorScreenPos();
        float const lineEnd = lineStart.x + ImGui::GetContentRegionAvail().x;
        float const middle = lineStart.y + ImGui::GetFrameHeight() * 0.5F;
        save = ImVec2(lineEnd - saveWidth * 0.5F, middle);
        revert = ImVec2(lineEnd - saveWidth - style.ItemSpacing.x - revertWidth * 0.5F, middle);
        std::optional<std::size_t> const action = studio::ViewHeader("Training", "How PPO learns.",
            {{"Revert", "Reads training.json again."}, {"Save", "Writes training.json.", saveEnabled, true}},
            "2 unsaved changes");
        if (action)
        {
            clicked = action;
        }
    };
    std::string const text = Frame(draw);
    Check(Has(text, "Training") && !Has(text, "How PPO learns."), "the header shows the title of the view, not a sentence");
    // The "?" follows the title, whose width depends on the font.
    bool explained = false;
    for (float x = 40.F; x < 300.F && !explained; x += 6.F) explained = Has(Hover(draw, ImVec2(x, save.y)), "How PPO learns.");
    Check(explained, "the \"?\" beside the title says what the view is for");
    Check(Has(text, "2 unsaved changes") && Has(text, "Revert") && Has(text, "Save"),
        "the header shows its note and its actions");
    Click(draw, revert);
    Check(clicked == std::optional<std::size_t>(0), "a click on the first action returns its position");
    clicked.reset();
    Click(draw, save);
    Check(clicked == std::optional<std::size_t>(1), "a click on the second action returns its position");
    clicked.reset();
    saveEnabled = false;
    Click(draw, save);
    Check(!clicked, "a disabled action ignores the click");

    std::string const plain = Frame([]() { studio::ViewHeader("Task", nullptr); });
    Check(Has(plain, "Task"), "a header without purpose and actions shows its title");
}

void HeaderActionsFitANarrowWindow()
{
    float const width = 260.F;
    float right = 0.F;
    float under = 0.F;
    float top = 0.F;
    Frame([&]() {
        top = ImGui::GetCursorScreenPos().y;
        // Without a purpose the last item of the header is its last action.
        studio::ViewHeader("Evaluation of the trained policy", nullptr, {{"Evaluate now", nullptr}, {"Save", nullptr}});
        right = ImGui::GetItemRectMax().x;
        under = ImGui::GetItemRectMin().y;
    }, width);
    Check(right <= width, "on a narrow window the actions stay inside the window");
    Check(under > top + ImGui::GetTextLineHeight(), "under a title that leaves them no room");
}

/** @brief A header has one line: the last actions that do not fit go to its menu, the one to press never does. */
void HeaderKeepsOneLine()
{
    std::optional<std::size_t> clicked;
    float line = 0.F;
    auto const draw = [&]() {
        float const top = ImGui::GetCursorScreenPos().y;
        auto const chosen = studio::ViewHeader("Evaluation", nullptr,
            {{"Revert", nullptr}, {"Save", nullptr, true, true}, {"Evaluate now", nullptr}, {"Export", nullptr}});
        if (chosen) clicked = chosen;
        line = ImGui::GetCursorScreenPos().y - top;
    };
    std::string text = Frame(draw);
    float const wide = line;
    Check(Has(text, "[ Revert ] [ Save ] [ Evaluate now ] [ Export ]"), "with room for all, the header has them all: " + text);
    std::size_t const names = text.size();
    for (float const width : {340.F, 260.F, 180.F})
    {
        std::string const narrow = Frame(draw, width);
        bool inside = true;
        for (std::size_t action = 0; action < 4; ++action) inside = inside && studio::ViewActionCenter(action).x < width;
        Check(narrow.size() < names && line == wide && inside, "at " + std::to_string(width) + " the header still has one line: " + narrow);
        Check(Has(narrow, "[ Save ]") && !Has(narrow, "Export"), "the last one leaves first, the one to press stays: " + narrow);
    }
    Click(draw, studio::ViewActionCenter(3), 180.F);
    text = Frame(draw, 180.F);
    Check(!clicked && Has(text, "Export"), "the menu has it: " + text);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Escape, true);
    Frame(draw, 180.F);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Escape, false);
    Frame(draw, 180.F);
}

/** @brief The room of a page is the same with and without something to scroll. */
void AScrollBarMovesNothing()
{
    auto const room = [](int lines) {
        float width = 0.F;
        for (int frame = 0; frame < 3; ++frame)
        {
            Frame([&]() {
                studio::BeginPageArea("page", ImVec2(0.F, 0.F));
                width = ImGui::GetContentRegionAvail().x;
                for (int index = 0; index < lines; ++index) ImGui::TextUnformatted("line");
                ImGui::EndChild();
            });
        }
        return width;
    };
    float const little = room(1);
    Check(little > 0.F && room(500) == little && room(1) == little, "what is on the right stays where it is once the page scrolls");
}

void SectionSubtitleFitsTheColumn()
{
    auto const height = [](float width, char const* subtitle) {
        float used = 0.F;
        Frame([&]() {
            float const top = ImGui::GetCursorPosY();
            float const right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
            studio::SectionHeader("Find good settings", subtitle);
            used = ImGui::GetCursorPosY() - top;
            Check(ImGui::GetCurrentWindow()->DC.CursorMaxPos.x <= right + 1.F,
                "the section subtitle stays inside its column");
        }, width);
        return used;
    };
    char const* const subtitle = "a short search around the settings below";
    Check(height(1000.F, subtitle) == height(1000.F, nullptr), "a short subtitle shares the title line");
    float const stacked = height(320.F, subtitle);
    Check(stacked > height(320.F, nullptr), "the subtitle moves below the title when space runs out");
    Check(height(240.F, subtitle) > stacked,
        "a long subtitle wraps below the section title");
}

void StatusLineSaysTheStateInPlainWords()
{
    std::string const text = Frame([]() {
        studio::StatusLine(editor::Health::Good, "Ready to train.");
        studio::StatusLine(editor::Health::Watch, "network.json cannot be opened.", "Open the file and fix line 12.");
    });
    Check(Has(text, "Ready to train."), "a status line shows its sentence");
    Check(Has(text, "network.json cannot be opened.") && Has(text, "Open the file and fix line 12."),
        "a status line shows what is wrong and what to do");
}

/** @brief A state on one line: what is under it does not move when the words get longer, and nothing of them is lost. */
void AStateKeepsItsLine()
{
    std::string const refusal = "Not saved: stage 'far' sets the distance from 0.5 to 9, and the task allows 0.2 to 1.5.";
    std::string sentence;
    std::string detail;
    ImVec2 middle{};
    ImVec2 under{};
    auto const draw = [&]() {
        studio::StatusInLine(editor::Health::Watch, sentence, detail, 200.F);
        middle = ItemCenter();
        ImGui::Button("under");
        under = ItemCenter();
    };
    sentence = "Not started yet.";
    Frame(draw);
    float const rest = under.y;
    sentence = refusal;
    std::string const text = Frame(draw);
    Check(under.y == rest && Has(text, refusal), "a long state takes the line of a short one: " + text);
    Check(middle.x * 2.F < 230.F, "it ends where it was told to");
    Check(Occurrences(Hover(draw, middle), refusal) == 2, "and it is whole in its tooltip");
    sentence = "Far";
    detail = refusal;
    Frame(draw);
    Check(under.y == rest && Occurrences(Hover(draw, middle), refusal) == 2, "so is its detail");
}

/** @brief A list whose values are wider than a field gives them their room, and keeps the names in their column. */
void WideValuesHaveTheirRoom()
{
    constexpr float RangeInEms = 16.F;
    float valueRoom = 0.F;
    float valueStart = 0.F;
    auto const list = [&](float valueInEms) {
        Frame([&]() {
            if (!studio::BeginSettings("ranges", valueInEms)) return;
            studio::SettingLabel("Distance", nullptr);
            valueStart = ImGui::GetCursorScreenPos().x;
            valueRoom = ImGui::GetContentRegionAvail().x;
            studio::SettingState(studio::SettingMark::Changed);
            studio::EndSettings();
        });
    };
    list(0.F);
    float const usualStart = valueStart;
    Check(valueRoom < RangeInEms * ImGui::GetFontSize(), "a list of fields has the usual column of values");
    list(RangeInEms);
    Check(valueRoom >= RangeInEms * ImGui::GetFontSize() - 0.5F && valueStart == usualStart,
        "a list of ranges has a wider one, that starts at the same place");
}

void ChangedSettingsGoBackToTheirDefault()
{
    double learningRate = 1e-3;
    double const defaultRate = 3e-4;
    ImVec2 reset{};
    ImVec2 help{};
    auto const draw = [&]() {
        studio::SectionHeader("Main settings", "five of them");
        if (!studio::BeginSettings("main"))
        {
            return;
        }
        studio::BeginSettingRow("Learning rate");
        help = ImVec2(ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + ImGui::GetFontSize() * 0.5F, ItemCenter().y);
        studio::SettingExplanation("Size of each learning step.");
        ImGui::InputDouble("##learning-rate", &learningRate);
        bool const changed = learningRate != defaultRate;
        if (studio::SettingState(changed ? studio::SettingMark::Changed : studio::SettingMark::Default,
                changed ? "0.0003" : nullptr))
        {
            learningRate = defaultRate;
        }
        reset = ItemCenter();
        studio::SettingLabel("Data per update", nullptr);
        ImGui::TextUnformatted("2048");
        studio::SettingUnit("steps");
        studio::SettingState(studio::SettingMark::None, "this PC has 16 threads");
        studio::EndSettings();
    };
    std::string const changed = Frame(draw);
    Check(Has(changed, "Main settings") && Has(changed, "five of them"), "a section shows its title and its subtitle");
    Check(Has(changed, "Learning rate") && !Has(changed, "Size of each learning step."), "a setting shows its name alone");
    Check(Has(Hover(draw, help), "Size of each learning step."), "the \"?\" beside its name explains it");
    Check(!Has(changed, "0.0003") && Has(Hover(draw, reset), "Back to 0.0003"), "a changed setting has an icon that says its default");
    Check(Has(changed, "steps") && Has(changed, "this PC has 16 threads"), "a setting shows its unit and its comparison");
    Click(draw, reset);
    Check(learningRate == defaultRate, "it puts the default value back");
    std::string const atDefault = Frame(draw);
    Check(!Has(atDefault, "default") && !Has(Hover(draw, reset), "Back to"), "a setting at its default says nothing about it");
}

void SettingsFitAfterResize()
{
    bool changed = true;
    ImVec2 reset{};
    bool resetFits = false;
    float labelSpace = 0.F;
    float labelBottom = 0.F;
    float valueTop = 0.F;
    int rows = 0;
    auto const draw = [&]() {
        if (!studio::BeginSettings("resize")) return;
        studio::BeginSettingRow("Learning rate", true);
        labelSpace = ImGui::GetContentRegionAvail().x;
        labelBottom = ImGui::GetItemRectMax().y;
        studio::SettingExplanation("Size of each learning step.");
        ImGui::Button("0.001");
        valueTop = ImGui::GetItemRectMin().y;
        if (studio::SettingState(changed ? studio::SettingMark::Changed : studio::SettingMark::Default,
                changed ? "0.0003" : nullptr))
        {
            changed = false;
        }
        reset = ItemCenter();
        float const left = ImGui::GetWindowPos().x;
        resetFits = ImGui::GetItemRectMin().x >= left && ImGui::GetItemRectMax().x <= left + ImGui::GetWindowWidth();
        studio::SettingLabel("Data per update", nullptr);
        ImGui::TextUnformatted("2048");
        studio::SettingUnit("steps");
        studio::SettingState(studio::SettingMark::None);
        rows = ImGui::TableGetRowIndex() + 1;
        studio::EndSettings();
    };
    for (float width : {1050.F, 380.F, 320.F, 1050.F})
    {
        changed = true;
        std::string const text = Frame(draw, width);
        if (width == 1050.F)
        {
            Check(valueTop < labelBottom, "wide settings place the editor beside the label");
        }
        else
        {
            Check(labelSpace > width * 0.8F && valueTop >= labelBottom, "narrow settings give the label its own line");
        }
        Check(rows == 2 && Has(text, "steps"), "each setting keeps one row and its unit");
        Check(resetFits && Has(Hover(draw, reset, width), "Back to 0.0003"), "the way back to the default stays inside the window");
        ImVec2 const icon = reset;
        Click(draw, icon, width);
        Check(!changed && !Has(Hover(draw, icon, width), "Back to"), "it responds and disappears at the default");
    }
}

/** @brief What one step of each kind gives, up then down again. */
void NumbersMoveByOneStep()
{
    using studio::NumberStep;
    struct Case { double value; studio::NumberRange range; double up; double down; };
    Case const cases[] = {
        {4., {1., 64., NumberStep::One, true}, 5., 3.},
        {64., {1., 64., NumberStep::One, true}, 64., 63.},
        {512., {1., 1e6, NumberStep::Factor, true}, 1024., 256.},
        {1., {1., 1e6, NumberStep::Factor, true}, 2., 1.},
        {0.0003, {0., 1., NumberStep::Factor}, 0.0006, 0.00015},
        {0.99, {0., 0.9999, NumberStep::Horizon}, 0.995, 0.98},
        {1., {0., 1., NumberStep::Horizon}, 1., 0.999},
        {0.2, {0., 1., NumberStep::Digit}, 0.3, 0.1},
        {0.1, {0., 1., NumberStep::Digit}, 0.2, 0.09},
        {0., {0., 1., NumberStep::Digit}, 0.01, 0.},
        {0.01, {0., 1., NumberStep::Digit}, 0.02, 0.},
        {0.5, {0., 100., NumberStep::Digit}, 0.6, 0.4},
        {0.1, {0., 100., NumberStep::Digit}, 0.2, 0.},
        {-0.5, {-100., 100., NumberStep::Digit}, -0.4, -0.6},
        {0.05, {0., 100., NumberStep::Digit}, 0.06, 0.04},
    };
    for (Case const& tried : cases)
    {
        double const up = studio::SteppedNumber(tried.value, tried.range, true);
        double const down = studio::SteppedNumber(tried.value, tried.range, false);
        Check(std::abs(up - tried.up) < 1e-12 && std::abs(down - tried.down) < 1e-12,
            std::to_string(tried.value) + " goes to " + std::to_string(up) + " and to " + std::to_string(down));
    }
    Check(studio::SteppedNumber(4., {1., 64., NumberStep::One, true}, true, true) == 14., "Ctrl makes ten steps at once");
}

/** @brief The fields of a list have the same ends, whatever they hold and whatever follows them. */
void FieldsShareOneWidth()
{
    double rate = 3e-4;
    double steps = 2048.;
    int choice = 0;
    char const* const choices[] = {"one", "another"};
    std::vector<ImVec2> ends;
    auto const draw = [&]() {
        ends.clear();
        auto const keep = [&] { ends.push_back(ImVec2(ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().x)); };
        if (!studio::BeginSettings("fields")) return;
        studio::SettingLabel("A choice", nullptr);
        ImGui::Combo("##choice", &choice, choices, 2);
        keep();
        studio::SettingState(studio::SettingMark::None);
        studio::SettingLabel("A rate with a longer name", "Its explanation.");
        studio::StepField("##rate", rate, {0., 1., studio::NumberStep::Factor});
        keep();
        studio::SettingState(studio::SettingMark::Changed, "0.001");
        studio::SettingLabel("Data", nullptr);
        studio::StepField("##steps", steps, {1., 1e6, studio::NumberStep::Factor, true});
        keep();
        studio::SettingUnit("steps");
        studio::SettingState(studio::SettingMark::None, "a note");
        studio::EndSettings();
    };
    for (float const width : {1000.F, 320.F})
    {
        Frame(draw, width);
        Frame(draw, width);
        for (ImVec2 const& end : ends)
            Check(end.x == ends.front().x && end.y == ends.front().y, "a field goes from " + std::to_string(end.x) + " to " + std::to_string(end.y)
                    + ", the first from " + std::to_string(ends.front().x) + " to " + std::to_string(ends.front().y));
    }
}

void AdvancedSettingsFoldAndUnfold()
{
    bool shown = false;
    ImVec2 link{};
    auto const draw = [&]() {
        studio::AdvancedSettingsFold(8, shown);
        link = ImVec2(ImGui::GetWindowPos().x + ImGui::GetStyle().WindowPadding.x + 20.F, ImGui::GetItemRectMin().y + 4.F);
    };
    std::string const hidden = Frame(draw);
    Check(Has(hidden, "Advanced settings") && Has(hidden, "8"), "folded, the advanced settings are named and counted: " + hidden);
    Click(draw, link);
    Check(shown, "a click on their name shows the advanced settings");
    Click(draw, link);
    Check(!shown, "another one folds them again");
}

void SentenceWithBlanksWraps()
{
    double threshold = 92.;
    int window = 200;
    int mode = 0;
    char const* const modes[] = {"success", "return"};
    float right = 0.F;
    float lastLine = 0.F;
    float firstLine = 0.F;
    auto const draw = [&]() {
        studio::FillInSentence rule;
        rule.Text("Move to the next stage when");
        firstLine = ImGui::GetItemRectMin().y;
        rule.Choice("##mode", mode, modes, 2, 6.F);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("reaches");
        rule.Number("##threshold", threshold, "%.0f", 4.F);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("over the last");
        rule.Whole("##window", window, 4.F);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("episodes.");
        right = std::max(right, ImGui::GetItemRectMax().x);
        lastLine = ImGui::GetItemRectMin().y;
    };
    std::string const wide = Frame(draw, 1000.F);
    Check(Has(wide, "Move") && Has(wide, "episodes."), "the sentence shows its words");
    Check(lastLine - firstLine < ImGui::GetTextLineHeight(), "on a wide column the sentence holds on one line");
    right = 0.F;
    float const narrow = 240.F;
    Frame(draw, narrow);
    Check(right <= narrow, "on a narrow column no word or blank passes the edge");
    Check(lastLine > firstLine + ImGui::GetTextLineHeight(), "on a narrow column the sentence wraps");
}

void SentenceHoldsBoxesButtonsAndLinks()
{
    bool during = false;
    bool removed = false;
    bool added = false;
    ImVec2 box;
    ImVec2 button;
    ImVec2 link;
    float right = 0.F;
    auto const draw = [&]() {
        studio::FillInSentence rule;
        rule.Checkbox("During training, run it", during);
        box = ImVec2(ImGui::GetItemRectMin().x + ImGui::GetFrameHeight() * 0.5F, ItemCenter().y);
        right = std::max(right, ImGui::GetItemRectMax().x);
        rule.Text("and stop when the campaign passes");
        removed = rule.Button("x##condition") || removed;
        button = ItemCenter();
        right = std::max(right, ImGui::GetItemRectMax().x);
        added = rule.Link("+ condition") || added;
        link = ItemCenter();
        right = std::max(right, ImGui::GetItemRectMax().x);
    };
    std::string const text = Frame(draw);
    Check(Has(text, "[ ] During training, run it") && Has(text, "[ x ]") && Has(text, "+ condition"),
        "a sentence holds a box, a button and a link: " + text);
    Click(draw, box);
    Check(during, "the box of a sentence is checked by a click");
    Click(draw, button);
    Check(removed, "the button of a sentence answers a click");
    Click(draw, link);
    Check(added, "the link of a sentence answers a click");
    right = 0.F;
    float const narrow = 200.F;
    Frame(draw, narrow);
    Check(right <= narrow, "on a narrow column the box, the button and the link stay inside");
}

void ColumnIsBounded()
{
    float columnWidth = 0.F;
    Frame([&]() {
        if (studio::BeginViewColumn("column"))
        {
            columnWidth = ImGui::GetContentRegionAvail().x;
            ImGui::TextUnformatted("content");
        }
        studio::EndViewColumn();
    }, 1400.F);
    Check(columnWidth > 0.F && columnWidth <= studio::ViewColumnWidth, "the reading column is bounded on a wide window");
}

/** @brief True when every vertex the window drew from `first` on lies between `left` and `right`. */
bool DrawnWithin(ImDrawList const& drawList, int first, float left, float right)
{
    for (int index = first; index < drawList.VtxBuffer.Size; ++index)
    {
        float const x = drawList.VtxBuffer[index].pos.x;
        if (x < left - 1.F || x > right + 1.F)
        {
            return false;
        }
    }
    return drawList.VtxBuffer.Size > first;
}

void BarsStayInsideTheirWidth()
{
    bool thin = false;
    float width = 0.F;
    Frame([&]() {
        ImDrawList const& drawList = *ImGui::GetWindowDrawList();
        float const left = ImGui::GetCursorScreenPos().x;
        int const first = drawList.VtxBuffer.Size;
        studio::ThinBar(1.7F, 120.F);
        width = ImGui::GetItemRectSize().x;
        thin = DrawnWithin(drawList, first, left, left + 120.F);
    });
    Check(width == 120.F, "a bar takes the width asked");
    Check(thin, "a share above 1 fills the bar and no more");
}

/** @brief Box around what the last frame drew in `color`, whatever its opacity; inverted when it drew nothing in it. */
ImRect Drawn(ImVec4 color)
{
    ImU32 const wanted = ImGui::ColorConvertFloat4ToU32(color) & ~IM_COL32_A_MASK;
    ImRect box(FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX);
    for (ImDrawList const* const list : ImGui::GetDrawData()->CmdLists)
    {
        for (ImDrawVert const& vertex : list->VtxBuffer)
        {
            if ((vertex.col & ~IM_COL32_A_MASK) == wanted && (vertex.col & IM_COL32_A_MASK) != 0) box.Add(vertex.pos);
        }
    }
    return box;
}

/** @brief The dot of the last tab stands between its name and the "?", and its help is written like any other. */
void TheDotOfATabIsBesideTheHelp()
{
    auto const draw = []() {
        studio::SetPageTabs({{"Task", "What the agent sees."},
                                {"Curriculum", "The file does not read.", studio::PageMark::Problem}}, 1);
        studio::ViewHeader("Curriculum", "Easy games first.");
        studio::TakePageTab();
    };
    Frame(draw);
    ImRect const dot = Drawn(studio::HealthColor(editor::Health::Watch));
    Check(!dot.IsInverted(), "the tab has its dot");
    std::string const text = Hover(draw, dot.GetCenter());
    Check(Has(text, "The file does not read.") && !Has(text, "Easy games first."),
        "the pointer on the dot of a tab is not on the \"?\" of the page: " + text);
    ImGuiWindow const* const tooltip = ImGui::FindWindowByName("##Tooltip_00");
    Check(tooltip != nullptr && tooltip->ContentSize.y == ImGui::GetFontSize(),
        "the help of a tab has the size of the text, not of the names of the tabs");
}

/** @brief The dot of a choice comes and goes while a page is read: no name moves, and the dot keeps to its choice. */
void TheDotOfAChoiceMovesNothing()
{
    auto const draw = [](bool marked) {
        return [marked]() {
            studio::Segments("views", {{"Rewards", "", false}, {"Learning", "", marked}, {"Probes", "", false}}, 0);
        };
    };
    Frame(draw(false));
    ImVec2 const learning = studio::SegmentCenter(1);
    ImVec2 const probes = studio::SegmentCenter(2);
    Check(Drawn(studio::HealthColor(editor::Health::Watch)).IsInverted(), "a choice without a remark has no dot");
    Frame(draw(true));
    ImRect const dot = Drawn(studio::HealthColor(editor::Health::Watch));
    Check(!dot.IsInverted() && dot.Min.x > learning.x && dot.Max.x < probes.x, "the dot is in its choice");
    Check(studio::SegmentCenter(1).x == learning.x && studio::SegmentCenter(2).x == probes.x, "and moves neither its name nor the next one");
}

/** @brief A text with exactly its width is drawn whole, wherever the rounding puts it. */
void ATextThatFitsIsNeverCut()
{
    static constexpr char Words[] = "Training."; // static: read in the lambdas under it
    auto const glyphs = [](float left, float missing) {
        int vertices = 0;
        Frame([&]() {
            ImGui::SetCursorScreenPos(ImVec2(left, 20.F));
            int const first = ImGui::GetWindowDrawList()->VtxBuffer.Size;
            studio::TrimmedText(Words, ImGui::CalcTextSize(Words).x - missing, studio::MutedText);
            vertices = ImGui::GetWindowDrawList()->VtxBuffer.Size - first;
        });
        return vertices / 4;
    };
    int const whole = static_cast<int>(sizeof(Words)) - 1;
    bool fits = true;
    for (int place = 0; place < 400; ++place) fits = fits && glyphs(20.F + 0.37F * static_cast<float>(place), 0.F) == whole;
    Check(fits, "a text that fits keeps all its letters");
    Check(glyphs(20.F, 12.F) != whole, "one that does not is cut");
    auto const tooltip = [](float width) {
        ImVec2 text;
        auto const draw = [&]() {
            studio::TrimmedText(Words, width, studio::MutedText, "What it is.");
            text = ItemCenter();
        };
        Frame(draw);
        return Hover(draw, text);
    };
    Check(Has(tooltip(500.F), "What it is.") && Has(tooltip(30.F), std::string(Words) + "\nWhat it is."), "its tooltip explains it, and has it whole once it is cut");
}

int errors = 0;

/** @brief Figures out of sight, or in a window too small for them, are skipped without an error of ImGui. */
void FiguresOutOfSightAreSkipped()
{
    ImGuiContext& context = *ImGui::GetCurrentContext();
    context.ErrorCallback = [](ImGuiContext*, void*, char const*) { ++errors; };
    bool const stops = ImGui::GetIO().ConfigErrorRecoveryEnableAssert;
    ImGui::GetIO().ConfigErrorRecoveryEnableAssert = false;
    auto const draw = [](float top, bool read) {
        return [top, read]() {
            // ImGui hides nothing from a log: without one, a card out of sight is skipped.
            if (!read) ImGui::LogFinish();
            ImGui::SetCursorPosY(top);
            studio::BeginCard("card", "Card");
            studio::BeginFigures("figures", 2);
            studio::DrawFigure({"Update", "100", "ended", editor::Health::Unknown, ""});
            studio::DrawFigure({"Success", "56 %", "goal 95 %", editor::Health::Watch, ""});
            studio::EndFigures();
            studio::EndCard();
        };
    };
    Frame(draw(0.F, true));
    Check(Has(Frame(draw(0.F, true)), "56 %"), "the figures of a card are drawn");
    for (float const top : {20000.F, 20000.F, 0.F, 20000.F, 20000.F}) Frame(draw(top, false));
    Check(errors == 0, "a card out of sight ends no table that was not begun");
    ImGui::GetIO().ConfigErrorRecoveryEnableAssert = stops;
    context.ErrorCallback = nullptr;
}

/** @brief The accent says "this one works now": it never colors what cannot be clicked. */
void TheAccentMarksWhatCanBeClicked()
{
    ImU32 const accent = ImGui::ColorConvertFloat4ToU32(studio::PrimaryAccent);
    bool enabled = true;
    auto const button = [&]() {
        ImGui::BeginDisabled(!enabled);
        studio::AccentButton("Save");
        ImGui::EndDisabled();
    };
    auto const filled = [&]() {
        ImVector<ImDrawVert> const& vertices = ImGui::GetDrawData()->CmdLists[0]->VtxBuffer;
        return std::any_of(vertices.begin(), vertices.end(), [&](ImDrawVert const& vertex) { return vertex.col == accent; });
    };
    Frame(button);
    Check(filled(), "the main button of a question is filled like Train");
    enabled = false;
    Frame(button);
    Check(!filled(), "it is dimmed when it cannot be clicked");

    auto const header = [&]() { studio::ViewHeader("Training", nullptr, {{"Save", nullptr, enabled, true}}); };
    Frame(header);
    Check(Drawn(studio::PrimaryAccent).IsInverted(), "Save has no accent when there is nothing to save");
    enabled = true;
    Frame(header);
    Check(!Drawn(studio::PrimaryAccent).IsInverted(), "it has it when there is");
}

/** @brief One key pressed, then released. */
void Press(std::function<void()> const& content, ImGuiKey key)
{
    ImGui::GetIO().AddKeyEvent(key, true);
    Frame(content);
    ImGui::GetIO().AddKeyEvent(key, false);
    Frame(content);
}

/** @brief A dialog has its main button on the right; Enter presses it, Escape cancels, and a field takes Escape first. */
void DialogsAnswerTheSameEverywhere()
{
    using studio::FormAnswer;
    std::string text;
    char typed[16] = "lander";
    bool open = false;
    bool ready = true;
    FormAnswer answer = FormAnswer::None;
    std::function<void()> const page = [&]
    {
        if (std::exchange(open, false)) studio::OpenDialog("Rename###rename");
        if (!studio::BeginDialog("Rename###rename")) return;
        ImGui::InputText("##name", typed, sizeof typed);
        FormAnswer const given = studio::FormButtons({"Rename", studio::StudioIcon::Check, "Give it this name.", ready}, {"Discard"});
        if (given != FormAnswer::None)
        {
            answer = given;
            studio::CloseDialog();
        }
        studio::EndDialog();
    };
    auto const ask = [&]
    {
        open = true;
        answer = FormAnswer::None;
        for (int frame = 0; frame < 3; ++frame) text = Frame(page);
    };
    auto const center = [](FormAnswer button) { return studio::FormButtonCenter(button); };

    ask();
    Check(Has(text, "Rename") && !Has(text, "###"), "a dialog shows its title, not its identifier: " + text);
    Check(center(FormAnswer::Other).x < center(FormAnswer::Cancel).x && center(FormAnswer::Cancel).x < center(FormAnswer::Accept).x
            && center(FormAnswer::Other).y == center(FormAnswer::Accept).y,
        "its buttons are on one line: the other one on the left, then Cancel and the main one");
    Click(page, center(FormAnswer::Other));
    Check(answer == FormAnswer::Other, "the button on the left answers");
    ask();
    Press(page, ImGuiKey_Enter);
    Check(answer == FormAnswer::Accept, "Enter presses the main button");
    ready = false;
    ask();
    Press(page, ImGuiKey_Enter);
    Check(answer == FormAnswer::None, "not while it is dimmed");
    Press(page, ImGuiKey_Escape);
    Check(answer == FormAnswer::Cancel, "Escape cancels");
    ready = true;
    ask();
    ImGuiWindow const* const dialog = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
    Click(page, ImVec2(dialog->Pos.x + 40.F, (center(FormAnswer::Accept).y + dialog->Pos.y) * 0.5F));
    Check(ImGui::GetIO().WantTextInput, "a click in the field gives it the keyboard");
    Press(page, ImGuiKey_Escape);
    Check(answer == FormAnswer::None && !ImGui::GetIO().WantTextInput, "Escape leaves the field first");
    Press(page, ImGuiKey_Escape);
    Check(answer == FormAnswer::Cancel, "then the dialog");
}

/** @brief Beside the game a dialog is in the middle of the room that is left: nothing of it is under the game. */
void DialogsStayBesideTheGame()
{
    constexpr float Game = 500.F;
    bool open = true;
    bool beside = true;
    auto const page = [&]
    {
        if (beside) studio::LeaveRightSide(Game);
        if (std::exchange(open, false)) studio::OpenDialog("Stop?###stop");
        if (!studio::BeginDialog("Stop?###stop")) return;
        if (studio::FormButtons({"Stop", studio::StudioIcon::Check}) != studio::FormAnswer::None) studio::CloseDialog();
        studio::EndDialog();
    };
    auto const middleIs = [&](float x)
    {
        for (int frame = 0; frame < 3; ++frame) Frame(page);
        ImGuiWindow const* const dialog = ImGui::GetCurrentContext()->OpenPopupStack.back().Window;
        return dialog->Pos.x > 0.F && std::abs(dialog->Pos.x + dialog->Size.x * 0.5F - x) <= 1.F;
    };
    float const window = ImGui::GetIO().DisplaySize.x;
    Check(middleIs((window - Game) * 0.5F), "beside the game, a dialog is in the middle of the page");
    beside = false;
    Check(middleIs(window * 0.5F), "without it, in the middle of the window");
    Press(page, ImGuiKey_Escape);
}

/** @brief Beside the game, the tooltip of a button at the edge of the page stays on the page. */
void TooltipsStayBesideTheGame()
{
    constexpr float Game = 500.F;
    float const edge = ImGui::GetIO().DisplaySize.x - Game;
    bool beside = true;
    ImVec2 button;
    auto const page = [&]
    {
        if (beside) studio::LeaveRightSide(Game);
        ImGui::SetCursorScreenPos(ImVec2(edge - 60.F, 100.F));
        ImGui::Button("Add");
        button = ItemCenter();
        studio::ItemTooltip("Stop the running program to edit this task.", ImGuiHoveredFlags_None);
    };
    Frame(page);
    ImGui::GetIO().AddMousePosEvent(button.x, button.y);
    auto const tooltip = [&]
    {
        for (int frame = 0; frame < 3; ++frame) Frame(page);
        ImGuiWindow const* const window = ImGui::FindWindowByName("##Tooltip_00");
        bool const shown = window != nullptr && window->Active && !window->Hidden;
        return shown ? ImVec2(window->Pos.x + window->Size.x, window->Pos.y) : ImVec2(-1.F, -1.F);
    };
    ImVec2 const moved = tooltip();
    Check(moved.x > 0.F && moved.x <= edge && moved.y > button.y, "the tooltip is under the button, and not under the game");
    beside = false;
    Check(tooltip().x > edge, "without the game it goes where there is room");
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(page);
}

/** @brief Escape, or the same text typed again, gives back the number of the start with the digits the field does not show. */
void ANumberLeftAsItWasKeepsItsDigits()
{
    constexpr double Rate = 0.000123456789;
    double rate = Rate;
    ImVec2 field{};
    auto const draw = [&] {
        ImGui::SetNextItemWidth(200.F);
        studio::StepField("##rate", rate, {0., 1., studio::NumberStep::Factor});
        field = ImVec2(ImGui::GetItemRectMin().x + 20.F, (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y) * 0.5F);
    };
    auto const type = [&](char const* text) {
        ImGui::GetIO().AddInputCharactersUTF8(text);
        for (int frame = 0; frame < 3; ++frame) Frame(draw);
    };
    Frame(draw);
    Click(draw, field);
    type("9");
    Check(rate == 1., "the number typed is taken at once, within its range: " + std::to_string(rate));
    Press(draw, ImGuiKey_Escape);
    Frame(draw);
    Check(rate == Rate, "Escape gives the number back whole");
    Click(draw, field);
    type("0.000123457");
    Press(draw, ImGuiKey_Enter);
    Frame(draw);
    Check(rate == Rate, "what the field showed is no other number");
}

/** @brief Tab goes through the fields of a page, whatever the cards they are in. */
void TabLeavesACard()
{
    char first[16] = "one";
    char second[16] = "two";
    ImVec2 field;
    bool inSecond = false;
    auto const page = [&]
    {
        studio::BeginCard("first", "First");
        ImGui::InputText("##first", first, sizeof first);
        field = ItemCenter();
        studio::EndCard();
        studio::BeginCard("second", "Second");
        ImGui::InputText("##second", second, sizeof second);
        inSecond = ImGui::IsItemActive();
        studio::EndCard();
    };
    Frame(page);
    Click(page, field);
    Check(ImGui::GetIO().WantTextInput && !inSecond, "a click in the first card gives its field the keyboard");
    Press(page, ImGuiKey_Tab);
    Frame(page);
    Check(inSecond, "Tab goes to the field of the next card");
    Press(page, ImGuiKey_Escape);
}

/** @brief The steps of a form on one line: their names in order, a click on one that can be shown, and why another cannot be yet. */
void StepsAreNamedAndClicked()
{
    std::optional<std::size_t> clicked;
    ImVec2 first{};
    ImVec2 last{};
    float right = 0.F;
    auto const steps = [&]
    {
        // The line of the steps takes the width: the first one starts it, the last one ends it.
        ImVec2 const corner = ImGui::GetCursorScreenPos();
        float const inside = ImGui::GetFontSize();
        right = corner.x + ImGui::GetContentRegionAvail().x;
        first = ImVec2(corner.x + inside, corner.y + inside * 0.8F);
        last = ImVec2(right - inside, corner.y + inside * 0.8F);
        if (auto const step = studio::Stepper({"Name", "Rules", "Players"}, 1, 2)) clicked = step;
        Check(ImGui::GetCurrentWindow()->DC.CursorMaxPos.x <= right + 1.F, "the steps stay inside their width");
    };
    std::string const text = Frame(steps);
    std::size_t const rules = text.find("Rules");
    Check(text.find("Name") < rules && rules != std::string::npos && rules < text.find("Players"), "the steps are named, in order: " + text);
    Check(Has(text, "2") && Has(text, "3") && !Has(text, "1"), "each has its number, or a tick once it is done: " + text);
    Click(steps, first);
    Check(clicked == std::optional<std::size_t>(0), "a click on a step that is done asks for it");
    clicked.reset();
    Click(steps, last);
    Check(!clicked, "one that comes later cannot be asked for");
    ImGui::GetIO().AddMousePosEvent(last.x, last.y);
    bool told = false;
    for (int frame = 0; frame < 60 && !told; ++frame) told = Has(Frame(steps), "Finish the steps before it first.");
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Check(told, "and says why");
}

/** @brief A context of its own, current while a page is drawn in it. */
class OwnContext final
{
public:
    OwnContext() : context_(ImGui::CreateContext())
    {
        ImGui::SetCurrentContext(context_);
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(1400.F, 1000.F);
        io.DeltaTime = 1.F / 60.F;
        io.IniFilename = nullptr;
        unsigned char* pixels = nullptr;
        int width = 0;
        int height = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    }
    ~OwnContext() { ImGui::DestroyContext(context_); }
    OwnContext(OwnContext const&) = delete;
    OwnContext& operator=(OwnContext const&) = delete;

    void Draw(std::function<void()> const& content)
    {
        ImGui::SetCurrentContext(context_);
        Frame(content);
    }
    void Key(ImGuiKey key, bool down)
    {
        ImGui::SetCurrentContext(context_);
        ImGui::GetIO().AddKeyEvent(key, down);
    }

private:
    ImGuiContext* context_;
};

/** @brief Presses Ctrl+S in a field, which is left for it. @return The frame: the next one is to save. */
int LeavesItsFieldToSave(OwnContext& context)
{
    char text[8] = "one";
    bool saved = false;
    auto const page = [&]() {
        if (ImGui::GetFrameCount() == 1) ImGui::SetKeyboardFocusHere();
        ImGui::InputText("##field", text, sizeof text);
        saved = studio::SavePressed() || saved;
    };
    for (int frame = 0; frame < 3; ++frame) context.Draw(page);
    bool typing = false;
    context.Draw([&]() { page(); typing = ImGui::GetIO().WantTextInput; });
    Check(typing, "the field has the cursor");
    context.Key(ImGuiMod_Ctrl, true);
    context.Key(ImGuiKey_S, true);
    int left = 0;
    context.Draw([&]() {
        page();
        left = ImGui::GetFrameCount();
        typing = ImGui::GetActiveID() != 0;
    });
    Check(!saved && !typing, "Ctrl+S leaves the field first");
    return left;
}

/** @brief A window opened after another one, or beside it, knows nothing of the keys pressed in that one. */
void TheKeysOfAWindowAreItsOwn()
{
    int left = 0;
    {
        OwnContext first;
        left = LeavesItsFieldToSave(first);
    }
    {
        OwnContext second;
        while (ImGui::GetFrameCount() < left) second.Draw([] {});
        bool saved = false;
        second.Draw([&]() { saved = studio::SavePressed(); });
        Check(!saved, "a window does not save for the keys of the one before it");
    }
    {
        OwnContext first;
        OwnContext second;
        LeavesItsFieldToSave(first);
        bool saved = false;
        second.Draw([&]() { saved = studio::SavePressed(); });
        Check(!saved, "nor for those of the one beside it");
        first.Draw([&]() { saved = studio::SavePressed(); });
        Check(saved, "which saves at its next frame");
    }

    auto const menu = []() {
        if (ImGui::GetFrameCount() == 1) ImGui::OpenPopup("menu");
        if (ImGui::BeginPopup("menu"))
        {
            ImGui::TextUnformatted("choice");
            ImGui::EndPopup();
        }
        studio::CloseMenuOnEscape();
    };
    auto const menuIsOpen = [] { return ImGui::GetCurrentContext()->OpenPopupStack.Size == 1; };
    {
        OwnContext first;
        first.Draw(menu);
        first.Draw(menu);
        Check(menuIsOpen(), "a menu is open");
    }
    OwnContext second;
    second.Key(ImGuiKey_Escape, true);
    second.Draw(menu);
    Check(menuIsOpen(), "Escape does not close the menu that opens with it, whatever was open in the window before");
    second.Key(ImGuiKey_Escape, false);
    second.Draw(menu);
    second.Key(ImGuiKey_Escape, true);
    second.Draw(menu);
    Check(!menuIsOpen(), "the next one does");
}

int Run()
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1400.F, 1000.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    HeaderSaysWhatTheViewIsFor();
    HeaderActionsFitANarrowWindow();
    HeaderKeepsOneLine();
    AScrollBarMovesNothing();
    SectionSubtitleFitsTheColumn();
    StatusLineSaysTheStateInPlainWords();
    AStateKeepsItsLine();
    WideValuesHaveTheirRoom();
    ChangedSettingsGoBackToTheirDefault();
    SettingsFitAfterResize();
    NumbersMoveByOneStep();
    FieldsShareOneWidth();
    AdvancedSettingsFoldAndUnfold();
    SentenceWithBlanksWraps();
    SentenceHoldsBoxesButtonsAndLinks();
    ColumnIsBounded();
    BarsStayInsideTheirWidth();
    TheDotOfATabIsBesideTheHelp();
    TheDotOfAChoiceMovesNothing();
    ATextThatFitsIsNeverCut();
    FiguresOutOfSightAreSkipped();
    DimmedButtonsHaveAnOutline();
    DialogsAnswerTheSameEverywhere();
    DialogsStayBesideTheGame();
    TooltipsStayBesideTheGame();
    ANumberLeftAsItWasKeepsItsDigits();
    TabLeavesACard();
    StepsAreNamedAndClicked();
    // Last: with the colors and the outlines of the studio.
    ImNodes::CreateContext();
    studio::ApplyStudioTheme();
    TheAccentMarksWhatCanBeClicked();

    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    TheKeysOfAWindowAreItsOwn();
    return failures;
}

} // namespace

int main()
{
    if (Run() != 0)
    {
        std::cerr << failures << " view layout check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio view layout tests passed\n";
    return 0;
}
