// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The PPO settings editor, run headless: every group drawn, with and without
 *        warnings, a save that keeps the other sections, a revert, a new file and an invalid one.
 */
#include "train_settings_view.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <imgui.h>
#include <imgui_internal.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace {

using ppokit::core::PpoParameter;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void Frame(ppokit::studio::TrainSettingsView& view, std::string* rendered = nullptr)
{
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.F, 0.F));
    ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
    ImGui::Begin("settings", nullptr, ImGuiWindowFlags_NoDecoration);
    if (rendered) ImGui::LogToBuffer(2);
    view.Draw();
    if (rendered)
    {
        *rendered = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
    }
    ImGui::End();
    ImGui::Render();
}

// Gamma is the only explicit main setting. Its Reset is the first text link,
// before the advanced settings link. The header's Reset to defaults is a button.
std::optional<ImRect> GammaResetBounds()
{
    ImU32 const link = ImGui::GetColorU32(ImGuiCol_TextLink);
    std::optional<ImRect> bounds;
    for (ImDrawList const* list : ImGui::GetDrawData()->CmdLists)
    {
        for (ImDrawVert const& vertex : list->VtxBuffer)
        {
            if (vertex.col == link)
            {
                if (!bounds) bounds.emplace(vertex.pos, vertex.pos);
                bounds->Add(vertex.pos);
            }
            else if (bounds)
            {
                return bounds;
            }
        }
    }
    return bounds;
}

/** @brief The text of the frame drawn with the pointer at `point`: its tooltip included. */
std::string Hover(ppokit::studio::TrainSettingsView& view, ImVec2 point)
{
    std::string text;
    ImGui::GetIO().AddMousePosEvent(point.x, point.y);
    // Longer than the delay of a tooltip.
    for (int frame = 0; frame < 40; ++frame) Frame(view);
    Frame(view, &text);
    ImGui::GetIO().AddMousePosEvent(-1.F, -1.F);
    Frame(view);
    return text;
}

void Click(ppokit::studio::TrainSettingsView& view, ImVec2 point)
{
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(point.x, point.y);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    Frame(view);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    Frame(view);
    io.AddMousePosEvent(-1.F, -1.F);
}

std::string ReadFile(std::filesystem::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void WriteFile(std::filesystem::path const& path, std::string const& text)
{
    std::ofstream(path, std::ios::binary) << text;
}

/** @brief What a number field holds once `text` is typed in it, instead of `value`, and it is left with Enter. */
double Typed(double value, char const* text)
{
    ImGuiIO& io = ImGui::GetIO();
    bool first = true;
    auto const frame = [&] {
        ImGui::NewFrame();
        ImGui::Begin("number");
        if (std::exchange(first, false)) ImGui::SetKeyboardFocusHere();
        ppokit::studio::NumberField("##number", value, "%.6g");
        ImGui::End();
        ImGui::Render();
    };
    for (int count = 0; count < 3; ++count) frame();
    for (char const* character = text; *character != '\0'; ++character)
    {
        io.AddInputCharacter(static_cast<unsigned int>(*character));
        frame();
    }
    for (bool const down : {true, false})
    {
        io.AddKeyEvent(ImGuiKey_Enter, down);
        frame();
    }
    frame();
    return value;
}

void NumbersTyped()
{
    Check(Typed(0.0003, "0.001") == 0.001, "a number typed is taken");
    Check(Typed(0.0003, "1e-4") == 1e-4, "and one with an exponent");
    Check(Typed(0.0003, "0.0.001") == 0.0003, "a text that is not a number puts back the number before it");
    Check(Typed(0.0003, "-") == 0.0003, "a sign alone too");
}

/** @brief The first number of the page from `top` down: the pointer becomes a text cursor over it. */
ImVec2 NumberFrom(ppokit::studio::TrainSettingsView& view, float top)
{
    ImGuiIO& io = ImGui::GetIO();
    for (float y = top; y < io.DisplaySize.y; y += 8.F)
    {
        for (float x = 8.F; x < io.DisplaySize.x; x += 24.F)
        {
            io.AddMousePosEvent(x, y);
            Frame(view);
            if (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput) return ImVec2(x, y);
        }
    }
    Check(false, "the page has a number to type");
    return ImVec2(-1.F, -1.F);
}

/** @brief Ctrl+Z gives back the value a field had before it was typed in, and one field or one button at a time. */
void OneChangePerGesture(std::filesystem::path const& folder)
{
    std::filesystem::path const path = folder / "gestures.json";
    WriteFile(path, R"({ "schema": "ppokit.train/1", "ppo": { "epochs": 8 } })");
    ppokit::studio::TrainSettingsView view(path);
    ImGuiIO& io = ImGui::GetIO();
    auto const value = [&view](PpoParameter parameter) { return view.Document().Values()[parameter]; };
    double const rate = value(PpoParameter::ActorLearningRate);
    double const steps = value(PpoParameter::RolloutSteps);
    ImVec2 const first = NumberFrom(view, 4.F);
    ImVec2 const second = NumberFrom(view, first.y + 32.F);
    auto const type = [&](ImVec2 field, char const* text) {
        Click(view, field);
        for (char const* key = text; *key != '\0'; ++key)
        {
            io.AddInputCharacter(static_cast<unsigned int>(*key));
            Frame(view);
        }
    };
    // Straight from one field to the next, then Enter.
    type(first, "0.0007");
    type(second, "4096");
    for (bool const down : {true, false})
    {
        io.AddKeyEvent(ImGuiKey_Enter, down);
        Frame(view);
    }
    Frame(view);
    Check(value(PpoParameter::ActorLearningRate) == 0.0007 && value(PpoParameter::RolloutSteps) == 4096.0, "both fields are typed in: "
            + std::to_string(value(PpoParameter::ActorLearningRate)) + ", " + std::to_string(value(PpoParameter::RolloutSteps)));
    view.Document().Undo();
    Check(value(PpoParameter::ActorLearningRate) == 0.0007 && value(PpoParameter::RolloutSteps) == steps,
        "Ctrl+Z gives back the value of the last field alone: " + std::to_string(value(PpoParameter::ActorLearningRate)) + ", "
            + std::to_string(value(PpoParameter::RolloutSteps)));
    view.Document().Undo();
    Check(value(PpoParameter::ActorLearningRate) == rate && !view.Document().CanUndo(),
        "then of the first, as it was before the first key: " + std::to_string(value(PpoParameter::ActorLearningRate)));
    // "/2", the first button after the field: each click is a change. It is lower than the field by its padding.
    ImVec2 half(first.x, first.y + 6.F);
    do
    {
        half.x += 4.F;
        io.AddMousePosEvent(half.x, half.y);
        Frame(view);
    } while (half.x < io.DisplaySize.x && (ImGui::GetMouseCursor() == ImGuiMouseCursor_TextInput || ImGui::GetCurrentContext()->HoveredId == 0));
    type(first, "0.0008");
    Click(view, half);
    Click(view, half);
    Check(value(PpoParameter::ActorLearningRate) == 0.0002, "typed, then halved twice: "
            + std::to_string(value(PpoParameter::ActorLearningRate)));
    for (double const expected : {0.0004, 0.0008, rate})
    {
        view.Document().Undo();
        Check(value(PpoParameter::ActorLearningRate) == expected, "Ctrl+Z takes back one click, then what was typed: "
                + std::to_string(value(PpoParameter::ActorLearningRate)) + " instead of " + std::to_string(expected));
    }
    ImGui::SetWindowFocus(nullptr);
    Frame(view);
}

/** @brief Ctrl+S saves the number being typed: the cursor may still be in its field. */
void SavedWhileTyping(std::filesystem::path const& folder)
{
    std::filesystem::path const path = folder / "typed.json";
    WriteFile(path, R"({ "schema": "ppokit.train/1", "ppo": { "epochs": 8 } })");
    ppokit::studio::TrainSettingsView view(path);
    ImGuiIO& io = ImGui::GetIO();
    ImVec2 const field = NumberFrom(view, 4.F);
    auto const chord = [&](ImGuiKey key) {
        for (bool const down : {true, false})
        {
            io.AddKeyEvent(ImGuiMod_Ctrl, down);
            io.AddKeyEvent(key, down);
            Frame(view);
        }
        Frame(view);
    };
    auto const type = [&](char const* text) {
        Click(view, field);
        io.AddInputCharactersUTF8(text);
        Frame(view);
        Frame(view);
        Check(io.WantTextInput, "the cursor is in the field");
    };
    type("0.0005");
    chord(ImGuiKey_S);
    Check(!view.Dirty() && ReadFile(path).find("0.0005") != std::string::npos,
        "Ctrl+S writes the number being typed: " + ReadFile(path));
    // A text that is not a number puts back the one before it, as Enter does.
    type("0.0.07");
    chord(ImGuiKey_S);
    Check(!view.Dirty() && ReadFile(path).find("0.0005") != std::string::npos,
        "what cannot be read is not saved in its place: " + ReadFile(path));
    // Nothing to save: the file is not written again.
    auto const written = std::filesystem::last_write_time(path) - std::chrono::hours(1);
    std::filesystem::last_write_time(path, written);
    chord(ImGuiKey_S);
    Check(std::filesystem::last_write_time(path) == written, "Ctrl+S without a change leaves the file as it is");
    // Ctrl+Z in a field is still for its text.
    type("0.0007");
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiKey_Z, true);
    Frame(view);
    Check(view.Document().CanUndo(), "Ctrl+Z in a field undoes no other setting");
    io.AddKeyEvent(ImGuiKey_Z, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    Frame(view);
    ImGui::SetWindowFocus(nullptr);
    Frame(view);
}

/** @brief A run that starts or ends says that the page is read only without moving the settings. */
void StaysInPlaceWhenLocked(std::filesystem::path const& folder)
{
    std::filesystem::path const path = folder / "locked.json";
    WriteFile(path, R"({ "schema": "ppokit.train/1", "ppo": { "epochs": 8 } })");
    ppokit::studio::TrainSettingsView view(path);
    auto const height = [&view] {
        Frame(view);
        Frame(view);
        ImGuiWindow const* const window = ImGui::FindWindowByName("settings");
        return window->DC.CursorMaxPos.y + window->Scroll.y;
    };
    float const before = height();
    view.SetEditingAllowed(false);
    std::string text;
    Frame(view, &text);
    Check(text.find("Read only while a program runs.") != std::string::npos && height() == before,
        "the page stays in place: " + std::to_string(before) + " then " + std::to_string(height()));
}

/** @brief A setting has one name, on this page, in the settings of a run and with the other algorithms. */
void OneNamePerSetting()
{
    std::map<std::string, std::string> names;
    for (std::size_t index = 0; index < ppokit::core::PpoParameterCount; ++index)
    {
        auto const parameter = static_cast<PpoParameter>(index);
        std::string const key = ppokit::core::SpecOf(parameter).name;
        names[key] = ppokit::studio::TrainSettingsView::Label(parameter);
        auto const* const help = ppokit::editor::FindHelp(key);
        Check(help != nullptr && help->title == names[key], key + " is \"" + names[key] + "\" on every page, not \""
                + (help != nullptr ? help->title : "") + '"');
    }
    for (auto const* const algorithm : {&ppokit::editor::DqnParameterHelp(), &ppokit::editor::SacParameterHelp()})
        for (ppokit::editor::HelpEntry const& entry : *algorithm)
            if (auto const known = names.find(entry.name); known != names.end())
                Check(known->second == entry.title, known->first + " is \"" + known->second + "\" with every algorithm, not \""
                        + entry.title + '"');
}

int Run()
{
    ImGui::CreateContext();
    // Give links a unique color in the draw data, distinct from buttons and slider grabs.
    ImGui::GetStyle().Colors[ImGuiCol_TextLink] = ImVec4(1.F, 0.F, 1.F, 1.F);
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1200.F, 900.F);
    io.DeltaTime = 1.F / 60.F;
    io.IniFilename = nullptr;
    unsigned char* pixels = nullptr;
    int width = 0;
    int height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_train_settings_view";
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
    std::filesystem::create_directories(folder);
    std::filesystem::path const path = folder / "train.json";
    WriteFile(path, R"({ "schema": "ppokit.train/1", "ppo": { "epochs": 8 },
  "optimizer": { "adam": "rltools" } })");

    NumbersTyped();
    OneNamePerSetting();
    SavedWhileTyping(folder);
    OneChangePerGesture(folder);
    StaysInPlaceWhenLocked(folder);
    {
        ppokit::studio::TrainSettingsView view(path);
        Frame(view);
        Check(!view.Dirty() && view.Document().Values()[PpoParameter::Epochs] == 8.0, "the file is loaded");
        // Values that raise warnings: the rows are highlighted and the remarks listed.
        view.Document().Set(PpoParameter::Minibatch, 8192);
        view.Document().Set(PpoParameter::ActorLearningRate, 0.05);
        Frame(view);
        Frame(view);
        Check(view.Dirty(), "an edit makes the document dirty");
        Check(view.Save() && !view.Dirty(), "save");
        std::string const saved = ReadFile(path);
        Check(saved.find("\"minibatch\": 8192") != std::string::npos && saved.find("\"rltools\"") != std::string::npos,
            "the file holds the new value and still the optimizer section");
        view.Document().Set(PpoParameter::Gamma, 0.9);
        view.Revert();
        Frame(view);
        Check(!view.Dirty() && view.Document().Values()[PpoParameter::Gamma] == 0.99, "revert drops the edit");
        // A file broken by hand while the editor is open: the edits stay, the reason is shown.
        view.Document().Set(PpoParameter::Gamma, 0.9);
        WriteFile(path, "{ broken");
        view.Revert();
        Frame(view);
        Check(view.Dirty() && view.Status().find("Cannot reload") == 0, "a broken file does not lose the edits");
    }

    std::filesystem::path const created = folder / "new" / "train.json";
    {
        ppokit::studio::TrainSettingsView view(created);
        Frame(view);
        view.Document().Set(PpoParameter::Seed, 7);
        Check(view.Save() && std::filesystem::exists(created), "a new file is created by the first save");

        // The environments of the collection are a setting of this panel, explained as they are edited.
        std::string panel;
        Frame(view, &panel);
        Check(panel.find("Parallel environments") != std::string::npos, "the panel offers the number of environments");

        // One column: a line that says how the values fit, the five main settings, the others behind a link.
        Check(panel.find("These values work together.") != std::string::npos, "values that fit are said to work together");
        for (char const* main : {"Learning rate", "Horizon (gamma)", "Data per update", "Exploration"})
        {
            Check(panel.find(main) != std::string::npos, std::string("a main setting is shown: ") + main);
        }
        Check(panel.find("How far ahead") == std::string::npos, "the page shows values, not sentences: " + panel);
        Check(panel.find("Show 18 advanced settings") != std::string::npos && panel.find("learning_rate_schedule") == std::string::npos,
            "the advanced settings are hidden and counted");
        Check(panel.find("Clip") == std::string::npos && panel.find("Probe the network blocks") == std::string::npos,
            "hidden, an advanced setting is not drawn");
        Check(panel.find("this PC has ") != std::string::npos, "the environments are compared with the threads of the machine");
        // "default" for a value the file does not set; the default and Reset once it sets it.
        Check(panel.find("default 0.99") == std::string::npos, "a setting at its default does not repeat the default value");
        float const originalWidth = io.DisplaySize.x;
        // An unsaved seed distinguishes a single Reset from reverting the whole document.
        view.Document().Set(PpoParameter::Seed, 11);
        for (float windowWidth : {1050.F, 480.F, 320.F, 1050.F})
        {
            std::string const atWidth = " at width " + std::to_string(static_cast<int>(windowWidth));
            view.Document().Set(PpoParameter::Gamma, 0.995);
            Frame(view);
            io.DisplaySize.x = windowWidth;
            Frame(view);
            Frame(view, &panel);
            Check(view.Document().IsSet(PpoParameter::Gamma) && view.Document().Values()[PpoParameter::Gamma] == 0.995,
                "gamma is explicitly set before the click" + atWidth);
            // The header also says "Reset to defaults". Look only in the gamma row.
            auto const gamma = panel.find("Horizon (gamma)");
            auto const next = panel.find("Data per update", gamma);
            Check(next != std::string::npos && panel.find("default 0.99", gamma) < next
                    && panel.find("Reset", gamma) < next,
                "resizing preserves the changed setting and its default" + atWidth);
            auto const reset = GammaResetBounds();
            Check(reset && ImRect(ImVec2(0.F, 0.F), io.DisplaySize).Contains(*reset),
                "the rendered gamma Reset bounds lie inside the display" + atWidth);
            if (!reset) continue;
            // Narrow, the row is stacked: its name is above its value.
            bool const stacked = windowWidth < 700.F;
            if (!stacked)
            {
                Check(Hover(view, ImVec2(40.F, reset->GetCenter().y)).find("about 200 steps") != std::string::npos,
                    "the name of the horizon explains it in steps" + atWidth);
            }
            Click(view, reset->GetCenter());
            Frame(view, &panel);
            Check(!view.Document().IsSet(PpoParameter::Gamma) && view.Document().Values()[PpoParameter::Gamma] == 0.99
                    && view.Document().Values()[PpoParameter::Seed] == 11.0,
                "clicking Reset restores gamma alone" + atWidth);
            auto const restored = panel.find("Horizon (gamma)");
            auto const end = panel.find("Data per update", restored);
            Check(end != std::string::npos && panel.find("Reset", restored) >= end,
                "the restored horizon has no Reset" + atWidth);
        }
        io.DisplaySize.x = originalWidth;
        view.Document().Set(PpoParameter::Seed, 7);
        view.SetAdvancedShown(true);
        Frame(view);
        Frame(view, &panel);
        Check(panel.find("Hide advanced settings") != std::string::npos && panel.find("Probe the network blocks") != std::string::npos
                && panel.find("lambda 0.95") == std::string::npos,
            "shown, the advanced settings replace their summary");
        // The end of a schedule is shown once the schedule is on.
        Check(panel.find("Final exploration") == std::string::npos, "a setting the training does not use is not drawn");
        view.Document().Set(PpoParameter::EntropySchedule, static_cast<double>(ppokit::core::EntropySchedule::Linear));
        Frame(view);
        Frame(view, &panel);
        Check(panel.find("Final exploration") != std::string::npos, "with the schedule on, its end is drawn");
        view.Document().Undo();
        view.SetAdvancedShown(false);
        view.Document().Set(PpoParameter::Environments, 4);
        // Behind the "?" of the line that says the values work together, right after its text.
        bool shared = false;
        for (float y = 40.F; y < 110.F && !shared; y += 8.F)
            for (float x = 170.F; x < 300.F && !shared; x += 8.F)
                shared = Hover(view, ImVec2(x, y)).find("4 environments step together: each collects 512 of the 2048 steps")
                    != std::string::npos;
        Check(shared, "the share of each environment is said while editing");
        view.Document().Set(PpoParameter::Environments, 3);
        Frame(view);
        Frame(view, &panel);
        Check(panel.find("3 environments cannot share 2048 rollout steps equally") != std::string::npos,
            "an uneven share is explained before saving");
        Check(!view.Save() && view.Status().find("cannot share 2048 rollout steps equally") != std::string::npos,
            "a rollout the environments cannot share is not saved, and the reason is shown: " + view.Status());
        view.Document().Set(PpoParameter::Environments, 4);
        Check(view.Save() && ReadFile(created).find("\"environments\": 4") != std::string::npos,
            "an even share is saved");
        view.Document().Reset(PpoParameter::Environments);
        Check(view.Save(), "back to one environment");

        // A link of Run that says to change a setting: the setting is shown, even an advanced one.
        Check(!view.AdvancedShown() && !view.Focused(), "nothing is asked for yet");
        view.Focus(PpoParameter::ActorLearningRate);
        Frame(view);
        Check(view.Focused() == std::optional<PpoParameter>(PpoParameter::ActorLearningRate) && !view.AdvancedShown(),
            "a main setting asked for is marked; the advanced settings stay closed");
        view.Focus(PpoParameter::CriticLearningRate);
        Frame(view);
        Frame(view, &panel);
        Check(view.AdvancedShown() && view.Focused() == std::optional<PpoParameter>(PpoParameter::CriticLearningRate)
                && panel.find("Hide advanced settings") != std::string::npos,
            "an advanced setting asked for opens the advanced settings");
        Check(!view.Dirty(), "showing a setting changes nothing in the file");
        view.SetAdvancedShown(false);
    }
    {
        ppokit::studio::TrainSettingsView view(created, true);
        view.SetAdvancedShown(true);
        Frame(view);
        std::string rendered;
        Frame(view, &rendered);
        Check(rendered.find("Not applicable") == std::string::npos && rendered.find("Value loss weight") == std::string::npos,
            "a separate team actor and critic do not offer the unused value coefficient");
        Check(!view.Dirty(), "displaying the unavailable coefficient does not change the file");
    }

    WriteFile(path, R"({ "schema": "ppokit.train/1", "ppo": { "gama": 0.9 } })");
    try
    {
        ppokit::studio::TrainSettingsView invalid(path);
        Check(false, "an invalid file is refused");
    }
    catch (ppokit::schema::SchemaError const& error)
    {
        Check(std::string(error.what()).find("did you mean 'gamma'") != std::string::npos,
            "the refusal says what to fix");
    }

    std::filesystem::remove_all(folder, ignored);
    ImGui::DestroyContext();
    if (failures != 0)
    {
        std::cerr << failures << " settings view check(s) failed\n";
        return 1;
    }
    std::cout << "PPOKit studio settings view tests passed\n";
    return 0;
}

} // namespace

int main()
{
    try
    {
        return Run();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
