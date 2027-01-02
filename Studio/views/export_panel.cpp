// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the export and import dialog: the same fields from the check to the save, one main button at a time.
 */
#include "export_panel.hpp"

#include "card.hpp"
#include "file_dialogs.hpp"
#include "form_panel.hpp"
#include "launch_settings.hpp"
#include "open_file.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/recent_projects.hpp"

#include <imgui.h>

#include <algorithm>
#include <exception>
#include <iterator>
#include <utility>

namespace ppokit::studio {
namespace {
namespace fs = std::filesystem;
using Action = editor::ExportAction;
using Source = editor::ExportSource;

/** @brief Width of the dialog, of the column of the names and of the fields that hold a name, in font sizes. */
constexpr float DialogWidthInEms = 36.F;
constexpr float NamesInEms = 7.F;
constexpr float ShortFieldInEms = 14.F;
/** @brief Lines kept under the fields for the answer of the check, the last one for its details: the dialog keeps its height. */
constexpr float AnswerLines = 2.F;

char const* TitleOf(Action action) noexcept
{
    if (action == Action::ExportC99) return "Export C99";
    return action == Action::ImportOnnx ? "Import ONNX" : "Export ONNX";
}

/** @brief Where the fields start: the names are in the column before. */
void AtFields()
{
    ImGui::SetCursorPosX(ImGui::GetFontSize() * NamesInEms);
}

/** @brief The name of the field drawn next. */
void Name(char const* name, char const* help = nullptr)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(name);
    if (help) ItemTooltip(help);
    ImGui::SameLine();
    AtFields();
}

/** @brief One faint line under a field, as high as a field: what takes its place moves nothing. */
void Note(char const* text)
{
    AtFields();
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, MutedText);
    ImGui::TextUnformatted(text);
    ImGui::PopStyleColor();
}

void Field(char const* id, std::string& value, float width)
{
    ImGui::SetNextItemWidth(width);
    value.resize(std::max<std::size_t>(value.size() + 1, 4096));
    ImGui::InputText(id, value.data(), value.size());
    value.resize(std::char_traits<char>::length(value.c_str()));
}

/** @brief A path, typed or chosen with the button after it. @return True when the button is clicked. */
bool PathField(char const* id, std::string& value, char const* button, char const* help)
{
    bool const browse = NativeDialogsAvailable();
    Field(id, value, browse ? -ImGui::GetFrameHeight() - ImGui::GetStyle().ItemSpacing.x * 2.F : -1.F);
    ItemTooltip("Whole path, or a path relative to the project.");
    if (!browse) return false;
    ImGui::SameLine();
    return IconButton(button, StudioIcon::Open, help);
}

/** @brief The end of a name, given by the kind of the file. */
void Unit(char const* text)
{
    ImGui::SameLine();
    ImGui::TextColored(FaintText, "%s", text);
}

// A suggestion only. The session still checks the chosen path at Check and at Save.
std::string FreeOnnxName(fs::path const& folder, Action action)
{
    auto const extension = action == Action::ImportOnnx ? ".ppokit" : ".onnx";
    for (std::size_t index = 1; ; ++index)
    {
        std::string const name = index == 1 ? "agent" : "agent_" + std::to_string(index);
        std::error_code error;
        auto const status = fs::symlink_status(folder / (name + extension), error);
        if (error || status.type() == fs::file_type::not_found) return name;
    }
}

/** @brief What went wrong: the last line of the log that does not repeat the command. */
std::string ReasonOf(std::string const& log)
{
    std::string reason;
    for (std::size_t start = 0; start < log.size();)
    {
        std::size_t const end = std::min(log.find('\n', start), log.size());
        std::string const line = log.substr(start, end - start);
        if (line.find_first_not_of(" \r") != std::string::npos && line.rfind("Failed (exit", 0) != 0) reason = line;
        start = end + 1;
    }
    return reason;
}

} // namespace

ExportPanel::ExportPanel(schema::Project const& project, std::vector<fs::path> const& programs, Action action,
    editor::TrainedAgents agents, editor::ExportSource source)
    : root_(fs::absolute(project.root)), project_(project.manifestName.empty() ? root_ : project.Manifest()),
      agents_(std::move(agents)),
      destination_((root_ / (action == Action::ImportOnnx ? "import" : "export")).u8string())
{
    request_.action = action;
    request_.source = source;
    if (action != Action::ExportC99) request_.name = FreeOnnxName(fs::u8path(destination_), action);
    // Use the runner beside Studio or registered by its build, even for projects with a custom Train command.
#ifdef _WIN32
    constexpr char Runner[] = "ppokit-run.exe";
#else
    constexpr char Runner[] = "ppokit-run";
#endif
    for (auto const& program : programs)
        if (program.filename() == Runner)
        {
            runner_ = program;
            break;
        }
}

std::string ExportPanel::Missing() const
{
    if (request_.action == Action::ImportOnnx || editor::HasAgent(agents_, request_.source)) return {};
    return request_.source == Source::Latest || !agents_.latest ? editor::TrainFirstHelp : "No BEST agent yet.";
}

void ExportPanel::DrawAgent()
{
    constexpr Source Sources[] = {Source::Best, Source::Latest, Source::File};
    constexpr char const* Choices[] = {"BEST", "LATEST", "Policy file"};
    int choice = static_cast<int>(std::find(std::begin(Sources), std::end(Sources), request_.source) - std::begin(Sources));
    Name("Agent", "Only what is saved in the project is exported.");
    ImGui::SetNextItemWidth(-1.F);
    if (ImGui::Combo("##source", &choice, Choices, static_cast<int>(std::size(Choices))))
    {
        request_.source = Sources[choice];
        if (request_.source != Source::File) chosen_ = request_.source;
    }
    if (request_.source == Source::File)
    {
        AtFields();
        if (PathField("##policy", input_, "choose-policy", "Choose a policy file"))
            if (auto const file = PickPolicy(root_)) input_ = file->u8string();
    }
    else if (auto const missing = Missing(); !missing.empty())
    {
        AtFields();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(HealthColor(editor::Health::Watch), "%s", missing.c_str());
    }
    else Note(request_.source == Source::Best ? "BEST of the first suite that has one, by file name." : "LATEST uses the last training save.");
}

void ExportPanel::DrawModel(fs::path const& lastOnnxExport)
{
    Name("ONNX model");
    if (PathField("##onnx", input_, "choose-policy", "Choose an ONNX file"))
        if (auto const file = PickOnnx(root_)) input_ = file->u8string();
    // One frame after the click: the field then gives back what was typed in it, for the last time.
    if (std::exchange(useLastExport_, false)) input_ = lastOnnxExport.u8string();
    if (lastOnnxExport.empty()) return;
    AtFields();
    useLastExport_ = ImGui::TextLink("Use last export");
    ItemTooltip(lastOnnxExport.u8string().c_str());
}

void ExportPanel::DrawFields(fs::path const& lastOnnxExport)
{
    bool const importing = request_.action == Action::ImportOnnx;
    if (importing) DrawModel(lastOnnxExport);
    else DrawAgent();
    Name("Folder");
    if (PathField("##destination", destination_, "choose-folder", "Choose a destination"))
        if (auto const folder = PickFolder(root_, importing ? L"Where to save the policy" : L"Where to save the exported actor"))
            destination_ = folder->u8string();
    float const width = std::min(ImGui::GetFontSize() * ShortFieldInEms, ImGui::GetContentRegionAvail().x * 0.5F);
    Name("File name");
    Field("##name", request_.name, width);
    Unit(request_.action == Action::ExportC99 ? ".h" : (importing ? ".ppokit" : ".onnx"));
    if (importing)
    {
        ImGui::Spacing();
        MutedWrapped("For Play and Evaluate: it cannot resume training. Without a checkpoint, Train starts from scratch.");
    }
    if (request_.action != Action::ExportC99) return;
    Name("C prefix", "In lowercase: it starts the name of each function.");
    Field("##prefix", request_.prefix, width);
    Unit("_act");
    Name("Test");
    if (job_.Compiler().empty())
    {
        ImGui::TextColored(FaintText, "No C compiler found on PATH: run it later.");
        return;
    }
    ImGui::Checkbox("Compile and run it here", &request_.verify);
    ItemTooltip(job_.Compiler().u8string().c_str());
}

void ExportPanel::Check()
{
    problem_.clear();
    try
    {
        request_.destination = editor::TypedPath(destination_);
        if (request_.action == Action::ImportOnnx) request_.onnx = editor::TypedPath(input_);
        else request_.policy = editor::TypedPath(input_);
        job_.Start(runner_, project_, request_);
    }
    catch (std::exception const& error) { problem_ = error.what(); }
}

void ExportPanel::Save(fs::path& lastOnnxExport)
{
    job_.Save();
    if (job_.Saved() && request_.action == Action::ExportOnnx) lastOnnxExport = job_.OutputFile();
    problem_ = job_.Ready() ? ReasonOf(job_.Log()) : "";
}

ExportPanel::PlayChoice ExportPanel::ForPlay(LaunchSettings const* settings) const
{
    if (request_.action != Action::ImportOnnx || !job_.Saved() || !settings) return PlayChoice::None;
    auto const& play = settings->inference;
    std::string const output = job_.OutputFile().u8string();
    if (output.size() >= play.customFile.size()) return PlayChoice::PathTooLong;
    return play.role == "CUSTOM" && output == play.customFile.data() ? PlayChoice::Chosen : PlayChoice::Offered;
}

void ExportPanel::DrawAnswer(PlayChoice play)
{
    bool const c99 = request_.action == Action::ExportC99;
    std::string const& log = job_.Log();
    float const top = ImGui::GetCursorPosY();
    if (job_.Busy()) ImGui::TextColored(MutedText, "%s", c99 ? "Making the C files from the saved project." : "Comparing the model with the saved project.");
    else if (!problem_.empty()) StatusLine(editor::Health::Problem, job_.Ready() || job_.Saved() ? "Not done." : "Check failed.", problem_.c_str());
    else if (job_.Saved())
    {
        if (play == PlayChoice::Chosen) StatusLine(editor::Health::Good, "Selected for Play in this window.", "Change it in Launch settings.");
        else if (play == PlayChoice::PathTooLong)
            StatusLine(editor::Health::Watch, "Saved. The path is too long for Play.", "Move the policy to a shorter path.");
        else StatusLine(editor::Health::Good, c99 ? "Saved all three files." : (request_.action == Action::ImportOnnx ? "Saved the PPOKit policy." : "Saved the ONNX model."));
    }
    else if (job_.Ready())
    {
        bool const compared = log.find("Warning: this test replays no decision") == std::string::npos;
        StatusLine(compared ? editor::Health::Good : editor::Health::Watch, "Compatible. Ready to save.",
            !c99 ? "" : (!compared ? "Its test compares no decision." : (request_.verify ? "Its test passed." : "")));
    }
    else if (!log.empty()) StatusLine(editor::Health::Problem, "Check failed.", ReasonOf(log).c_str());
    if (job_.Ready() || job_.Saved())
    {
        std::string const& name = request_.name;
        ImGui::TextColored(MutedText, "%s", c99 ? (name + ".h, " + name + "_test.c, " + name + "_report.md").c_str()
                                                : job_.OutputFile().filename().u8string().c_str());
        ImGui::SameLine();
        if (c99) CopyLink("Copy folder path", job_.Destination().u8string());
        else CopyLink("Copy file path", job_.OutputFile().u8string());
    }
    // The reason alone is said above: only what is more is worth a fold.
    if (!job_.Busy() && log.find('\n') < log.find_last_not_of("\r\n ") && Fold("Details")) MutedWrapped(log.c_str());
    float const missing = top + ImGui::GetTextLineHeightWithSpacing() * (c99 ? AnswerLines + 1.F : AnswerLines) - ImGui::GetCursorPosY();
    if (missing > 0.F) ImGui::Dummy(ImVec2(0.F, std::max(0.F, missing - ImGui::GetStyle().ItemSpacing.y)));
}

void ExportPanel::DrawButtons(LaunchSettings* settings, PlayChoice play, fs::path& lastOnnxExport)
{
    FormAccept accept;
    FormOther other;
    bool const saved = job_.Saved();
    bool const ready = job_.Ready();
    std::string const missing = Missing();
    std::string const folder = job_.Destination().u8string();
    if (job_.Busy()) accept = {"Checking...", StudioIcon::Verdict, nullptr, false};
    else if (ready)
    {
        accept = {request_.action == Action::ExportC99 ? "Save files" : "Save file", StudioIcon::Save, "A file that exists is never replaced."};
        other = {"Edit", "Change the fields, then check again."};
    }
    else if (saved && play == PlayChoice::Offered)
    {
        accept = {"Use for Play", StudioIcon::Watch, "Play this policy from this window. Launch settings choose another."};
        other = {"Open folder", folder.c_str()};
    }
    else if (saved) accept = {"Open folder", StudioIcon::Open, folder.c_str()};
    else accept = {"Check compatibility", StudioIcon::Verdict, missing.empty() ? "Nothing is written in the folder yet." : missing.c_str(), missing.empty()};

    FormAnswer const answer = FormButtons(accept, other, saved ? "Close" : "Cancel");
    if (answer == FormAnswer::Cancel)
    {
        open_ = false;
        CloseDialog();
    }
    else if (answer == FormAnswer::None) return;
    else if (saved && (play != PlayChoice::Offered || answer == FormAnswer::Other))
    {
        problem_ = OpenWithDefaultProgram(job_.Destination()) ? "" : "Could not open this folder. Copy the path.";
    }
    else if (saved)
    {
        std::string const output = job_.OutputFile().u8string();
        settings->inference.role = "CUSTOM";
        std::copy_n(output.c_str(), output.size() + 1, settings->inference.customFile.begin());
    }
    else if (answer == FormAnswer::Other)
    {
        job_.Cancel();
        problem_.clear();
    }
    else if (ready) Save(lastOnnxExport);
    else Check();
}

bool ExportPanel::Draw(LaunchSettings* settings, fs::path& lastOnnxExport)
{
    char const* const title = TitleOf(request_.action);
    if (std::exchange(opening_, false)) OpenDialog(title);
    if (!BeginDialog(title, DialogWidthInEms)) return false;
    job_.Poll();
    ImGui::BeginDisabled(job_.Busy() || job_.Ready() || job_.Saved());
    DrawFields(lastOnnxExport);
    ImGui::EndDisabled();
    ImGui::Spacing();
    PlayChoice const play = ForPlay(settings);
    DrawAnswer(play);
    DrawButtons(settings, play, lastOnnxExport);
    EndDialog();
    return open_;
}

} // namespace ppokit::studio
