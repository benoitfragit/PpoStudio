// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "competition_panel.hpp"
#include "card.hpp"
#include "file_dialogs.hpp"
#include "launch_settings.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/recent_projects.hpp"
#include "ppokit/editor/run_training_state.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/environment/python_game.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <iterator>
#include <sstream>

namespace ppokit::studio {
namespace fs = std::filesystem;
namespace {
/** @brief The most a plan accepts (runtime::ParseCompetition). */
constexpr int MostPoliciesKept = 64;

// Only probe native modules on opening the popup, and release them before a possible rebuild.
bool OffersMatches(schema::Project const& project, std::vector<fs::path> const& programs)
{
    if (project.program.train)
    {
        auto const& args = project.program.train->arguments;
        if (std::find(args.begin(), args.end(), "--competition") != args.end()) return true;
    }
    if (project.environmentLibrary.empty()) return false;
    try
    {
        auto const path = schema::FindLibrary(project, project.environmentLibrary, programs);
        if (path.empty() || environment::IsPythonGame(path)) return false;
        return environment::EnvironmentLibrary::OpenFor(project, path)->MatchInterface() != nullptr;
    }
    catch (std::exception const&)
    {
        // A missing or incompatible library is reported with the other project issues.
        return false;
    }
}

// A missing file must never consume --resume or --fresh when the option is turned off.
auto PlanOption(std::vector<std::string> const& args)
{
    auto const flag = std::find(args.begin(), args.end(), "--competition");
    if (flag == args.end()) return flag;
    auto const file = std::next(flag);
    if (file == args.end() || file->empty() || file->rfind("--", 0) == 0
        || std::find(std::next(file), args.end(), "--competition") != args.end())
        throw std::runtime_error("Give --competition one settings file in project.json, for example competition.json.");
    return flag;
}
/** @brief Width of a field, that of the other launch settings, and of a number, in font sizes. */
constexpr float FieldInEms = 15.F;
constexpr float NumberFieldInEms = 8.F;
/** @brief Lines of scores shown at once: more of them scroll. */
constexpr int ScoreRows = 9;

/** @brief Width of a field. Not what the window leaves: the window takes the width of its contents, and the two would grow together once it scrolls. */
float FieldWidth()
{
    return ImGui::GetFontSize() * FieldInEms;
}

/** @brief The name of a setting; its field comes next, in the column of the other launch settings. */
void Row(char const* label, char const* help)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    HelpMark(help);
    ImGui::SameLine(ImGui::GetFontSize() * LaunchValueColumnInEms);
}
} // namespace

void CompetitionPanel::Load(schema::Project const& project)
{
    valid_ = dirty_ = false;
    message_.clear();
    file_ = "competition.json";
    enabled_ = explicitChoice_ = false;
    if (project.program.train)
    {
        auto const& args = project.program.train->arguments;
        auto const it = PlanOption(args);
        if (it != args.end())
        {
            file_ = fs::u8path(*std::next(it));
            enabled_ = true;
        }
    }
    auto const path = project.root / file_;
    original_.reset();
    if (fs::exists(path)) original_ = editor::TextsOnDisk({path}).at(path);
    plan_ = original_ ? runtime::ParseCompetition(*original_) : runtime::CompetitionPlan{};
    if (plan_.script.size() >= script_.size()) throw std::runtime_error("Script name too long for the editor.");
    std::copy_n(plan_.script.c_str(), plan_.script.size() + 1, script_.begin());
    valid_ = true;
}

void CompetitionPanel::Save(schema::Project const& project)
{
    auto const path = project.root / file_;
    if (file_.has_parent_path() || file_.extension() != ".json" || fs::is_symlink(path))
        throw std::runtime_error("Save a .json file directly in this project folder.");
    plan_.script = script_.data();
    auto const text = runtime::CompetitionText(plan_);
    (void)runtime::ParseCompetition(text);
    runtime::WriterLock const lock({project.Journal()});
    auto const onDisk = editor::TextsOnDisk({path});
    if (original_ ? !onDisk.count(path) || onDisk.at(path) != *original_ : fs::exists(path))
        throw std::runtime_error("Settings changed on disk. Reload before saving.");
    artifacts::AtomicWriteOptions options;
    options.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    options.mode = std::ios::out | std::ios::binary;
    artifacts::WriteFileAtomically(path, [&](std::ostream& out) { out << text; }, options, "competition");
    original_ = text;
    dirty_ = false;
    message_.clear();
}

void CompetitionPanel::Apply(schema::ProjectCommand command, std::vector<std::string>& args) const
{
    if (offered_ == false) return;
    if (command == schema::ProjectCommand::Evaluate && opponent_[0])
    {
        if (std::find(args.begin(), args.end(), "--opponent") != args.end())
            throw std::runtime_error("The project already sets an evaluation opponent.");
        args.insert(args.end(), {"--opponent", editor::TypedPath(opponent_.data()).u8string()});
    }
    if (command != schema::ProjectCommand::Train) return;
    auto const it = PlanOption(args);
    if (!valid_) return;
    // The manifest can be reloaded between opening the popup and starting Train.
    // Only a click may override its current choice. Still check a matching plan before use.
    if (!explicitChoice_ && (!enabled_ || it == args.end() || fs::u8path(*std::next(it)) != file_)) return;
    if (enabled_)
    {
        if (dirty_ || !original_) throw std::runtime_error("Save the self-play settings or turn off self-play.");
        if (it == args.end()) args.insert(args.end(), {"--competition", file_.u8string()});
    }
    else if (it != args.end()) args.erase(it, it + 2);
}

void CompetitionPanel::Results(schema::Project const& project)
{
    results_.clear();
    std::ifstream input(project.Checkpoints() / "generation.json");
    if (!input) return;
    auto const state = nlohmann::json::parse(nlohmann::json::parse(input).at("state").get<std::string>(), nullptr, false);
    if (!state.contains("competition") || !state.contains("schema") || state.at("schema") != editor::RunTrainingStateSchema)
        return;
    auto const& data = state.at("competition");
    std::ostringstream text;
    text << "Wins / draws / losses\n";
    auto row = [&](std::string const& name, auto const& record) {
        text << name << "   " << record.at("wins") << " / " << record.at("draws") << " / "
             << record.at("losses") << '\n';
    };
    row("All matches", data.at("total"));
    row("Script", data.at("script"));
    for (auto const& entry : data.at("history"))
        row("Update " + entry.at("update").dump() + "  " + entry.at("sha256").get<std::string>().substr(0, 10),
            entry.at("record"));
    results_ = text.str();
}

void CompetitionPanel::DrawPlan(schema::Project const& project)
{
    bool const unsaved = dirty_ || (enabled_ && !original_);
    if (!FoldLine("Self-play settings", unsaved ? "not saved" : nullptr, shown_)) return;
    float const width = NumberFieldInEms * ImGui::GetFontSize();
    Row("Snapshot every", "How often a saved version joins the opponents.");
    ImGui::SetNextItemWidth(width);
    dirty_ |= ImGui::InputInt("updates##every", &plan_.every);
    Row("Policies kept", "Maximum number of frozen versions available to play against.");
    ImGui::SetNextItemWidth(width);
    dirty_ |= ImGui::InputInt("##kept", &plan_.keep);
    plan_.keep = std::clamp(plan_.keep, 1, MostPoliciesKept);
    Row("Script share (0 to 1)", "The chance of playing the script instead of a frozen opponent. Use 0.5 for half the games.");
    ImGui::SetNextItemWidth(width);
    dirty_ |= ImGui::InputDouble("##share", &plan_.scripted, 0, 0, "%.3f");
    Row("Script name", "Use a script name supported by the game.");
    ImGui::SetNextItemWidth(FieldWidth());
    dirty_ |= ImGui::InputText("##script", script_.data(), script_.size());
    if (!unsaved) return;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + ImGui::GetFontSize() * LaunchValueColumnInEms);
    if (ImGui::Button("Save self-play settings")) Save(project);
    ItemTooltip("Save before training. Choose From scratch to use a changed plan.");
    ImGui::SameLine();
    if (ImGui::Button("Reload settings")) Load(project);
    ItemTooltip("Takes the settings of the file again.");
}

void CompetitionPanel::DrawOpponent(schema::Project const& project)
{
    Row("Evaluation opponent", "Leave blank for the usual evaluation. Choose a .ppokit policy for a separate score in Evaluation.");
    bool const browse = NativeDialogsAvailable();
    ImGui::SetNextItemWidth(FieldWidth() - (browse ? ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x : 0.F));
    ImGui::InputTextWithHint("##opponent", "none", opponent_.data(), opponent_.size());
    if (!browse) return;
    ImGui::SameLine();
    if (!IconButton("choose-opponent", StudioIcon::Open, "Choose an opponent policy")) return;
    auto const file = PickPolicy(project.Checkpoints());
    if (!file) return;
    auto const path = file->u8string();
    if (path.size() >= opponent_.size()) throw std::runtime_error("Choose a shorter file path.");
    std::copy_n(path.c_str(), path.size() + 1, opponent_.begin());
}

void CompetitionPanel::DrawScores(schema::Project const& project)
{
    Row("Training matches", "Wins, draws and losses from the learner's side in the latest saved run.");
    if (ImGui::Button("Refresh")) ReadResults(project);
    ItemTooltip("Reads the latest save again.");
    if (results_.empty())
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        FaintLine("none yet");
        return;
    }
    bool const scroll = std::count(results_.begin(), results_.end(), '\n') > ScoreRows;
    if (scroll) ImGui::BeginChild("match-scores", ImVec2(ImGui::GetFontSize() * LaunchValueColumnInEms + FieldWidth(),
        static_cast<float>(ScoreRows) * ImGui::GetTextLineHeightWithSpacing()));
    ImGui::TextUnformatted(results_.c_str());
    if (scroll) ImGui::EndChild();
}

void CompetitionPanel::ReadResults(schema::Project const& project)
{
    try { Results(project); }
    catch (nlohmann::json::exception const&) { results_ = "Match scores unavailable"; }
}

void CompetitionPanel::Draw(schema::Project const& project, std::vector<fs::path> const& programs)
{
    bool const opening = !offered_ || ImGui::IsWindowAppearing();
    if (opening) offered_ = OffersMatches(project, programs);
    if (!*offered_) return;
    try
    {
        if (opening && !dirty_ && !explicitChoice_) Load(project);
        if (opening) ReadResults(project);
        if (valid_)
        {
            Row("Self-play", "Train against saved versions of your agent. This choice lasts for the session.");
            if (ImGui::Checkbox("Train against frozen opponents", &enabled_)) explicitChoice_ = true;
        }
        DrawOpponent(project);
        DrawScores(project);
        if (valid_) DrawPlan(project);
        else if (ImGui::Button("Reload settings")) Load(project);
    }
    catch (std::exception const& error) { message_ = error.what(); }
    if (!message_.empty()) StatusLine(editor::Health::Watch, message_.c_str());
}
} // namespace ppokit::studio
