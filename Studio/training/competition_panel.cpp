// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "competition_panel.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include <imgui.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <sstream>

namespace ppokit::studio {
namespace fs = std::filesystem;

void CompetitionPanel::Load(schema::Project const& project)
{
    valid_ = dirty_ = false;
    message_.clear();
    file_ = "competition.json";
    enabled_ = false;
    if (project.program.train)
    {
        auto const& args = project.program.train->arguments;
        auto const it = std::find(args.begin(), args.end(), "--competition");
        if (it != args.end() && std::next(it) != args.end())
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
    message_ = "Saved. Select From scratch for a changed plan.";
}

void CompetitionPanel::Apply(schema::ProjectCommand command, std::vector<std::string>& args) const
{
    if (command == schema::ProjectCommand::Evaluate && opponent_[0])
    {
        if (std::find(args.begin(), args.end(), "--opponent") != args.end())
            throw std::runtime_error("The project already sets an evaluation opponent.");
        args.insert(args.end(), {"--opponent", opponent_.data()});
    }
    if (command != schema::ProjectCommand::Train || !enabled_ || !valid_) return;
    auto it = std::find(args.begin(), args.end(), "--competition");
    if (*enabled_)
    {
        if (dirty_ || !original_) throw std::runtime_error("Save the self-play settings or turn off self-play.");
        if (it == args.end()) args.insert(args.end(), {"--competition", file_.u8string()});
    }
    else if (it != args.end() && std::next(it) != args.end()) args.erase(it, it + 2);
}

void CompetitionPanel::Results(schema::Project const& project)
{
    std::ifstream input(project.Checkpoints() / "generation.json");
    if (!input) throw std::runtime_error("Train and save a generation to see results.");
    auto const state = nlohmann::json::parse(nlohmann::json::parse(input).at("state").get<std::string>());
    if (!state.contains("competition")) throw std::runtime_error("This run has no match data.");
    auto const& data = state.at("competition");
    std::ostringstream text;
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

void CompetitionPanel::Draw(schema::Project const& project)
{
    if (!ImGui::TreeNode("Self-play and opponents")) return;
    try
    {
        if (!enabled_ || ImGui::Button("Reload settings")) Load(project);
        if (valid_)
        {
            ImGui::Checkbox("Train against frozen opponents", &*enabled_);
            ImGui::TextWrapped("Requires a competitive environment. The check box applies to this session. A changed plan requires a fresh run.");
            if (*enabled_)
            {
                dirty_ |= ImGui::InputInt("Snapshot every (updates)", &plan_.every);
                dirty_ |= ImGui::SliderInt("Policies kept", &plan_.keep, 1, 64);
                dirty_ |= ImGui::InputDouble("Script share (0 to 1)", &plan_.scripted, 0, 0, "%.3f");
                dirty_ |= ImGui::InputText("Script name", script_.data(), script_.size());
                if (ImGui::Button("Save self-play settings")) Save(project);
                if (dirty_ || !original_) ImGui::TextUnformatted("Save before training.");
            }
        }
        ImGui::InputText("Evaluation opponent", opponent_.data(), opponent_.size());
        ImGui::TextWrapped("Optional fixed .ppokit file. Leave empty to use the usual evaluation.");
        if (ImGui::Button("Refresh match results"))
        {
            results_.clear();
            message_.clear();
            Results(project);
        }
        if (!results_.empty())
        {
            ImGui::TextUnformatted("Wins / draws / losses");
            ImGui::TextUnformatted(results_.c_str());
        }
    }
    catch (std::exception const& error) { message_ = error.what(); }
    if (!message_.empty()) ImGui::TextWrapped("%s", message_.c_str());
    ImGui::TreePop();
}
} // namespace ppokit::studio
