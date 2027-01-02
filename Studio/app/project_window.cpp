// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The window of one open project: its frame, its menu and the page shown.
 */
#include "project_window.hpp"

#include "evaluation_view.hpp"
#include "export_panel.hpp"
#include "graph_editor_view.hpp"
#include "overview_view.hpp"
#include "page_header.hpp"
#include "page_keys.hpp"
#include "project_window_parts.hpp"
#include "scenario_view.hpp"
#include "side_menu.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "time_machine_view.hpp"
#include "top_bar.hpp"
#include "train_settings_view.hpp"
#include "training_dashboard_view.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/algorithm_readiness.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/schema/project.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {
namespace {

/** @brief Width of the menu, in pixels at the studio font size. */
constexpr float NavigationWidth = 190.F;
/** @brief How often the agents of the project are looked for again on the page that exports them. */
constexpr auto AgentsPeriod = std::chrono::seconds(1);

using Section = ProjectWindow::Section;

/** @brief One page. */
struct PageInfo final
{
    Section section;
    /** @brief Name of its tab, when its menu entry has several pages. */
    char const* tab;
    char const* help;
};

constexpr PageInfo OverviewPages[] = {{Section::Overview, "Overview", "Where the project stands: its last training, BEST and LATEST."}};
constexpr PageInfo EnvironmentPages[] = {
    {Section::Task, "Observations", "What the agent sees."},
    {Section::Actions, "Actions", "What the agent controls."},
    {Section::Rewards, "Rewards", "What the agent is rewarded for, and what it is judged on."},
    {Section::Curriculum, "Curriculum", "Optional: train on easy scenarios first."},
    {Section::Environment, "Settings", "The settings of the simulation."},
};
constexpr PageInfo NetworkPages[] = {{Section::Network, "Network", "The blocks that turn what the agent sees into actions."}};
constexpr PageInfo TrainingPages[] = {
    {Section::Training, "Settings", "How the agent learns."},
    {Section::Run, "Progress", "The curves and the health of the training, live while it runs."},
    {Section::TimeMachine, "Time machine", "Replays the same episodes with the agent of update 0, 10, 100..."},
};
constexpr PageInfo EvaluationPages[] = {{Section::Evaluation, "Evaluation", "Tests the trained agent on games it never trained on."}};
constexpr PageInfo ConsolePages[] = {{Section::Console, "Console", "What the program writes."}};

/** @brief One entry of the menu and its pages, in reading order. */
struct EntryInfo final
{
    template <std::size_t Count>
    constexpr EntryInfo(char const* name, StudioIcon picture, PageInfo const (&list)[Count])
        : label(name), icon(picture), pages(list), count(Count) {}

    PageInfo const* begin() const noexcept { return pages; }
    PageInfo const* end() const noexcept { return pages + count; }

    char const* label;
    StudioIcon icon;
    PageInfo const* pages;
    std::size_t count;
};

/** @brief The menu follows the order of the work. */
constexpr EntryInfo Entries[] = {
    {"Overview", StudioIcon::Home, OverviewPages},
    {"Environment", StudioIcon::World, EnvironmentPages},
    {"Network", StudioIcon::Network, NetworkPages},
    {"Training", StudioIcon::Curve, TrainingPages},
    {"Evaluation", StudioIcon::Verdict, EvaluationPages},
    {"Console", StudioIcon::Console, ConsolePages},
};

/** @brief Position in the menu of the entry that holds a page. */
std::size_t EntryOf(Section section) noexcept
{
    for (std::size_t entry = 0; entry < std::size(Entries); ++entry)
        for (PageInfo const& page : Entries[entry])
            if (page.section == section) return entry;
    return 0;
}

PageInfo const& InfoOf(Section section) noexcept
{
    for (PageInfo const& page : Entries[EntryOf(section)])
        if (page.section == section) return page;
    return OverviewPages[0];
}

/** @brief Whether a page shows a part of task.json. */
bool IsTaskPage(Section section) noexcept
{
    return section == Section::Task || section == Section::Actions || section == Section::Rewards;
}

/** @brief Padding inside the menu, in text lines. */
constexpr float NavigationInsetInLines = 0.45F;
/** @brief Padding around the view of a section, in text lines: left and right, then top and bottom. */
constexpr ImVec2 SectionPaddingInLines{1.5F, 1.1F};

/** @brief Whether `issues` holds a problem of `section`. */
bool HasIssue(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section) noexcept
{
    return std::any_of(issues.begin(), issues.end(),
        [section](ProjectWindow::SectionIssue const& issue) { return issue.section == section; });
}

/** @brief The problems of `issues` about `section`, one per line. */
std::string IssueTextOf(std::vector<ProjectWindow::SectionIssue> const& issues, ProjectWindow::Section section)
{
    std::string text;
    for (ProjectWindow::SectionIssue const& issue : issues)
    {
        if (issue.section == section)
        {
            text += (text.empty() ? "" : "\n") + issue.problem.Text();
        }
    }
    return text;
}

} // namespace

ProjectWindow::ProjectWindow(std::filesystem::path const& folder, std::vector<std::filesystem::path> programs)
    : project_(schema::LoadProject(std::filesystem::absolute(folder))), projectOnDisk_(editor::TextsOnDisk({project_.Manifest()})),
      scenario_(std::make_unique<ScenarioView>(project_, programs)), timeMachine_(std::make_unique<TimeMachineView>(project_.Checkpoints())),
      programs_(std::move(programs)), overview_(std::make_unique<OverviewModel>()), overviewState_(std::make_unique<OverviewState>())
{
    Open();
    // The Curriculum page says what the next Train does: that depends on the launch settings too.
    scenario_->SetTrainContinues([this] { return TrainContinuesCurriculum(); });
    scenario_->ReloadCurriculumStatus();
}

ProjectWindow::~ProjectWindow()
{
    TaskKeyboard(false);
}

// ImGui reads the navigation flags at NewFrame. Restore the host's setting on leaving Task.
void ProjectWindow::TaskKeyboard(bool enabled)
{
    if (!ImGui::GetCurrentContext()) return;
    auto& flags = ImGui::GetIO().ConfigFlags;
    if (enabled && !(flags & ImGuiConfigFlags_NavEnableKeyboard))
    {
        flags |= ImGuiConfigFlags_NavEnableKeyboard;
        taskKeyboardEnabled_ = true;
    }
    else if (!enabled && taskKeyboardEnabled_)
    {
        flags &= ~ImGuiConfigFlags_NavEnableKeyboard;
        taskKeyboardEnabled_ = false;
    }
}

bool ProjectWindow::ConfigurationLocked() const noexcept
{
    if (running_)
    {
        return true;
    }
    if (!control_ || !control_->Connected())
    {
        return false;
    }
    ipc::State const state = control_->LastState();
    return state != ipc::State::Stopped && state != ipc::State::Error;
}

void ProjectWindow::ApplyEditingPolicy() noexcept
{
    bool const allowed = !ConfigurationLocked();
    // Locked by a training (of this window, or of a terminal followed here) unless Evaluate or Play runs.
    bool const training = !allowed && running_ != schema::ProjectCommand::Evaluate
        && running_ != schema::ProjectCommand::Inference && !timelineRunning_;
    scenario_->SetEditingAllowed(allowed, training);
    if (network_) network_->SetEditingAllowed(allowed);
    if (training_) training_->SetEditingAllowed(allowed);
    if (evaluation_) evaluation_->SetEditingAllowed(allowed);
}

void ProjectWindow::Report(std::string message, bool error)
{
    status_ = std::move(message);
    statusIsError_ = error;
    statusOffersFresh_ = false;
    networkRefusal_.clear();
    fileRefused_ = false;
    curriculumSaid_ = CurriculumSaid::Nothing;
    curriculumSaidAt_ = scenario_->CurriculumRevision();
}

std::vector<ProjectWindow::SectionIssue> ProjectWindow::Issues() const
{
    std::vector<SectionIssue> issues = openIssues_;
    // A view adds its own problem only where opening the project found none: the remark
    // made at opening already says it in plain words.
    if (network_ && !network_->LastValidation().valid && !HasIssue(issues, Section::Network))
    {
        // The view says it itself, under the graph, with a link to the block concerned.
        issues.push_back({Section::Network, {"The network cannot train yet.", network_->ValidationText()}, true});
    }
    ViewProblem environment = scenario_->EnvironmentProblem();
    if (environment.Any() && !HasIssue(issues, Section::Environment))
    {
        issues.push_back({Section::Environment, std::move(environment)});
    }
    ViewProblem curriculum = scenario_->CurriculumProblem();
    if (curriculum.Any() && !HasIssue(issues, Section::Curriculum))
    {
        issues.push_back({Section::Curriculum, std::move(curriculum)});
    }
    for (editor::ReadinessProblem& problem : ProblemsOfAlgorithm())
    {
        issues.push_back({Section::Training, {std::move(problem.summary), std::move(problem.detail)}, false, problem.fix, true});
    }
    if (EnvironmentOutdated())
    {
        std::string command = compiledEnvironment_.RebuildCommand();
        issues.push_back({Section::Training, {OutdatedSummary, "The actions changed in task.json, but the compiled "
            "environment still uses the old ones. Build it again: open a terminal in the folder of the project and run\n\n"
            + command + "\n\nThis line goes away once it is built."}, false, editor::ReadinessFix::None, true, command});
    }
    // The problem of a page the project does not have is said on the first one of the environment.
    for (SectionIssue& issue : issues)
    {
        if (!HasPage(issue.section)) issue.section = Section::Task;
    }
    return issues;
}

std::string ProjectWindow::IssueText(Section section) const
{
    return IssueTextOf(Issues(), section);
}

ImVec2 ProjectWindow::NavigationEntryCenter(Section section) const noexcept
{
    return navigationCenters_[static_cast<std::size_t>(section)];
}

void ProjectWindow::Follow()
{
    Poll();
    if (section_ == Section::Run) dashboard_->FollowJournal();
}

void ProjectWindow::Draw()
{
    Poll();
    computers_.Poll();
    if (!networkRefusal_.empty() && network_ && network_->ValidationText() != networkRefusal_)
    {
        // The network was repaired, or has another problem now: the refusal no longer says what is true.
        Report({}, false);
    }
    DropStaleCurriculumStatus();
    // A file another program changed, broke or repaired: its page follows, without opening the project again.
    if (!readAgainAt_ || std::chrono::steady_clock::now() - *readAgainAt_ >= ReadAgainPeriod)
    {
        readAgainAt_ = std::chrono::steady_clock::now();
        if (DropPagesOfChangedFiles() || !openIssues_.empty()) ReadAgain();
        if (network_) network_->WatchFile();
        // A curriculum written, or repaired, after the project was opened: whatever the page shown.
        if (scenario_->CurriculumProblem().Any()) scenario_->ReloadCurriculumIfChanged();
    }
    frameIssues_ = Issues();
    DrawTopBar();
    float const line = ImGui::GetTextLineHeight();
    float const height = ImGui::GetContentRegionAvail().y;
    float const inset = line * NavigationInsetInLines;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(inset, inset));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, PanelSurface);
    ImGui::BeginChild("navigation", ImVec2(NavigationWidth * ImGui::GetFontSize() / StudioFontSize, height),
        ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
    ImGui::PopStyleVar();
    DrawNavigation();
    ImGui::EndChild();
    // One line separates the menu from the view.
    ImGui::GetWindowDrawList()->AddLine(ImVec2(ImGui::GetItemRectMax().x, ImGui::GetItemRectMin().y),
        ImGui::GetItemRectMax(), ImGui::GetColorU32(Hairline));
    ImGui::SameLine(0.F, 0.F);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(line * SectionPaddingInLines.x, line * SectionPaddingInLines.y));
    // The page leaves its place to the player.
    bool const shared = viewer_.Running() && PlayerFits();
    float const player = shared ? ImGui::GetIO().DisplaySize.x - PlayerPlace().x : 0.F;
    LeaveRightSide(player);
    BeginPageArea("section", ImVec2(-player, height));
    ImGui::PopStyleVar();
    DrawSection();
    TaskKeyboard(IsTaskPage(section_));
    ImGui::EndChild();
    if (evaluation_)
    {
        if (auto const agent = evaluation_->TakeExportChoice()) exportChoice_ = agent;
        if (auto const action = evaluation_->TakeExportRequest()) OpenExport(*action);
    }
    if (exportPanel_)
    {
        RefreshAgents();
        exportPanel_->SetAgents(agents_);
        auto const& play = project_.program.inference;
        bool const canSelect = play && !play->arguments.empty() && play->arguments.front() == "play"
            && std::find(play->arguments.begin(), play->arguments.end(), "--teacher") == play->arguments.end()
            && TrainsWithRunner()
            && std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Inference)).stem() == "ppokit-run";
        if (!exportPanel_->Draw(canSelect ? &launchSettings_ : nullptr, lastOnnxExport_)) exportPanel_.reset();
        else if (auto const agent = exportPanel_->TakeChoice()) exportChoice_ = agent;
    }
    CloseMenuOnEscape();
}

ExportOffer ProjectWindow::OfferedExport() const
{
    return {editor::AgentToExport(agents_, exportChoice_), editor::HasAgent(agents_, editor::ExportSource::Best),
        editor::HasAgent(agents_, editor::ExportSource::Latest)};
}

void ProjectWindow::RefreshAgents()
{
    auto const now = std::chrono::steady_clock::now();
    if (agentsReadAt_ && now - *agentsReadAt_ < AgentsPeriod) return;
    agentsReadAt_ = now;
    agents_ = ReadAgents();
}

void ProjectWindow::OpenExport(editor::ExportAction action)
{
    exportPanel_ = std::make_unique<ExportPanel>(project_, programs_, action, agents_, OfferedExport().source);
}

bool ProjectWindow::HasPage(Section section) const
{
    if (section == Section::Environment) return project_.SettingsFile().has_value();
    if (section == Section::Curriculum) return project_.HasDeclaredCurriculum();
    return true;
}

std::vector<ProjectWindow::Section> ProjectWindow::PagesOfEntry(std::size_t entry) const
{
    std::vector<Section> pages;
    for (PageInfo const& page : Entries[entry])
    {
        if (HasPage(page.section)) pages.push_back(page.section);
    }
    return pages;
}

ProjectWindow::Section ProjectWindow::PageOfEntry(std::size_t entry) const
{
    if (lastPages_[entry]) return *lastPages_[entry];
    // A project already trained opens Training on its curves, a new one on its settings.
    bool const curves = dashboard_->Log() != nullptr && !dashboard_->Log()->updates.empty();
    if (entry == EntryOf(Section::Run) && curves) return Section::Run;
    return Entries[entry].pages[0].section;
}

void ProjectWindow::Open(Section section)
{
    if (section == Section::Curriculum) scenario_->Reload();
    section_ = section;
}

PageMark ProjectWindow::MarkOf(Section section) const
{
    if (!IssueTextOf(frameIssues_, section).empty()) return PageMark::Problem;
    if (section == Section::Run && running_ == schema::ProjectCommand::Train) return PageMark::Live;
    return SectionUnsaved(section) ? PageMark::Unsaved : PageMark::None;
}

std::string ProjectWindow::HelpOf(Section section) const
{
    char const* const help = InfoOf(section).help;
    switch (MarkOf(section))
    {
    case PageMark::Problem: return IssueTextOf(frameIssues_, section);
    case PageMark::Live: return "A training is running: its curves are live here.";
    case PageMark::Unsaved: return std::string(help) + "\n\nUnsaved changes.";
    case PageMark::None: break;
    }
    return help;
}

MenuEntry ProjectWindow::MenuEntryOf(std::size_t entry) const
{
    MenuEntry line;
    line.label = Entries[entry].label;
    line.icon = Entries[entry].icon;
    // One dot at most, the most pressing of its pages; they are listed from the most pressing on.
    for (PageMark const candidate : {PageMark::Problem, PageMark::Live, PageMark::Unsaved, PageMark::None})
    {
        for (Section const page : PagesOfEntry(entry))
        {
            if (MarkOf(page) != candidate) continue;
            line.help += (line.help.empty() ? "" : "\n") + HelpOf(page);
            line.mark = candidate;
        }
        if (!line.help.empty()) break;
    }
    return line;
}

void ProjectWindow::DrawNavigation()
{
    std::vector<MenuEntry> entries;
    for (std::size_t entry = 0; entry < std::size(Entries); ++entry) entries.push_back(MenuEntryOf(entry));
    std::optional<std::size_t> const clicked = SideMenu(entries, EntryOf(section_));
    for (std::size_t entry = 0; entry < std::size(Entries); ++entry)
        for (PageInfo const& page : Entries[entry]) navigationCenters_[static_cast<std::size_t>(page.section)] = SideMenuCenter(entry);
    if (clicked) Open(PageOfEntry(*clicked));
}

bool ProjectWindow::SectionUnsaved(Section section) const
{
    if (section == Section::Environment)
        return scenario_->EnvironmentDirty();
    if (section == Section::Curriculum)
        return scenario_->CurriculumDirty();
    if (section == Section::Network)
    {
        return network_ && network_->Dirty();
    }
    if (section == Section::Training)
    {
        return training_ && training_->Dirty();
    }
    if (section == Section::Evaluation)
    {
        return evaluation_ && evaluation_->Dirty();
    }
    return false;
}

void ProjectWindow::DrawSectionIssues()
{
    bool any = false;
    // While task.json does not read, its three pages have the same reason to be empty.
    Section const subject = !task_ && IsTaskPage(section_) ? Section::Task : section_;
    for (SectionIssue const& issue : frameIssues_)
    {
        if (issue.section == subject && !issue.shownByView)
        {
            if (!issue.readiness)
            {
                StatusLine(editor::Health::Watch, issue.problem.summary.c_str(), issue.problem.detail.c_str());
                any = true;
                continue;
            }
            // A problem of the algorithm is one line: the reason is behind "?", the repair beside it.
            ImGui::PushID(issue.problem.summary.c_str());
            StatusLine(editor::Health::Watch, issue.problem.summary.c_str());
            HelpMark(issue.problem.detail.c_str());
            if (issue.fix != editor::ReadinessFix::None)
            {
                ImGui::SameLine();
                bool const records = issue.fix == editor::ReadinessFix::RecordTeacher;
                ImGui::BeginDisabled(ConfigurationLocked() || (records && evaluationNotBuilt_));
                if (ImGui::SmallButton(records ? "Record the teacher"
                            : issue.fix == editor::ReadinessFix::StartFresh ? "Start from scratch" : "Fix")) Repair(issue.fix);
                ImGui::EndDisabled();
                if (records && evaluationNotBuilt_) ItemTooltip(NotBuiltTooltip);
            }
            if (!issue.command.empty())
            {
                ImGui::SameLine();
                if (ImGui::SmallButton("Copy the command"))
                {
                    ImGui::SetClipboardText(issue.command.c_str());
                    Report("Copied: " + issue.command, false);
                }
            }
            ImGui::PopID();
            any = true;
        }
    }
    if (any)
    {
        ImGui::Spacing();
    }
    if (section_ == Section::Training) DrawActionMapUndo();
}

void ProjectWindow::DrawSection()
{
    ApplyEditingPolicy();
    // Without a settings file or a curriculum the environment has the pages of its task only.
    if (!HasPage(section_)) section_ = Section::Task;
    std::size_t const entry = EntryOf(section_);
    lastPages_[entry] = section_;
    std::vector<Section> const pages = PagesOfEntry(entry);
    if (pages.size() > 1)
    {
        std::vector<PageTab> tabs;
        for (Section const page : pages) tabs.push_back({InfoOf(page).tab, HelpOf(page), MarkOf(page)});
        SetPageTabs(std::move(tabs),
            static_cast<std::size_t>(std::find(pages.begin(), pages.end(), section_) - pages.begin()));
    }
    DrawPage();
    if (pages.size() <= 1) return;
    std::optional<std::size_t> const clicked = TakePageTab();
    for (std::size_t tab = 0; tab < pages.size(); ++tab)
    {
        navigationCenters_[static_cast<std::size_t>(pages[tab])] = PageTabCenter(tab);
    }
    if (clicked) Open(pages[*clicked]);
}

void ProjectWindow::DrawPage()
{
    DrawActionMapConfirmation();
    DrawSectionIssues();
    switch (section_)
    {
    case Section::Overview:
        DrawOverview();
        break;
    case Section::Environment:
        scenario_->DrawEnvironment();
        break;
    case Section::Network:
        DrawNetwork();
        break;
    case Section::Training:
        DrawTraining();
        break;
    case Section::Curriculum:
        DrawCurriculum();
        break;
    case Section::Evaluation:
        DrawEvaluation();
        break;
    case Section::Task:
    case Section::Actions:
    case Section::Rewards:
        DrawTask();
        break;
    case Section::Run:
        DrawRun();
        break;
    case Section::TimeMachine:
        DrawTimeMachine();
        break;
    case Section::Console:
        DrawConsole();
        break;
    }
}

bool ProjectWindow::TrainsWithRunner() const
{
    return std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Train)).stem() == "ppokit-run";
}

bool ProjectWindow::TrainingTakesOrders() const
{
    return TrainsWithRunner() || project_.controlProtocol == "udp/1";
}

} // namespace ppokit::studio
