// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The Evaluation page (documented in the header).
 */
#include "evaluation_view.hpp"

#include "page_keys.hpp"
#include "studio_theme.hpp"

#include "ppokit/editor/program_failure.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <utility>

namespace ppokit::studio {
namespace {

/** @brief The actions of the header, in the order they are given to it. */
enum Action : std::size_t
{
    // What comes and goes is on the left: the others keep their place.
    ActionRevert,
    ActionSave,
    ActionEvaluate,
    ActionExport,
    ActionImport,
    ActionDuplicate,
    ActionRemove,
    ActionReread,
};
/** @brief Tabs of the header. */
constexpr std::size_t ResultsTab = 0;
constexpr std::size_t SettingsTab = 1;
/** @brief Narrower than this, in font sizes, the note of the header stands beside the suites. */
constexpr float NoteInHeaderInEms = 48.F;

/** @brief A name as suites are named: lowercase, '_' for what an identifier does not take. */
std::string AsIdentifier(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char letter) {
        return std::isalnum(letter) != 0 ? static_cast<char>(std::tolower(letter)) : '_';
    });
    return text;
}

/** @brief Whether the header has room for its note. Asked at the start of a line. */
bool WidePage()
{
    return ImGui::GetContentRegionAvail().x >= NoteInHeaderInEms * ImGui::GetFontSize();
}

} // namespace

std::vector<std::string> ShortSuiteNames(std::vector<std::string> names, std::string const& project)
{
    std::string const prefix = AsIdentifier(project) + "_";
    bool const all = !project.empty() && std::all_of(names.begin(), names.end(), [&prefix](std::string const& name) {
        return name.size() > prefix.size() && AsIdentifier(name).compare(0, prefix.size(), prefix) == 0;
    });
    if (all)
        for (std::string& name : names) name.erase(0, prefix.size());
    return names;
}

EvaluationView::EvaluationView(std::filesystem::path folder, std::filesystem::path checkpoints,
    std::vector<schema::EpisodeMetric> metrics, std::vector<schema::PolicyReference> const& references)
    : document_(std::move(folder), std::move(metrics)), results_(document_, std::move(checkpoints), references), settings_(document_)
{
    // Opens on the suite that follows the training, else on the first one.
    std::vector<editor::EditableSuite> const& suites = document_.Suites();
    for (std::size_t index = suites.size(); index-- > 0;)
        if (suites[index].duringTraining) selected_ = index;
}

bool EvaluationView::Save()
{
    saveRefused_ = true;
    if (!editingAllowed_)
    {
        status_ = "Stop the active run before saving evaluation suites.";
        refusal_ = "Not saved. " + status_;
        return false;
    }
    std::string error;
    bool const saved = document_.Save(error);
    saveRefused_ = !saved;
    status_ = saved ? "Suites saved." : error;
    refusal_ = saved ? std::string() : "Not saved. " + error;
    if (std::optional<std::size_t> const refused = saved ? std::nullopt : Refused())
    {
        // Its settings say what is wrong, where it is corrected.
        refusal_.clear();
        Choose(*refused);
        settingsShown_ = true;
    }
    return saved;
}

void EvaluationView::Revert()
{
    saveRefused_ = false;
    if (!editingAllowed_)
    {
        refusal_ = status_ = "Stop the active run before reverting evaluation suites.";
        return;
    }
    try
    {
        document_.Revert();
    }
    catch (std::exception const& error)
    {
        refusal_ = status_ = "Cannot reload: " + editor::PlainReason(error.what());
        return;
    }
    results_.Refresh();
    selected_ = std::min(selected_, document_.Suites().empty() ? 0 : document_.Suites().size() - 1);
    status_ = "Reloaded from the files.";
    refusal_.clear();
}

void EvaluationView::RefreshResults() noexcept
{
    settingsShown_ = false;
    results_.Refresh();
}

bool EvaluationView::TakeMetricsRequest() noexcept
{
    return std::exchange(metricsAsked_, false);
}

std::optional<editor::ExportAction> EvaluationView::TakeExportRequest() noexcept
{
    return std::exchange(exportAsked_, std::nullopt);
}

std::optional<editor::ExportSource> EvaluationView::TakeExportChoice() noexcept
{
    return std::exchange(exportChosen_, std::nullopt);
}

std::string EvaluationView::SelectedSuite() const
{
    return selected_ < document_.Suites().size() ? document_.Suites()[selected_].name : std::string();
}

void EvaluationView::SetProject(std::vector<std::filesystem::path> latest, std::string name)
{
    results_.SetProject(std::move(latest));
    projectName_ = std::move(name);
}

void EvaluationView::Choose(std::size_t suite) noexcept
{
    if (suite != selected_) results_.ForgetChoices();
    selected_ = suite;
}

void EvaluationView::SelectSuite(std::string const& name) noexcept
{
    std::vector<editor::EditableSuite> const& suites = document_.Suites();
    for (std::size_t index = 0; index < suites.size(); ++index)
        if (suites[index].name == name) return Choose(index);
}

void EvaluationView::AddSuite()
{
    Choose(document_.Add());
    settingsShown_ = true;
}

void EvaluationView::RemoveSuite()
{
    document_.Remove(selected_);
    results_.ForgetChoices();
    selected_ = selected_ == 0 ? 0 : selected_ - 1;
}

std::optional<std::size_t> EvaluationView::Refused() const
{
    // What was read from the files is valid.
    if (!document_.Dirty()) return std::nullopt;
    for (std::size_t suite = 0; suite < document_.Suites().size(); ++suite)
        if (!settings_.Problem(suite).empty()) return suite;
    return std::nullopt;
}

bool EvaluationView::Draw(runtime::RunLog const* journal, bool canEvaluate, std::string const& whyNot)
{
    hotspots_ = {};
    bool evaluate = false;
    bool const save = editingAllowed_ && SavePressed();
    if (saveRefused_ && !document_.Dirty())
    {
        // Nothing is left of the change that was refused: nor is the reason.
        saveRefused_ = false;
        status_.clear();
        refusal_.clear();
    }
    if (BeginViewColumn("evaluation"))
    {
        selected_ = document_.Suites().empty() ? 0 : std::min(selected_, document_.Suites().size() - 1);
        evaluate = DrawHeader(canEvaluate && !document_.Suites().empty(), whyNot);
        if (document_.Suites().empty()) DrawNoSuite();
        else
        {
            DrawSuites();
            evaluate = DrawSuite(journal, canEvaluate, whyNot) || evaluate;
        }
    }
    EndViewColumn();
    if (save && document_.Dirty()) Save();
    return evaluate;
}

bool EvaluationView::DrawHeader(bool canEvaluate, std::string const& whyNot)
{
    using Place = ViewAction::Place;
    std::optional<std::size_t> const refused = Refused();
    std::string const problem = refused ? "'" + document_.Suites()[*refused].name + "': " + settings_.Problem(*refused) : std::string();
    bool const changed = editingAllowed_ && document_.Dirty();
    bool const suites = !document_.Suites().empty();
    SetPageTabs({{"Results", "What the suite gave.", PageMark::None},
                    {"Suite settings", problem.empty() ? "The episodes it plays, and what an agent has to reach." : problem,
                        !problem.empty() ? PageMark::Problem : document_.Dirty() ? PageMark::Unsaved : PageMark::None}},
        settingsShown_ ? SettingsTab : ResultsTab);
    std::string const evaluateHelp = !whyNot.empty() ? whyNot
        : "Play this suite " + (opponent_.empty() ? "with the trained agent" : "against " + opponent_) + ". Unsaved changes are saved first.";
    std::string const saveHelp = problem.empty() ? "Write the suites (Ctrl+S)." : problem;
    Place const editing = changed ? Place::Header : Place::Hidden;
    Place const onSuite = suites ? Place::Menu : Place::Hidden;
    std::string const note = !editingAllowed_ ? ReadOnlyWhileRunning : !changed && refusal_.empty() ? status_ : std::string();
    std::optional<std::size_t> const action = ViewHeader("Evaluation", EvaluationPurpose,
        {{"Revert", "Drop the unsaved changes and read the files again.", true, false, editing},
            {"Save", saveHelp.c_str(), problem.empty(), true, editing},
            // Filled when the result shown is of an agent the project no longer has.
            {"Evaluate now", evaluateHelp.c_str(), canEvaluate, !changed && !settingsShown_ && results_.OfFormerAgent(), Place::Header, StudioIcon::Verdict},
            ExportViewAction(exportOffer_), ImportViewAction(),
            {"Duplicate the suite", "A copy of this suite, under a free name.", editingAllowed_, false, onSuite},
            {"Remove the suite", "Its file is deleted at the next Save.", editingAllowed_, false, onSuite},
            {"Read the results again", "Reads the files of the last evaluations once more.", true, false, onSuite}},
        WidePage() && !note.empty() ? note.c_str() : nullptr);
    hotspots_.results = PageTabCenter(ResultsTab);
    hotspots_.settings = PageTabCenter(SettingsTab);
    hotspots_.revert = ViewActionCenter(ActionRevert);
    hotspots_.save = ViewActionCenter(ActionSave);
    hotspots_.evaluate = ViewActionCenter(ActionEvaluate);
    hotspots_.exportMenu = ViewActionCenter(ActionExport);
    hotspots_.more = ViewActionCenter(ActionImport);
    if (std::optional<std::size_t> const tab = TakePageTab()) settingsShown_ = *tab == SettingsTab;
    hotspots_.exportArrow = ViewActionChoiceCenter(ActionExport);
    ExportSpots menus;
    ExportAnswer const exported = DrawExportMenus(exportOffer_, ActionExport, action == ActionExport, &menus);
    hotspots_.exportC99 = menus.c99;
    hotspots_.exportOnnx = menus.onnx;
    hotspots_.exportBest = menus.best;
    hotspots_.exportLatest = menus.latest;
    if (exported.format) exportAsked_ = exported.format;
    if (exported.agent) exportChosen_ = exported.agent;
    if (action == ActionRevert) Revert();
    else if (action == ActionSave) Save();
    else if (action == ActionImport) exportAsked_ = editor::ExportAction::ImportOnnx;
    else if (action == ActionDuplicate) Choose(document_.Duplicate(selected_));
    else if (action == ActionRemove) RemoveSuite();
    else if (action == ActionReread) results_.Refresh();
    return action == ActionEvaluate;
}

void EvaluationView::DrawSuites()
{
    std::vector<std::string> names;
    for (editor::EditableSuite const& suite : document_.Suites()) names.push_back(suite.name);
    names = ShortSuiteNames(std::move(names), projectName_);
    std::vector<Segment> choices;
    for (std::size_t index = 0; index < names.size(); ++index)
    {
        editor::EditableSuite const& suite = document_.Suites()[index];
        std::string const when = suite.duringTraining ? "Runs every " + std::to_string(suite.everyUpdates) + " updates of a training, and on demand."
                                                      : "Runs on demand only.";
        choices.push_back({names[index], suite.name + "\n" + when, document_.Dirty() && !settings_.Problem(index).empty()});
    }
    ImGuiStyle const& style = ImGui::GetStyle();
    // The list the names become when they do not fit leaves room for "+".
    float const room = ImGui::GetContentRegionAvail().x - ImGui::GetFrameHeight() - style.ItemSpacing.x;
    ImGui::BeginChild("suites", ImVec2(std::min(std::ceil(SegmentsWidth(choices)), room), ImGui::GetFrameHeight()));
    std::optional<std::size_t> const chosen = Segments("suite", choices, selected_);
    ImGui::EndChild();
    ImGui::SameLine();
    bool const add = IconButton("add-suite", StudioIcon::New, "Add a suite", editingAllowed_);
    hotspots_.addSuite = ItemCenter();
    bool const refused = !refusal_.empty();
    if (refused || (!editingAllowed_ && !WidePage()))
    {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        TrimmedText(refused ? refusal_.c_str() : ReadOnlyWhileRunning, ImGui::GetContentRegionAvail().x,
            refused ? HealthColor(editor::Health::Watch) : MutedText);
    }
    if (chosen) Choose(*chosen);
    if (add) AddSuite();
}

void EvaluationView::DrawNoSuite()
{
    BeginCard("no-suite");
    if (EmptyState(StudioIcon::Verdict, "No suite yet", nullptr,
            {"Add a suite", "Ten seeds, one episode each. Then choose what an agent has to reach to pass.", EmptyAction::Look::Button, editingAllowed_}))
        AddSuite();
    // The button is above the last empty room of the card, in its middle.
    hotspots_.addSuite = ImVec2(ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x * 0.5F,
        ImGui::GetItemRectMin().y - ImGui::GetStyle().ItemSpacing.y - ImGui::GetFrameHeight() * 0.5F);
    EndCard();
    if (!refusal_.empty()) StatusLine(editor::Health::Watch, refusal_.c_str());
}

bool EvaluationView::DrawSuite(runtime::RunLog const* journal, bool canEvaluate, std::string const& whyNot)
{
    if (settingsShown_)
    {
        ImGui::BeginDisabled(!editingAllowed_);
        if (settings_.Draw(selected_)) metricsAsked_ = true;
        ImGui::EndDisabled();
        hotspots_.suite = settings_.LastHotspots();
        return false;
    }
    results_.SetEditingAllowed(editingAllowed_);
    bool const evaluate = results_.Draw(document_.Suites()[selected_], journal, canEvaluate, whyNot);
    hotspots_.metricSelector = results_.LastHotspots().metricSelector;
    hotspots_.firstMeasurement = results_.LastHotspots().firstMeasurement;
    hotspots_.firstWatch = results_.LastHotspots().firstWatch;
    return evaluate;
}

} // namespace ppokit::studio
