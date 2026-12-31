// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file scenario_view.cpp
 * @brief Display the configured JSON sources with their actual paths and parse diagnostics.
 */
#include "scenario_view.hpp"
#include "open_file.hpp"
#include "page_keys.hpp"
#include "settings_form.hpp"
#include "studio_theme.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/runtime/curriculum_draft.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <random>
#include <utility>

#include <fstream>
#include <imgui.h>

namespace ppokit::studio {
namespace {
using Json = nlohmann::ordered_json;

/** @brief Load a new snapshot on open or refresh. An invalid file clears the old snapshot. */
Json Read(std::filesystem::path const& path, std::string& error)
{
    error.clear();
    try
    {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("Cannot open file");
        auto document = Json::parse(input);
        if (!document.is_object()) throw std::runtime_error("Expected a JSON object");
        return document;
    }
    catch (std::exception const& failure)
    {
        error = path.lexically_normal().string() + ": " + failure.what();
        return nullptr;
    }
}

/** @brief The path of a configuration file, muted, above what was read from it. */
void DrawPath(std::filesystem::path const& path)
{
    MutedWrapped(path.lexically_normal().string().c_str());
}

/** @brief Width of the "Find a setting" field, in font sizes. */
constexpr float FindWidthInEms = 22.F;
/** @brief Width of a number inside the sentence of a promotion rule, in font sizes. */
constexpr float RuleNumberWidthInEms = 4.5F;
/** @brief A share of episodes as the page shows it. */
constexpr double PercentOfShare = 100.;
/** @brief Widest name of a value a stage sets, and the gap after it, in font sizes. */
constexpr float PayloadLabelWidthInEms = 16.F;
constexpr float PayloadLabelGapInEms = 2.F;
/** @brief Leave room for both ends of a range and their label beside the stage list. */
constexpr float StageListWidthInEms = 14.F;
constexpr float StageDetailWidthInEms = 36.F;
/** @brief What a locked page says, by what runs. */
constexpr char ReadOnlyWhileTraining[] = "Read-only while training.";
constexpr char ReadOnlyWhileRunning[] = "Read-only while a program is running.";

/** @brief Places, from 0, of the stages that differ between two documents of a curriculum of `count` stages. */
std::vector<std::size_t> ChangedStages(nlohmann::ordered_json const& before, nlohmann::ordered_json const& after, std::size_t count)
{
    std::vector<std::size_t> changed;
    if (!before.is_object() || !after.is_object())
    {
        return changed;
    }
    // The stages are the entries of one list of the file ("stages", "gates").
    for (auto const& member : after.items())
    {
        auto const former = before.find(member.key());
        bool const stages = member.value().is_array() && member.value().size() == count && former != before.end()
            && former->is_array() && former->size() == count;
        for (std::size_t stage = 0; stages && stage < count; ++stage)
        {
            if (member.value()[stage] != (*former)[stage])
            {
                changed.push_back(stage);
            }
        }
    }
    return changed;
}

/** @brief Continues the line when `width` more fits on it; a new line starts otherwise. */
void SameLineIfFits(float width)
{
    // The cursor is at the start of the next line: what is left of it is the width of the page.
    float const lineEnd = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + width <= lineEnd)
    {
        ImGui::SameLine();
    }
}

/** @brief Number of values that differ between two documents of the same shape. */
std::size_t CountDifferences(Json const& first, Json const& second)
{
    bool const sameShape = first.is_structured() && first.type() == second.type() && first.size() == second.size();
    if (!sameShape)
    {
        return first == second ? 0 : 1;
    }
    std::size_t count = 0;
    if (first.is_array())
    {
        for (std::size_t index = 0; index < first.size(); ++index)
        {
            count += CountDifferences(first[index], second[index]);
        }
        return count;
    }
    for (auto const& item : first.items())
    {
        count += second.contains(item.key()) ? CountDifferences(item.value(), second[item.key()]) : 1;
    }
    return count;
}

/** @brief Whether the name or the place of a setting contains the text searched, whatever the case. */
bool Matches(EditableSetting const& setting, std::string const& wanted)
{
    if (wanted.empty())
    {
        return true;
    }
    auto const contains = [&wanted](std::string const& text) {
        return std::search(text.begin(), text.end(), wanted.begin(), wanted.end(), [](char first, char second) {
            return std::tolower(static_cast<unsigned char>(first)) == std::tolower(static_cast<unsigned char>(second));
        }) != text.end();
    };
    return contains(setting.label) || contains(setting.pointer);
}

/** @brief Show a read-only configuration file as a form, or explain why it could not be read. */
void DrawSource(std::filesystem::path const& path, Json const& root, std::string const& error)
{
    DrawPath(path);
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
    else DrawSettingsForm(root, Json::json_pointer{}, nullptr);
}

/** @brief A private validation folder; never write candidate settings to the active project. */
class ValidationFolder final
{
public:
    ValidationFolder()
    {
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt)
        {
            auto candidate = std::filesystem::temp_directory_path() / ("ppokit-scenario-" + std::to_string(random()));
            if (std::filesystem::create_directory(candidate))
            {
                path_ = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("Cannot allocate a private scenario validation folder");
    }
    ~ValidationFolder()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    ValidationFolder(ValidationFolder const&) = delete;
    ValidationFolder& operator=(ValidationFolder const&) = delete;
    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

/** @brief Editing rights of the scenario file: the environment decides, value by value. */
class ScenarioAccess final : public SettingsFormAccess
{
public:
    explicit ScenarioAccess(ScenarioView& view) noexcept : view_(view) {}
    bool CanEdit(std::string const& pointer) const override { return view_.CanEdit(pointer); }
    void Set(std::string const& pointer, Json value) override { view_.SetScalar(pointer, std::move(value)); }

private:
    ScenarioView& view_;
};

/** @brief Editing rights of the common curriculum file: the gate settings the runner accepts. */
class CurriculumAccess final : public SettingsFormAccess
{
public:
    explicit CurriculumAccess(ScenarioView& view) noexcept : view_(view) {}
    bool CanEdit(std::string const& pointer) const override { return view_.CanEditExternal(pointer); }
    bool TakesDecimals(std::string const& pointer) const override { return view_.TakesDecimals(pointer); }
    void Set(std::string const& pointer, Json value) override { view_.SetExternalScalar(pointer, std::move(value)); }

private:
    ScenarioView& view_;
};

/** @brief Vertical navigation on a wide page and a single picker on a narrow one. */
std::optional<std::size_t> StagePicker(std::vector<runtime::OrchestrationStage> const& stages,
    std::size_t selected, std::optional<std::size_t> current, std::size_t passed)
{
    auto const label = [&](std::size_t index) {
        return std::to_string(index + 1) + "  " + stages[index].name + (index == current ? " \xC2\xB7 now" : "");
    };
    auto const& style = ImGui::GetStyle();
    float const width = StageListWidthInEms * ImGui::GetFontSize();
    std::optional<std::size_t> choice;
    if (ImGui::GetContentRegionAvail().x < width + style.ItemSpacing.x + StageDetailWidthInEms * ImGui::GetFontSize())
    {
        if (passed > 0) ImGui::TextColored(MutedText, "Passed: %zu of %zu stages", passed, stages.size());
        ImGui::SetNextItemWidth(-1.F);
        if (ImGui::BeginCombo("##stage-picker", label(selected).c_str(), ImGuiComboFlags_HeightLarge))
        {
            for (std::size_t i = 0; i < stages.size(); ++i)
            {
                if (ImGui::Selectable((label(i) + "###stage-" + std::to_string(i)).c_str(), i == selected)) choice = i;
                if (i == selected) ImGui::SetItemDefaultFocus();
                ItemTooltip(stages[i].name.c_str());
            }
            ImGui::EndCombo();
        }
        return choice;
    }

    ImGui::BeginGroup();
    ImGui::Spacing();
    TitleText("Stages");
    ImGui::SameLine();
    if (passed > 0) ImGui::TextColored(MutedText, "%zu / %zu passed", passed, stages.size());
    else ImGui::TextColored(MutedText, "%zu", stages.size());
    // An odd number of rows keeps the selected item centred without clipping either end.
    auto const rows = static_cast<float>(std::min<std::size_t>(stages.size(), 9));
    float const height = rows * ImGui::GetFrameHeightWithSpacing() - style.ItemSpacing.y + style.WindowPadding.y * 2.F;
    if (BeginPanel("stage-list", ImVec2(width, height)))
    {
        // Follow a new selection, but leave the scrollbar alone while browsing a long plan.
        auto* const state = ImGui::GetStateStorage();
        ImGuiID const key = ImGui::GetID("listed-stage");
        bool const reveal = ImGui::IsWindowAppearing() || state->GetInt(key, -1) != static_cast<int>(selected);
        state->SetInt(key, static_cast<int>(selected));
        ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.F, .5F));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.F);
        for (std::size_t i = 0; i < stages.size(); ++i)
        {
            auto const name = label(i);
            auto const color = i == selected || i == current ? PrimaryAccent
                : i < passed ? HealthColor(editor::Health::Good) : MutedText;
            ImGui::PushStyleColor(ImGuiCol_Text, color);
            if (i == selected) ImGui::PushStyleColor(ImGuiCol_Button, style.Colors[ImGuiCol_Header]);
            if (ImGui::Button((name + "###stage-" + std::to_string(i)).c_str(), ImVec2(-1.F, 0.F))) choice = i;
            if (i == selected && reveal) ImGui::SetScrollHereY();
            ItemTooltip(name.c_str());
            ImGui::PopStyleColor(i == selected ? 2 : 1);
        }
        ImGui::PopStyleVar(2);
    }
    EndPanel();
    ImGui::EndGroup();
    ImGui::SameLine();
    return choice;
}

std::string RehearsalLabel(runtime::OrchestrationPlan const& plan, std::size_t index)
{
    auto const& weights = plan.stages[index].rehearsalWeights;
    std::string label = "Rehearsals";
    if (index < weights.size())
    {
        auto const total = std::accumulate(weights.begin(), weights.end(), std::uint64_t{0});
        label += " \xC2\xB7 " + std::to_string(total - weights[index]) + " of " + std::to_string(total) + " blocks";
    }
    else if (index > 0 && plan.rehearsalEveryBlocks > 0)
    {
        label += " \xC2\xB7 every " + std::to_string(plan.rehearsalEveryBlocks) + " blocks";
    }
    return label + "###rehearsals";
}

bool OpenStageParameters(Json const& entry)
{
    auto const payload = entry.find("payload");
    bool const structured = payload != entry.end() && payload->is_object();
    bool const nested = structured && std::any_of(payload->begin(), payload->end(), [](Json const& field) {
        return editor::KindOf(field) != editor::SettingsKind::Field;
    });
    std::string name = "Scenario parameters";
    if (structured && !payload->empty()) name += " (" + std::to_string(payload->size()) + ")";
    // Keep short flat forms in view. An environment with its own subforms can fill several screens.
    auto const flags = ImGuiTreeNodeFlags_NoAutoOpenOnLog | (nested ? 0 : ImGuiTreeNodeFlags_DefaultOpen);
    return ImGui::CollapsingHeader((name + "###stage-parameters").c_str(), flags);
}
/**
 * @brief Keeps the room of the status lines drawn since `top` once the page has changes: a change takes
 *        some of them away, and the field being typed in would move under the hand.
 * @param room Their height while nothing was changed.
 */
void KeepRoom(float top, bool changed, float& room)
{
    float const height = ImGui::GetCursorPosY() - top;
    if (!changed) room = height;
    else if (height < room) ImGui::SetCursorPosY(top + room);
}
} // namespace

ScenarioView::ScenarioView(schema::Project const& project, std::vector<std::filesystem::path> const& programs)
    : project_(project)
{
    ReadProject(programs);
}

void ScenarioView::ReadProject(std::vector<std::filesystem::path> const& programs)
{
    StopStageCheck();
    stageRunner_.clear();
    if (project_.HasDeclaredCurriculum()
        && std::filesystem::path(schema::CommandExecutable(project_, schema::ProjectCommand::Train)).stem() == "ppokit-run")
        stageRunner_ = schema::FindProgram(project_, schema::ProjectCommand::Train, programs);
    provider_.reset();
    providerError_.clear();
    selectedStage_.reset();
    if (!project_.environmentLibrary.empty() && project_.SettingsFile())
    {
        try
        {
            auto const path = schema::FindLibrary(project_, project_.environmentLibrary, programs);
            if (path.empty()) throw std::runtime_error("Environment module not found");
            auto const provider = environment::EnvironmentLibrary::OpenFor(project_, path);
            provider->VerifyTaskContract(schema::SemanticHash(schema::LoadTaskSchema(project_.Task())));
            if (provider->HasScenarioEditor()) provider_ = provider;
        }
        catch (std::exception const& error) { providerError_ = error.what(); }
    }
    Reload();
}

ViewProblem ScenarioView::EnvironmentProblem() const
{
    if (!scenarioError_.empty())
    {
        return {"The scenario cannot be read.", scenarioError_ + ". Fix the file, then reload the settings."};
    }
    if (!providerError_.empty())
    {
        return {"The environment module cannot be used: the scenario is read-only.", providerError_ + "."};
    }
    return {};
}

ViewProblem ScenarioView::CurriculumProblem() const
{
    if (!project_.externalCurriculum.empty())
    {
        // The page reads the file again as soon as it is saved (ReloadCurriculumIfChanged).
        char const* const next = " Fix the file and save it: it is read again at once.";
        std::string const file = std::filesystem::u8path(project_.externalCurriculum).filename().u8string();
        if (!externalCurriculumError_.empty())
        {
            // The reason without the path, which the sentence already gives, nor the code of the JSON reader.
            std::string const path = (project_.root / project_.externalCurriculum).lexically_normal().string() + ": ";
            std::string const reason = externalCurriculumError_.compare(0, path.size(), path) == 0
                ? externalCurriculumError_.substr(path.size()) : externalCurriculumError_;
            return {file + " cannot be read.", editor::PlainReason(reason) + "." + next};
        }
        if (!externalPlanError_.empty())
        {
            return {"ppokit-run would refuse this curriculum.", editor::PlainReason(externalPlanError_) + "." + next};
        }
    }
    return {};
}

bool ScenarioView::Editable() const noexcept
{
    return editingAllowed_ && provider_ && scenarioError_.empty() && scenario_.is_object();
}

bool ScenarioView::CanEdit(std::string const& pointer) const noexcept
{
    return Editable() && provider_->CanEditScenario(pointer);
}

bool ScenarioView::SetScalar(std::string const& pointer, Json value)
{
    if (!CanEdit(pointer)) return false;
    try
    {
        auto& old = scenario_.at(Json::json_pointer(pointer));
        if ((!old.is_number() && !old.is_boolean()) || old.type() != value.type()
            || (value.is_number_float() && !std::isfinite(value.get<double>()))) return false;
        old = std::move(value);
        dirty_ = scenario_ != savedScenario_;
        status_.clear();
        return true;
    }
    catch (Json::exception const&) { return false; }
}

bool ScenarioView::CanEditExternal(std::string const& pointer) const noexcept
{
    try
    {
        if (editor::IsCommonCurriculum(externalCurriculum_))
        {
            // The common format: what a stage sets and the numbers of its rule, while ppokit-run reads the file.
            return editingAllowed_ && externalCurriculumError_.empty() && externalPlan_.has_value()
                && editor::CurriculumValueEditable(externalCurriculum_, pointer);
        }
        if (!editingAllowed_ || !externalCurriculumError_.empty() || !externalCurriculum_.is_object()
            || externalCurriculum_.value("formatVersion", 0) != 2
            || externalCurriculum_.value("contractId", std::string{}) != "triangular-v1"
            || externalCurriculum_.value("maxTeamSize", 0) != 4) return false;
        if (pointer == "/rehearsalEveryBlocks") return true;
        constexpr char prefix[] = "/gates/";
        if (pointer.compare(0, sizeof(prefix) - 1, prefix) != 0) return false;
        auto const separator = pointer.find('/', sizeof(prefix) - 1);
        if (separator == std::string::npos || separator == sizeof(prefix) - 1) return false;
        if (!std::all_of(pointer.begin() + sizeof(prefix) - 1, pointer.begin() + separator,
                [](char c) { return c >= '0' && c <= '9'; })) return false;
        auto const field = pointer.substr(separator + 1);
        if (field != "thresholdPercent" && field != "maxSeconds"
            && field != "autoAdvance" && field != "hostileZones") return false;
        return externalCurriculum_.contains(Json::json_pointer(pointer));
    }
    catch (...) { return false; }
}

bool ScenarioView::TakesDecimals(std::string const& pointer) const
{
    return task_ && editor::IsCommonCurriculum(externalCurriculum_) && editor::TakesDecimals(*task_, pointer);
}

bool ScenarioView::SetExternalScalar(std::string const& pointer, Json value)
{
    if (!CanEditExternal(pointer)) return false;
    try
    {
        if (editor::IsCommonCurriculum(externalCurriculum_))
        {
            std::string problem = editor::CurriculumEditProblem(externalCurriculum_, pointer, value, task_ ? &*task_ : nullptr);
            if (!problem.empty())
            {
                status_ = std::move(problem);
                statusIsError_ = true;
                return false;
            }
            // Validate before applying just the scalar. The current frame can still hold
            // references into the document and its stage list.
            auto const path = Json::json_pointer(pointer);
            if (task_)
            {
                Json candidate = externalCurriculum_;
                candidate[path] = value;
                auto const plan = runtime::ParseCurriculumDraft(candidate);
                draftProblem_ = editor::CurriculumPlanProblem(plan, *task_, &savedExternalCurriculum_);
                if (draftProblem_.empty())
                    draftProblem_ = editor::StageEvaluationProblem(plan, stageSuites_ ? &*stageSuites_ : nullptr);
            }
            externalCurriculum_[path] = std::move(value);
            externalDirty_ = externalCurriculum_ != savedExternalCurriculum_;
            status_.clear();
            return true;
        }
        auto& old = externalCurriculum_.at(Json::json_pointer(pointer));
        if (old.type() != value.type()) return false;
        auto const field = pointer.substr(pointer.find_last_of('/') + 1);
        if (pointer == "/rehearsalEveryBlocks")
        {
            if (!value.is_number_unsigned() || value.get<std::uint64_t>() < 2
                || value.get<std::uint64_t>() > 100)
            {
                status_ = "Rehearsal period must be between 2 and 100 blocks.";
                statusIsError_ = true;
                return false;
            }
        }
        else if (field == "thresholdPercent")
        {
            if (!value.is_number()) return false;
            double const threshold = value.get<double>();
            if (!std::isfinite(threshold) || threshold <= 0. || threshold > 100.)
            {
                status_ = "Threshold must be greater than 0 and at most 100 percent.";
                statusIsError_ = true;
                return false;
            }
        }
        else if (field == "maxSeconds")
        {
            if (!value.is_number_unsigned() || value.get<std::uint64_t>() < 1
                || value.get<std::uint64_t>() > 18000)
            {
                status_ = "Gate duration must be between 1 and 18000 seconds.";
                statusIsError_ = true;
                return false;
            }
        }
        else if (!value.is_boolean()) return false;
        old = std::move(value);
        externalDirty_ = externalCurriculum_ != savedExternalCurriculum_;
        status_.clear();
        return true;
    }
    catch (std::exception const& error)
    {
        status_ = error.what();
        statusIsError_ = true;
        return false;
    }
}

bool ScenarioView::Save()
{
    if (dirty_ && !SaveScenario()) return false;
    return !externalDirty_ || SaveExternal();
}

bool ScenarioView::SaveScenario()
{
    try
    {
        if (!Editable()) throw std::runtime_error("The native scenario editor is unavailable while a run is active");
        auto const path = *project_.SettingsFile();
        std::string error;
        auto const current = Read(path, error);
        if (!error.empty() || current != savedScenario_)
            throw std::runtime_error("Scenario changed on disk. Revert and reload before saving.");
        ValidationFolder folder;
        auto const candidate = folder.Path() / "scenario.json";
        artifacts::WriteFileAtomically(candidate, [&](std::ostream& out) { out << scenario_.dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "scenario candidate");
        provider_->ValidateScenario(project_.root, candidate);
        // Native validation may take time. Recheck the source before replacing it.
        if (Read(path, error) != savedScenario_ || !error.empty())
            throw std::runtime_error("Scenario changed during validation. Revert and reload before saving.");
        artifacts::WriteFileAtomically(path, [&](std::ostream& out) { out << scenario_.dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "scenario settings");
        savedScenario_ = scenario_;
        dirty_ = false;
        status_ = "Scenario validated by the environment and saved.";
        statusIsError_ = false;
        return true;
    }
    catch (std::exception const& error)
    {
        status_ = std::string("Not saved: ") + error.what();
        statusIsError_ = true;
        return false;
    }
}

bool ScenarioView::SaveExternal()
{
    try
    {
        if (!editingAllowed_) throw std::runtime_error("Curriculum editing is unavailable while a run is active");
        char const* const changedOnDisk = editor::ChangedOnDiskText;
        auto const path = project_.root / project_.externalCurriculum;
        std::string error;
        if (Read(path, error) != savedExternalCurriculum_ || !error.empty())
            throw std::runtime_error(changedOnDisk);
        if (editor::IsCommonCurriculum(externalCurriculum_))
        {
            // Nothing is written that a training would refuse: the candidate is read apart, by
            // the reader of ppokit-run, and what the page changed is compared with what the task lets a stage set.
            ValidationFolder folder;
            auto const candidate = folder.Path() / path.filename();
            artifacts::WriteFileAtomically(candidate, [&](std::ostream& out) { out << externalCurriculum_.dump(2) << '\n'; },
                artifacts::AtomicWriteOptions{}, "curriculum candidate");
            std::optional<schema::TaskSchema> task;
            try
            {
                task = schema::LoadTaskSchema(project_.Task());
            }
            catch (std::exception const&)
            {
                throw std::runtime_error("task.json cannot be read, so the values of the stages cannot be checked");
            }
            if (std::string const problem = editor::CurriculumFileProblem(candidate, *task, &savedExternalCurriculum_); !problem.empty())
                throw std::runtime_error(problem);
            auto const draft = runtime::ParseCurriculumDraft(externalCurriculum_);
            if (std::any_of(draft.stages.begin(), draft.stages.end(), [](auto const& stage) {
                return stage.promotion.source == runtime::PromotionSource::Evaluation;
            }))
            {
                editor::EvaluationDocument const suites(project_.Evaluations(), task->metrics);
                if (auto const issue = editor::StageEvaluationProblem(draft, &suites); !issue.empty())
                    throw std::runtime_error(issue);
            }
            if (Read(path, error) != savedExternalCurriculum_ || !error.empty())
                throw std::runtime_error(changedOnDisk);
        }
        artifacts::WriteFileAtomically(path, [&](std::ostream& out) { out << externalCurriculum_.dump(2) << '\n'; },
            artifacts::AtomicWriteOptions{}, "external curriculum");
        nlohmann::ordered_json const former = std::exchange(savedExternalCurriculum_, externalCurriculum_);
        externalDirty_ = false;
        ++curriculumRevision_;
        RememberCurriculumFile();
        ReloadCurriculumPlan();
        CheckStageRules();
        ReloadCurriculumStatus();
        // One line, true for the stage the next Train trains, whatever the format of the file.
        savedStages_ = ChangedStages(former, savedExternalCurriculum_, CurriculumStageCount());
        status_ = saveAnswer_ = editor::CurriculumSavedText(nextTrain_, savedStages_);
        statusIsError_ = false;
        return true;
    }
    catch (std::exception const& error)
    {
        status_ = std::string("Not saved: ") + error.what();
        statusIsError_ = true;
        return false;
    }
}

editor::CurriculumResume ScenarioView::NextTrain() const
{
    // A launch that starts from scratch, or runs another curriculum, continues nothing of what is saved.
    if (trainContinues_ && !trainContinues_())
    {
        return {};
    }
    return savedProgress_;
}

bool ScenarioView::RestartsAtNextTrain() const noexcept
{
    // A training that runs publishes where it stands: the question is for the next one.
    return !training_ && project_.RunsCommonCurriculum() && externalPlan_.has_value()
        && nextTrain_.kind == editor::CurriculumResume::Kind::Changed;
}

std::string ScenarioView::CurriculumRestartLine() const
{
    return RestartsAtNextTrain() ? editor::CurriculumRestartText(nextTrain_) : std::string();
}

void ScenarioView::RememberCurriculumFile()
{
    std::error_code error;
    externalWrittenAt_ = std::filesystem::last_write_time(project_.root / project_.externalCurriculum, error);
    if (error) externalWrittenAt_.reset();
}

void ScenarioView::Revert()
{
    dirty_ = false;
    status_.clear();
    Reload();
}

void ScenarioView::RevertExternal()
{
    externalDirty_ = false;
    status_.clear();
    Reload();
}

void ScenarioView::ReloadCurriculumPlan()
{
    readStageChecks_ = true;
    externalPlan_.reset();
    externalPlanError_.clear();
    if (!externalCurriculumError_.empty())
    {
        return; // The file does not read: that is said first.
    }
    try
    {
        // The reader ppokit-run uses: the stages are the ones training goes through.
        externalPlan_ = runtime::LoadOrchestrationPlan(project_.root / project_.externalCurriculum);
    }
    catch (std::exception const& error)
    {
        externalPlanError_ = error.what();
    }
}

void ScenarioView::Reload()
{
    if (auto const file = project_.SettingsFile())
    {
        if (!dirty_)
        {
            scenario_ = Read(*file, scenarioError_);
            savedScenario_ = scenario_;
        }
    }
    if (!project_.learnerSettings.empty())
        learnerSettings_ = Read(project_.root / project_.learnerSettings, learnerError_);
    if (!project_.externalCurriculum.empty())
    {
        if (!externalDirty_)
        {
            std::string const formerError = externalCurriculumError_;
            externalCurriculum_ = Read(project_.root / project_.externalCurriculum, externalCurriculumError_);
            // Read again as it was (a page opened, a Revert of nothing saved): the curriculum did not change.
            if (externalCurriculum_ != savedExternalCurriculum_ || externalCurriculumError_ != formerError)
            {
                ++curriculumRevision_;
                // Changed in another editor since: what the last save answered is about another file.
                if (!saveAnswer_.empty() && status_ == saveAnswer_) status_.clear();
                saveAnswer_.clear();
            }
            savedExternalCurriculum_ = externalCurriculum_;
            RememberCurriculumFile();
            ReloadCurriculumPlan();
        }
        // What the task lets a stage set says how the page shows it.
        try
        {
            task_ = schema::LoadTaskSchema(project_.Task());
        }
        catch (std::exception const&)
        {
            task_.reset();
        }
        CheckStageRules();
        ReloadCurriculumStatus();
    }
}

void ScenarioView::ReloadCurriculumStatus()
{
    externalProgress_ = nullptr;
    externalProgressError_.clear();
    savedProgress_ = {};
    nextTrain_ = {};
    if (project_.externalCurriculum.empty())
    {
        return;
    }
    // The training itself tells whether the curriculum ever ran in it, and whether its file changed since.
    savedProgress_ = editor::ResumeOfCurriculum(project_);
    nextTrain_ = NextTrain();
    if (!saveAnswer_.empty() && status_ == saveAnswer_)
    {
        // What the last save answered is said again for the launch settings as they are now:
        // "Train restarts at stage 2" is not left on the page once Train starts from scratch.
        status_ = saveAnswer_ = editor::CurriculumSavedText(nextTrain_, savedStages_);
    }
    auto const progress = project_.CurriculumStatus();
    std::error_code error;
    bool const exists = std::filesystem::exists(progress, error);
    if (error) externalProgressError_ = error.message();
    else if (exists) externalProgress_ = Read(progress, externalProgressError_);
}

void ScenarioView::ReloadCurriculumIfChanged()
{
    if (project_.externalCurriculum.empty() || externalDirty_)
    {
        return; // Unsaved edits are kept: Save says that the file changed under them.
    }
    std::error_code error;
    std::filesystem::file_time_type const written =
        std::filesystem::last_write_time(project_.root / project_.externalCurriculum, error);
    if (error ? externalWrittenAt_.has_value() : externalWrittenAt_ != std::optional<std::filesystem::file_time_type>(written))
    {
        Reload();
    }
}

void ScenarioView::SetFind(std::string const& text)
{
    std::size_t const length = std::min(text.size(), find_.size() - 1);
    std::copy_n(text.begin(), length, find_.begin());
    find_[length] = '\0';
}

std::size_t ScenarioView::UnsavedScenarioChanges() const
{
    return CountDifferences(scenario_, savedScenario_);
}

void ScenarioView::DrawEnvironment()
{
    if (BeginViewColumn("environment"))
    {
        std::size_t const changes = dirty_ ? std::max<std::size_t>(1, UnsavedScenarioChanges()) : 0;
        std::string const note = changes == 0 ? std::string()
            : std::to_string(changes) + (changes == 1 ? " unsaved change" : " unsaved changes");
        bool const savable = provider_ != nullptr && editingAllowed_ && dirty_;
        std::optional<std::size_t> const action = ViewHeader("Environment",
            "What the simulation does in each episode. The environment checks every value before it is saved.",
            {{"Revert", "Drop the unsaved changes and read the file again.", savable},
                {"Save", "Have the environment validate the values, then write the file (Ctrl+S). They apply at the next launch.",
                    savable, true}},
            note.empty() ? nullptr : note.c_str());
        if (action == std::optional<std::size_t>(0))
        {
            Revert();
        }
        else if (action == std::optional<std::size_t>(1) || (SavePressed() && savable))
        {
            SaveScenario();
        }
        DrawEnvironmentSettings();
    }
    EndViewColumn();
}

void ScenarioView::DrawEnvironmentSettings()
{
    std::optional<std::filesystem::path> const path = project_.SettingsFile();
    if (!path)
    {
        return;
    }
    if (!scenarioError_.empty())
    {
        // The first line of the view says that the scenario does not read, and why.
        DrawPath(*path);
        if (ImGui::TextLink("Read the file again"))
        {
            Reload();
        }
        return;
    }
    float const top = ImGui::GetCursorPosY();
    if (!status_.empty())
    {
        // What the environment answered to the last Save: its refusal must be read.
        if (statusIsError_)
        {
            StatusLine(editor::Health::Watch, status_.c_str());
        }
        else
        {
            StatusLine(editor::Health::Good, status_.c_str());
        }
    }
    KeepRoom(top, dirty_, scenarioStatusHeight_);
    if (provider_ == nullptr)
    {
        ImGui::TextColored(MutedText, "Read only");
        HelpMark("This environment has no way to check a change made here: edit the file itself.");
        DrawWholeScenario(*path);
        return;
    }
    if (!editingAllowed_)
    {
        MutedWrapped(training_ ? ReadOnlyWhileTraining : ReadOnlyWhileRunning);
    }

    ImGui::SetNextItemWidth(ImGui::GetFontSize() * FindWidthInEms);
    ImGui::InputTextWithHint("##find", "Find a setting\xE2\x80\xA6", find_.data(), find_.size());
    std::string const wanted = find_.data();
    // No task-specific list of fields is kept in the Studio: the environment says, value by
    // value, what may be edited, and the file gives the groups.
    ScenarioAccess access(*this);
    EditableLayout const layout = LayOutEditable(scenario_, access);
    bool any = false;
    for (EditableGroup const& group : layout.groups)
    {
        any = DrawEnvironmentGroup(group, wanted, access) || any;
    }
    for (EditableSetting const& table : layout.tables)
    {
        if (!Matches(table, wanted))
        {
            continue;
        }
        any = true;
        SectionHeader(table.label.c_str());
        DrawSettingsForm(scenario_.at(Json::json_pointer(table.pointer)), Json::json_pointer(table.pointer), &access);
    }
    if (!any)
    {
        MutedWrapped(wanted.empty() ? "The environment lets no value of this scenario be edited here."
                                    : "No editable setting matches this search.");
    }
    ImGui::Spacing();
    if (ImGui::TextLink(wholeFileShown_ ? "Hide the whole file###whole-file" : "Show the whole file###whole-file"))
    {
        wholeFileShown_ = !wholeFileShown_;
    }
    ItemTooltip("Every value of the scenario file, read only: also those the environment keeps to itself.");
    if (wholeFileShown_)
    {
        DrawWholeScenario(*path);
    }
}

bool ScenarioView::DrawEnvironmentGroup(EditableGroup const& group, std::string const& wanted, SettingsFormAccess& access)
{
    bool const any = std::any_of(group.settings.begin(), group.settings.end(),
        [&wanted](EditableSetting const& setting) { return Matches(setting, wanted); });
    if (!any)
    {
        return false;
    }
    SectionHeader(group.title.c_str(), group.path.empty() ? nullptr : group.path.c_str());
    std::string const identifier = "settings" + group.path + "/" + group.title;
    if (!BeginSettings(identifier.c_str()))
    {
        return true;
    }
    ImGui::BeginDisabled(!editingAllowed_);
    for (EditableSetting const& setting : group.settings)
    {
        if (!Matches(setting, wanted))
        {
            continue;
        }
        Json::json_pointer const pointer(setting.pointer);
        ImGui::PushID(setting.pointer.c_str());
        BeginSettingRow(setting.label.c_str());
        // The tooltip says where the value is in the file.
        ItemTooltip(setting.pointer.c_str());
        SettingExplanation(nullptr);
        DrawEditableSetting(scenario_, setting.pointer, access);
        // "changed" compares with the file: Reset puts back the value it holds.
        bool const changed = !savedScenario_.contains(pointer) || scenario_.at(pointer) != savedScenario_.at(pointer);
        if (SettingState(changed ? SettingMark::Changed : SettingMark::None) && savedScenario_.contains(pointer))
        {
            scenario_.at(pointer) = savedScenario_.at(pointer);
            dirty_ = scenario_ != savedScenario_;
            status_.clear();
        }
        ImGui::PopID();
    }
    ImGui::EndDisabled();
    EndSettings();
    return true;
}

void ScenarioView::DrawWholeScenario(std::filesystem::path const& path)
{
    SectionHeader("The whole file", "read only");
    DrawPath(path);
    ImGui::TextWrapped("Environment module  %s", project_.environmentLibrary.empty()
        ? schema::CommandExecutable(project_, schema::ProjectCommand::Inference).c_str() : project_.environmentLibrary.c_str());
    CopyLink("Copy the path", path.lexically_normal().string());
    ImGui::SameLine();
    if (ImGui::TextLink("Read the file again"))
    {
        Reload();
    }
    DrawSettingsForm(scenario_, Json::json_pointer{}, nullptr);
}

bool ScenarioView::CurriculumEditable() const noexcept
{
    if (project_.externalCurriculum.empty())
    {
        return false;
    }
    // The common format, while ppokit-run reads the file: the values of its stages.
    if (editor::IsCommonCurriculum(externalCurriculum_))
    {
        return editingAllowed_ && externalCurriculumError_.empty() && externalPlan_.has_value();
    }
    // The gate schedule the Studio knows: its first threshold tells whether the file is one.
    return CanEditExternal("/gates/0/thresholdPercent");
}

void ScenarioView::DrawCurriculumHeader()
{
    char const* const title = "Curriculum";
    char const* const purpose = "Optional. Train on easy scenarios first and move on once the agent succeeds.";
    bool const changed = externalDirty_;
    if (!changed && !CurriculumEditable())
    {
        // Nothing can be changed here: the header offers no action.
        ViewHeader(title, purpose);
        return;
    }
    std::optional<std::size_t> const action = ViewHeader(title, purpose,
        {{"Revert", "Drop the unsaved changes and read the file again.", editingAllowed_ && changed},
            {"Save", "Check the values, then write the curriculum file (Ctrl+S). They apply at the next Train.",
                editingAllowed_ && changed, true}},
        changed ? "Unsaved changes" : nullptr);
    if (action == std::optional<std::size_t>(0))
    {
        RevertExternal();
    }
    else if (action == std::optional<std::size_t>(1) || (SavePressed() && editingAllowed_ && changed))
    {
        SaveExternal();
    }
}

void ScenarioView::DrawCurriculumProgress(std::optional<editor::CurriculumProgress> const& progress) const
{
    if (!externalProgressError_.empty())
    {
        StatusLine(editor::Health::Watch, "The progress of the curriculum cannot be read.", externalProgressError_.c_str());
        return;
    }
    if (externalProgress_.is_null())
    {
        // No status: a training that never ran the curriculum has not started it, whatever it
        // learned; one copied without its status still says where it stands.
        std::size_t const stages = CurriculumStageCount();
        if (savedProgress_.kind == editor::CurriculumResume::Kind::Completed)
        {
            StatusLine(editor::Health::Good, stages == 1 ? "Completed: its stage is passed"
                : ("Completed: all " + std::to_string(stages) + " stages passed").c_str());
        }
        else if (savedProgress_.kind == editor::CurriculumResume::Kind::Continues)
        {
            StatusLine(editor::Health::Good, editor::StagePosition(savedProgress_.index, stages, savedProgress_.stage).c_str());
        }
        else
        {
            StatusLine(editor::Health::Unknown, "Not started yet.");
        }
        return;
    }
    if (!progress)
    {
        StatusLine(editor::Health::Unknown, "The progress file is not a curriculum status this Studio knows.",
            project_.externalCurriculumProgress.c_str());
        return;
    }
    // The rule of the stage is said with the stage, below: here, where the training stands in it.
    StatusLine(editor::Health::Good, progress->position.c_str(), progress->window.empty() ? nullptr : progress->window.c_str());
    // An evaluation or a budget of updates has no window of episodes: its last decision says where it stands.
    if (!progress->completed && !progress->countsEpisodes && !progress->reason.empty())
    {
        MutedWrapped(("Last decision: " + progress->reason).c_str());
    }
}

void ScenarioView::DrawCurriculumSaveStatus() const
{
    if (!status_.empty())
    {
        StatusLine(statusIsError_ ? editor::Health::Watch : editor::Health::Good, status_.c_str());
    }
}

void ScenarioView::SelectCurriculumStage(std::size_t stage) noexcept
{
    selectedStage_ = stage;
}

std::vector<std::string> ScenarioView::CurriculumStageNames() const
{
    std::vector<std::string> names;
    if (externalPlan_)
    {
        for (runtime::OrchestrationStage const& stage : externalPlan_->stages)
        {
            names.push_back(stage.name);
        }
    }
    return names;
}

void ScenarioView::DrawCurriculumStages(std::optional<editor::CurriculumProgress> const& progress)
{
    auto const& stages = externalPlan_->stages;
    if (stages.empty()) return;
    // The published position belongs to the old plan until the next Train after edits.
    bool const restarts = RestartsAtNextTrain() || externalDirty_;
    std::optional<std::size_t> current;
    std::size_t passed = 0;
    if (!restarts && progress)
    {
        if (progress->completed) passed = progress->count;
        else
        {
            current = progress->index;
            passed = progress->index;
        }
    }
    else if (!restarts && externalProgress_.is_null() && externalProgressError_.empty())
    {
        // A checkpoint copied without the status file still tells us where the training stopped.
        using Kind = editor::CurriculumResume::Kind;
        if (savedProgress_.kind == Kind::Completed) passed = stages.size();
        else if (savedProgress_.kind == Kind::Continues && savedProgress_.index < stages.size())
        {
            current = savedProgress_.index;
            passed = savedProgress_.index;
        }
    }

    auto const preferred = restarts ? nextTrain_.index : current.value_or(0);
    auto const selected = std::min(selectedStage_.value_or(preferred), stages.size() - 1);
    if (externalDirty_) selectedStage_ = selected;
    if (auto const clicked = StagePicker(stages, selected, current, passed)) selectedStage_ = clicked;
    // Only the inspector changes a draft. The list remains usable during a run.
    if (BeginViewColumn("stage-detail"))
    {
        auto const index = std::min(selectedStage_.value_or(selected), stages.size() - 1);
        DrawCurriculumStage(index, index == current);
    }
    EndViewColumn();
}

void ScenarioView::DrawCurriculumStage(std::size_t stage, bool current)
{
    std::string const title = "Stage " + std::to_string(stage + 1) + " \xC2\xB7 " + externalPlan_->stages[stage].name;
    ImGui::PushTextWrapPos(0.F);
    SectionHeader(title.c_str(), current ? "training is at this stage" : nullptr);
    ImGui::PopTextWrapPos();
    bool const builder = editingAllowed_ && task_ && editor::IsCommonCurriculum(externalCurriculum_);
    if (builder)
    {
        DrawStageTools(stage);
        // A structural action can replace both the document and its plan.
        stage = std::min(selectedStage_.value_or(stage), CurriculumStageCount() - 1);
    }

    // Keep a path, not a reference: editing rule options can also replace the whole draft.
    Json::json_pointer pointer;
    for (auto const& member : externalCurriculum_.items())
    {
        if (editor::IsCommonCurriculum(externalCurriculum_) && member.key() != "stages") continue;
        if (member.value().is_array() && member.value().size() == CurriculumStageCount() && member.value()[stage].is_object())
        {
            pointer = Json::json_pointer{} / member.key() / stage;
            break;
        }
    }
    ImGui::PushID(static_cast<int>(stage));
    DrawPromotionRule(stage, pointer);
    if (builder && !pointer.empty())
    {
        ImGui::Spacing();
        constexpr auto closed = ImGuiTreeNodeFlags_NoAutoOpenOnLog;
        if (ImGui::CollapsingHeader("Promotion and evaluation", closed)) DrawStageRuleOptions(stage);
        if (OpenStageParameters(externalCurriculum_.at(pointer)))
        {
            DrawStageEntry(externalCurriculum_.at(pointer), pointer);
            if (!task_->scenario.empty())
            {
                bool const choose = ImGui::TreeNodeEx("Choose parameters", closed);
                ItemTooltip("Select the values to send. Edit numbers above. The environment decides whether a range or a single number is valid.");
                if (choose)
                {
                    DrawStageParameters(stage);
                    ImGui::TreePop();
                }
            }
        }
        if (ImGui::CollapsingHeader(RehearsalLabel(*externalPlan_, stage).c_str(), closed)) DrawRehearsals(stage);
    }
    else if (!pointer.empty())
    {
        DrawStageEntry(externalCurriculum_.at(pointer), pointer);
    }
    ImGui::PopID();
}

void ScenarioView::DrawPromotionRule(std::size_t stage, Json::json_pointer const& pointer)
{
    // The last stage moves on to nothing: passing it completes the curriculum.
    bool const last = stage + 1 == externalPlan_->stages.size();
    editor::PromotionSentence const sentence = editor::PromotionWords(externalPlan_->stages[stage], last);
    // A number the file leaves out is the one ppokit-run reads in its place.
    runtime::PromotionCriterion const& read = externalPlan_->stages[stage].promotion;
    // For a whole suite the runner scores a failure as zero, which can still
    // meet the threshold of a hand-written plan.
    if (editor::IsCommonCurriculum(externalCurriculum_) && read.source == runtime::PromotionSource::Evaluation
        && read.metric.empty() && read.threshold == 0.)
    {
        std::string const suite = read.suite.empty() ? "Any training suite" : "Suite '" + read.suite + "'";
        StatusLine(editor::Health::Watch, "A threshold of 0 accepts even a failed evaluation.", suite.c_str());
        if (editingAllowed_) HelpMark("To require a pass, open Promotion and evaluation and select Suite passes again.");
        if (!sentence.notes.empty()) MutedWrapped(sentence.notes.c_str());
        return;
    }
    Json::json_pointer const promotion = pointer / "promotion";
    bool const editable = !sentence.fields.empty() && std::all_of(sentence.fields.begin(), sentence.fields.end(),
        [&](std::string const& field) { return CanEditExternal((promotion / field).to_string()); });
    if (!editable)
    {
        // The common editor already displays the draft. Only historical plans
        // keep the rule from disk until the next save.
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextUnformatted(editor::PromotionRule(externalPlan_->stages[stage], last).c_str());
        ImGui::PopTextWrapPos();
        if (externalDirty_ && !editor::IsCommonCurriculum(externalCurriculum_))
        {
            ImGui::SameLine();
            ImGui::TextColored(FaintText, "(as saved)");
        }
        return;
    }
    // The sentence of the rule, with a field in place of each of its numbers.
    float const numberWidth = ImGui::GetFontSize() * RuleNumberWidthInEms;
    Json const& values = externalCurriculum_.at(promotion);
    ImGui::PushID("rule");
    ImVec2 const gap = ImGui::GetStyle().ItemSpacing;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(gap.x * .5F, gap.y));
    for (std::size_t word = 0; word < sentence.words.size(); ++word)
    {
        if (word > 0)
        {
            SameLineIfFits(ImGui::CalcTextSize(sentence.words[word].c_str()).x);
        }
        ImGui::AlignTextToFramePadding();
        ImGui::PushTextWrapPos(0.F);
        ImGui::TextUnformatted(sentence.words[word].c_str());
        ImGui::PopTextWrapPos();
        if (word >= sentence.fields.size())
        {
            continue;
        }
        std::string const& field = sentence.fields[word];
        std::string const path = (promotion / field).to_string();
        SameLineIfFits(numberWidth);
        ImGui::SetNextItemWidth(numberWidth);
        ImGui::PushID(field.c_str());
        // What is typed becomes what the file keeps (editor::CurriculumRuleValue): a share of
        // episodes typed in percent, from 1 to 100; at least 1 episode or update. Never a 0.
        if (field == "threshold")
        {
            double shown = values.value(field, read.threshold) * (sentence.percent ? PercentOfShare : 1.);
            if (NumberField("##number", shown, "%.10g"))
            {
                SetExternalScalar(path, editor::CurriculumRuleValue(externalCurriculum_, path, shown));
            }
        }
        else
        {
            std::uint64_t shown = values.value(field, field == "window" ? std::uint64_t{read.window} : read.updates);
            if (ImGui::InputScalar("##number", ImGuiDataType_U64, &shown))
            {
                SetExternalScalar(path, std::max(shown, std::uint64_t{1}));
            }
        }
        ImGui::PopID();
    }
    ImGui::PopStyleVar();
    ImGui::PopID();
    if (read.source == runtime::PromotionSource::Evaluation && editor::IsRateMetric(read.metric))
    {
        double const target = values.value("threshold", read.threshold);
        if (target >= 0. && target <= 1.) ImGui::TextColored(PrimaryAccent, "Target  %.10g %%", target * PercentOfShare);
    }
    if (read.source == runtime::PromotionSource::Episode && !read.metric.empty() && read.metric != "success")
        ImGui::TextWrapped("Success metric  %s", read.metric.c_str());
    if (!sentence.notes.empty())
    {
        MutedWrapped(sentence.notes.c_str());
    }
}

void ScenarioView::DrawStageEntry(Json const& entry, Json::json_pointer const& pointer)
{
    CurriculumAccess access(*this);
    auto const payload = entry.find("payload");
    if (payload == entry.end() && editor::IsCommonCurriculum(externalCurriculum_))
    {
        MutedWrapped("No scenario overrides");
        if (editingAllowed_ && task_ && !task_->scenario.empty()) HelpMark("Use Choose parameters to add values.");
        return;
    }
    if (payload == entry.end() || !payload->is_object())
    {
        // A list of gates: the entry is the stage, with the fields the Studio may change.
        DrawSettingsForm(entry, pointer, &access, {}, false);
        return;
    }
    // The common format: the payload is what the stage sets in the environment. Its name is
    // the title above and its promotion the sentence above; other fields follow.
    if (payload->empty())
    {
        MutedWrapped("No scenario overrides");
        HelpMark("The environment runs as configured.");
    }
    else
    {
        ImGui::TextColored(MutedText, "This stage sets");
        ImGui::PushID("payload");
        DrawStagePayload(*payload, pointer / "payload");
        ImGui::PopID();
    }
    if (editor::IsCommonCurriculum(externalCurriculum_) && editingAllowed_) return;
    Json others = Json::object();
    for (auto const& member : entry.items())
    {
        if (member.key() != "name" && member.key() != "payload" && member.key() != "promotion")
        {
            others[member.key()] = member.value();
        }
    }
    if (!others.empty())
    {
        ImGui::PushID("others");
        DrawSettingsForm(others, pointer, &access, {}, false);
        ImGui::PopID();
    }
}

void ScenarioView::DrawStagePayload(Json const& payload, Json::json_pointer const& pointer)
{
    CurriculumAccess access(*this);
    float const em = ImGui::GetFontSize();
    float labelWidth = 0.F;
    for (auto const& member : payload.items())
    {
        labelWidth = std::max(labelWidth, ImGui::CalcTextSize(editor::FieldCaption(member.key()).c_str()).x);
    }
    labelWidth = std::min({labelWidth + em * PayloadLabelGapInEms, em * PayloadLabelWidthInEms, ImGui::GetContentRegionAvail().x * .4F});
    if (ImGui::BeginTable("##sets", 2, ImGuiTableFlags_RowBg))
    {
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, labelWidth);
        ImGui::TableSetupColumn("Set to", ImGuiTableColumnFlags_WidthStretch);
        for (auto const& member : payload.items())
        {
            if (editor::KindOf(member.value()) != editor::SettingsKind::Field)
            {
                continue; // A group of values: under the rows, as a form of its own.
            }
            Json::json_pointer const where = pointer / member.key();
            editor::StageValueShape const shape =
                task_ ? editor::ShapeOfStageValue(*task_, member.key(), member.value()) : editor::StageValueShape{};
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::TextWrapped("%s", editor::FieldCaption(member.key()).c_str());
            // What the task allows, in plain words: never the place of the value in the file.
            if (!shape.allowed.empty()) ItemTooltip(shape.allowed.c_str());
            ImGui::TableNextColumn();
            ImGui::PushID(member.key().c_str());
            if (shape.range)
            {
                // Two numbers of a parameter the task declares with a range: where the environment draws from.
                char const* const words[] = {"from", "to"};
                for (std::size_t end = 0; end < 2; ++end)
                {
                    if (end > 0) SameLineIfFits(em * 5.F + ImGui::CalcTextSize("to").x + ImGui::GetStyle().ItemSpacing.x);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(MutedText, "%s", words[end]);
                    ImGui::SameLine();
                    ImGui::AlignTextToFramePadding();
                    DrawEditableSetting(externalCurriculum_, (where / end).to_string(), access, true);
                }
            }
            else
            {
                ImGui::AlignTextToFramePadding();
                DrawEditableSetting(externalCurriculum_, where.to_string(), access);
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    for (auto const& member : payload.items())
    {
        if (editor::KindOf(member.value()) != editor::SettingsKind::Field)
        {
            ImGui::TextColored(MutedText, "%s", editor::FieldCaption(member.key()).c_str());
            DrawSettingsForm(member.value(), pointer / member.key(), &access, {}, false);
        }
    }
}

void ScenarioView::DrawCurriculumRest()
{
    // What the file says for every stage: its values other than the list of stages. The
    // schema and the identifier of the common format are of no use to who trains.
    bool const common = editor::IsCommonCurriculum(externalCurriculum_);
    if (common && editingAllowed_) return;
    Json rest = Json::object();
    for (auto const& member : externalCurriculum_.items())
    {
        bool const stages = member.value().is_array() && externalPlan_
            && member.value().size() == externalPlan_->stages.size() && !member.value().empty()
            && member.value().front().is_object();
        bool const identity = common && (member.key() == "schema" || member.key() == "id");
        if (!stages && !identity)
        {
            rest[member.key()] = member.value();
        }
    }
    if (rest.empty())
    {
        return;
    }
    SectionHeader("For every stage");
    CurriculumAccess access(*this);
    ImGui::PushID("every-stage");
    DrawSettingsForm(rest, Json::json_pointer{}, &access, {}, false);
    ImGui::PopID();
}

void ScenarioView::DrawStageCheck()
{
    using Kind = editor::CurriculumResume::Kind;
    bool const available = savedProgress_.kind == Kind::Completed
        || (savedProgress_.kind == Kind::Continues && savedProgress_.index > 0);
    if (!available)
    {
        StopStageCheck();
        readStageChecks_ = true;
        return;
    }
    if (readStageChecks_ && !stageCheck_.Running())
    {
        stageCheck_.Reload();
        readStageChecks_ = false;
    }
    if (stageCheck_.Running())
    {
        ImGui::Text("Checking stage %zu of %zu", stageCheck_.Completed() + 1, stageCheck_.Total());
        ImGui::SameLine();
        if (ImGui::Button("Stop##stage-check")) StopStageCheck();
    }
    else
    {
        ImGui::BeginDisabled(!editingAllowed_ || Dirty());
        if (ImGui::Button("Check earlier stages")) stageCheck_.Start(stageRunner_);
        ImGui::EndDisabled();
        ItemTooltip(Dirty() ? "Save or revert your changes first."
            : "Play the latest agent on the stages it has passed. Keep the results here.");
    }
    if (!stageCheck_.Error().empty()) StatusLine(editor::Health::Watch, stageCheck_.Error().c_str());
    auto const& history = stageCheck_.History();
    if (history.empty()) return;
    auto const amber = HealthColor(editor::Health::Watch);
    auto const& latest = history.back();
    auto const rows = stageCheck_.Total();
    for (std::size_t row = 0; row < std::min(latest.size(), rows); ++row)
        if (latest[row].dropFrom)
            ImGui::TextColored(amber, "Stage %zu dropped from %d %% to %d %%", row + 1,
                *latest[row].dropFrom, latest[row].Percent());

    // The newest result is always visible. Keep long histories below ImGui's column limit.
    auto const flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY
        | ImGuiTableFlags_SizingFixedFit;
    float const height = ImGui::GetTextLineHeightWithSpacing() * static_cast<float>(std::min<std::size_t>(rows, 6) + 2);
    for (std::size_t end = history.size(); end > 0;)
    {
        std::size_t const start = end > 64 ? end - 64 : 0;
        ImGui::PushID(static_cast<int>(start));
        if (ImGui::BeginTable("stage-results", static_cast<int>(end - start + 1), flags, ImVec2(0, height)))
        {
            ImGui::TableSetupScrollFreeze(1, 1);
            ImGui::TableSetupColumn("Stage", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * 11.F);
            for (std::size_t i = end; i > start; --i)
                ImGui::TableSetupColumn(("Check " + std::to_string(i)).c_str(), ImGuiTableColumnFlags_WidthFixed,
                    ImGui::GetFontSize() * 5.5F);
            ImGui::TableHeadersRow();
            for (std::size_t row = 0; row < rows; ++row)
            {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::Text("%zu. %s", row + 1, stageCheck_.Stages()[row].c_str());
                for (std::size_t i = end; i > start; --i)
                {
                    if (!ImGui::TableNextColumn()) continue;
                    auto const& column = history[i - 1];
                    if (row >= column.size() || !column[row].assessed) { ImGui::TextDisabled("-"); continue; }
                    auto const& score = column[row];
                    if (score.dropFrom)
                    {
                        ImGui::TableSetBgColor(ImGuiTableBgTarget_CellBg, ImGui::GetColorU32(ImVec4(amber.x, amber.y, amber.z, .18F)));
                        ImGui::TextColored(amber, "%d %%", score.Percent());
                    }
                    else ImGui::Text("%d %%", score.Percent());
                }
            }
            ImGui::EndTable();
        }
        ImGui::PopID();
        end = start;
    }
    if (ImGui::TreeNodeEx("Details##stage-check", ImGuiTreeNodeFlags_NoAutoOpenOnLog))
    {
        ImGui::Text("%s, %zu episodes per stage", stageCheck_.Suite().c_str(), stageCheck_.Episodes());
        MutedWrapped("A percentage counts episodes that met every measured yes/no condition. "
            "A dash means missing results. Only complete checks with the same stages, suite and seeds are compared.");
        ImGui::TreePop();
    }
}

void ScenarioView::DrawCommonCurriculum()
{
    auto const source = project_.root / project_.externalCurriculum;
    auto progress = editor::ReadCurriculumProgress(externalProgress_);
    float const top = ImGui::GetCursorPosY();
    if (RestartsAtNextTrain())
    {
        // The status is the one of the curriculum as it was. One line says what is true now:
        // the answer of the Save that changed it, or the same without "Saved".
        std::string const restart = editor::CurriculumRestartText(nextTrain_);
        if (status_.find(restart) == std::string::npos)
        {
            StatusLine(editor::Health::Unknown, restart.c_str(), "The curriculum changed.");
        }
    }
    else if (!externalDirty_)
    {
        // A copied status can name another plan. Do not colour this list from that file.
        if (progress && externalPlan_ &&
            ((externalProgress_.contains("plan") && externalProgress_.at("plan") != externalPlan_->id)
                || progress->count > CurriculumStageCount() || progress->index >= progress->count
                || (progress->completed && progress->index + 1 != progress->count)
                || progress->stage != externalPlan_->stages[progress->index].name))
        {
            progress.reset();
            StatusLine(editor::Health::Watch, "The reported progress does not match this curriculum.");
        }
        else DrawCurriculumProgress(progress);
    }
    if (!draftProblem_.empty() && status_.empty())
        StatusLine(editor::Health::Watch, draftProblem_.c_str());
    DrawCurriculumSaveStatus();
    KeepRoom(top, externalDirty_, curriculumStatusHeight_);
    // A file that does not read is said once, by the first line of the page (CurriculumProblem):
    // why, where, and what to do.
    bool const reads = externalCurriculumError_.empty();
    if (reads && !externalPlan_)
    {
        // The file reads but ppokit-run would refuse it (said above): its values are shown as written.
        SectionHeader("The file as written", source.filename().string().c_str());
        DrawSettingsForm(externalCurriculum_, Json::json_pointer{}, nullptr, {}, false);
    }
    else if (reads)
    {
        ImGui::Spacing();
        if (!editingAllowed_) MutedWrapped(training_ ? ReadOnlyWhileTraining : ReadOnlyWhileRunning);
        DrawCurriculumStages(progress);
        DrawCurriculumRest();
        if (externalPlan_ && !stageRunner_.empty()) DrawStageCheck();
    }
    // Opaque fields of a custom environment remain available in the original file.
    ImGui::Spacing();
    if (ImGui::TextLink("Open the file")) OpenWithDefaultProgram(source);
    ItemTooltip(source.lexically_normal().string().c_str());
}

void ScenarioView::DrawCurriculum()
{
    if (!project_.externalCurriculum.empty())
    {
        DrawCommonCurriculum();
    }
}

void ScenarioView::DrawLearnerSettings() const
{
    if (!project_.learnerSettings.empty())
    {
        auto const path = project_.root / project_.learnerSettings;
        MutedWrapped("Native learner configuration (read-only in the Studio).");
        if (ImGui::Button("Copy learner settings path"))
            ImGui::SetClipboardText(path.lexically_normal().string().c_str());
        DrawSource(path, learnerSettings_, learnerError_);
    }
    else if (auto const source = project_.SettingsFile())
    {
        DrawPath(*source);
        if (!scenarioError_.empty()) ImGui::TextWrapped("%s", scenarioError_.c_str());
        else if (scenario_.contains("training"))
            DrawSettingsForm(scenario_.at("training"), Json::json_pointer("/training"), nullptr);
        else MutedWrapped("No training section is declared in this configuration.");
    }
}
} // namespace ppokit::studio
