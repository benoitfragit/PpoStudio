// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The files behind the pages of the environment and of the curriculum: read, checked, changed as a draft, saved.
 * @details The pages are drawn in environment_settings_view.cpp, learner_settings_view.cpp, curriculum_view.cpp,
 * curriculum_stage_view.cpp, curriculum_builder_view.cpp and stage_check_view.cpp.
 */
#include "scenario_view.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/file_texts.hpp"
#include "ppokit/editor/program_failure.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/runtime/curriculum_draft.hpp"
#include "ppokit/schema/task_schema.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <utility>

namespace ppokit::studio {
namespace {
using Json = nlohmann::ordered_json;
using editor::StageEdit;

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

bool ScenarioView::Offers(std::string const& pointer) const noexcept
{
    return provider_ && scenarioError_.empty() && scenario_.is_object() && provider_->CanEditScenario(pointer);
}

bool ScenarioView::CanEdit(std::string const& pointer) const noexcept
{
    return editingAllowed_ && Offers(pointer);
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
        status_ = settingsAnswer_ = "Scenario validated by the environment and saved.";
        statusIsError_ = false;
        return true;
    }
    catch (std::exception const& error)
    {
        // The reason without the path of the module that gave it: its one line is for what to correct.
        std::string reason = error.what();
        std::string const module = provider_ ? provider_->Path().string() + ": " : std::string();
        if (!module.empty() && reason.compare(0, module.size(), module) == 0) reason.erase(0, module.size());
        status_ = settingsAnswer_ = "Not saved: " + reason;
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
    filePlan_.reset();
    externalPlanError_.clear();
    if (!externalCurriculumError_.empty())
    {
        return; // The file does not read: that is said first.
    }
    try
    {
        // The reader ppokit-run uses: the stages are the ones training goes through.
        filePlan_ = runtime::LoadOrchestrationPlan(project_.root / project_.externalCurriculum);
        externalPlan_ = filePlan_;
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

void ScenarioView::CheckStageRules()
{
    draftProblem_.clear();
    stageSuites_.reset();
    if (!task_ || !externalPlan_ || !editor::IsCommonCurriculum(externalCurriculum_)) return;
    try
    {
        stageSuites_.emplace(project_.Evaluations(), task_->metrics);
        draftProblem_ = editor::CurriculumPlanProblem(*externalPlan_, *task_, &savedExternalCurriculum_);
        if (draftProblem_.empty()) draftProblem_ = editor::StageEvaluationProblem(*externalPlan_, &*stageSuites_);
    }
    catch (std::exception const& error)
    {
        draftProblem_ = error.what();
    }
}

bool ScenarioView::SetCurriculumDraft(Json draft, std::size_t selected)
{
    if (!CurriculumEditable() || !task_ || !editor::IsCommonCurriculum(externalCurriculum_)) return false;
    try
    {
        auto plan = runtime::ParseCurriculumDraft(draft);
        if (selected >= plan.stages.size()) throw std::invalid_argument("Select an existing stage.");
        draftProblem_ = editor::CurriculumPlanProblem(plan, *task_, &savedExternalCurriculum_);
        if (draftProblem_.empty())
            draftProblem_ = editor::StageEvaluationProblem(plan, stageSuites_ ? &*stageSuites_ : nullptr);
        externalPlan_ = std::move(plan);
        externalCurriculum_.swap(draft);
        externalDirty_ = externalCurriculum_ != savedExternalCurriculum_;
        selectedStage_ = selected;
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

bool ScenarioView::ChangeStage(StageEdit edit, std::size_t index, std::string const& name)
{
    if (!CurriculumEditable() || !task_ || !editor::IsCommonCurriculum(externalCurriculum_)) return false;
    try
    {
        Json draft = externalCurriculum_;
        auto const selected = editor::ChangeStage(draft, index, edit, *task_, name);
        return SetCurriculumDraft(std::move(draft), selected);
    }
    catch (std::exception const& error)
    {
        status_ = error.what();
        statusIsError_ = true;
        return false;
    }
}

} // namespace ppokit::studio
