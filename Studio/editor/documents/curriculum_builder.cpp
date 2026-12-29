// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/editor/curriculum_builder.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/runtime/curriculum_draft.hpp"

#include <algorithm>
#include <stdexcept>

namespace ppokit::editor {
namespace {
using Json = SettingsJson;

Json NewStage(schema::TaskSchema const& task, std::string const& name)
{
    Json payload = Json::object();
    for (auto const& parameter : task.scenario)
        payload[parameter.name] = InitialStageValue(parameter);
    Json rule{{"source", "updates"}, {"updates", 20}};
    for (auto const& metric : task.metrics)
    {
        if (metric.kind != schema::MetricKind::Flag || metric.name != "success") continue;
        rule = {{"source", "episode"}, {"metric", metric.name}, {"window", 50}, {"threshold", 0.8}};
        break;
    }
    return {{"name", name}, {"payload", payload}, {"promotion", rule}};
}

std::string DuplicateName(std::string const& name, std::size_t number)
{
    std::string const suffix = "-" + std::to_string(number);
    // Keep the whole suffix in the rename field, cutting only between UTF-8 characters.
    std::size_t end = std::min(name.size(), EditableStageNameBytes - suffix.size());
    while (end > 0 && end < name.size() && (static_cast<unsigned char>(name[end]) & 0xC0) == 0x80)
        --end;
    return name.substr(0, end) + suffix;
}

void UpdateWeight(Json& stage, std::string const& old, std::string const& name)
{
    auto weights = stage.find("rehearsal_weights");
    if (weights == stage.end() || !weights->contains(old)) return;
    Json const weight = weights->at(old);
    weights->erase(old);
    if (!name.empty()) (*weights)[name] = weight;
}
} // namespace

SettingsJson InitialStageValue(schema::ScenarioParameter const& parameter)
{
    using schema::ParameterType;
    if (parameter.type == ParameterType::Enum)
        return parameter.values.at(static_cast<std::size_t>(parameter.defaultValue.value_or(0.)));
    if (parameter.type == ParameterType::Bool) return parameter.defaultValue.value_or(0.) != 0.;
    // The sample environments read numeric ranges. Equal ends give a fixed value.
    double const number = parameter.defaultValue.value_or(parameter.minimum);
    Json value = number;
    if (parameter.type == ParameterType::Int && number >= -0x1p63 && number < 0x1p63)
        value = static_cast<std::int64_t>(number);
    return Json::array({value, value});
}

SettingsJson NewCurriculum(schema::TaskSchema const& task)
{
    return {{"schema", "ppokit.curriculum/1"}, {"id", "curriculum"},
        {"stages", Json::array({NewStage(task, "stage1")})}};
}

std::size_t ChangeStage(Json& document, std::size_t index, StageEdit edit,
    schema::TaskSchema const& task, std::string const& name)
{
    Json draft = document;
    Json& stages = draft.at("stages");
    auto const old = stages.at(index).at("name").get<std::string>();
    auto const taken = [&](std::string const& candidate) {
        return std::any_of(stages.begin(), stages.end(), [&](Json const& stage) { return stage.at("name") == candidate; });
    };
    switch (edit)
    {
    case StageEdit::Add:
    case StageEdit::Duplicate:
    {
        std::size_t suffix = edit == StageEdit::Add ? 1 : 2;
        std::string next;
        do
        {
            next = edit == StageEdit::Add ? "stage" + std::to_string(suffix) : DuplicateName(old, suffix);
            ++suffix;
        } while (taken(next));
        Json stage = edit == StageEdit::Add ? NewStage(task, next) : stages.at(index);
        // A numeric task parameter can use a scalar or a range. Follow the environment's
        // existing representation, for example Starteam's button_size and door_width.
        if (edit == StageEdit::Add && stages.at(index).contains("payload"))
        {
            auto const& previous = stages.at(index).at("payload");
            for (auto& item : stage.at("payload").items())
                if (item.value().is_array() && previous.contains(item.key()) && previous.at(item.key()).is_number())
                    item.value() = Json(item.value().front());
        }
        stage["name"] = next;
        UpdateWeight(stage, old, next);
        ++index;
        stages.insert(stages.begin() + static_cast<Json::difference_type>(index), stage);
        break;
    }
    case StageEdit::Remove:
        if (stages.size() == 1) throw std::invalid_argument("Keep at least one stage.");
        stages.erase(index);
        for (auto& stage : stages) UpdateWeight(stage, old, {});
        index = std::min(index, stages.size() - 1);
        break;
    case StageEdit::Rename:
        if (name == old) return index;
        if (name.find_first_not_of(" \t\r\n") == std::string::npos || name.find("##") != std::string::npos)
            throw std::invalid_argument("Enter a non-empty stage name without ##.");
        if (taken(name)) throw std::invalid_argument("Another stage already has that name.");
        stages.at(index)["name"] = name;
        for (auto& stage : stages) UpdateWeight(stage, old, name);
        break;
    case StageEdit::Earlier:
    case StageEdit::Later:
    {
        if ((edit == StageEdit::Earlier && index == 0) || (edit == StageEdit::Later && index + 1 == stages.size()))
            throw std::invalid_argument("That stage cannot move any further.");
        auto const next = edit == StageEdit::Earlier ? index - 1 : index + 1;
        // Only the stage moving earlier can gain a forward reference. An omitted
        // weight already means zero, so keep every other rehearsal unchanged.
        auto& movingEarlier = stages.at(std::max(index, next));
        auto const& crossed = stages.at(std::min(index, next)).at("name").get_ref<std::string const&>();
        auto weights = movingEarlier.find("rehearsal_weights");
        if (weights != movingEarlier.end() && weights->contains(crossed))
        {
            if (weights->at(crossed) != 0)
                throw std::invalid_argument("Open Rehearsals for '" + movingEarlier.at("name").get<std::string>()
                    + "' and set the weight of '" + crossed + "' to zero before moving this stage.");
            weights->erase(crossed);
        }
        stages.at(index).swap(stages.at(next));
        index = next;
        break;
    }
    }
    // A move cannot turn an earlier stage into a forward reference.
    runtime::ParseCurriculumDraft(draft);
    document.swap(draft);
    return index;
}

std::string StageEvaluationProblem(runtime::OrchestrationPlan const& plan, EvaluationDocument const* evaluations)
{
    for (auto const& stage : plan.stages)
    {
        auto const& rule = stage.promotion;
        if (rule.source != runtime::PromotionSource::Evaluation) continue;
        auto const prefix = "Stage '" + stage.name + "': ";
        if (!evaluations || std::none_of(evaluations->Suites().begin(), evaluations->Suites().end(),
            [&](auto const& suite) { return suite.duringTraining && (rule.suite.empty() || suite.name == rule.suite); }))
            return prefix + "choose a suite that runs during training. Configure it under Evaluation.";
        auto const& names = evaluations->MetricNames();
        if (!rule.metric.empty() && std::find(names.begin(), names.end(), rule.metric) == names.end())
            return prefix + "choose an available evaluation metric.";
        if ((rule.metric.empty() || IsRateMetric(rule.metric)) && rule.threshold > 1.)
            return prefix + "a rate must be between 0 and 1.";
    }
    return {};
}

void CreateCurriculum(schema::Project& project, schema::TaskSchema const& task, FileTexts const& manifest)
{
    auto const path = project.Manifest();
    if (project.HasDeclaredCurriculum() || !manifest.count(path) || TextsOnDisk({path}) != manifest)
        throw std::runtime_error(ChangedOnDiskText);
    auto next = project;
    next.externalCurriculum = "curriculum.json";
    next.externalCurriculumProgress = project.CurriculumStatus().lexically_relative(project.root).generic_string();
    next.curriculumEnabled = true;
    auto updated = Json::parse(manifest.at(path));
    updated["externalCurriculum"] = next.externalCurriculum;
    updated["externalCurriculumProgress"] = next.externalCurriculumProgress;
    auto const file = project.root / next.externalCurriculum;
    if (project.program.train)
    {
        auto const& args = project.program.train->arguments;
        if (std::find(args.begin(), args.end(), "--no-curriculum") != args.end())
            throw std::runtime_error("Train disables stages. Remove --no-curriculum from project.json and reopen the project.");
        if (std::find(args.begin(), args.end(), "--curriculum") != args.end())
            throw std::runtime_error("Train forces a curriculum even when the switch is off. Remove --curriculum"
                " and its file name from project.json and reopen the project.");
    }
    auto const draft = NewCurriculum(task);
    auto const plan = runtime::ParseCurriculumDraft(draft);
    if (auto const issue = CurriculumPlanProblem(plan, task, nullptr); !issue.empty())
        throw std::runtime_error(issue);
    auto const text = draft.dump(2) + "\n";
    auto options = artifacts::AtomicWriteOptions::Binary();
    options.backupPolicy = artifacts::BackupPolicy::LeaveBackupAlone;
    // Publish a complete file exclusively. A concurrent creator or an unregistered
    // file (even a broken symlink) wins, and we never replace it.
    auto const staging = artifacts::detail::UniqueTemporaryPath(file, ".new");
    std::error_code ignored;
    try
    {
        artifacts::WriteFileAtomically(staging, [&](std::ostream& out) { out << text; }, options, "new curriculum");
        std::error_code error;
        std::filesystem::create_hard_link(staging, file, error);
        if (error == std::errc::file_exists)
            throw std::runtime_error("curriculum.json already exists. Move it before creating a curriculum.");
        if (error) throw std::runtime_error("Cannot create curriculum.json: " + error.message());
        artifacts::WriteFileAtomically(path, [&](std::ostream& out) {
            if (TextsOnDisk({path}) != manifest) throw std::runtime_error(ChangedOnDiskText);
            out << updated.dump(2) << '\n';
        }, options, "project manifest");
    }
    catch (...)
    {
        if (std::filesystem::equivalent(staging, file, ignored) && !ignored
            && TextsOnDisk({path}) == manifest && TextsOnDisk({file}) == FileTexts{{file, text}})
            std::filesystem::remove(file, ignored);
        std::filesystem::remove(staging, ignored);
        throw;
    }
    std::filesystem::remove(staging, ignored);
    project = std::move(next);
}

} // namespace ppokit::editor
