// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once

#include "ppokit/editor/curriculum_document.hpp"
#include "ppokit/editor/evaluation_document.hpp"

#include <cstddef>

namespace ppokit::editor {

inline constexpr std::size_t EditableStageNameBytes = 255;

/** Structural edits operate on the original JSON, including opaque environment data and notes. */
enum class StageEdit { Add, Duplicate, Earlier, Later, Remove, Rename };

SettingsJson InitialStageValue(schema::ScenarioParameter const& parameter);
SettingsJson NewCurriculum(schema::TaskSchema const& task);

/** Returns the next selection. A refused edit leaves the document intact. */
std::size_t ChangeStage(SettingsJson& document, std::size_t index, StageEdit edit,
    schema::TaskSchema const& task, std::string const& name = {});

/** A held-out suite never promotes a stage. */
std::string StageEvaluationProblem(runtime::OrchestrationPlan const& plan, EvaluationDocument const* evaluations);

/** Create the file before registering it, only if the manifest is still the one the page opened. */
void CreateCurriculum(schema::Project& project, schema::TaskSchema const& task, FileTexts const& manifest);

} // namespace ppokit::editor
