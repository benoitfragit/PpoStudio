// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Whether a project has an agent to evaluate or to play, before the program is started.
 * @details ppokit-run refuses to evaluate or play a project that has no policy yet, or no BEST
 * when BEST is asked. The studio knows it beforehand from the files of the project and from the
 * command it is about to launch: Evaluate and Play are then dimmed, with what to do in a few
 * words. The choice follows ppokit-run (ChoosePolicy): `--best` or `--model BEST` needs a BEST
 * for each suite played (ChooseBest, the rule ppokit-run itself applies: the BEST of the suite,
 * or the one BEST of the project for a suite that keeps none of its own), `--model LATEST` the
 * policy of the training, no option the policy of the project (Play takes the BEST first when
 * there is one). Only what is sure is refused: a role of models.json or a custom file is left
 * to the program. No GUI.
 *
 * @code
 * TrainedAgents const agents = ReadTrainedAgents(project, suiteNames, references);
 * MissingAgent const missing =
 *     MissingAgentOf(project, schema::ProjectCommand::Inference, arguments, suiteNames, keepingNames, agents);
 * // missing.kind == MissingAgent::Kind::NotTrained: "Train first."
 * @endcode
 */
#pragma once

#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace ppokit::editor {

/** @brief The agents a project has on disk now. */
struct TrainedAgents final
{
    /** @brief The policy Evaluate and Play load unless told otherwise exists (schema::Project::Policy). */
    bool policy = false;
    /** @brief The policy the training saves exists (LATEST, schema::Project::TrainingPolicy). */
    bool latest = false;
    /** @brief Suites that have a BEST: a promotion of this project, or the HISTORICAL_BEST of models.json. */
    std::vector<std::string> best;
};

/**
 * @brief The names of the suites of eval/, in file-name order (the order ppokit-run reads them in), whatever else is
 *        wrong in their files.
 * @param skipUnreadable True passes over a file that is not JSON.
 * @throws std::runtime_error naming such a file otherwise.
 */
std::vector<std::string> SuiteNames(schema::Project const& project, bool skipUnreadable = false);

/**
 * @brief Looks for the agents of a project.
 * @param project The project.
 * @param suites Names of its evaluation suites.
 * @param references The roles of its models.json.
 * @return What exists; a BEST counts as soon as its manifest is there (ppokit-run verifies it).
 */
TrainedAgents ReadTrainedAgents(schema::Project const& project, std::vector<std::string> const& suites,
    std::vector<schema::PolicyReference> const& references);

/** @brief The BEST `--best` (or `--model BEST`) loads for a suite that is evaluated or played. */
struct BestChoice final
{
    enum class Kind
    {
        /** @brief No BEST to load yet. */
        None,
        /** @brief The BEST of `suite` is loaded. */
        Found,
        /** @brief The suite keeps no BEST of its own and several suites have one: `candidates`. */
        Several,
    };
    Kind kind = Kind::None;
    /** @brief Found: the suite whose BEST is loaded; not the suite asked when that one keeps none. */
    std::string suite;
    /** @brief Several: the suites that have a BEST. */
    std::vector<std::string> candidates;
};

/**
 * @brief Chooses the BEST to load for a suite: the one rule of ppokit-run and of the Studio.
 * @details A suite that has a BEST loads it. A suite that keeps none of its own (it declares
 *          no "best" criteria: a quick check beside the suite that ranks the BEST) loads the
 *          BEST of the project when exactly one suite has one, and is refused when several
 *          have one. A suite that keeps a BEST but has none yet has nothing to load.
 * @param suite The suite evaluated or played; empty when none is named (Play): the first BEST
 *        of the project is then loaded.
 * @param keepsBest Whether `suite` keeps a BEST of its own (it declares "best").
 * @param withBest The suites that have a BEST now, in the order of the project (TrainedAgents::best).
 */
BestChoice ChooseBest(std::string const& suite, bool keepsBest, std::vector<std::string> const& withBest);

/** @brief Why a command has no agent to load. */
struct MissingAgent final
{
    enum class Kind
    {
        /** @brief It has one, or the studio cannot know: the program decides. */
        None,
        /** @brief No policy yet: the project was never trained. */
        NotTrained,
        /** @brief BEST is asked and none was promoted. */
        NoBest,
        /** @brief BEST is asked for a suite that keeps none, and several suites have one: `candidates`. */
        SeveralBest,
    };
    Kind kind = Kind::None;
    /** @brief NoBest, SeveralBest: the suite without BEST: the one the command names, or the first an evaluation would play. */
    std::string suite;
    /** @brief SeveralBest: the suites that have a BEST. */
    std::vector<std::string> candidates;
};

/**
 * @brief Whether `command` would find its agent.
 * @param project The project (its declared policy applies when the arguments select none).
 * @param command Evaluate or Inference; Train never misses an agent.
 * @param arguments The arguments of the launch, with the choices of the launch settings.
 * @param suites Names of the evaluation suites of the project.
 * @param keeping Those of them that keep a BEST of their own (they declare "best").
 * @param agents What the project has (ReadTrainedAgents).
 */
MissingAgent MissingAgentOf(schema::Project const& project, schema::ProjectCommand command,
    std::vector<std::string> const& arguments, std::vector<std::string> const& suites,
    std::vector<std::string> const& keeping, TrainedAgents const& agents);

/**
 * @brief The suite whose BEST Play shows when started with `arguments`, as ppokit-run chooses it:
 *        the BEST asked (--best, --model BEST), or the BEST Play prefers when nothing is selected.
 * @param arguments The arguments of the launch, with the choices of the launch settings.
 * @param keeping The suites that keep a BEST of their own (they declare "best").
 * @return Empty when Play shows another agent (LATEST, a role of models.json, a file), or has no BEST to show.
 */
std::string BestPlayed(schema::Project const& project, std::vector<std::string> const& arguments,
    std::vector<std::string> const& keeping, TrainedAgents const& agents);

/**
 * @brief The file of the agent Evaluate or Play loads when started with `arguments`, by the same choice: a promotion of
 *        this project comes before the HISTORICAL_BEST of models.json.
 * @param arguments The arguments of the launch; MissingAgentOf finds nothing missing for them.
 * @param agents What the project has (ReadTrainedAgents).
 * @param references The roles of its models.json.
 * @return Empty when the command loads no agent (Train, --teacher), one per suite, or one only the program can find.
 * @throws std::exception when the BEST of the project is damaged: ppokit-run refuses it too.
 */
std::filesystem::path SelectedAgentFile(schema::Project const& project, schema::ProjectCommand command,
    std::vector<std::string> const& arguments, TrainedAgents const& agents, std::vector<schema::PolicyReference> const& references);

/** @brief "Train first.": what a dimmed Evaluate or Play says when the project was never trained. */
inline constexpr char TrainFirstHelp[] = "Train first.";
/** @brief The same for the status line, when a launch is refused. */
inline constexpr char NotTrainedStatus[] = "No trained agent yet: press Train first.";

/**
 * @brief Why there is no BEST to evaluate or play, and what to do.
 * @param suite The suite whose BEST was asked; empty for any suite.
 * @param keeping Suites of the project that keep a BEST (they rank by some criteria): the
 *        BEST one of them keeps is also the one loaded for a suite that keeps none.
 */
std::string NoBestText(std::string const& suite, std::vector<std::string> const& keeping);

/**
 * @brief What to do when a suite that keeps no BEST is asked for one and several suites have one.
 * @param candidates The suites that have a BEST.
 */
std::string SeveralBestText(std::vector<std::string> const& candidates);

/** @brief "'a' or 'b'": names of suites inside a sentence. */
std::string QuotedNames(std::vector<std::string> const& names, char const* joint = " or ");

} // namespace ppokit::editor
