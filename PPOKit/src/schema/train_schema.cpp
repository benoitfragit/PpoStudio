// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/schema/train_schema.cpp
 * @brief Parsing and validation of `train.json` (PPO parameters, optimizer and probes).
 */
#include "ppokit/schema/train_schema.hpp"

#include "json_validation.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::schema {
namespace {

using detail::ErrorReporter;
using detail::Json;
using detail::RequireFiniteNumber;
using detail::RequireKnownKeys;
using detail::RequireObject;
using detail::RequirePositiveInteger;

/** @brief Format identifier accepted in the "schema" key. */
constexpr char const* TrainingSchemaVersion = "ppokit.train/1";

/** @brief Edit distance between two short names, for "did you mean" hints. */
std::size_t EditDistance(std::string_view a, std::string_view b)
{
    std::vector<std::size_t> previous(b.size() + 1);
    std::vector<std::size_t> current(b.size() + 1);
    for (std::size_t j = 0; j <= b.size(); ++j)
    {
        previous[j] = j;
    }
    for (std::size_t i = 1; i <= a.size(); ++i)
    {
        current[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j)
        {
            std::size_t const substitution = previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1);
            current[j] = std::min({previous[j] + 1, current[j - 1] + 1, substitution});
        }
        std::swap(previous, current);
    }
    return previous[b.size()];
}

/** @brief "unknown <algorithm> parameter", with the closest name when it is a likely typo. */
template<typename Specs>
std::string UnknownParameterMessage(char const* algorithm, Specs const& specs, std::string const& name)
{
    std::string closest;
    std::size_t best = 4; // farther than three edits is not a typo
    for (core::PpoParameterSpec const& spec : specs)
    {
        std::size_t const distance = EditDistance(name, spec.name);
        if (distance < best)
        {
            best = distance;
            closest = spec.name;
        }
    }
    std::string message = std::string("unknown ") + algorithm + " parameter";
    if (!closest.empty())
    {
        message += " (did you mean '" + closest + "'?)";
    }
    return message;
}

/** @brief A number as a user would write it (0.0003, 4096). */
std::string Shown(double value)
{
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(10) << value;
    return text.str();
}

/**
 * @brief The environments stepped together share the rollout equally: its steps are a
 *        multiple of their number. The message proposes the nearest rollouts that are.
 */
void RequireSharedRollout(std::string const& section, std::size_t rollout, std::size_t environments,
    ErrorReporter const& errors)
{
    if (rollout % environments == 0)
    {
        return;
    }
    std::size_t const below = rollout - rollout % environments;
    std::string proposal = "rollout_steps " + std::to_string(below + environments);
    if (below != 0)
    {
        proposal = "rollout_steps " + std::to_string(below) + " or " + std::to_string(below + environments);
    }
    errors.Fail(section + ".environments", std::to_string(environments) + " environments cannot share "
        + std::to_string(rollout) + " rollout steps equally: use " + proposal
        + ", or a number of environments that divides the rollout");
}

/** @brief A parameter with choices: one of their names, as a string. @return Its index. */
double ReadChoice(core::PpoParameterSpec const& spec, Json const& value, std::string const& path,
    ErrorReporter const& errors)
{
    std::optional<std::size_t> choice;
    for (std::size_t index = 0; value.is_string() && index < spec.choiceCount; ++index)
    {
        if (value.get<std::string>() == spec.choices[index]) choice = index;
    }
    if (!choice)
    {
        std::string expected;
        for (std::size_t index = 0; index < spec.choiceCount; ++index)
        {
            expected += std::string(index == 0 ? "" : (index + 1 == spec.choiceCount ? " or " : ", ")) + "\""
                + spec.choices[index] + "\"";
        }
        errors.Fail(path, "expected " + expected);
    }
    return static_cast<double>(*choice);
}

/** @brief A parameter of the catalog: one of its choices, or a finite number in range, whole when needed. */
double ReadParameter(core::PpoParameterSpec const& spec, Json const& value, std::string const& path,
    ErrorReporter const& errors)
{
    if (spec.choices != nullptr)
    {
        return ReadChoice(spec, value, path, errors);
    }
    double const number = RequireFiniteNumber(value, path, errors);
    if (number < spec.minimum || number > spec.maximum)
    {
        errors.Fail(path, Shown(number) + " is outside [" + Shown(spec.minimum) + ", " + Shown(spec.maximum) + "]");
    }
    if (spec.integral && std::floor(number) != number)
    {
        errors.Fail(path, "expected a whole number, got " + Shown(number));
    }
    return number;
}

/** @brief The "ppo" object: known names only, each value finite, in range and whole when needed. */
core::PpoParameterValues ReadPpoSection(Json const& section, ErrorReporter const& errors)
{
    RequireObject(section, "ppo", errors);
    core::PpoParameterValues values;
    for (auto const& [name, value] : section.items())
    {
        std::string const path = detail::ChildPath("ppo", name);
        auto const parameter = core::FindPpoParameter(name);
        if (!parameter)
        {
            errors.Fail(path, UnknownParameterMessage("PPO", core::PpoParameterSpecs, name));
        }
        values.Set(*parameter, ReadParameter(core::SpecOf(*parameter), value, path, errors));
    }
    try
    {
        core::ValidatePpoSettings(values.Settings());
    }
    catch (std::invalid_argument const& error)
    {
        errors.Fail("ppo", error.what());
    }
    RequireSharedRollout("ppo", values.RolloutSteps(), values.Environments(), errors);
    return values;
}

/**
 * @brief The section of an algorithm with a catalog of its own ("dqn", "sac", "imitation"), read as the "ppo" one.
 * @tparam Parameter Its parameters, in the order of `specs`.
 */
template<typename Parameter, typename Settings, typename Specs>
Settings ReadCatalogSection(char const* key, char const* title, Specs const& specs, Json const& section,
    ErrorReporter const& errors)
{
    RequireObject(section, key, errors);
    Settings values;
    for (auto const& [name, value] : section.items())
    {
        std::string const path = detail::ChildPath(key, name);
        std::size_t index = 0;
        while (index < specs.size() && name != specs[index].name) ++index;
        if (index == specs.size())
        {
            errors.Fail(path, UnknownParameterMessage(title, specs, name));
        }
        values.Set(static_cast<Parameter>(index), ReadParameter(specs[index], value, path, errors));
    }
    return values;
}

/** @brief ReadCatalogSection for an algorithm whose environments share the steps of a collection. */
template<typename Parameter, typename Settings, typename Specs>
Settings ReadOwnSection(char const* key, char const* title, Specs const& specs, Json const& section,
    ErrorReporter const& errors)
{
    Settings const values = ReadCatalogSection<Parameter, Settings>(key, title, specs, section, errors);
    RequireSharedRollout(key, values.Whole(Parameter::RolloutSteps), values.Whole(Parameter::Environments), errors);
    return values;
}

core::SacSettings ReadSacSection(Json const& section, ErrorReporter const& errors)
{
    auto const values =
        ReadOwnSection<core::SacParameter, core::SacSettings>("sac", "SAC", core::SacParameterSpecs, section, errors);
    std::size_t const memory = values.Whole(core::SacParameter::ReplaySteps);
    std::size_t const minibatch = values.Whole(core::SacParameter::Minibatch);
    if (memory < minibatch)
    {
        errors.Fail("sac.replay_steps", "a replay memory of " + std::to_string(memory) + " steps never holds a minibatch of "
                + std::to_string(minibatch) + ": the training would never learn");
    }
    return values;
}

core::ImitationSettings ReadImitationSection(Json const& section, ErrorReporter const& errors)
{
    auto const values = ReadCatalogSection<core::ImitationParameter, core::ImitationSettings>(
        "imitation", "imitation", core::ImitationParameterSpecs, section, errors);
    if (values.Whole(core::ImitationParameter::ValidationEvery) == 1)
    {
        errors.Fail("imitation.validation_every", "1 keeps every episode aside and leaves none to learn from: write 5 for one "
                                                  "episode in five, or 0 to learn from all of them");
    }
    return values;
}

/** @brief The parameters of an algorithm that does not learn are refused: nothing would read them. */
void RequireRead(bool read, char const* key, ErrorReporter const& errors)
{
    if (!read)
    {
        errors.Fail(key, std::string("these parameters are read only with \"algorithm\": \"") + key + "\"");
    }
}

/** @brief The "improve" object, for the `algorithm` that reads it. */
Improvement ReadImprovement(Json const& section, std::string const& algorithm, ErrorReporter const& errors)
{
    RequireObject(section, "improve", errors);
    RequireKnownKeys(section, {"policy", "demonstrations", "deviation", "critic_updates"}, "improve", errors);
    if (algorithm != "ppo" && algorithm != "sac")
        errors.Fail("improve", "\"" + algorithm + "\" does not go on from a copy: use \"ppo\" or \"sac\"");
    Improvement improvement;
    if (section.contains("policy"))
    {
        Json const& policy = section.at("policy");
        if (!policy.is_string() || policy.get<std::string>().empty())
            errors.Fail("improve.policy", "expected the name of a policy file of the project");
        improvement.policy = policy.get<std::string>();
    }
    if (section.contains("demonstrations"))
    {
        if (!section.at("demonstrations").is_boolean()) errors.Fail("improve.demonstrations", "expected true or false");
        improvement.demonstrations = section.at("demonstrations").get<bool>();
        if (improvement.demonstrations && algorithm != "sac")
        {
            errors.Fail("improve.demonstrations", "PPO learns from what it has just played, never from what another did: "
                                                  "remove this line, or use \"sac\"");
        }
    }
    if (!improvement.Asked())
        errors.Fail("improve", "set \"policy\": the copy to start from" + std::string(algorithm == "sac" ? ", or \"demonstrations\": true" : ""));
    if (section.contains("deviation"))
    {
        improvement.deviation = RequireFiniteNumber(section.at("deviation"), "improve.deviation", errors);
        if (improvement.deviation < 1e-3 || improvement.deviation > 1.0)
            errors.Fail("improve.deviation", Shown(improvement.deviation) + " is outside [0.001, 1]");
    }
    if (section.contains("critic_updates"))
    {
        double const updates = RequireFiniteNumber(section.at("critic_updates"), "improve.critic_updates", errors);
        if (updates < 0.0 || updates > 1000000.0 || std::floor(updates) != updates)
            errors.Fail("improve.critic_updates", "expected a whole number from 0 to 1000000, got " + Shown(updates));
        improvement.criticUpdates = static_cast<std::size_t>(updates);
    }
    return improvement;
}

/** @brief The "algorithm" key: one of the names that exist. */
std::string ReadAlgorithm(Json const& value, ErrorReporter const& errors)
{
    std::string known;
    for (char const* const name : TrainingAlgorithms)
    {
        if (value == name) return name;
        known += std::string(known.empty() ? "" : ", ") + "\"" + name + "\"";
    }
    errors.Fail("algorithm", "expected one of " + known);
}

/** @brief The "probes" object: `every`, a positive number of updates. */
std::size_t ReadProbeEvery(Json const& section, ErrorReporter const& errors)
{
    RequireObject(section, "probes", errors);
    RequireKnownKeys(section, {"every"}, "probes", errors);
    if (!section.contains("every"))
    {
        errors.Fail("probes", "set \"every\": the number of updates between two probed updates");
    }
    return RequirePositiveInteger(section.at("every"), "probes.every", errors);
}

/**
 * @brief The "optimizer" object: `adam` ("reference" or "rltools") and an optional `epsilon`,
 *        which defaults to that arithmetic's own (1e-8, or rl_tools' 1e-7).
 */
void ReadOptimizer(Json const& section, core::PpoParameterValues& values, ErrorReporter const& errors)
{
    RequireObject(section, "optimizer", errors);
    RequireKnownKeys(section, {"adam", "epsilon"}, "optimizer", errors);
    core::AdamArithmetic arithmetic = core::AdamArithmetic::Reference;
    if (section.contains("adam"))
    {
        Json const& adam = section.at("adam");
        if (adam == "rltools")
        {
            arithmetic = core::AdamArithmetic::RlTools;
        }
        else if (adam != "reference")
        {
            errors.Fail("optimizer.adam", "expected \"reference\" or \"rltools\"");
        }
    }
    double epsilon = arithmetic == core::AdamArithmetic::RlTools ? core::RlToolsAdamEpsilon
                                                                 : core::PpoSettings{}.adamEpsilon;
    if (section.contains("epsilon"))
    {
        epsilon = RequireFiniteNumber(section.at("epsilon"), "optimizer.epsilon", errors);
    }
    values.SetAdam(arithmetic, epsilon);
    try
    {
        core::ValidatePpoSettings(values.Settings());
    }
    catch (std::invalid_argument const& error)
    {
        errors.Fail("optimizer", error.what());
    }
}

/** @brief The "random" key, for the `algorithm` that reads it: "per_environment", its only value. */
bool ReadRandom(Json const& value, std::string const& algorithm, ErrorReporter const& errors)
{
    if (algorithm != "ppo" && algorithm != "mappo")
    {
        errors.Fail("random", "\"" + algorithm + "\" draws from one generator only: \"per_environment\" is for \"ppo\" and "
                                                "\"mappo\". Remove this line");
    }
    if (value != RandomPerEnvironment)
    {
        errors.Fail("random", std::string("expected \"") + RandomPerEnvironment
            + "\" (without this line, one generator serves every environment)");
    }
    return true;
}

/** @brief Checks the "schema" key of a train.json root. */
void RequireTrainingSchema(Json const& root, ErrorReporter const& errors)
{
    if (!root.contains("schema") || root.at("schema") != TrainingSchemaVersion)
    {
        errors.Fail("schema", std::string("expected \"") + TrainingSchemaVersion + "\"");
    }
}

} // namespace

core::PpoParameterValues ParsePpoParameters(std::string_view text, std::string_view sourceName)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    RequireTrainingSchema(root, errors);
    return root.contains("ppo") ? ReadPpoSection(root.at("ppo"), errors) : core::PpoParameterValues{};
}

std::size_t ParseProbeEvery(std::string_view text, std::string_view sourceName)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    RequireTrainingSchema(root, errors);
    return root.contains("probes") ? ReadProbeEvery(root.at("probes"), errors) : 0;
}

TrainingPlan ParseTrainingPlan(std::string_view text, std::string_view sourceName)
{
    ErrorReporter const errors(sourceName);
    Json const root = detail::ParseRootObject(text, errors);
    if (root.contains("curriculum"))
    {
        errors.Fail("curriculum", "a curriculum is not declared in this file: its stages go in the curriculum file "
            "of the project (project.json \"externalCurriculum\": \"curriculum.json\")");
    }
    RequireKnownKeys(root, {"schema", "algorithm", "ppo", "dqn", "sac", "imitation", "improve", "optimizer", "probes", "random"}, "", errors);
    RequireTrainingSchema(root, errors);
    TrainingPlan plan;
    if (root.contains("algorithm"))
    {
        plan.algorithm = ReadAlgorithm(root.at("algorithm"), errors);
    }
    if (root.contains("dqn"))
    {
        plan.dqn = ReadOwnSection<core::DqnParameter, core::DqnSettings>(
            "dqn", "DQN", core::DqnParameterSpecs, root.at("dqn"), errors);
        RequireRead(plan.Dqn(), "dqn", errors);
    }
    if (root.contains("sac"))
    {
        plan.sac = ReadSacSection(root.at("sac"), errors);
        RequireRead(plan.Sac(), "sac", errors);
    }
    if (root.contains("imitation"))
    {
        plan.imitation = ReadImitationSection(root.at("imitation"), errors);
        RequireRead(plan.Imitates(), "imitation", errors);
    }
    if (root.contains("ppo"))
    {
        plan.ppo = ReadPpoSection(root.at("ppo"), errors);
    }
    if (root.contains("improve"))
    {
        plan.improvement = ReadImprovement(root.at("improve"), plan.AlgorithmFor(false), errors);
    }
    if (root.contains("optimizer"))
    {
        ReadOptimizer(root.at("optimizer"), plan.ppo, errors);
    }
    if (root.contains("probes"))
    {
        plan.probeEvery = ReadProbeEvery(root.at("probes"), errors);
    }
    if (root.contains("random"))
    {
        plan.randomPerEnvironment = ReadRandom(root.at("random"), plan.AlgorithmFor(false), errors);
    }
    return plan;
}

TrainingPlan LoadTrainingPlan(std::filesystem::path const& path)
{
    return ParseTrainingPlan(detail::ReadTextFile(path), path.filename().string());
}

} // namespace ppokit::schema
