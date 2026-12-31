// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief PPO parameters of train.json: the catalog, the "ppo" section and its messages,
 *        the studio document (kept sections, reset, save) and the plain-language advice.
 */
#include "ppokit/core/dqn_settings.hpp"
#include "ppokit/editor/ppo_help.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>

namespace {

using ppokit::core::PpoParameter;
using ppokit::core::PpoParameterValues;
using ppokit::editor::AdviceLevel;
using ppokit::editor::TrainSettingsDocument;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The C++ entry point rejects invalid floating-point inputs even without JSON. */
void NativeSettings()
{
    using namespace ppokit::core;
    for (double PpoSettings::*field : {&PpoSettings::actorLearningRate, &PpoSettings::criticLearningRate,
             &PpoSettings::entropyCoefficient, &PpoSettings::targetKl, &PpoSettings::minimumLogStd,
             &PpoSettings::maximumLogStd, &PpoSettings::initialLogStd, &PpoSettings::valueCoefficient,
             &PpoSettings::maxGradientNorm, &PpoSettings::clip, &PpoSettings::gamma, &PpoSettings::lambda})
    {
        for (double bad : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        {
            PpoSettings settings;
            settings.*field = bad;
            bool refused = false;
            try { ValidatePpoSettings(settings); }
            catch (std::invalid_argument const&) { refused = true; }
            Check(refused, "native non-finite PPO setting is rejected");
        }
    }
}

/** @brief The message of the SchemaError raised by `text`, or empty when it parses. */
std::string ErrorOf(std::string const& text)
{
    try
    {
        ppokit::schema::ParsePpoParameters(text, "train.json");
    }
    catch (ppokit::schema::SchemaError const& error)
    {
        return error.what();
    }
    return {};
}

/** @brief What Load says of a file it cannot read, or empty when it opens a document. */
std::string RefusalOf(std::filesystem::path const& file)
{
    try
    {
        (void)TrainSettingsDocument::Load(file);
    }
    catch (std::exception const& error)
    {
        return error.what();
    }
    return {};
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

void CatalogMatchesTheLearners()
{
    PpoParameterValues const defaults;
    ppokit::core::PpoSettings const reference;
    auto const settings = defaults.Settings();
    Check(settings.gamma == reference.gamma && settings.lambda == reference.lambda && settings.clip == reference.clip
            && settings.actorLearningRate == reference.actorLearningRate
            && settings.criticLearningRate == reference.criticLearningRate
            && settings.entropyCoefficient == reference.entropyCoefficient && settings.epochs == reference.epochs
            && settings.minibatch == reference.minibatch && settings.initialLogStd == reference.initialLogStd
            && settings.seed == reference.seed,
        "catalog defaults are the PpoSettings defaults");
    for (auto const& spec : ppokit::core::PpoParameterSpecs)
    {
        Check(ppokit::editor::FindHelp(spec.name) != nullptr, std::string("help text for ") + spec.name);
        Check(spec.minimum <= spec.defaultValue && spec.defaultValue <= spec.maximum,
            std::string("default in range for ") + spec.name);
    }
    PpoParameterValues values;
    values.Set(PpoParameter::Epochs, 3.6);
    values.Set(PpoParameter::Gamma, 7.0);
    Check(values[PpoParameter::Epochs] == 4.0 && values[PpoParameter::Gamma] == 1.0,
        "Set rounds whole-number parameters and clamps to the range");
}

void ReadsThePpoSection()
{
    auto const values = ppokit::schema::ParsePpoParameters(
        R"({ "schema": "ppokit.train/1", "ppo": { "gamma": 0.995, "rollout_steps": 4096 } })", "train.json");
    Check(values[PpoParameter::Gamma] == 0.995 && values.RolloutSteps() == 4096
            && values.IsDefault(PpoParameter::Clip),
        "set values are read, the others keep their default");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "gama": 0.9 } })"), "did you mean 'gamma'"),
        "a typo suggests the closest name");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "zzzzzzzzzz": 1 } })"), "unknown PPO parameter")
            && !Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "zzzzzzzzzz": 1 } })"), "did you mean"),
        "an unrelated name is not given a far-fetched suggestion");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "clip": 3 } })"), "ppo.clip: 3 is outside [0.01, 1]"),
        "an out-of-range value names the key and the range");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "epochs": 2.5 } })"), "expected a whole number"),
        "whole-number parameters refuse fractions");
}

void EditsAndKeepsTheRestOfTheFile()
{
    std::string const original = R"({
  "schema": "ppokit.train/1",
  "optimizer": { "adam": "rltools" },
  "ppo": { "epochs": 8 }
})";
    auto document = TrainSettingsDocument::Open(original, "train.json");
    Check(!document.Dirty() && document.IsSet(PpoParameter::Epochs) && !document.IsSet(PpoParameter::Gamma),
        "opening a file: clean, with the parameters it sets");
    document.Set(PpoParameter::Gamma, 0.995);
    document.Reset(PpoParameter::Epochs);
    Check(document.Dirty() && document.Values()[PpoParameter::Epochs] == 4.0, "a reset returns to the default");
    auto const text = document.Text();
    Check(Contains(text, "\"gamma\": 0.995") && !Contains(text, "epochs") && Contains(text, "\"rltools\""),
        "written: the set values only, and the optimizer section unchanged");
    Check(text.find("\"ppo\"") < text.find("\"optimizer\""), "the ppo section comes right after the schema");
    document.Set(PpoParameter::Gamma, 0.99);
    document.Reset(PpoParameter::Gamma);
    document.Set(PpoParameter::Epochs, 8);
    Check(!document.Dirty(), "undoing every change by hand leaves the document clean");

    // A drag is one change: undone at once, then redone.
    document.Set(PpoParameter::Clip, 0.25);
    document.Set(PpoParameter::Clip, 0.3, true);
    document.Set(PpoParameter::Clip, 0.35, true);
    document.Undo();
    Check(!document.IsSet(PpoParameter::Clip) && !document.Dirty(), "undo reverts a whole drag");
    document.Redo();
    Check(document.Values()[PpoParameter::Clip] == 0.35 && document.Dirty(), "redo replays it");
    document.Undo();
    Check(document.CanUndo() && document.CanRedo(), "both histories are kept");

    // One generator per environment: a key beside the sections, which an undo takes back whatever was done meanwhile.
    std::string const oneGenerator = document.Text();
    document.SetRandomPerEnvironment(true);
    Check(document.RandomPerEnvironment() && Contains(document.Text(), "\"random\": \"per_environment\"")
            && ppokit::schema::ParseTrainingPlan(document.Text(), "train.json").randomPerEnvironment,
        "each environment can have its own generator");
    std::string const ownGenerators = document.Text();
    document.SetRandomPerEnvironment(true);
    document.Undo();
    Check(!document.RandomPerEnvironment() && document.Text() == oneGenerator, "one undo takes the key back");
    document.Redo();
    Check(document.Text() == ownGenerators, "and a redo puts it again");
    document.Undo();

    // Probes: a section of their own, absent when off.
    document.SetProbeEvery(10);
    Check(Contains(document.Text(), "\"probes\": {\n    \"every\": 10"), "probes on: written with their interval");
    Check(TrainSettingsDocument::Open(document.Text(), "train.json").ProbeEvery() == 10, "probes read back");
    document.Undo();
    Check(document.ProbeEvery() == 0 && !Contains(document.Text(), "probes"), "probes off: the section leaves the file");

    auto const reread = TrainSettingsDocument::Open(document.Text(), "train.json");
    Check(reread.Values()[PpoParameter::Epochs] == 8.0, "what is written reads back");

    std::filesystem::path const path = std::filesystem::temp_directory_path() / "ppokit_train_settings_test.json";
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    auto created = TrainSettingsDocument::Load(path);
    Check(created.Dirty() && Contains(created.Text(), "ppokit.train/1"), "a missing file starts a new document");
    created.Set(PpoParameter::RolloutSteps, 4096);
    created.Save(path);
    Check(!created.Dirty() && TrainSettingsDocument::Load(path).Values().RolloutSteps() == 4096,
        "saving writes the file and cleans the document");
    std::ifstream stream(path);
    std::string const saved((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
    Check(Contains(saved, "\"rollout_steps\": 4096") && !Contains(saved, "4096.0"), "whole numbers are written as such");
    stream.close();
    // A file that is there and cannot be read is no missing file: Save would write the default values over it.
    std::filesystem::path const folder = path.parent_path() / "ppokit_train_settings_folder.json";
    std::filesystem::create_directories(folder);
    std::string refusal = RefusalOf(folder);
    std::filesystem::remove(folder, ignored);
    Check(refusal == "cannot read " + folder.u8string(), "a folder in the place of the file is refused by its name: " + refusal);
    std::filesystem::permissions(path, std::filesystem::perms::owner_write);
    if (!std::ifstream(path)) // an administrator, or Windows, reads it all the same
    {
        refusal = RefusalOf(path);
        Check(refusal == "cannot read " + path.u8string(), "a file that cannot be opened is refused by its name: " + refusal);
    }
    std::filesystem::permissions(path, std::filesystem::perms::owner_read | std::filesystem::perms::owner_write);
    created.Set(PpoParameter::InitialLogStd, 1.0);
    created.Set(PpoParameter::MaximumLogStd, 0.0);
    bool refused = false;
    try
    {
        created.Save(path);
    }
    catch (ppokit::schema::SchemaError const&)
    {
        refused = true;
    }
    std::ifstream unchanged(path);
    std::string const after((std::istreambuf_iterator<char>(unchanged)), std::istreambuf_iterator<char>());
    Check(refused && created.Dirty() && after == saved, "invalid PPO relationships do not overwrite the file");
    unchanged.close();
    std::filesystem::remove(path, ignored);
}

bool HasAdvice(std::vector<ppokit::editor::PpoAdvice> const& advice, AdviceLevel level, std::string const& part)
{
    for (auto const& entry : advice)
    {
        if (entry.level == level && Contains(entry.message, part))
        {
            return true;
        }
    }
    return false;
}

void ExplainsTheValues()
{
    PpoParameterValues values;
    auto advice = ppokit::editor::CheckPpoParameters(values);
    Check(HasAdvice(advice, AdviceLevel::Info, "about 100 steps ahead"), "gamma 0.99 means about 100 steps");
    Check(HasAdvice(advice, AdviceLevel::Info, "collects 2048 steps, then makes 128 optimizer steps"),
        "the work of one update is spelled out");
    for (auto const& entry : advice)
    {
        Check(entry.level == AdviceLevel::Info, "the defaults raise no warning: " + entry.message);
    }
    values.Set(PpoParameter::Minibatch, 4096);
    values.Set(PpoParameter::ActorLearningRate, 1e-2);
    values.Set(PpoParameter::Gamma, 1.0);
    advice = ppokit::editor::CheckPpoParameters(values);
    Check(HasAdvice(advice, AdviceLevel::Warning, "larger than the rollout"), "minibatch larger than the rollout");
    Check(HasAdvice(advice, AdviceLevel::Warning, "large for PPO"), "large actor learning rate");
    Check(HasAdvice(advice, AdviceLevel::Warning, "never discounts"), "gamma 1");
    values.Set(PpoParameter::Minibatch, 1000);
    Check(HasAdvice(ppokit::editor::CheckPpoParameters(values), AdviceLevel::Warning, "only 48 samples"),
        "an uneven split names the size of the last minibatch");
    // The engine keeps the partial last minibatch (PpoUpdateEngine::RunEpochs): 3 steps per epoch, not 2.
    Check(HasAdvice(ppokit::editor::CheckPpoParameters(values), AdviceLevel::Info,
              "collects 2048 steps, then makes 12 optimizer steps (4 epochs)"),
        "the optimizer steps count the partial last minibatch of each epoch");
    values.Set(PpoParameter::Minibatch, 4096);
    Check(HasAdvice(ppokit::editor::CheckPpoParameters(values), AdviceLevel::Info, "then makes 4 optimizer steps"),
        "a minibatch larger than the rollout is one optimizer step per epoch");
}

/**
 * @brief "environments": read and written like any PPO setting; the environments share the
 *        rollout equally, which the editor explains while editing and the loader requires.
 */
void SharesTheRolloutBetweenEnvironments()
{
    PpoParameterValues values;
    Check(values.Environments() == 1 && values.IsDefault(PpoParameter::Environments),
        "one environment unless the file says otherwise");
    auto const read = ppokit::schema::ParsePpoParameters(
        R"({ "schema": "ppokit.train/1", "ppo": { "rollout_steps": 4096, "environments": 8 } })", "train.json");
    Check(read.Environments() == 8 && read.RolloutSteps() == 4096, "the number of environments is read");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "rollout_steps": 1000, "environments": 3 } })"),
              "ppo.environments: 3 environments cannot share 1000 rollout steps equally: "
              "use rollout_steps 999 or 1002"),
        "a rollout the environments cannot share names the nearest ones that they can");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "rollout_steps": 2, "environments": 4 } })"),
              "use rollout_steps 4,"),
        "a rollout smaller than the environments is not proposed an empty one");
    Check(Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "environments": 0 } })"), "is outside [1, 256]")
            && Contains(ErrorOf(R"({ "schema": "ppokit.train/1", "ppo": { "environments": 1.5 } })"),
                "expected a whole number"),
        "the number of environments is a whole number of at least one");

    values.Set(PpoParameter::Environments, 4);
    auto advice = ppokit::editor::CheckPpoParameters(values);
    Check(HasAdvice(advice, AdviceLevel::Info, "4 environments step together: each collects 512 of the 2048 steps"),
        "the share of each environment is spelled out");
    values.Set(PpoParameter::Environments, 3);
    advice = ppokit::editor::CheckPpoParameters(values);
    Check(HasAdvice(advice, AdviceLevel::Warning, "3 environments cannot share 2048 rollout steps equally")
            && HasAdvice(advice, AdviceLevel::Warning, "rollout_steps 2046 or 2049"),
        "an uneven share warns before the training refuses it, with the nearest rollouts");

    auto document = TrainSettingsDocument::Open({}, "train.json");
    document.Set(PpoParameter::Environments, 4);
    Check(Contains(document.Text(), "\"environments\": 4"), "the editor writes the number of environments");
    document.Reset(PpoParameter::Environments);
    Check(!Contains(document.Text(), "environments"), "one environment is the default: nothing is written");
}

/** @brief The "algorithm" and "dqn" keys: read, edited, undone, and the parameters of PPO kept beside them. */
void EditsDqn()
{
    using ppokit::core::DqnParameter;
    auto const at = [](DqnParameter parameter) { return static_cast<std::size_t>(parameter); };
    ppokit::editor::AlgorithmEntry const& dqn = ppokit::editor::AlgorithmCatalog().at(0);
    auto document = TrainSettingsDocument::Open(
        R"({ "schema": "ppokit.train/1", "algorithm": "dqn", "dqn": { "gamma": 0.5 }, "ppo": { "gamma": 0.9 } })", "train.json");
    Check(document.Algorithm() == &dqn && document.OwnValue(at(DqnParameter::Gamma)) == 0.5 && document.OwnIsSet(at(DqnParameter::Gamma))
            && !document.OwnIsSet(at(DqnParameter::Seed)) && !document.Dirty(), "a DQN file is read, and unchanged when opened");
    document.SetOwn(at(DqnParameter::DoubleTargets), 0.0);
    document.SetOwn(at(DqnParameter::Loss), 1.0);
    document.SetOwn(at(DqnParameter::ReplaySteps), 30000.0);
    Check(Contains(document.Text(), "\"double_targets\": \"off\"") && Contains(document.Text(), "\"loss\": \"squared\"")
            && Contains(document.Text(), "\"replay_steps\": 30000")
            && Contains(document.Text(), "\"algorithm\": \"dqn\"") && Contains(document.Text(), "0.9"),
        "DQN parameters are written as training reads them, beside those of PPO");
    ppokit::schema::ParseTrainingPlan(document.Text(), "train.json");
    document.Undo();
    Check(!document.OwnIsSet(at(DqnParameter::ReplaySteps)) && document.OwnIsSet(at(DqnParameter::DoubleTargets)), "one step is undone");
    document.UseAlgorithm(nullptr);
    Check(!Contains(document.Text(), "dqn"), "back to PPO: nothing of DQN is written, training would refuse it");
    ppokit::schema::ParseTrainingPlan(document.Text(), "train.json");
    document.Undo();
    Check(document.Algorithm() == &dqn && document.OwnValue(at(DqnParameter::Gamma)) == 0.5, "the choice of the algorithm is undone");
    auto named = TrainSettingsDocument::Open(R"({ "schema": "ppokit.train/1", "algorithm": "ppo" })", "train.json");
    named.UseAlgorithm(&dqn);
    Check(Contains(named.Text(), "\"dqn\"") && !Contains(named.Text(), "\"ppo\""), "DQN replaces the name the file gave");
    named.Undo();
    Check(!named.Dirty(), "an undo gives the name back");
    Check(dqn.check(document.OwnValues()).empty(), "the defaults of DQN work together");
    document.SetOwn(at(DqnParameter::Environments), 3.0);
    Check(Contains(dqn.check(document.OwnValues()), "cannot share 1024"), "an uneven share is said before Save refuses it");
    document.SetOwn(at(DqnParameter::Environments), 1.0);
    document.SetOwn(at(DqnParameter::ReplaySteps), 100.0);
    Check(Contains(dqn.check(document.OwnValues()), "replay memory (100"), "a replay memory too small is said");
    for (ppokit::editor::AlgorithmEntry const& entry : ppokit::editor::AlgorithmCatalog())
    {
        auto all = TrainSettingsDocument::Open({}, "train.json");
        all.UseAlgorithm(&entry);
        for (std::size_t index = 0; index < entry.count; ++index) all.SetOwn(index, entry.specs[index].defaultValue);
        ppokit::schema::ParseTrainingPlan(all.Text(), "train.json");
        Check(entry.help().size() == entry.count && !entry.main.empty(), std::string(entry.name) + ": every setting has its help");
    }
    document.ResetAll();
    Check(document.Algorithm() == &dqn && !document.OwnIsSet(at(DqnParameter::Gamma)), "Reset to defaults keeps the algorithm");
}

void KeepsTheSettingsOfBeforeACopy()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit-former-settings";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const former = folder / "demonstrations" / "former.training.json";
    auto const algorithm = [](std::string_view name) {
        for (ppokit::editor::AlgorithmEntry const& entry : ppokit::editor::AlgorithmCatalog())
            if (name == entry.name) return &entry;
        throw std::runtime_error("no such algorithm");
    };
    auto document = TrainSettingsDocument::Open(R"({ "schema": "ppokit.train/1", "algorithm": "sac", "sac": { "gamma": 0.95 } })", "training.json");
    document.Save(folder / "training.json");
    Check(!std::filesystem::exists(former), "a save that copies no teacher keeps nothing aside");
    document.UseAlgorithm(algorithm("imitation"));
    document.Save(folder / "training.json");
    auto const read = [&former] {
        std::ifstream in(former);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    Check(Contains(read(), "0.95") && Contains(read(), "\"sac\""), "the settings of SAC wait for the training after the copy");
    std::string const kept = read();
    document.SetOwn(0, algorithm("imitation")->specs[0].defaultValue);
    document.Save(folder / "training.json");
    Check(read() == kept, "another save of the imitation leaves them");
    document.SetOwn(0, algorithm("imitation")->specs[0].maximum);
    document.Save(folder / "training.json");

    // From one algorithm to another and back, the file closed in between: each finds its settings again.
    auto const gamma = static_cast<std::size_t>(ppokit::core::SacParameter::Gamma);
    auto again = TrainSettingsDocument::Load(folder / "training.json");
    Check(again.Text() == document.Text(), "the settings kept aside are not in training.json");
    again.UseAlgorithm(algorithm("sac"));
    Check(again.OwnValue(gamma) == 0.95 && again.OwnIsSet(gamma), "SAC finds the settings it had before the copy");
    again.Save(folder / "training.json");
    again = TrainSettingsDocument::Load(folder / "training.json");
    again.UseAlgorithm(algorithm("imitation"));
    Check(again.OwnValue(0) == algorithm("imitation")->specs[0].maximum, "and so does the copy");
    // Changed, then left before any save: kept too.
    again = TrainSettingsDocument::Load(folder / "training.json");
    again.SetOwn(gamma, 0.8);
    again.UseAlgorithm(nullptr);
    again.Save(folder / "training.json");
    again = TrainSettingsDocument::Load(folder / "training.json");
    again.UseAlgorithm(algorithm("sac"));
    Check(again.OwnValue(gamma) == 0.8, "the last value set is kept, saved or not");
    std::ofstream(folder / "training.imitation.json") << "{ damaged";
    again = TrainSettingsDocument::Load(folder / "training.json");
    again.UseAlgorithm(algorithm("imitation"));
    Check(!again.OwnIsSet(0), "a damaged file of former settings gives the defaults, not an error");
    auto const text = [&folder](char const* name) {
        std::ifstream in(folder / name);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    again.UseAlgorithm(nullptr);
    again.Set(PpoParameter::Gamma, 0.91);
    again.Save(folder / "training.json");
    Check(text("training.imitation.json") == "{ damaged", "a save that does not need the damaged file leaves it as it is");
    again.UseAlgorithm(algorithm("imitation"));
    again.SetOwn(0, algorithm("imitation")->specs[0].maximum);
    again.UseAlgorithm(nullptr);
    std::string const before = text("training.json");
    std::string refusal;
    try { again.Save(folder / "training.json"); }
    catch (std::exception const& error) { refusal = error.what(); }
    Check(Contains(refusal, "training.imitation.json") && Contains(refusal, "Correct the file or delete it")
            && text("training.imitation.json") == "{ damaged" && text("training.json") == before,
        "a damaged file is named, never replaced");
    std::filesystem::remove(folder / "training.imitation.json");

    // Settings that do not work together, left so: found again, to be corrected.
    auto const minibatch = static_cast<std::size_t>(ppokit::core::SacParameter::Minibatch);
    again.UseAlgorithm(algorithm("sac"));
    again.SetOwn(minibatch, 1024.0);
    again.SetOwn(static_cast<std::size_t>(ppokit::core::SacParameter::ReplaySteps), 1000.0);
    again.UseAlgorithm(nullptr);
    again.Save(folder / "training.json");
    again = TrainSettingsDocument::Load(folder / "training.json");
    again.Set(PpoParameter::Gamma, 0.92);
    again.Save(folder / "training.json");
    again = TrainSettingsDocument::Load(folder / "training.json");
    again.UseAlgorithm(algorithm("sac"));
    Check(again.OwnValue(minibatch) == 1024.0 && again.OwnValue(gamma) == 0.8, "settings that do not work together are not lost");
    again.UseAlgorithm(nullptr);

    // Two windows on one project: a save writes what its window changed.
    auto other = TrainSettingsDocument::Load(folder / "training.json");
    other.UseAlgorithm(algorithm("sac"));
    other.SetOwn(gamma, 0.7);
    other.UseAlgorithm(nullptr);
    other.Save(folder / "training.json");
    std::string const written = text("training.sac.json");
    again.Set(PpoParameter::Gamma, 0.93);
    again.Save(folder / "training.json");
    Check(Contains(written, "0.7") && text("training.sac.json") == written, "the settings another window kept are left alone");

    // The start from a copy comes back with SAC, and not to a PPO that starts from zero.
    std::string const improves =
        R"({"schema":"ppokit.train/1","algorithm":"sac","improve":{"policy":"demonstrations/copy.ppokit","demonstrations":true,"deviation":0.1}})";
    for (std::string const name : {"ppo", "dqn", "imitation"})
    {
        std::filesystem::remove(folder / "training.sac.json");
        std::ofstream(folder / "training.json") << improves;
        again = TrainSettingsDocument::Load(folder / "training.json");
        std::string const start = again.Text();
        again.UseAlgorithm(name == "ppo" ? nullptr : algorithm(name));
        again.Save(folder / "training.json");
        again = TrainSettingsDocument::Load(folder / "training.json");
        Check(!again.Dirty() && again.RemembersDemonstrations() == false, name + " does not read what SAC alone uses");
        again.UseAlgorithm(algorithm("sac"));
        Check(nlohmann::json::parse(again.Text()) == nlohmann::json::parse(start), "SAC still starts from the copy after " + name + ": " + again.Text());
    }
    again.UseAlgorithm(nullptr);
    again.StartFromZero();
    again.Save(folder / "training.json");
    again = TrainSettingsDocument::Load(folder / "training.json");
    Check(!again.Improves(), "a start from zero stays one");
    again.UseAlgorithm(algorithm("sac"));
    Check(!again.Improves(), "with SAC too");
    std::filesystem::remove_all(folder);
}

/** @brief "random": "per_environment", which the other algorithms refuse in training.json, waits with the settings of PPO. */
void KeepsTheGeneratorsOfPpo()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit-former-generators";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder);
    std::filesystem::path const file = folder / "training.json";
    std::filesystem::path const waiting = folder / "training.ppo.json";
    auto const load = [&file] { return TrainSettingsDocument::Load(file); };
    auto const throughSac = [&](TrainSettingsDocument document) {
        for (ppokit::editor::AlgorithmEntry const& entry : ppokit::editor::AlgorithmCatalog())
            if (std::string_view(entry.name) == "sac") document.UseAlgorithm(&entry);
        document.Save(file);
        document = load();
        document.UseAlgorithm(nullptr);
        return document;
    };

    std::ofstream(file) << R"({"schema":"ppokit.train/1","ppo":{"seed":3}})";
    Check(!throughSac(load()).RandomPerEnvironment() && !std::filesystem::exists(waiting), "one generator for all: nothing waits");
    for (ppokit::editor::AlgorithmEntry const& entry : ppokit::editor::AlgorithmCatalog())
    {
        std::filesystem::remove(waiting);
        std::ofstream(file) << R"({"schema":"ppokit.train/1","ppo":{"seed":3,"environments":8},"random":"per_environment"})";
        auto document = load();
        std::string const before = document.Text();
        document.UseAlgorithm(&entry);
        document.Save(file);
        document = load();
        Check(!document.Dirty() && !Contains(document.Text(), "random"), std::string(entry.name) + " does not read what PPO alone uses");
        // Another save, the project closed in between, does not lose it.
        document.SetProbeEvery(10);
        document.Save(file);
        document = load();
        document.SetProbeEvery(0);
        document.UseAlgorithm(nullptr);
        Check(document.Text() == before, std::string("PPO finds its generators after ") + entry.name + ": " + document.Text());
    }

    // One generator for all again: what waited must not come back.
    auto document = load();
    document.UseAlgorithm(nullptr);
    document.SetRandomPerEnvironment(false);
    document = throughSac(document);
    Check(!document.RandomPerEnvironment(), "a key taken away stays away");
    document.SetRandomPerEnvironment(true);
    document.Save(file);
    std::ofstream(waiting) << "{ damaged";
    std::string refusal;
    try { (void)throughSac(document); }
    catch (std::exception const& error) { refusal = error.what(); }
    Check(Contains(refusal, "training.ppo.json") && Contains(refusal, "Correct the file or delete it") && load().RandomPerEnvironment(),
        "a damaged file is named, never replaced: " + refusal);
    std::filesystem::remove_all(folder);
}

} // namespace

int main()
{
    try
    {
        NativeSettings();
        Check(Contains(ErrorOf(R"({"schema":"ppokit.train/1","ppo":{"initial_log_std":1,"maximum_log_std":0}})"),
                  "initial_log_std"), "cross-field settings rejected by the JSON loader");
        CatalogMatchesTheLearners();
        ReadsThePpoSection();
        EditsAndKeepsTheRestOfTheFile();
        ExplainsTheValues();
        SharesTheRolloutBetweenEnvironments();
        EditsDqn();
        KeepsTheSettingsOfBeforeACopy();
        KeepsTheGeneratorsOfPpo();
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    if (failures != 0)
    {
        std::cerr << failures << " train settings check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit train settings tests passed\n";
    return EXIT_SUCCESS;
}
