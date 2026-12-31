// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/train_settings_document.cpp
 * @brief Editing the PPO section of train.json, and the plain-language advice on it.
 */
#include "ppokit/editor/train_settings_document.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ppokit::editor {
namespace {

using Json = nlohmann::ordered_json;
using core::PpoParameter;

constexpr char const* TrainingSchemaVersion = "ppokit.train/1";

/**
 * @brief A value as JSON: the name of a choice ("kl_adaptive"), an integer for whole-number
 *        parameters, so the file reads 4096, not 4096.0, or a number.
 */
Json ValueJson(core::PpoParameterSpec const& spec, double value)
{
    if (char const* const choice = core::ChoiceName(spec, value))
    {
        return Json(choice);
    }
    if (spec.integral)
    {
        return Json(static_cast<std::int64_t>(value));
    }
    return Json(value);
}

/** @brief A number as a user would read it (0.0003, 4096, 0.99). */
std::string Shown(double value)
{
    std::ostringstream text;
    text << std::setprecision(10) << value;
    return text.str();
}

std::string NameOf(PpoParameter parameter)
{
    return core::SpecOf(parameter).name;
}

std::string ReadText(std::filesystem::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::runtime_error UnreadableFormer(std::filesystem::path const& file, std::string const& algorithm)
{
    return std::runtime_error(file.string() + ": the settings of " + algorithm
        + " kept in this file cannot be read. Correct the file or delete it, then save again");
}

/** @brief Whether the settings of PPO kept in `file` give each environment its generator. @throws std::runtime_error naming a file that cannot be read. */
bool ReadFormerRandom(std::filesystem::path const& file)
{
    Json const root = Json::parse(ReadText(file), nullptr, false);
    bool readable = root.is_object();
    if (readable && root.contains("algorithm")) readable = root.at("algorithm") == "ppo" || root.at("algorithm") == "mappo";
    bool const own = readable && root.contains("random");
    if (!readable || (own && root.at("random") != "per_environment")) throw UnreadableFormer(file, "ppo");
    return own;
}

} // namespace

TrainSettingsDocument TrainSettingsDocument::Open(std::string_view text, std::string_view sourceName)
{
    TrainSettingsDocument document;
    if (text.empty())
    {
        document.others_ = Json::object();
        document.others_["schema"] = TrainingSchemaVersion;
    }
    else
    {
        // The whole file is validated as training reads it, with a message naming the key: a
        // file training would refuse is not edited.
        (void)schema::ParseTrainingPlan(text, sourceName);
        document.values_ = schema::ParsePpoParameters(text, sourceName);
        document.probeEvery_ = schema::ParseProbeEvery(text, sourceName);
        document.others_ = Json::parse(text);
        document.others_.erase("probes");
        document.ReadOwn();
        if (document.others_.contains("ppo"))
        {
            for (auto const& item : document.others_.at("ppo").items())
            {
                document.set_[Index(*core::FindPpoParameter(item.key()))] = true;
            }
            document.others_.erase("ppo");
        }
    }
    document.Render();
    document.savedText_ = text.empty() ? std::string() : document.text_;
    document.kept_ = document.own_;
    document.keptRandom_ = document.RandomPerEnvironment();
    return document;
}

TrainSettingsDocument TrainSettingsDocument::Load(std::filesystem::path const& path)
{
    if (!std::filesystem::exists(path))
    {
        return Open({}, path.filename().string());
    }
    TrainSettingsDocument document = Open(ReadText(path), path.filename().string());
    document.RecallOthers(path);
    return document;
}

std::filesystem::path FormerSettingsFile(std::filesystem::path const& training, std::string const& algorithm)
{
    return training.parent_path() / (training.stem().u8string() + "." + algorithm + training.extension().u8string());
}

TrainSettingsDocument::OwnSettings TrainSettingsDocument::ReadFormer(std::filesystem::path const& file, AlgorithmEntry const& entry)
{
    TrainSettingsDocument former;
    former.others_ = Json::parse(ReadText(file), nullptr, false);
    Json const& root = former.others_;
    bool readable = root.is_object() && root.contains("algorithm") && root.at("algorithm") == entry.name;
    // Settings that do not work together are read: they were left so, and are corrected once their algorithm is chosen.
    Json const section = readable && root.contains(entry.name) ? root.at(entry.name) : Json::object();
    readable = readable && section.is_object();
    for (auto const& item : section.items())
    {
        auto const* const spec = std::find_if(entry.specs, entry.specs + entry.count,
            [&item](core::PpoParameterSpec const& known) { return item.key() == known.name; });
        if (!readable || spec == entry.specs + entry.count) { readable = false; break; }
        Json const& value = item.value();
        readable = value.is_string()
            ? std::any_of(spec->choices, spec->choices + spec->choiceCount, [&value](char const* choice) { return value == choice; })
            : value.is_number() && core::Constrain(*spec, value.get<double>()) == value.get<double>();
    }
    if (readable && root.contains("improve"))
    {
        Json const& improve = root.at("improve");
        readable = improve.is_object() && (!improve.contains("demonstrations") || improve.at("demonstrations").is_boolean());
    }
    if (!readable) throw UnreadableFormer(file, entry.name);
    former.ReadOwn();
    return former.own_;
}

/** @brief The settings the algorithms not chosen had when they were left. A file that no longer reads is left alone. */
void TrainSettingsDocument::RecallOthers(std::filesystem::path const& path)
{
    for (std::size_t index = 0; index < AlgorithmCatalog().size(); ++index)
    {
        AlgorithmEntry const& entry = AlgorithmCatalog()[index];
        std::filesystem::path const file = FormerSettingsFile(path, entry.name);
        std::error_code unknown;
        if (own_.algorithm == &entry || !std::filesystem::is_regular_file(file, unknown)) continue;
        try
        {
            OwnSettings const former = ReadFormer(file, entry);
            own_.all[index] = former.all[index];
            // PPO writes its own start, but for the demonstrations; without one, it starts from zero. The others write none.
            if (former.improve.is_null()) continue;
            if (own_.algorithm != nullptr) own_.improve = former.improve;
            else if (!own_.improve.is_null() && former.improve.contains("demonstrations"))
                own_.improve["demonstrations"] = former.improve.at("demonstrations");
        }
        catch (std::exception const&)
        {
            // Save refuses to replace it.
        }
    }
    kept_ = own_;
    // PPO keeps its section in training.json, whatever the algorithm: only the key that the others refuse waits beside it.
    std::filesystem::path const ppo = FormerSettingsFile(path, "ppo");
    std::error_code unknown;
    if (own_.algorithm == nullptr || !std::filesystem::is_regular_file(ppo, unknown)) return;
    try
    {
        KeepRandom(ReadFormerRandom(ppo));
    }
    catch (std::exception const&)
    {
        // Save refuses to replace it.
    }
    keptRandom_ = RandomPerEnvironment();
}

/** @brief Whether the settings of an algorithm not chosen are to be written: a file that another window wrote is not undone. */
bool TrainSettingsDocument::OtherChanged(AlgorithmEntry const& entry, std::filesystem::path const& file) const
{
    std::size_t const index = static_cast<std::size_t>(&entry - AlgorithmCatalog().data());
    Settings const& now = own_.all[index];
    Settings const& before = kept_.all[index];
    // SAC alone keeps a start that the algorithm chosen does not write.
    bool const start = std::string_view(entry.name) == "sac" && own_.improve != Improvement();
    bool const left = kept_.algorithm == &entry;
    if (!left && now.set == before.set && now.values == before.values && !(start && own_.improve != kept_.improve)) return false;
    std::error_code unknown;
    return start || std::any_of(now.set.begin(), now.set.end(), [](bool set) { return set; }) || std::filesystem::exists(file, unknown);
}

void TrainSettingsDocument::Set(PpoParameter parameter, double value, bool continuing)
{
    if (!continuing || undo_.empty())
    {
        Remember();
    }
    values_.Set(parameter, value);
    set_[Index(parameter)] = true;
    Render();
}

void TrainSettingsDocument::Reset(PpoParameter parameter)
{
    Remember();
    values_.Set(parameter, core::SpecOf(parameter).defaultValue);
    set_[Index(parameter)] = false;
    Render();
}

TrainSettingsDocument::OwnSettings::OwnSettings()
{
    for (AlgorithmEntry const& entry : AlgorithmCatalog())
    {
        Settings settings{{}, std::vector<bool>(entry.count, false)};
        for (std::size_t index = 0; index < entry.count; ++index) settings.values.push_back(entry.specs[index].defaultValue);
        all.push_back(std::move(settings));
    }
}

std::size_t TrainSettingsDocument::OwnSettings::Position() const
{
    if (algorithm == nullptr) throw std::logic_error("PPO has no settings of its own section");
    return static_cast<std::size_t>(algorithm - AlgorithmCatalog().data());
}

/** @brief Takes the algorithm and its section out of the kept keys. The file is valid. */
void TrainSettingsDocument::ReadOwn()
{
    if (others_.contains("improve"))
    {
        own_.improve = others_.at("improve");
        others_.erase("improve");
    }
    std::string const name = others_.value("algorithm", "");
    for (AlgorithmEntry const& entry : AlgorithmCatalog())
    {
        if (name != entry.name) continue;
        own_.algorithm = &entry;
        Json const section = others_.value(entry.name, Json::object());
        for (std::size_t index = 0; index < entry.count; ++index)
        {
            core::PpoParameterSpec const& spec = entry.specs[index];
            if (!section.contains(spec.name)) continue;
            Json const& value = section.at(spec.name);
            double number = value.is_number() ? value.get<double>() : 0.0;
            for (std::size_t choice = 0; value.is_string() && choice < spec.choiceCount; ++choice)
            {
                if (value == spec.choices[choice]) number = static_cast<double>(choice);
            }
            Own().values[index] = number;
            Own().set[index] = true;
        }
        others_.erase("algorithm");
        others_.erase(entry.name);
    }
}

nlohmann::ordered_json TrainSettingsDocument::Improvement() const
{
    bool const sac = own_.algorithm != nullptr && std::string_view(own_.algorithm->name) == "sac";
    if (own_.improve.is_null() || (own_.algorithm != nullptr && !sac)) return nullptr;
    Json improve = own_.improve;
    // PPO learns from what it has just played alone.
    if (!sac || !improve.value("demonstrations", false)) improve.erase("demonstrations");
    return improve.contains("policy") || improve.contains("demonstrations") ? improve : Json(nullptr);
}

void TrainSettingsDocument::StartFromZero()
{
    Remember();
    own_.improve = nullptr;
    Render();
}

void TrainSettingsDocument::UseAlgorithm(AlgorithmEntry const* algorithm)
{
    if (algorithm == own_.algorithm)
    {
        return;
    }
    Remember();
    own_.algorithm = algorithm;
    Render();
}

void TrainSettingsDocument::SetOwn(std::size_t index, double value, bool continuing)
{
    if (!continuing || undo_.empty())
    {
        Remember();
    }
    Own().values.at(index) = core::Constrain(own_.algorithm->specs[index], value);
    Own().set.at(index) = true;
    Render();
}

void TrainSettingsDocument::ResetOwn(std::size_t index)
{
    Remember();
    Own().values.at(index) = own_.algorithm->specs[index].defaultValue;
    Own().set.at(index) = false;
    Render();
}

void TrainSettingsDocument::ResetAll()
{
    Remember();
    if (own_.algorithm != nullptr)
    {
        Own() = OwnSettings().all[own_.Position()];
        Render();
        return;
    }
    values_ = core::PpoParameterValues{};
    set_.fill(false);
    Render();
}

void TrainSettingsDocument::SetProbeEvery(std::size_t every)
{
    if (every == probeEvery_)
    {
        return;
    }
    Remember();
    probeEvery_ = every;
    Render();
}

void TrainSettingsDocument::KeepRandom(bool own)
{
    if (own) others_["random"] = "per_environment";
    else others_.erase("random");
}

void TrainSettingsDocument::SetRandomPerEnvironment(bool own)
{
    if (own == RandomPerEnvironment()) return;
    Remember();
    KeepRandom(own);
    Render();
}

void TrainSettingsDocument::Undo()
{
    if (undo_.empty())
    {
        return;
    }
    redo_.push_back(Current());
    Restore(undo_.back());
    undo_.pop_back();
}

void TrainSettingsDocument::Redo()
{
    if (redo_.empty())
    {
        return;
    }
    undo_.push_back(Current());
    Restore(redo_.back());
    redo_.pop_back();
}

void TrainSettingsDocument::Remember()
{
    undo_.push_back(Current());
    redo_.clear();
}

void TrainSettingsDocument::Restore(State const& state)
{
    values_ = state.values;
    set_ = state.set;
    probeEvery_ = state.probeEvery;
    own_ = state.own;
    KeepRandom(state.randomPerEnvironment);
    Render();
}

void TrainSettingsDocument::Save(std::filesystem::path const& path)
{
    // Use the same validation as the learner, including relationships between PPO settings.
    if (schema::ParseTrainingPlan(text_, path.filename().string()).Imitates() && !savedText_.empty()
        && !schema::ParseTrainingPlan(savedText_, path.filename().string()).Imitates())
    {
        std::filesystem::path const former = path.parent_path() / demonstrations::FormerTrainingFile;
        std::filesystem::create_directories(former.parent_path());
        artifacts::WriteFileAtomically(
            former, [this](std::ostream& out) { out << savedText_; }, artifacts::AtomicWriteOptions{}, "former training.json");
    }
    // A file with the settings of two algorithms is refused by training: those of the others are kept beside it, for the
    // day they are chosen again.
    for (AlgorithmEntry const& entry : AlgorithmCatalog())
    {
        std::filesystem::path const file = FormerSettingsFile(path, entry.name);
        if (own_.algorithm == &entry || !OtherChanged(entry, file)) continue;
        if (std::filesystem::exists(file)) (void)ReadFormer(file, entry); // What cannot be read is not replaced.
        WriteFormer(file, &entry);
    }
    std::filesystem::path const ppo = FormerSettingsFile(path, "ppo");
    bool const present = std::filesystem::exists(ppo);
    if (own_.algorithm != nullptr && (kept_.algorithm == nullptr || RandomPerEnvironment() != keptRandom_) && (present || RandomPerEnvironment()))
    {
        if (present) (void)ReadFormerRandom(ppo);
        WriteFormer(ppo, nullptr);
    }
    artifacts::WriteFileAtomically(
        path, [this](std::ostream& out) { out << text_; }, artifacts::AtomicWriteOptions{}, "PPOKit train.json");
    savedText_ = text_;
    kept_ = own_;
    keptRandom_ = RandomPerEnvironment();
}

/** @brief Writes to `file` what training.json would hold with this algorithm. */
void TrainSettingsDocument::WriteFormer(std::filesystem::path const& file, AlgorithmEntry const* algorithm) const
{
    TrainSettingsDocument other = *this;
    other.own_.algorithm = algorithm;
    other.Render();
    artifacts::WriteFileAtomically(
        file, [&other](std::ostream& out) { out << other.text_; }, artifacts::AtomicWriteOptions{}, "settings of another algorithm");
}

void TrainSettingsDocument::Render()
{
    // Order of the file: schema, then ppo, then the other sections as they were.
    Json root = Json::object();
    root["schema"] = others_.contains("schema") ? others_.at("schema") : Json(TrainingSchemaVersion);
    if (own_.algorithm != nullptr)
    {
        root["algorithm"] = own_.algorithm->name;
        Json section = Json::object();
        for (std::size_t index = 0; index < own_.algorithm->count; ++index)
        {
            core::PpoParameterSpec const& spec = own_.algorithm->specs[index];
            if (Own().set[index]) section[spec.name] = ValueJson(spec, Own().values[index]);
        }
        if (!section.empty()) root[own_.algorithm->name] = std::move(section);
    }
    Json ppo = Json::object();
    for (std::size_t index = 0; index < core::PpoParameterCount; ++index)
    {
        if (set_[index])
        {
            auto const parameter = static_cast<PpoParameter>(index);
            ppo[core::PpoParameterSpecs[index].name] = ValueJson(core::SpecOf(parameter), values_[parameter]);
        }
    }
    if (!ppo.empty())
    {
        root["ppo"] = std::move(ppo);
    }
    if (probeEvery_ != 0)
    {
        root["probes"] = Json{{"every", probeEvery_}};
    }
    if (Json improve = Improvement(); !improve.is_null()) root["improve"] = std::move(improve);
    for (auto const& item : others_.items())
    {
        // The name the file gave ("ppo") waits while another algorithm is chosen, and so does what only PPO reads.
        bool const waits = own_.algorithm != nullptr && (item.key() == "algorithm" || item.key() == "random");
        if (item.key() != "schema" && !waits)
        {
            root[item.key()] = item.value();
        }
    }
    text_ = root.dump(2) + "\n";
}

namespace {

/**
 * @brief How several environments share the rollout: the steps each one collects, or the
 *        rollouts they can share when the current one does not split equally.
 */
void AdviseEnvironments(core::PpoParameterValues const& values, std::vector<PpoAdvice>& advice)
{
    double const rollout = values[PpoParameter::RolloutSteps];
    double const environments = values[PpoParameter::Environments];
    if (environments <= 1.0)
    {
        return;
    }
    if (std::string const unequal = UnequalShare(rollout, environments); !unequal.empty())
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::Environments, PpoParameter::RolloutSteps}, unequal});
        return;
    }
    advice.push_back({AdviceLevel::Info, {PpoParameter::Environments, PpoParameter::RolloutSteps},
        Shown(environments) + " environments step together: each collects " + Shown(rollout / environments)
            + " of the " + Shown(rollout) + " steps of an update."});
}

} // namespace

std::vector<PpoAdvice> CheckPpoParameters(core::PpoParameterValues const& values)
{
    std::vector<PpoAdvice> advice;
    double const rollout = values[PpoParameter::RolloutSteps];
    double const minibatch = values[PpoParameter::Minibatch];
    double const epochs = values[PpoParameter::Epochs];

    if (minibatch > rollout)
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::Minibatch, PpoParameter::RolloutSteps},
            "The minibatch (" + Shown(minibatch) + ") is larger than the rollout (" + Shown(rollout)
                + "): each epoch is a single step on the whole rollout. Lower " + NameOf(PpoParameter::Minibatch)
                + " or raise " + NameOf(PpoParameter::RolloutSteps) + "."});
    }
    else if (std::fmod(rollout, minibatch) != 0.0)
    {
        double const remainder = std::fmod(rollout, minibatch);
        advice.push_back({AdviceLevel::Warning, {PpoParameter::Minibatch, PpoParameter::RolloutSteps},
            Shown(rollout) + " steps do not split evenly into minibatches of " + Shown(minibatch)
                + ": the last one of each epoch has only " + Shown(remainder)
                + " samples and a noisier step. A divisor of the rollout is better."});
    }

    double const steps = epochs * std::ceil(rollout / minibatch);
    if (steps > 20000.0)
    {
        advice.push_back({AdviceLevel::Warning,
            {PpoParameter::Epochs, PpoParameter::Minibatch, PpoParameter::RolloutSteps},
            Shown(steps) + " optimizer steps per update: updates will be slow and move far from the data. "
                "Fewer epochs or a larger minibatch."});
    }

    double const actorRate = values[PpoParameter::ActorLearningRate];
    if (actorRate > 3e-3)
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::ActorLearningRate},
            "An actor learning rate of " + Shown(actorRate)
                + " is large for PPO: watch approx_kl, and lower it if the returns collapse."});
    }
    double const criticRate = values[PpoParameter::CriticLearningRate];
    if (criticRate > 1e-2)
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::CriticLearningRate},
            "A critic learning rate of " + Shown(criticRate)
                + " is large: the value loss may oscillate instead of decreasing."});
    }
    if (values[PpoParameter::Clip] > 0.4)
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::Clip},
            "A clip range above 0.4 barely limits the updates; 0.1 to 0.3 is the usual range."});
    }
    if (values[PpoParameter::EntropyCoefficient] > 0.05)
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::EntropyCoefficient},
            "An entropy bonus above 0.05 can keep the policy random: the returns may never settle."});
    }

    // What the values mean, for a reader learning PPO.
    double const gamma = values[PpoParameter::Gamma];
    if (gamma >= 1.0)
    {
        advice.push_back({AdviceLevel::Warning, {PpoParameter::Gamma},
            "gamma = 1 never discounts: returns of long episodes grow without bound and the critic struggles. "
            "0.99 to 0.999 is safer."});
    }
    else
    {
        double const horizon = 1.0 / (1.0 - gamma);
        advice.push_back({AdviceLevel::Info, {PpoParameter::Gamma},
            "With gamma = " + Shown(gamma) + ", the policy looks about " + Shown(std::round(horizon))
                + " steps ahead: rewards further away count little."});
    }
    advice.push_back({AdviceLevel::Info, {PpoParameter::RolloutSteps, PpoParameter::Minibatch, PpoParameter::Epochs},
        "Each update collects " + Shown(rollout) + " steps, then makes " + Shown(steps) + " optimizer steps ("
            + Shown(epochs) + " epochs)."});
    AdviseEnvironments(values, advice);
    return advice;
}

} // namespace ppokit::editor
