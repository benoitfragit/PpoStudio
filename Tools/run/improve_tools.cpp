// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Implementation of improve_tools.hpp.
 */
#include "improve_tools.hpp"

#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/editor/train_settings_document.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

using Json = nlohmann::ordered_json;

std::string ReadFile(fs::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    std::ostringstream content;
    content << in.rdbuf();
    if (!in) throw std::runtime_error(file.string() + ": this file cannot be read");
    return content.str();
}

/** @brief Why the demonstrations cannot be the memories of a training; empty when they can. */
std::string NotRemembered(schema::Project const& project, schema::TaskSchema const& task)
{
    if (demonstrations::DemonstrationFiles(project.root).empty()) return "there is none in the project";
    for (schema::RewardChannel const& channel : task.rewards)
        if (channel.potential) return "the reward " + channel.name + " is a potential, which a recording does not hold as a training pays it";
    auto const lines = demonstrations::LoadDemonstrations(project.root, task);
    for (demonstrations::File const& file : lines.Files())
        if (!file.tellsRewards)
            return file.path.filename().string() + ": " + file.withoutRewards + " (ppokit-run demonstrate writes what is needed)";
    return "";
}

/** @brief The same settings, with the policy that "improve" needs and that is still to be put in its place. */
std::string WithPolicy(std::string const& text)
{
    Json settings = Json::parse(text, nullptr, false);
    if (!settings.is_object() || !settings.contains("improve") || !settings.at("improve").is_object()) return text;
    settings["improve"]["policy"] = CopyPolicyFile;
    return settings.dump();
}

/** @brief Whether training.json, which keeps the settings of PPO whatever the algorithm, gives it others than `former`. */
bool GivesPpoOthers(std::string const& training, std::string const& former)
{
    // Not Json, for which the order of the keys counts.
    auto const current = nlohmann::json::parse(training);
    auto const left = nlohmann::json::parse(former);
    for (char const* const section : {"ppo", "optimizer"})
        if (current.contains(section) && current.at(section) != left.value(section, nlohmann::json::object())) return true;
    return false;
}

/**
 * @brief The file with the settings the project had for this algorithm: those Studio kept when it was left, else those
 *        of before the copy, which may be older. Empty without any.
 * @param training The text of training.json.
 * @param aside Receives a file of PPO that training.json contradicts: its settings were changed since, or it is somebody's
 *        own. It is neither taken nor changed.
 */
fs::path FormerSettings(schema::Project const& project, std::string const& algorithm, std::string const& training, fs::path& aside)
{
    fs::path const left = editor::FormerSettingsFile(project.Training(), algorithm);
    for (fs::path const& file : {left, project.root / demonstrations::FormerTrainingFile})
    {
        if (!fs::exists(file)) continue;
        std::string const text = ReadFile(file);
        if (!Json::accept(text))
            throw std::runtime_error(file.string() + ": this file of former settings is not valid JSON. Correct it or delete it");
        if (schema::ParseTrainingPlan(text, file.lexically_relative(project.root).generic_string()).AlgorithmFor(false) != algorithm)
            continue;
        if (algorithm == "ppo" && file == left && GivesPpoOthers(training, text))
        {
            aside = file;
            return {};
        }
        return file;
    }
    return {};
}

} // namespace

PreparedImprovement::PreparedImprovement(schema::Project const& project, schema::TaskSchema const& task,
    schema::BlockGraphSchema const& graphs, ImproveRequest const& request)
    : training_(project.Training())
{
    std::string const current = fs::exists(project.Training()) ? ReadFile(project.Training()) : "";
    schema::TrainingPlan const plan =
        current.empty() ? schema::TrainingPlan{} : schema::ParseTrainingPlan(current, project.Training().filename().string());
    if (plan.improvement.Asked())
    {
        throw std::runtime_error("training.json already goes on from a copy: train it with ppokit-run train (with --fresh the first time). To start from another "
                                 "copy, first put back the settings of the copy, kept in "
            + (project.root / CopyTrainingFile).string());
    }
    if (!plan.Imitates())
        throw std::runtime_error("improve goes on from a copy, and training.json does not say \"algorithm\": \"imitation\": train a copy first");

    bool const valuesActions = !schema::ActionInputOf(graphs.critic).empty();
    algorithm_ = request.algorithm.empty() ? (valuesActions ? "sac" : "ppo") : request.algorithm;
    if (algorithm_ != "sac" && algorithm_ != "ppo") throw std::runtime_error("--algorithm takes sac or ppo");
    if (request.algorithm.empty())
    {
        reason_ = valuesActions ? "the critic of network.json values an action, as SAC needs"
                                : "the critic of network.json values the state alone, as PPO needs";
    }

    Json written;
    written["schema"] = "ppokit.train/1";
    written["algorithm"] = algorithm_;
    Json const copied = Json::parse(current);
    if (!request.settings.empty())
    {
        std::string const text = WithPolicy(ReadFile(request.settings));
        schema::TrainingPlan const given = schema::ParseTrainingPlan(text, request.settings.filename().string());
        if (given.AlgorithmFor(false) != algorithm_)
        {
            throw std::runtime_error(request.settings.string() + ": these are settings of \"" + given.AlgorithmFor(false) + "\", and the training is with \""
                + algorithm_ + "\"");
        }
        written = Json::parse(text);
        settings_ = request.settings.string();
    }
    else if (fs::path const former = FormerSettings(project, algorithm_, current, aside_); !former.empty())
    {
        written = Json::parse(ReadFile(former));
        settings_ = former.lexically_relative(project.root).generic_string();
    }
    else
    {
        for (char const* const key : {"ppo", "optimizer", "probes"})
            if (copied.contains(key)) written[key] = copied.at(key);
        if (algorithm_ == "ppo" && copied.contains("ppo")) settings_ = project.Training().filename().string();
    }
    written["algorithm"] = algorithm_;
    // How far to try and how long the critic learns alone are settings too: they are kept.
    Json improve = written.contains("improve") ? written.at("improve") : Json::object();
    improve["policy"] = CopyPolicyFile;
    bool const wanted = !improve.contains("demonstrations") || improve.at("demonstrations") != false;
    improve.erase("demonstrations");
    if (algorithm_ == "sac")
    {
        withoutDemonstrations_ = wanted ? NotRemembered(project, task) : "the settings say \"demonstrations\": false";
        demonstrations_ = withoutDemonstrations_.empty();
        if (demonstrations_) improve["demonstrations"] = true;
    }
    written["improve"] = std::move(improve);
    text_ = written.dump(2) + "\n";
    plan_ = schema::ParseTrainingPlan(text_, project.Training().filename().string());

    std::string const policy = ReadFile(request.policy);
    try
    {
        fs::create_directories(project.root / demonstrations::FolderName);
        Write(project.root / CopyPolicyFile, policy);
        Write(project.root / CopyTrainingFile, current);
        // Where Studio looks for them when Imitation is chosen again.
        Write(editor::FormerSettingsFile(project.Training(), "imitation"), current);
    }
    catch (...)
    {
        Undo();
        throw;
    }
}

PreparedImprovement::~PreparedImprovement()
{
    if (!kept_) Undo();
}

void PreparedImprovement::WriteTraining()
{
    Write(training_, text_);
}

void PreparedImprovement::Write(fs::path const& file, std::string const& content)
{
    Former former{file, fs::exists(file), {}};
    if (former.existed) former.content = ReadFile(file);
    former_.push_back(std::move(former));
    // Byte for byte: a file read with the line ends of Windows is copied, and put back, with the same.
    artifacts::WriteFileAtomically(
        file, [&](std::ostream& out) { out << content; }, artifacts::AtomicWriteOptions::Binary(), "improve");
}

void PreparedImprovement::Undo() noexcept
{
    for (auto former = former_.rbegin(); former != former_.rend(); ++former)
    {
        try
        {
            if (former->existed)
            {
                artifacts::WriteFileAtomically(former->file, [&](std::ostream& out) { out << former->content; },
                    artifacts::AtomicWriteOptions::Binary(), "improve");
            }
            else fs::remove(former->file);
        }
        catch (std::exception const& failure)
        {
            std::cerr << former->file.string() << " could not be put back: " << failure.what() << '\n';
        }
    }
    former_.clear();
}

void PreparedImprovement::Describe(std::ostream& stream) const
{
    stream << "The next training goes on from the copy, with " << (algorithm_ == "sac" ? "SAC" : "PPO");
    if (!reason_.empty()) stream << " (" << reason_ << ")";
    stream << ".\n";
    if (demonstrations_) stream << "It also learns from the demonstrations, as if it had lived them.\n";
    if (!withoutDemonstrations_.empty()) stream << "It does not learn from the demonstrations: " << withoutDemonstrations_ << ".\n";
    if (!settings_.empty()) stream << "Its settings are those of " << settings_ << ".\n";
    else
    {
        stream << "Its settings are the defaults of " << (algorithm_ == "sac" ? "SAC" : "PPO")
               << ". If you have better ones for this project in a file, give it with --settings FILE.\n";
    }
    if (!aside_.empty()) stream << "To take those of " << aside_.filename().string() << " instead, give it with --settings FILE.\n";
    stream << "The settings of the copy are kept in " << CopyTrainingFile << ".\n";
}

void CheckDemonstratedWeights(schema::Project const& project, schema::TaskSchema const& task, std::vector<double> const& weights,
    bool resumed)
{
    for (fs::path const& file : demonstrations::DemonstrationFiles(project.root))
    {
        std::ifstream in(fs::path(file).replace_extension(".json"), std::ios::binary);
        auto const about = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
        if (!about.is_object() || !about.contains("reward_weights") || !about.at("reward_weights").is_object()) continue;
        nlohmann::json const& counted = about.at("reward_weights");
        for (std::size_t channel = 0; channel < weights.size(); ++channel)
        {
            std::string const& name = task.rewards[channel].name;
            double const was = counted.contains(name) && counted.at(name).is_number() ? counted.at(name).get<double>() : 0.0;
            if (std::abs(was - weights[channel]) <= 1e-9 * std::max(1.0, std::abs(was))) continue;
            std::ostringstream text;
            text << file.filename().string() << ": its rewards were counted with a weight of " << was << " for " << name
                 << ", and this training gives it " << weights[channel];
            if (!resumed)
                throw std::runtime_error(text.str() + ": the agent would learn from two different goals. Record the teacher again with the weights of the training (ppokit-run demonstrate, "
                    "with --reward-weights FILE if the training has it)");
            std::cerr << text.str() << ". Record the teacher again before the next new training.\n";
            break;
        }
    }
}

} // namespace ppokit::tools
