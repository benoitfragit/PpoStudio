// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Where the next Train starts from (documented in the header).
 */
#include "ppokit/editor/train_start.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/graph/checkpoint_io.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <fstream>
#include <limits>
#include <system_error>

namespace ppokit::editor {
namespace {

bool Has(std::vector<std::string> const& arguments, char const* option)
{
    return std::find(arguments.begin(), arguments.end(), option) != arguments.end();
}

/** @brief "Latest checkpoint: update 870." or, for an unreadable file, that one exists. */
std::string CheckpointSentence(TrainCheckpoint const& checkpoint)
{
    if (!checkpoint.update)
    {
        return "A checkpoint exists (its update cannot be read).";
    }
    return "Latest checkpoint: update " + std::to_string(*checkpoint.update) + ".";
}

} // namespace

TrainStart TrainStartOf(std::vector<std::string> const& arguments, bool environmentDecides)
{
    if (Has(arguments, "--fresh"))
    {
        return TrainStart::Fresh;
    }
    if (Has(arguments, "--resume"))
    {
        return TrainStart::Resume;
    }
    return environmentDecides ? TrainStart::Environment : TrainStart::Default;
}

std::optional<TrainCheckpoint> ReadTrainCheckpoint(std::filesystem::path const& file)
{
    std::error_code error;
    if (!std::filesystem::is_regular_file(file, error))
    {
        return std::nullopt;
    }
    try
    {
        return TrainCheckpoint{artifacts::ReadArtifactHeader(file).updates};
    }
    catch (std::exception const&)
    {
        // A checkpoint of another format, or one being replaced: it exists, that is all we know.
        return TrainCheckpoint{};
    }
}

std::string AlgorithmOfCheckpoint(std::filesystem::path const& file)
{
    std::ifstream in(file, std::ios::binary);
    // The header, then "actor N" and its N lines, then what the algorithm keeps for itself, named first.
    std::string line;
    if (!std::getline(in, line) || !artifacts::IsArtifactHeaderLine(line)) return {};
    std::string label;
    std::size_t tensors = 0;
    if (!(in >> label >> tensors) || label != "actor") return {};
    in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    for (std::size_t tensor = 0; tensor < tensors && in; ++tensor) in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    if (!(in >> label)) return {};
    // With "normalize": "running", the statistics of the observations come between the two.
    if (label == "observation_statistics")
        while (in >> label && !graph::checkpoint::StartsLearner(label)) {}
    if (label == graph::checkpoint::DqnTargetLabel) return "dqn";
    if (label == graph::checkpoint::SacCriticLabel) return "sac";
    if (label == graph::checkpoint::ImitationAdamLabel) return "imitation";
    return graph::checkpoint::StartsLearner(label) ? "ppo" : "";
}

std::string DescribeTrainStart(std::optional<TrainCheckpoint> const& checkpoint, TrainStart start, bool curriculumCompleted, bool improves)
{
    if (!checkpoint)
    {
        return start == TrainStart::Resume ? "No checkpoint yet: Train cannot resume (see Launch settings)."
                                           : "No checkpoint yet: Train starts a new training.";
    }
    std::string const found = CheckpointSentence(*checkpoint);
    if (curriculumCompleted && start != TrainStart::Fresh)
    {
        // Continuing would train nothing: no resume is promised.
        return found + " Its curriculum is completed: nothing is left to train.";
    }
    switch (start)
    {
    case TrainStart::Fresh:
        return found + (improves ? " Train starts from the copy and archives that run." : " Train starts from scratch and archives that run.");
    case TrainStart::Resume:
        return found + " Train resumes from it.";
    case TrainStart::Environment:
        return found + " Train continues from it or starts from scratch, as the environment decides.";
    case TrainStart::Default:
        break;
    }
    return found + " Train continues from it by default.";
}

std::optional<std::uint64_t> TrainLimitOf(std::vector<std::string> const& arguments)
{
    // The last one counts, as in ppokit-run.
    std::optional<std::uint64_t> limit;
    for (std::size_t argument = 0; argument + 1 < arguments.size(); ++argument)
    {
        if (arguments[argument] != "--until-update") continue;
        std::string const& text = arguments[argument + 1];
        std::uint64_t value = 0;
        auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        limit = error == std::errc() && end == text.data() + text.size() ? std::optional<std::uint64_t>(value) : std::nullopt;
    }
    return limit;
}

std::string TrainGoalOf(std::vector<std::string> const& arguments)
{
    // The last one counts, as in ppokit-run.
    std::string suite;
    for (std::size_t argument = 0; argument + 1 < arguments.size(); ++argument)
    {
        if (arguments[argument] == "--until-passed") suite = arguments[argument + 1];
    }
    return suite;
}

std::string TrainFurtherStep(TrainStart start, std::optional<std::uint64_t> limit, std::optional<std::uint64_t> reached)
{
    if (start == TrainStart::Fresh || start == TrainStart::Environment)
    {
        // Train would start over, or could: going on needs the other start, and room after the update reached.
        return limit ? "Choose Continue and a longer length in Launch settings to train further"
                     : "Choose Continue in Launch settings to train further";
    }
    if (limit && reached && *reached >= *limit)
    {
        return "Raise the length in Launch settings to train further";
    }
    return "Press Train to continue";
}

std::string GoalNotReachedText(std::string const& shortfall, std::string const& step, std::string const& best)
{
    return "Goal not reached" + (shortfall.empty() ? std::string() : ": " + shortfall) + ". " + step
        + (best.empty() ? std::string() : ", or Play to watch " + best) + ".";
}

std::string NothingTrainedText(std::optional<std::uint64_t> limit, bool setInLaunchSettings)
{
    if (limit && setInLaunchSettings)
    {
        return "Nothing was trained: update " + std::to_string(*limit)
            + ", the length set in Launch settings, is already reached. Raise it to train further.";
    }
    return "Nothing was trained: " + (limit ? "update " + std::to_string(*limit) + ", the length of this training, is"
                                            : std::string("the length of this training is"))
        + " already reached. Choose a longer one in Launch settings.";
}

std::string TrainAgainStep(TrainStart start, std::optional<TrainCheckpoint> const& checkpoint)
{
    if (start == TrainStart::Fresh || !checkpoint)
    {
        return "Press Train to start again.";
    }
    std::string const step = start == TrainStart::Environment ? "Choose Continue in Launch settings to continue" : "Press Train to continue";
    return step + (checkpoint->update ? " from update " + std::to_string(*checkpoint->update) : std::string()) + ".";
}

} // namespace ppokit::editor
