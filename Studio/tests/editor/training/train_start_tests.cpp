// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The studio's "where Train starts from" line: the checkpoint on disk and the launch
 *        command, never a guess.
 */
#include "ppokit/editor/train_start.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

using ppokit::editor::DescribeTrainStart;
using ppokit::editor::ReadTrainCheckpoint;
using ppokit::editor::TrainCheckpoint;
using ppokit::editor::TrainStart;
using ppokit::editor::TrainStartOf;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

void ReadsTheCommand()
{
    Check(TrainStartOf({"train", "--project", "."}) == TrainStart::Default, "no option: the default start");
    Check(TrainStartOf({"train", "--resume", "--updates", "10"}) == TrainStart::Resume, "--resume");
    Check(TrainStartOf({"train", "--fresh"}) == TrainStart::Fresh, "--fresh");
    Check(TrainStartOf({"train", "--resume", "--fresh"}) == TrainStart::Fresh, "--fresh wins, as in ppokit-run");
    Check(TrainStartOf({"train", "--project", "--fresh-air"}) == TrainStart::Default, "only the exact option counts");
    Check(TrainStartOf({"train"}, true) == TrainStart::Environment && TrainStartOf({"train", "--resume"}, true) == TrainStart::Resume
            && TrainStartOf({"train", "--fresh"}, true) == TrainStart::Fresh,
        "an environment with a run profile decides the start until an option does");
}

void SaysWhereTrainStarts()
{
    Check(DescribeTrainStart(std::nullopt, TrainStart::Default) == "No checkpoint yet: Train starts a new training."
            && DescribeTrainStart(std::nullopt, TrainStart::Fresh) == "No checkpoint yet: Train starts a new training.",
        "without a checkpoint Train starts a new training");
    Check(DescribeTrainStart(std::nullopt, TrainStart::Resume)
            == "No checkpoint yet: Train cannot resume (see Launch settings).",
        "a required resume without a checkpoint is announced before the launch");
    TrainCheckpoint const checkpoint{870};
    Check(DescribeTrainStart(checkpoint, TrainStart::Default)
            == "Latest checkpoint: update 870. Train continues from it by default.", "the default continues");
    Check(DescribeTrainStart(checkpoint, TrainStart::Resume) == "Latest checkpoint: update 870. Train resumes from it.",
        "a required resume");
    Check(DescribeTrainStart(checkpoint, TrainStart::Fresh)
            == "Latest checkpoint: update 870. Train starts from scratch and archives that run.", "a fresh start");
    Check(DescribeTrainStart(checkpoint, TrainStart::Environment)
                == "Latest checkpoint: update 870. Train continues from it or starts from scratch, as the environment decides."
            && DescribeTrainStart(std::nullopt, TrainStart::Environment) == "No checkpoint yet: Train starts a new training.",
        "nothing is promised in the place of the environment");
    Check(ppokit::editor::DescribeTrainStart(TrainCheckpoint{870}, TrainStart::Fresh, false, true)
            == "Latest checkpoint: update 870. Train starts from the copy and archives that run.", "a fresh start from a copy");
    Check(DescribeTrainStart(TrainCheckpoint{}, TrainStart::Default)
            == "A checkpoint exists (its update cannot be read). Train continues from it by default.",
        "an unreadable checkpoint is said to exist, its update is not invented");
    // Every stage of the curriculum is passed: continuing trains nothing, so no resume is promised.
    Check(DescribeTrainStart(checkpoint, TrainStart::Default, true)
                == "Latest checkpoint: update 870. Its curriculum is completed: nothing is left to train."
            && DescribeTrainStart(checkpoint, TrainStart::Resume, true)
                == "Latest checkpoint: update 870. Its curriculum is completed: nothing is left to train.",
        "a completed curriculum: Train has nothing to continue, and no resume is promised");
    Check(DescribeTrainStart(checkpoint, TrainStart::Fresh, true)
            == "Latest checkpoint: update 870. Train starts from scratch and archives that run.",
        "from scratch the curriculum starts again with the training");
}

/** @brief After a training that missed its goal, the line says what the next Train needs to go further. */
void SaysHowToTrainFurther()
{
    using ppokit::editor::GoalNotReachedText;
    using ppokit::editor::NothingTrainedText;
    using ppokit::editor::TrainAgainStep;
    using ppokit::editor::TrainFurtherStep;
    using ppokit::editor::TrainLimitOf;
    Check(!TrainLimitOf({"train", "--updates", "60"}) && !TrainLimitOf({"train"}) && !TrainLimitOf({"train", "--until-update"})
            && !TrainLimitOf({"train", "--until-update", "sixty"}),
        "a number of updates more, or nothing readable, is no update to train up to");
    Check(TrainLimitOf({"train", "--until-update", "60"}) == std::uint64_t{60}
            && TrainLimitOf({"train", "--until-update", "60", "--until-update", "80"}) == std::uint64_t{80},
        "--until-update names the update, and the last one counts");
    using ppokit::editor::TrainGoalOf;
    Check(TrainGoalOf({"train", "--until-passed", "land", "--until-passed", "land_far"}) == "land_far"
            && TrainGoalOf({"train", "--until-passed"}).empty() && TrainGoalOf({"train"}).empty(),
        "--until-passed names the suite, and the last one counts");

    Check(TrainFurtherStep(TrainStart::Default, std::nullopt, 60) == "Press Train to continue"
            && TrainFurtherStep(TrainStart::Resume, 800, 60) == "Press Train to continue"
            && TrainFurtherStep(TrainStart::Default, 800, std::nullopt) == "Press Train to continue",
        "a Train that continues and has updates left is the next step");
    Check(TrainFurtherStep(TrainStart::Default, 60, 60) == "Raise the length in Launch settings to train further"
            && TrainFurtherStep(TrainStart::Resume, 60, 75) == "Raise the length in Launch settings to train further",
        "the length reached: Train would train nothing, so the length is what to change");
    Check(TrainFurtherStep(TrainStart::Fresh, std::nullopt, 60) == "Choose Continue in Launch settings to train further"
            && TrainFurtherStep(TrainStart::Fresh, 20, 20)
                == "Choose Continue and a longer length in Launch settings to train further",
        "from scratch, Train would start over: the start is what to change, and the length when it is reached");
    Check(TrainFurtherStep(TrainStart::Environment, 30, 30) == "Choose Continue and a longer length in Launch settings to train further",
        "and so when the environment decides: it may start over");

    Check(GoalNotReachedText("'pong_validation' at 75 % of 95 %", "Press Train to continue")
            == "Goal not reached: 'pong_validation' at 75 % of 95 %. Press Train to continue.",
        "the goal, how far, the next step: one line");
    Check(GoalNotReachedText("'pong_validation' at 75 % of 95 %", "Press Train to continue", "BEST (update 150)")
            == "Goal not reached: 'pong_validation' at 75 % of 95 %. Press Train to continue, or Play to watch BEST (update 150).",
        "a BEST agent kept on the way is named with how to watch it, without saying it passed");
    Check(GoalNotReachedText({}, "Raise the length in Launch settings to train further")
            == "Goal not reached. Raise the length in Launch settings to train further.",
        "without a figure the line still says the goal and the next step");

    Check(NothingTrainedText(60, true)
            == "Nothing was trained: update 60, the length set in Launch settings, is already reached. Raise it to train further.",
        "a Train that ended at once says why and the way out");
    Check(NothingTrainedText(60, false)
            == "Nothing was trained: update 60, the length of this training, is already reached. Choose a longer one in Launch settings."
            && NothingTrainedText(std::nullopt, false)
                == "Nothing was trained: the length of this training is already reached. Choose a longer one in Launch settings.",
        "a length the project gives is not called a launch setting");

    Check(TrainAgainStep(TrainStart::Default, TrainCheckpoint{40}) == "Press Train to continue from update 40."
            && TrainAgainStep(TrainStart::Resume, TrainCheckpoint{}) == "Press Train to continue.",
        "after a kill, Train goes on from the last save");
    Check(TrainAgainStep(TrainStart::Default, std::nullopt) == "Press Train to start again."
            && TrainAgainStep(TrainStart::Fresh, TrainCheckpoint{40}) == "Press Train to start again.",
        "without a save, or from scratch, Train starts again");
    Check(TrainAgainStep(TrainStart::Environment, TrainCheckpoint{40}) == "Choose Continue in Launch settings to continue from update 40.",
        "an environment that decides may start over: continuing is a choice to make");
}

void ReadsTheCheckpointOnDisk()
{
    namespace fs = std::filesystem;
    fs::path const folder = fs::temp_directory_path() / "ppokit_train_start_tests";
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    fs::create_directories(folder);
    Check(!ReadTrainCheckpoint(folder / "latest.ppokit"), "no file: no checkpoint");
    Check(!ReadTrainCheckpoint(folder), "a folder is not a checkpoint");
    std::ofstream(folder / "latest.ppokit") << "not a PPOKit artifact\n";
    auto const foreign = ReadTrainCheckpoint(folder / "latest.ppokit");
    Check(foreign && !foreign->update, "a file of another format exists, without an update");
    // The algorithm is told by what follows the actor, and the statistics of a "normalize": "running".
    auto const algorithm = [&](std::string const& rest) {
        std::ofstream(folder / "latest.ppokit") << "{\"schema\":\"ppokit.artifact/1\"}\nactor 2\n3 1 2 3\n1 0.5\n" << rest;
        return ppokit::editor::AlgorithmOfCheckpoint(folder / "latest.ppokit");
    };
    Check(algorithm("critic 1\n1 2\n") == "ppo" && algorithm("sac_critic1 1\n") == "sac" && algorithm("dqn_target 2\n") == "dqn"
            && algorithm("imitation_adam 2\n") == "imitation",
        "each algorithm is recognised");
    Check(algorithm("observation_statistics 2 10 0.5 1 0.25 2\ncritic 1\n") == "ppo"
            && algorithm("observation_statistics 2 10 0.5 1 0.25 2\nimitation_adam 1\n") == "imitation",
        "behind normalised observations too");
    Check(algorithm("").empty() && algorithm("something 1\n").empty(), "a policy, or anything else, says nothing");
    fs::remove_all(folder, ignored);
}

} // namespace

int main()
{
    ReadsTheCommand();
    SaysWhereTrainStarts();
    SaysHowToTrainFurther();
    ReadsTheCheckpointOnDisk();
    if (failures != 0)
    {
        std::cerr << failures << " train start check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit train start tests passed\n";
    return EXIT_SUCCESS;
}
