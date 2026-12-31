// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/run_options.hpp
 * @brief The command line of the commands of ppokit-run that open a project: each option is one row of run_options.cpp.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::tools {

/** @brief A mistake on the command line: printed with the usage, exit code 2. */
class UsageError final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

/** @brief demonstrate: seed of the episodes, away from the small ones that suites and trainings are given. */
inline constexpr std::uint64_t DefaultDemonstrationSeed = 700001;
/** @brief demonstrate: episodes recorded when --episodes does not say. */
inline constexpr std::uint64_t DefaultDemonstrationEpisodes = 100;

/** @brief What a command line asks for; a field keeps its default when its option is not given. */
struct Options final
{
    std::string command;
    std::filesystem::path project;
    std::optional<std::uint64_t> updates;
    /** @brief With --until-update: the update to reach (absolute), instead of `updates` more. */
    std::optional<std::uint64_t> untilUpdate;
    std::optional<std::uint64_t> saveEvery;
    /** @brief Single-agent train only: updates between probe records, zero when omitted. */
    std::uint32_t probeEvery = 0;
    std::uint32_t teamEvery = 0;
    std::string teamRoles, teamIdentities;
    bool fresh = false;
    bool requireResume = false;
    std::optional<std::uint64_t> episodes;
    bool realtime = false;
    double stepSeconds = 0.02;
    /** @brief Train until a campaign of this suite passes (empty: no such goal). */
    std::string untilPassed;
    /** @brief The suite of eval, or whose BEST play uses (empty: every suite / the first with a BEST). */
    std::string suite;
    /** @brief Evaluate or play the BEST policy instead of policy.ppokit. */
    bool best = false;
    /** @brief Evaluate or play this policy file (relative to the project folder) instead. */
    std::filesystem::path policy;
    std::string model;
    /** @brief Evaluate or play the teacher of the environment instead of a policy. */
    bool teacher = false;
    /** @brief demonstrate: seed of the episodes, and name of the file. */
    std::uint64_t demonstrationSeed = DefaultDemonstrationSeed;
    std::string demonstrationName;
    std::filesystem::path evaluationState;
    /** @brief Single-suite evaluation for a separate check, leaving the ordinary report alone. */
    std::filesystem::path reportFile;
    std::string controlEndpoint;
    /** @brief Updates between two campaigns of the suites run during training; 0 keeps theirs. */
    std::uint64_t evaluateEvery = 0;
    /** @brief Training time budget in seconds; 0 for none. */
    double maxSeconds = 0.0;
    /** @brief Override the project's declared common curriculum (legacy Blue files are accepted). */
    std::filesystem::path curriculum;
    /** @brief Continue across stages until the common curriculum reports completion, or the number of updates given with it. */
    bool untilCurriculum = false;
    /**
     * @brief Run without the project curriculum, as the project switch does: a resumed run
     *        carries the curriculum progress unchanged for when the curriculum runs again.
     */
    bool noCurriculum = false;
    /**
     * @brief On resume, a curriculum file that changed since the checkpoint starts again with
     *        the learner as trained, instead of being refused.
     */
    bool restartCurriculum = false;
    /** @brief Start a historical stage when no common state is present. */
    std::string curriculumStage;
    /** @brief Stop when the selected stage changes, for bounded CI clients. */
    bool oneCurriculumStage = false;
    /** @brief Optional last stage of a curriculum prefix. */
    std::string curriculumLastStage;
    /** @brief Optional evaluation threshold override in [0,1]. */
    std::optional<double> curriculumThreshold;
    /** @brief Optional Blue payload overrides used by CI scenario variants. */
    std::optional<bool> curriculumHostileZones;
    std::string curriculumObjectiveLayout;
    /** @brief transfer: the checkpoint of another environment to start from. */
    std::filesystem::path from;
    /** @brief improve: the algorithm that goes on, and a training.json that holds its settings. */
    std::string improveAlgorithm;
    std::filesystem::path improveSettings;
    /** @brief train, bench: threads that step the environments; train, eval: threads that play the campaigns (--threads N); nothing or 0 for "auto". */
    std::optional<std::size_t> threads;
    /** @brief train, eval, bench: share the work with the computers added (--computers). */
    bool computers = false;
    /** @brief eval: record the world frames of the campaign's episodes beside its report (--replay). */
    bool replay = false;
    /** @brief train: updates between two snapshots of the learning history (--history-every N); 0 keeps none. */
    std::uint64_t historyEvery = 0;
    std::filesystem::path competition;
    std::filesystem::path opponent;
    /** @brief train: most snapshots the history keeps (--history-keep K); nothing for the default. */
    std::optional<std::uint64_t> historyKeep;
    /** @brief eval --replay, timeline: record the decision X-ray beside each replay (--xray). */
    bool xray = false;
    /** @brief bench: also write the measures to this file (--json FILE, ppokit.bench/1). */
    std::filesystem::path json;
    /** @brief computers estimate: answer with one line of JSON (--json). */
    bool answerJson = false;
    /**
     * @brief train: the reward weights the run starts with (--reward-weights FILE, a JSON
     *        object {"Channel": weight}); the channels it does not name keep the weights of
     *        the environment library, or those a resumed run was trained with.
     */
    std::filesystem::path rewardWeights;
};

/** @brief timeline: episodes of each snapshot's campaign recorded in its replay, when --episodes does not say. */
inline constexpr std::uint64_t DefaultTimelineEpisodes = 1;

/** @brief The two words a user types; the other `computers` commands are those of tools::RunComputers. */
inline constexpr char EstimateName[] = "computers estimate";

/**
 * @brief The options of `ppokit-run COMMAND ...`, `argv[1]` being the command, checked one by one and then together.
 * @throws UsageError for the first mistake.
 */
Options ParseOptions(int argc, char** argv);

/** @brief The first option given that chooses a stage, or changes or ends a curriculum: it needs one that runs. Empty without. */
std::string CurriculumOption(Options const& options);

/** @brief The names of the options that ParseOptions reads. */
std::vector<std::string_view> OptionNames();

/**
 * @brief The start of `ppokit-run --help`: what each command is for, then the options of ParseOptions.
 * @details PrintToolUsage and PrintComputersUsage print those of the other commands.
 */
void PrintUsage(std::ostream& stream);

} // namespace ppokit::tools
