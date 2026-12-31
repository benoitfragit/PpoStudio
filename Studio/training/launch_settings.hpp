// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/** @file
 * @brief Per-launch choices for the generic runner, independent of the persisted project defaults.
 */
#pragma once

#include "competition_panel.hpp"
#include "settings_rows.hpp"
#include "ppokit/schema/policy_reference.hpp"
#include "ppokit/schema/project.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace ppokit::studio {
/** @brief The columns of every list of the panel, that of the computers included. */
inline constexpr SettingsColumns LaunchColumns{11.F, 15.5F};

struct LaunchSettings final
{
    enum class Start { Project, Resume, Fresh };
    enum class Budget { Project, Additional, Absolute };
    Start start = Start::Project;
    Budget budget = Budget::Project;
    std::uint64_t updates = 100;
    struct PolicyChoice
    {
        std::string role;
        std::array<char, 1024> customFile{};
    };
    PolicyChoice evaluation, inference;
    /** @brief Seconds a stopped training has to save its checkpoint before it is ended. */
    int stopTimeoutSeconds = 30;
    /**
     * @brief Threads that step the environments of a training (ppokit-run --threads); 0 for
     *        automatic: as many as the environments and the processor allow, when they pay.
     */
    int collectionThreads = 0;

    /**
     * @brief "Keep learning history": the training keeps a snapshot of its policy every
     *        `historyEvery` updates (ppokit-run --history-every), for the Time machine. Off until
     *        the project asks for it (ConfigureHistory): its command is then left as it is.
     */
    bool keepHistory = false;
    /** @brief Updates between two snapshots of the learning history, when it is kept. */
    int historyEvery = DefaultHistoryEvery;
    /** @brief Updates between two snapshots unless the user says otherwise. */
    static constexpr int DefaultHistoryEvery = 10;

    /** @brief Starts with the history the train command of the project asks for, so that the box shows what Train does. */
    void ConfigureHistory(schema::Project const& project);

    /** @brief Offer the matching diagnostics only for a recognised graph training command. */
    void ConfigureProbes(schema::Project const& project, std::size_t maximumAgents);
    /** @brief Unchecked preserves any interval declared by the project. */
    bool recordProbes = false;
    int probeEvery = 10;
    bool recordTeam = false;
    int teamEvery = 10;
    std::vector<char> teamRoles, teamIdentities;

    /** @brief Apply only explicit choices, preserving manifest arguments unrelated to this launch. */
    std::vector<std::string> Arguments(schema::ProjectCommand command, std::vector<std::string> args) const;
    /**
     * @brief Draw the launch-settings button and the panel that opens under it.
     * @param project Project supplying command defaults and checkpoint paths.
     * @param references Named policy references available to the project.
     * @param programs Where the runner looks for the native environment.
     * @param runnerOptions True when the project is run by ppokit-run: the panel then offers
     *        the training start, the update budget and the policy of each command. A project
     *        with its own program only has the stop timeout.
     * @param computers Draws the computers that share the work, after the common choices; nothing without it.
     */
    void Draw(schema::Project const& project, std::vector<schema::PolicyReference> const& references,
        bool runnerOptions, std::vector<std::filesystem::path> const& programs = {}, std::function<void()> const& computers = {});

    /** @brief Width of the button Draw starts with, in pixels. */
    static float OpenerWidth();

    /** @brief The policy an evaluation plays against; empty without one. */
    std::string EvaluationOpponent() const { return competition_.Opponent(); }

    /** @brief Shows or hides the choices rarely needed, as a click on their line does. */
    void SetAdvancedShown(bool shown) noexcept { advancedShown_ = shown; }

    /**
     * @brief Draws "Keep learning history" and its period: in the launch settings, and on the
     *        Time machine page of a project that has no history yet.
     * @return True when the choice changed in this frame.
     */
    bool DrawHistory();

private:
    /** @brief The train command of the project keeps a history itself: unchecking the box then removes it. */
    bool projectHistory_ = false;
    CompetitionPanel competition_;
    bool offerProbes_ = false;
    std::size_t teamSlots_ = 0;
    std::string teamLabelError_;
    void CheckTeamLabels() const;
    /** @brief The choices of the panel in place of what the train command of the project says of them. */
    void ReplaceTrainArguments(std::vector<std::string>& args) const;
    void AddTeamDiagnostics(std::vector<std::string>& args) const;
    void DrawTeamDiagnostics();
    /** @brief Choices that become ppokit-run arguments: training start, budget, policies. */
    void DrawRunnerOptions(schema::Project const& project, std::vector<schema::PolicyReference> const& references,
        std::vector<std::filesystem::path> const& programs, std::function<void()> const& computers);
    /** @brief Whether the last training is continued, as the next Train does it. */
    void DrawStart(schema::Project const& project);
    /** @brief The updates of the next training: those of the project until another number is typed. */
    void DrawLength(schema::Project const& project);
    /** @brief Whether the choices rarely needed are shown, and the frames left to bring them into view once opened. */
    bool advancedShown_ = false;
    int reveal_ = 0;
    void DrawAdvanced(schema::Project const& project, std::vector<schema::PolicyReference> const& references);
    void DrawStopTimeout();
    /** @brief The threads of a training's collection: automatic, or a number. */
    void DrawCollectionThreads();
};
} // namespace ppokit::studio
