// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/run/trial_computers.hpp
 * @brief `--computers` of sweep and tune: whole trials carried out by serve-trial on the computers of a session.
 */
#pragma once

#include "computers_session.hpp"
#include "removed_on_stop.hpp"
#include "trial_sharing.hpp"
#include "ppokit/distributed/folder_transfer.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace ppokit::tools {

/**
 * @details A computer carries out as many trials at once as the threads it lends hold: a trial takes the threads of its
 * training. One that is lost gets no other; its trials start again elsewhere. A trial that its program could not carry out is
 * done here: when the trial itself is to blame, this computer says what it says without `--computers`. A computer that fails so
 * several times in a row gets no other trial.
 */
class TrialComputers final : public TrialHelpers
{
public:
    /** @brief Waits for the computers added and sends them `base`, the project in the base snapshot, which does not change. */
    TrialComputers(std::filesystem::path const& base, distributed::ProgressListener const& listener);

    std::size_t Computers() const noexcept override { return helpers_.size(); }
    void Work(std::size_t computer, std::vector<TrialJob> const& jobs, TrialBoard& board) noexcept override;

private:
    ComputersSession session_;
    /** @brief Ctrl+C ends a sweep or a search at once, wherever it is. */
    RemovedOnStop folder_;
    /** @brief One that was lost keeps its place, without a computer. */
    std::vector<Helper> helpers_;
    std::unique_ptr<distributed::KnownFiles> known_;
};

} // namespace ppokit::tools
