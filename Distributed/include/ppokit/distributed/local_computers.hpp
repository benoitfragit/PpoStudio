// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/local_computers.hpp
 * @brief Several computers played by this one, without a network: the same sessions, projects and programs as with a real one.
 */
#pragma once

#include "ppokit/distributed/computers.hpp"
#include "ppokit/distributed/progress_listener.hpp"

namespace ppokit::distributed {

/** @brief For the tests: everything but the sockets is what a worker of the network does, encryption included. */
class LocalComputers final : public Computers
{
public:
    struct Settings final
    {
        std::size_t count = 2;
        /** @brief Threads of each one. */
        std::size_t threads = 1;
        /** @brief A folder of their own, where each one keeps its projects. */
        std::filesystem::path folder;
        /** @brief The program started; ppokit-run beside this program when empty. */
        std::filesystem::path program;
        ProgressListener listener;
    };

    explicit LocalComputers(Settings settings);
    ~LocalComputers() override;

    /** @brief All of them at once; one that was lost comes back. */
    std::vector<std::shared_ptr<Computer>> Gather(std::chrono::milliseconds patience, std::vector<std::string>& notes) override;

    /** @brief Cuts the connection of the computer `index`, as a cable that is pulled does; its program dies. */
    void Lose(std::size_t index);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace ppokit::distributed
