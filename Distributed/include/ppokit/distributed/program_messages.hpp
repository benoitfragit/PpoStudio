// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/program_messages.hpp
 * @brief The other end of a RemoteProgram: how a program started by ppokit-worker talks to the main one.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"

#include <optional>

namespace ppokit::distributed {

/**
 * @brief Whole messages on the standard input and output: four bytes for the size, least significant first, then the bytes.
 * @details From its construction on, what the program prints by habit goes to its error output, which is a log: only Send
 * writes to the main program. One in a program, for its whole life.
 */
class ProgramMessages final
{
public:
    /** @throws std::runtime_error */
    ProgramMessages();
    ~ProgramMessages();
    ProgramMessages(ProgramMessages const&) = delete;
    ProgramMessages& operator=(ProgramMessages const&) = delete;

    /** @brief Waits for the next message. @return Nothing once the main program is gone. @throws std::runtime_error when what comes is not a message. */
    std::optional<Bytes> Receive();
    /** @brief One thread at a time. @throws std::length_error above MaximumProgramMessage; std::runtime_error once nobody listens. */
    void Send(Bytes const& message);

private:
    int input_;
    int output_;
};

} // namespace ppokit::distributed
