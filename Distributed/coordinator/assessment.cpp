// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/assessment.cpp
 * @brief The sentences are for the user of this computer.
 */
#include "coordinator/assessment.hpp"

#include "host/this_computer.hpp"

namespace ppokit::distributed::coordinator {

Assessment AssessProgram(std::string const& variant, std::string const& version)
{
    if (version != host::Version())
        return {ComputerState::OtherVersion, "It has PPOStudio " + version + " and this computer has " + host::Version() + ": install the same version on both."};
    if (variant != host::Variant())
        return {ComputerState::OtherVariant, "It runs " + variant + " programs and this computer " + host::Variant()
            + " ones, which do not compute the same numbers: use the same package of PPOStudio on both."};
    return {ComputerState::Ready, {}};
}

Assessment Assess(PairedComputer const* paired, protocol::Announcement const* self)
{
    if (self == nullptr)
        return {ComputerState::Offline, "Start ppokit-worker there. If it runs, let ppokit-run through the firewall of this computer, or give ppokit-worker the address of this one."};
    if (self->protocol != protocol::ProtocolVersion)
    {
        std::string const version = self->version.empty() ? "another version of PPOStudio" : "PPOStudio " + self->version;
        return {ComputerState::OtherVersion, "It has " + version + " and this computer has " + host::Version() + ": install the same version on both."};
    }
    Assessment const program = AssessProgram(self->variant, self->version);
    if (program.state != ComputerState::Ready) return program;
    if (paired == nullptr) return {ComputerState::NotAdded, "Type the code that ppokit-worker shows there to add it."};
    if (paired->codeSerial != self->codeSerial) return {ComputerState::CodeChanged, "Its code was changed: add it again with the one it shows now."};
    if (self->busy) return {ComputerState::Busy, {}};
    return {ComputerState::Ready, {}};
}

} // namespace ppokit::distributed::coordinator
