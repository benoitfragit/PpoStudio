// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "actors.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include <stdexcept>

namespace ppokit::tools {

std::unique_ptr<Actor> OpenActor(RunSetup const& setup, std::filesystem::path const& file, std::string const& digest)
{
    std::unique_ptr<Actor> actor;
    if (setup.network->Info().agentCapacity > 1)
        actor = std::make_unique<TeamActor>(setup.network, setup.project.root, file);
    else
        actor = std::make_unique<SingleActor>(setup.network, setup.project.root, file);
    if (artifacts::Sha256OfFile(file) != digest)
        throw std::runtime_error("policy changed while opening: " + file.string());
    return actor;
}

} // namespace ppokit::tools
