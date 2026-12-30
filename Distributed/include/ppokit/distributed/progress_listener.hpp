// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/include/ppokit/distributed/progress_listener.hpp
 * @brief What a main program tells its user, and asks it, while it waits for other computers.
 */
#pragma once

#include <functional>
#include <string>

namespace ppokit::distributed {

struct ProgressListener final
{
    /** @brief A line for the user, such as "Waiting on PC-Salon: its user must allow 'Cloudbreak' there." */
    std::function<void(std::string const&)> say;
    /** @brief Whether the user asked to stop: the waits then end early. */
    std::function<bool()> stopping;

    void Say(std::string const& line) const
    {
        if (say) say(line);
    }
    bool Stopping() const { return stopping && stopping(); }
};

} // namespace ppokit::distributed
