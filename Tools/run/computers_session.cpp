// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "computers_session.hpp"

#include "ppokit/distributed/network_computers.hpp"

#include <algorithm>
#include <future>
#include <string_view>
#include <utility>

namespace ppokit::tools {

std::string ReasonOf(std::string const& computer, std::string const& why)
{
    std::string const named = computer + ": ";
    std::string reason = why.compare(0, named.size(), named) == 0 ? why.substr(named.size()) : why;
    reason.erase(reason.find_last_not_of(" \n") + 1);
    if (!reason.empty() && std::string_view(".!?").find(reason.back()) == std::string_view::npos) reason += '.';
    return reason;
}

ComputersSession::ComputersSession(std::filesystem::path project, distributed::ProgressListener listener)
    : ComputersSession(std::move(project), std::move(listener), nullptr)
{
    computers_ = std::make_unique<distributed::NetworkComputers>(
        distributed::ProgressListener{[this](std::string const& line) { Say(line); }, listener_.stopping});
}

ComputersSession::ComputersSession(std::filesystem::path project, distributed::ProgressListener listener,
    std::unique_ptr<distributed::Computers> computers)
    : project_(std::move(project)), listener_(std::move(listener)), computers_(std::move(computers))
{
}

ComputersSession::~ComputersSession() = default;

void ComputersSession::Say(std::string const& line)
{
    std::lock_guard<std::mutex> const lock(saying_);
    listener_.Say(line);
}

std::optional<Helper> ComputersSession::Prepare(std::shared_ptr<distributed::Computer> const& computer)
{
    std::string const& name = computer->Description().name;
    try
    {
        return Helper{computer, computer->Offer(packed_->folder, packed_->project, packed_->loaded.name)};
    }
    catch (distributed::ComputerRefused const& refused)
    {
        Say(name + " does not help: " + ReasonOf(name, refused.what()));
    }
    catch (distributed::ComputerLost const& lost)
    {
        Say(name + " does not help: " + ReasonOf(name, lost.what()));
    }
    return std::nullopt;
}

std::vector<Helper> ComputersSession::Gather(std::chrono::milliseconds patience)
{
    std::vector<std::string> notes;
    std::vector<std::shared_ptr<distributed::Computer>> const present = computers_->Gather(patience, notes);
    // A computer that stays away is said once, not at each call.
    for (std::string const& note : notes)
        if (std::find(said_.begin(), said_.end(), note) == said_.end()) Say(note);
    said_ = std::move(notes);
    if (!present.empty() && !packed_)
    {
        packed_ = PackProject(project_, folder_.Path() / "project");
        if (!packed_->notes.empty()) Say(packed_->notes.substr(0, packed_->notes.find_last_not_of('\n') + 1));
    }
    // All at once: one that waits for its user, or for a slow cable, does not hold the others.
    std::vector<std::future<std::optional<Helper>>> arriving;
    std::vector<Helper> helpers;
    for (std::shared_ptr<distributed::Computer> const& computer : present)
    {
        auto const known = std::find_if(helpers_.begin(), helpers_.end(),
            [&](Helper const& helper) { return helper.computer == computer; });
        if (known != helpers_.end()) helpers.push_back(*known);
        else arriving.push_back(std::async(std::launch::async, [this, computer] { return Prepare(computer); }));
    }
    for (std::future<std::optional<Helper>>& arrival : arriving)
    {
        std::optional<Helper> helper = arrival.get();
        if (!helper) continue;
        std::size_t const threads = helper->computer->Threads();
        Say(helper->Name() + " helps with " + std::to_string(threads) + (threads == 1 ? " thread." : " threads."));
        helpers.push_back(std::move(*helper));
    }
    if (helpers.empty() && !alone_)
    {
        if (present.empty() && said_.empty())
            Say("No computer was added. Start ppokit-worker on another one, then: ppokit-run computers add CODE");
        Say("No other computer helps: this one works alone.");
    }
    alone_ = helpers.empty();
    helpers_ = std::move(helpers);
    return helpers_;
}

} // namespace ppokit::tools
