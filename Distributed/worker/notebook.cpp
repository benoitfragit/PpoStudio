// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/notebook.cpp
 * @brief Reading and writing worker.json.
 */
#include "worker/notebook.hpp"

#include "host/this_computer.hpp"
#include "json_validation.hpp"
#include "ppokit/runtime/user_folders.hpp"
#include "protection/protection.hpp"

#include <algorithm>

namespace ppokit::distributed::worker {
namespace {

using schema::detail::Json;
constexpr char Schema[] = "ppokit.worker/1";
constexpr char File[] = "worker.json";

template<std::size_t Size>
std::array<std::uint8_t, Size> RequireBytes(Json const& object, char const* key, std::string const& path, schema::detail::ErrorReporter const& errors)
{
    std::array<std::uint8_t, Size> bytes{};
    if (!protocol::FromHex(schema::detail::RequireString(object.value(key, Json()), path + key, errors), bytes))
        errors.Fail(path + key, "expected " + std::to_string(2 * Size) + " hexadecimal characters");
    return bytes;
}

std::uint32_t DrawSerial()
{
    auto const random = protection::SodiumProtection().Random<4>();
    return protocol::WireReader(random.data(), random.size()).Number<std::uint32_t>();
}

} // namespace

Notebook::Notebook(std::filesystem::path folder) : folder_(std::move(folder)), code_(protection::SodiumProtection().NewCode())
{
    if (std::filesystem::exists(folder_ / File))
    {
        Read();
        return;
    }
    id_ = protection::SodiumProtection().Random<16>();
    name_ = protocol::Shown(host::ComputerName());
    codeSerial_ = DrawSerial();
    Save();
}

void Notebook::Read()
{
    std::filesystem::path const file = folder_ / File;
    schema::detail::ErrorReporter const errors(file.u8string());
    Json const root = schema::detail::ParseRootObject(schema::detail::ReadTextFile(file), errors);
    if (root.value("schema", Json()) != Schema) errors.Fail("schema", std::string("expected \"") + Schema + "\"");
    id_ = RequireBytes<16>(root, "id", "", errors);
    name_ = protocol::Shown(schema::detail::RequireString(root.value("name", Json()), "name", errors));
    try
    {
        code_ = protection::PairingCode::Parse(schema::detail::RequireString(root.value("code", Json()), "code", errors));
    }
    catch (std::invalid_argument const& problem)
    {
        errors.Fail("code", problem.what());
    }
    Json const serial = root.value("code_serial", Json());
    Json const threads = root.value("threads", Json());
    if (!serial.is_number_unsigned() || serial.get<std::uint64_t>() > UINT32_MAX) errors.Fail("code_serial", "expected a 32-bit number");
    if (!threads.is_number_unsigned() || threads.get<std::uint64_t>() > 65535) errors.Fail("threads", "expected a number of threads, 0 for all");
    codeSerial_ = serial.get<std::uint32_t>();
    threads_ = threads.get<std::size_t>();
    Json const mains = root.value("mains", Json());
    if (!mains.is_array()) errors.Fail("mains", "expected a list");
    for (std::size_t index = 0; index < mains.size(); ++index)
    {
        std::string const path = "mains[" + std::to_string(index) + "].";
        schema::detail::RequireObject(mains[index], path, errors);
        Main main;
        main.id = RequireBytes<16>(mains[index], "id", path, errors);
        main.ticket = RequireBytes<32>(mains[index], "ticket", path, errors);
        Json const grants = mains[index].value("projects", Json());
        if (!grants.is_array()) errors.Fail(path + "projects", "expected a list");
        for (Json const& entry : grants)
        {
            schema::detail::RequireObject(entry, path + "projects", errors);
            Json const always = entry.value("always", Json());
            if (!always.is_boolean()) errors.Fail(path + "projects.always", "expected true or false");
            main.grants.push_back({schema::detail::RequireString(entry.value("name", Json()), path + "projects.name", errors),
                schema::detail::RequireString(entry.value("code", Json()), path + "projects.code", errors), always.get<bool>()});
        }
        mains_.push_back(std::move(main));
    }
}

void Notebook::Save() const
{
    Json root{{"schema", Schema}, {"id", protocol::Hex(id_)}, {"name", name_}, {"code", code_.Text()}, {"code_serial", codeSerial_}, {"threads", threads_},
        {"mains", Json::array()}};
    for (Main const& main : mains_)
    {
        Json projects = Json::array();
        for (Grant const& grant : main.grants) projects.push_back({{"name", grant.project}, {"code", grant.code}, {"always", grant.always}});
        root["mains"].push_back({{"id", protocol::Hex(main.id)}, {"ticket", protocol::Hex(main.ticket)}, {"projects", std::move(projects)}});
    }
    runtime::CreatePrivateFolder(folder_);
    runtime::WritePrivateFile(folder_ / File, root.dump(2) + "\n");
}

protocol::Identity Notebook::Id() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return id_;
}

std::string Notebook::Name() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return name_;
}

protection::PairingCode Notebook::Code() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return code_;
}

std::uint32_t Notebook::CodeSerial() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return codeSerial_;
}

std::size_t Notebook::Threads() const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    return threads_;
}

void Notebook::SetName(std::string const& name)
{
    if (name.empty() || protocol::Shown(name) != name) throw std::invalid_argument("this is not a name for a computer");
    std::lock_guard<std::mutex> const lock(mutex_);
    name_ = name;
    Save();
}

void Notebook::SetThreads(std::size_t threads)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    threads_ = std::min<std::size_t>(threads, 65535);
    Save();
}

void Notebook::NewCode()
{
    std::lock_guard<std::mutex> const lock(mutex_);
    code_ = protection::SodiumProtection().NewCode();
    std::uint32_t const former = codeSerial_;
    while (codeSerial_ == former) codeSerial_ = DrawSerial();
    mains_.clear();
    Save();
}

protocol::Ticket Notebook::Meet(protocol::Identity const& main, protocol::Ticket const& ticket)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    auto const found = std::find_if(mains_.begin(), mains_.end(), [&](Main const& known) { return known.id == main; });
    if (found != mains_.end())
    {
        if (found->ticket == ticket) return ticket;
        mains_.erase(found);
    }
    if (mains_.size() >= MaximumMains) mains_.erase(mains_.begin());
    Main met;
    met.id = main;
    met.ticket = protection::SodiumProtection().Random<32>();
    mains_.push_back(met);
    Save();
    return met.ticket;
}

std::optional<Grant> Notebook::Find(protocol::Identity const& main, std::string const& project) const
{
    std::lock_guard<std::mutex> const lock(mutex_);
    for (Main const& known : mains_)
        if (known.id == main)
            for (Grant const& grant : known.grants)
                if (grant.project == project) return grant;
    return std::nullopt;
}

void Notebook::Allow(protocol::Identity const& main, Grant grant)
{
    std::lock_guard<std::mutex> const lock(mutex_);
    // Gone when a new code was drawn meanwhile: what was allowed under the former one is worth nothing.
    auto const found = std::find_if(mains_.begin(), mains_.end(), [&](Main const& known) { return known.id == main; });
    if (found == mains_.end()) return;
    std::vector<Grant>& grants = found->grants;
    grants.erase(std::remove_if(grants.begin(), grants.end(), [&](Grant const& other) { return other.project == grant.project; }), grants.end());
    if (grants.size() >= MaximumGrants) grants.erase(grants.begin());
    grants.push_back(std::move(grant));
    Save();
}

} // namespace ppokit::distributed::worker
