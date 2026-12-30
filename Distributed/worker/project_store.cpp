// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/project_store.cpp
 * @brief Receiving, verifying, keeping and removing projects.
 */
#include "worker/project_store.hpp"

#include "ppokit/artifacts/atomic_file.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <system_error>

namespace ppokit::distributed::worker {

namespace fs = std::filesystem;

namespace {

/** @brief Beside `files/`: who sent it, its name, its manifest. Its date is the last use of the project. */
constexpr char Card[] = "project";
constexpr char Aside[] = ".new";
constexpr std::uint32_t CardFormat = 1;

std::string HexOf(protocol::ManifestFile const& file) { return protocol::Hex(file.digest); }

/** @brief Whether `folder` holds the files of `manifest`, and nothing else: no other file, no link, no changed byte. */
bool Holds(fs::path const& folder, protocol::Manifest const& manifest)
{
    std::map<std::string, protocol::ManifestFile const*> expected;
    for (protocol::ManifestFile const& file : manifest.files) expected[file.path] = &file;
    std::error_code error;
    fs::recursive_directory_iterator entries(folder, error);
    if (error) return false;
    std::size_t found = 0;
    for (fs::directory_entry const& entry : entries)
    {
        fs::file_type const type = entry.symlink_status().type();
        if (type == fs::file_type::directory) continue;
        auto const known = expected.find(entry.path().lexically_relative(folder).generic_u8string());
        if (type != fs::file_type::regular || known == expected.end() || entry.file_size() != known->second->size) return false;
        if (artifacts::Sha256OfFile(entry.path()) != HexOf(*known->second)) return false;
        ++found;
    }
    return found == expected.size();
}

void Place(fs::path const& from, fs::path const& to, bool executable)
{
    fs::create_directories(to.parent_path());
    if (from != to) fs::copy_file(from, to);
    auto permissions = fs::perms::owner_read | fs::perms::owner_write;
    if (executable) permissions |= fs::perms::owner_exec;
    fs::permissions(to, permissions);
}

} // namespace

/** @brief A project of the store. */
struct ProjectStore::Entry final
{
    std::string key;
    protocol::Identity main{};
    std::string name;
    protocol::Manifest manifest;
    std::uint64_t bytes = 0;
    fs::file_time_type used;
};

ProjectStore::ProjectStore(fs::path folder, StoreLimits limits) : folder_(std::move(folder)), limits_(limits) {}

std::vector<ProjectStore::Entry> ProjectStore::Entries() const
{
    std::vector<Entry> entries;
    std::error_code error;
    for (fs::directory_entry const& folder : fs::directory_iterator(folder_, error))
    {
        if (folder.path().extension() == Aside) continue;
        fs::path const card = folder.path() / Card;
        std::ifstream stream(card, std::ios::binary);
        if (!stream) continue;
        Bytes const bytes{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
        try
        {
            protocol::WireReader reader(bytes);
            if (reader.Number<std::uint32_t>() != CardFormat) continue;
            Entry entry;
            entry.key = folder.path().filename().u8string();
            std::copy_n(reader.Raw(entry.main.size()), entry.main.size(), entry.main.begin());
            entry.name = reader.Text(4096);
            entry.manifest = protocol::ReadManifest(reader);
            for (protocol::ManifestFile const& file : entry.manifest.files) entry.bytes += file.size;
            entry.used = fs::last_write_time(card);
            entries.push_back(std::move(entry));
        }
        catch (protocol::MalformedMessage const&) {}
    }
    std::sort(entries.begin(), entries.end(), [](Entry const& a, Entry const& b) { return a.used > b.used; });
    return entries;
}

ProjectStore::Arrival::~Arrival()
{
    if (aside_.empty()) return;
    file_.close();
    std::error_code ignored;
    fs::remove_all(aside_, ignored);
}

std::unique_ptr<ProjectStore::Arrival> ProjectStore::Begin(protocol::Identity const& main, std::string const& name, protocol::Manifest const& manifest)
{
    protocol::CheckManifest(manifest, limits_.project);
    protocol::WireWriter card;
    card.Number(CardFormat).Raw(main.data(), main.size()).Text(name);
    protocol::Write(card, manifest);
    Bytes const bytes = card.Take();
    std::string const key = artifacts::Sha256Hex({reinterpret_cast<char const*>(bytes.data()), bytes.size()}).substr(0, 32);
    // make_unique has no access to the constructor.
    std::unique_ptr<Arrival> arrival(new Arrival(key, manifest));
    if (fs::exists(folder_ / key / Card) && Holds(Files(key), manifest)) return arrival;

    std::uint64_t total = 0;
    for (protocol::ManifestFile const& file : manifest.files) total += file.size;
    fs::create_directories(folder_);
    if (total + limits_.freeBytes > fs::space(folder_).available)
        throw StoreFull("there is no room on its disk for a project of " + std::to_string((total >> 20U) + 1) + " MiB");
    fs::path const aside = folder_ / (key + Aside);
    fs::remove_all(aside);
    arrival->aside_ = aside;
    fs::create_directories(aside / "files");
    std::ofstream stream(aside / Card, std::ios::binary);
    stream.write(reinterpret_cast<char const*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    stream.close();
    if (!stream) throw StoreFull("its disk cannot be written");

    std::map<std::string, fs::path> here;
    for (Entry const& entry : Entries())
        if (entry.main == main)
            for (protocol::ManifestFile const& file : entry.manifest.files) here.emplace(HexOf(file), Files(entry.key) / fs::u8path(file.path));
    std::map<std::string, bool> asked;
    for (std::uint32_t index = 0; index < manifest.files.size(); ++index)
    {
        protocol::ManifestFile const& file = manifest.files[index];
        std::string const digest = HexOf(file);
        auto const known = here.find(digest);
        std::error_code error;
        if (known != here.end() && fs::symlink_status(known->second, error).type() == fs::file_type::regular && artifacts::Sha256OfFile(known->second) == digest)
            Place(known->second, aside / "files" / fs::u8path(file.path), file.executable);
        // The same contents under two names come once.
        else if (asked.emplace(digest, true).second) arrival->missing_.push_back(index);
    }
    return arrival;
}

void ProjectStore::Arrival::Take(protocol::FilePart const& part)
{
    if (Complete() || part.file != missing_[next_] || part.offset != offset_) throw DamagedProject("the files do not arrive in the order they were asked");
    protocol::ManifestFile const& file = manifest_.files[part.file];
    if (part.size > file.size - offset_) throw DamagedProject("'" + file.path + "' is longer than announced");
    if (part.size == 0 && file.size != 0) throw DamagedProject("'" + file.path + "' arrives in empty parts");
    fs::path const path = aside_ / "files" / fs::u8path(file.path);
    if (offset_ == 0)
    {
        fs::create_directories(path.parent_path());
        // The names that this disk takes for one are its own affair: capitals, accents, and links put there meanwhile.
        if (fs::exists(fs::symlink_status(path))) throw DamagedProject("'" + file.path + "' has the same name as another file on its disk");
        file_ = std::ofstream(path, std::ios::binary);
        digest_ = artifacts::Sha256();
    }
    file_.write(reinterpret_cast<char const*>(part.bytes), static_cast<std::streamsize>(part.size));
    digest_.Update(part.bytes, part.size);
    offset_ += part.size;
    if (!file_) throw StoreFull("its disk cannot be written");
    if (offset_ < file.size) return;

    file_.close();
    if (!file_) throw StoreFull("its disk cannot be written");
    if (digest_.HexDigest() != HexOf(file)) throw DamagedProject("'" + file.path + "' did not arrive as announced: it changed while it was sent, or was damaged");
    Place(path, path, file.executable);
    offset_ = 0;
    ++next_;
}

fs::path ProjectStore::Arrived(Arrival const& arrival) const
{
    if (!arrival.Complete()) throw DamagedProject("files are missing");
    if (arrival.aside_.empty()) return Files(arrival.key_);
    fs::path files = arrival.aside_ / "files";
    std::map<std::string, fs::path> arrived;
    for (std::uint32_t const index : arrival.missing_)
        arrived.emplace(HexOf(arrival.manifest_.files[index]), files / fs::u8path(arrival.manifest_.files[index].path));
    for (protocol::ManifestFile const& file : arrival.manifest_.files)
    {
        fs::path const path = files / fs::u8path(file.path);
        if (!fs::exists(path)) Place(arrived.at(HexOf(file)), path, file.executable);
    }
    return files;
}

std::string ProjectStore::Finish(std::unique_ptr<Arrival> arrival)
{
    Arrived(*arrival);
    std::string const key = arrival->key_;
    if (!arrival->aside_.empty())
    {
        fs::remove_all(folder_ / key);
        artifacts::RenameWhileHeld(arrival->aside_, folder_ / key);
        arrival->aside_.clear();
    }
    fs::last_write_time(folder_ / key / Card, fs::file_time_type::clock::now());
    Prune(key);
    return key;
}

fs::path ProjectStore::Work(std::string const& key) const
{
    fs::path const work = folder_ / key / "work";
    fs::create_directories(work);
    return work;
}

void ProjectStore::Prune(std::string const& kept)
{
    std::error_code ignored;
    std::uint64_t total = 0;
    std::map<std::pair<protocol::Identity, std::string>, std::size_t> versions;
    for (Entry const& entry : Entries())
    {
        total += entry.bytes;
        bool const old = ++versions[{entry.main, entry.name}] > limits_.versions || total > limits_.totalBytes;
        if (!old || entry.key == kept) continue;
        total -= entry.bytes;
        // One that is still open on Windows goes the next time.
        fs::remove_all(folder_ / entry.key, ignored);
    }
    // What a program killed in the middle of an arrival left.
    for (fs::directory_entry const& entry : fs::directory_iterator(folder_, ignored))
        if (entry.path().extension() == Aside) fs::remove_all(entry.path(), ignored);
}

} // namespace ppokit::distributed::worker
