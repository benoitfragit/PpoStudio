// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/folder_transfer.cpp
 * @brief The files of a folder in messages, and back.
 */
#include "ppokit/distributed/folder_transfer.hpp"

#include "coordinator/project_files.hpp"
#include "host/program_files.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "protocol/messages.hpp"

#include <algorithm>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace ppokit::distributed {

namespace fs = std::filesystem;

struct KnownFiles::State final
{
    fs::path folder;
    /** @brief Relative to the folder; several files may have the same contents. */
    std::multimap<std::array<std::uint8_t, 32>, std::string> files;
};

KnownFiles::KnownFiles(fs::path const& folder)
{
    auto state = std::make_unique<State>();
    state->folder = folder;
    for (protocol::ManifestFile const& file : coordinator::ListFiles(folder).files) state->files.emplace(file.digest, file.path);
    state_ = std::move(state);
}

KnownFiles::~KnownFiles() = default;

struct FolderSender::State final
{
    fs::path folder;
    protocol::Manifest manifest;
    /** @brief The files whose contents are sent, in the order of the list. */
    std::vector<std::uint32_t> sent;
    bool listed = false;
    std::size_t next = 0;
    std::uint64_t offset = 0;
    std::ifstream file;
    std::vector<std::uint8_t> buffer;
};

FolderSender::FolderSender(fs::path folder, KnownFiles const& known, std::function<bool(fs::path const&)> const& leftOut)
    : state_(std::make_unique<State>())
{
    state_->folder = std::move(folder);
    state_->manifest = coordinator::ListFiles(state_->folder);
    std::vector<protocol::ManifestFile>& files = state_->manifest.files;
    if (leftOut)
        files.erase(std::remove_if(files.begin(), files.end(), [&](protocol::ManifestFile const& file) { return leftOut(fs::u8path(file.path)); }), files.end());
    for (std::uint32_t index = 0; index < state_->manifest.files.size(); ++index)
        if (known.state_->files.count(state_->manifest.files[index].digest) == 0) state_->sent.push_back(index);
}

FolderSender::~FolderSender() = default;

std::optional<Bytes> FolderSender::Next()
{
    State& state = *state_;
    if (!state.listed)
    {
        state.listed = true;
        protocol::WireWriter writer;
        protocol::Write(writer, state.manifest);
        return writer.Take();
    }
    if (state.next == state.sent.size()) return std::nullopt;
    std::uint32_t const index = state.sent[state.next];
    protocol::ManifestFile const& file = state.manifest.files[index];
    if (state.offset == 0) state.file = std::ifstream(state.folder / fs::u8path(file.path), std::ios::binary);
    state.buffer.resize(static_cast<std::size_t>(std::min<std::uint64_t>(protocol::MaximumFilePart, file.size - state.offset)));
    if (!state.buffer.empty()) state.file.read(reinterpret_cast<char*>(state.buffer.data()), static_cast<std::streamsize>(state.buffer.size()));
    if (!state.file) throw std::runtime_error("'" + file.path + "' changed, or cannot be read, while it is sent");
    Bytes message = protocol::Encode(protocol::FilePart{index, state.offset, state.buffer.data(), state.buffer.size()});
    state.offset += state.buffer.size();
    if (state.offset == file.size)
    {
        state.file.close();
        state.offset = 0;
        ++state.next;
    }
    return message;
}

struct FolderReceiver::State final
{
    fs::path folder;
    fs::path aside;
    KnownFiles::State const& known;
    bool listed = false;
    protocol::Manifest manifest;
    /** @brief The files whose contents are sent. */
    std::vector<std::uint32_t> awaited;
    std::size_t next = 0;
    std::uint64_t offset = 0;
    std::ofstream file;
    artifacts::Sha256 digest;

    fs::path PathOf(protocol::ManifestFile const& entry) const { return aside / fs::u8path(entry.path); }

    /** @brief Whether the project that was offered has this file there: at `path`, in whatever folder a trial keeps its copy. */
    bool IsOfTheProject(protocol::ManifestFile const& entry) const
    {
        auto const [first, last] = known.files.equal_range(entry.digest);
        return std::any_of(first, last, [&](auto const& file) {
            std::string const& path = file.second;
            return entry.path == path || (entry.path.size() > path.size() && entry.path.compare(entry.path.size() - path.size(), path.size(), path) == 0
                && entry.path[entry.path.size() - path.size() - 1] == '/');
        });
    }

    /**
     * @brief Whether it says which libraries are loaded, or where a run writes: project.json and network.json, which no trial changes.
     * A path in them may lead anywhere on this computer, or to a share of another one.
     */
    static bool NamesPrograms(protocol::ManifestFile const& entry)
    {
        std::string name = entry.path.substr(entry.path.rfind('/') + 1);
        for (char& character : name)
            if (character >= 'A' && character <= 'Z') character = static_cast<char>(character - 'A' + 'a');
        return name == "project.json" || name == "network.json";
    }

    /** @brief A folder brings results: the only programs in it are those of the project, that the user of this computer knows. */
    void RequireNoOtherProgram(protocol::ManifestFile const& entry) const
    {
        if (IsOfTheProject(entry) || (!NamesPrograms(entry) && host::IsData(PathOf(entry), entry.executable))) return;
        throw std::runtime_error("'" + entry.path + "' may be a program or name one, which the project does not have: it is refused");
    }

    static void SetExecutable(fs::path const& path, bool executable)
    {
        auto permissions = fs::perms::owner_read | fs::perms::owner_write;
        if (executable) permissions |= fs::perms::owner_exec;
        fs::permissions(path, permissions);
    }

    void List(Bytes const& message)
    {
        protocol::WireReader reader(message);
        manifest = protocol::ReadManifest(reader);
        reader.End();
        protocol::CheckManifest(manifest, {});
        fs::remove_all(aside);
        fs::create_directories(aside);
        for (std::uint32_t index = 0; index < manifest.files.size(); ++index)
        {
            protocol::ManifestFile const& entry = manifest.files[index];
            auto const here = known.files.find(entry.digest);
            if (here == known.files.end())
            {
                awaited.push_back(index);
                continue;
            }
            fs::path const path = PathOf(entry);
            fs::create_directories(path.parent_path());
            fs::copy_file(known.folder / fs::u8path(here->second), path);
            RequireNoOtherProgram(entry);
            SetExecutable(path, entry.executable);
        }
        listed = true;
    }

    void Add(Bytes const& message)
    {
        protocol::FilePart const part = protocol::DecodeFilePart(message);
        if (next == awaited.size() || part.file != awaited[next] || part.offset != offset) throw std::runtime_error("the files of a folder do not arrive in their order");
        protocol::ManifestFile const& entry = manifest.files[part.file];
        if (part.size > entry.size - offset || (part.size == 0 && entry.size != 0)) throw std::runtime_error("'" + entry.path + "' has not the size announced");
        fs::path const path = PathOf(entry);
        if (offset == 0)
        {
            fs::create_directories(path.parent_path());
            file = std::ofstream(path, std::ios::binary);
            digest = artifacts::Sha256();
        }
        file.write(reinterpret_cast<char const*>(part.bytes), static_cast<std::streamsize>(part.size));
        digest.Update(part.bytes, part.size);
        offset += part.size;
        if (offset == entry.size) file.close();
        if (!file) throw std::runtime_error("'" + path.u8string() + "' cannot be written: is the disk full?");
        if (offset < entry.size) return;
        if (digest.HexDigest() != protocol::Hex(entry.digest)) throw std::runtime_error("'" + entry.path + "' did not arrive as announced");
        RequireNoOtherProgram(entry);
        SetExecutable(path, entry.executable);
        offset = 0;
        ++next;
    }
};

FolderReceiver::FolderReceiver(fs::path folder, KnownFiles const& known) : state_(new State{folder, {}, *known.state_})
{
    state_->aside = folder;
    state_->aside += ".arriving";
}

FolderReceiver::~FolderReceiver()
{
    state_->file.close();
    std::error_code ignored;
    fs::remove_all(state_->aside, ignored);
}

bool FolderReceiver::Take(Bytes const& message)
{
    State& state = *state_;
    if (!state.listed) state.List(message);
    else state.Add(message);
    if (state.next != state.awaited.size()) return false;
    fs::remove_all(state.folder);
    fs::create_directories(state.folder.parent_path());
    artifacts::RenameWhileHeld(state.aside, state.folder);
    return true;
}

} // namespace ppokit::distributed
