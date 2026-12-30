// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "project_copy.hpp"

#include "ppokit/component/native_module.hpp"
#include "ppokit/environment/python_game.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ppokit::tools {

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;

/** @brief `path` made absolute and canonical, without a trailing separator. */
fs::path Canonical(fs::path const& path)
{
    fs::path result = fs::weakly_canonical(fs::absolute(path)).lexically_normal();
    return !result.has_filename() && result.has_parent_path() ? result.parent_path() : result;
}

/** @brief True when `path` lies in one of `folders` (Within). */
bool WithinAny(fs::path const& path, std::vector<fs::path> const& folders)
{
    return std::any_of(folders.begin(), folders.end(), [&](fs::path const& folder) { return Within(path, folder); });
}

/** @brief A folder or a file that a copy holds. */
struct TreeEntry final
{
    /** @brief Where it is, links resolved. */
    fs::path source;
    /** @brief Its place in the copy, relative to the folder copied. */
    fs::path relative;
    bool folder = false;
};

/**
 * @brief Lists what a copy of the folder `from` holds, each folder before its content, as
 *        regular files and folders: a symbolic link (or a junction) is listed as what it points
 *        to, never as a link, so that nothing written in the copy can reach the original.
 * @details A link to nothing is left out, with a note: an editor's lock file (`.#task.json`)
 * is one, and no run reads it (RequireNamedFiles refused the copy before if one did).
 * @param excluded Canonical folders left out, whatever path reaches them.
 * @param listing Canonical folders being listed, `from` last: a link to one of them, or to a
 *        folder above one, would copy it into itself.
 * @throws std::runtime_error for such a loop, or an entry that is neither a file nor a folder.
 */
void ListResolved(fs::path const& from, fs::path const& relative, std::vector<fs::path> const& excluded,
    std::vector<fs::path>& listing, std::vector<TreeEntry>& entries)
{
    for (fs::directory_entry const& entry : fs::directory_iterator(from))
    {
        fs::file_status const status = fs::status(entry.path());
        if (!fs::exists(status))
        {
            std::cout << "Note: " << entry.path().string() << " is a link to nothing; the copy leaves it out." << std::endl;
            continue;
        }
        fs::path const source = Canonical(entry.path());
        if (WithinAny(source, excluded)) continue;
        fs::path const place = relative / entry.path().filename();
        if (fs::is_regular_file(status))
        {
            entries.push_back({source, place, false});
        }
        else if (fs::is_directory(status))
        {
            auto const holds = [&](fs::path const& folder) { return Within(folder, source); };
            if (std::any_of(listing.begin(), listing.end(), holds))
            {
                throw std::runtime_error(entry.path().string() + " is a link back to a folder being copied (a loop): "
                    + "a copy of the project cannot hold it; remove the link or point it elsewhere");
            }
            entries.push_back({source, place, true});
            listing.push_back(source);
            ListResolved(source, place, excluded, listing, entries);
            listing.pop_back();
        }
        else
        {
            throw std::runtime_error(entry.path().string() + " is neither a file nor a folder: a copy of the project cannot hold it");
        }
    }
}

/** @brief Every file project.json names for its runs, normalized; one that climbs out of the project included. */
std::vector<NamedFile> EveryFileNamedBy(schema::Project const& project)
{
    std::vector<NamedFile> named;
    auto const add = [&named](char const* key, fs::path const& relative) {
        fs::path const normal = relative.lexically_normal();
        if (!normal.empty() && !normal.is_absolute()) named.push_back({key, normal});
    };
    for (auto const& [key, name] : {std::pair<char const*, std::string const*>{"libraries.environment",
                                        &project.environmentLibrary},
             {"libraries.network", &project.networkLibrary}})
    {
        for (fs::path const& file : schema::LocalLibraryFiles(project, *name)) add(key, file.lexically_relative(project.root));
    }
    add("settings", project.settings);
    add("learnerSettings", project.learnerSettings);
    add("externalCurriculum", project.externalCurriculum);
    return named;
}

/** @brief Whether `name` starts with `prefix`. */
bool StartsWith(std::string const& name, std::string_view prefix) noexcept
{
    return name.compare(0, prefix.size(), prefix) == 0;
}

/** @brief Whether a folder name is that of a build tree: `build`, `build-*`, `build_*` or `cmake-build-*`. */
bool IsBuildTreeName(std::string const& name) noexcept
{
    return name == "build" || StartsWith(name, "build-") || StartsWith(name, "build_") || StartsWith(name, "cmake-build-");
}

/**
 * @brief Whether an entry at the top of a project is a folder its copies leave out, unless
 *        project.json names a file in it: hidden (version control: .git, .svn, .hg; editors:
 *        .vs, .idea...) or a build tree (IsBuildTreeName). No run reads them otherwise, and a
 *        repository or a build tree can weigh gigabytes.
 */
bool LeftOutOfCopies(fs::directory_entry const& entry)
{
    std::error_code error;
    if (!entry.is_directory(error)) return false;
    std::string const name = entry.path().filename().string();
    return (!name.empty() && name.front() == '.') || IsBuildTreeName(name);
}

/**
 * @brief The folders a copy of the folder `root` into `target` leaves out, canonical: its
 *        checkpoints when it is a project, the copy itself, and the folders at its top
 *        LeftOutOfCopies names, but for those that hold a file of `named` (whatever path or link
 *        leads to it).
 */
std::vector<fs::path> LeftOut(fs::path const& root, std::optional<schema::Project> const& project, fs::path const& target,
    std::vector<NamedFile> const& named)
{
    std::vector<fs::path> needed;
    for (NamedFile const& file : named)
    {
        std::error_code missing;
        if (fs::exists(root / file.path, missing)) needed.push_back(Canonical(root / file.path));
    }
    std::vector<fs::path> excluded{Canonical(target)};
    if (project) excluded.push_back(Canonical(project->Checkpoints()));
    for (fs::directory_entry const& entry : fs::directory_iterator(root))
    {
        if (!LeftOutOfCopies(entry)) continue;
        fs::path const folder = Canonical(entry.path());
        auto const inside = [&folder](fs::path const& file) { return Within(file, folder); };
        if (std::none_of(needed.begin(), needed.end(), inside)) excluded.push_back(folder);
    }
    return excluded;
}

/** @brief The first link to nothing on the way from `root` to `root / relative`, that file included; empty when none. */
fs::path DanglingLinkOn(fs::path const& root, fs::path const& relative)
{
    fs::path walked = root;
    for (fs::path const& part : relative)
    {
        walked /= part;
        std::error_code error;
        if (fs::is_symlink(fs::symlink_status(walked, error)) && !fs::exists(walked, error)) return walked;
    }
    return {};
}

/**
 * @brief Refuses, before anything is copied, a copy that would lack a file project.json
 *        names: one reached through a link to nothing, or one in a folder the copy leaves out
 *        (`excluded`: the checkpoints folder).
 * @throws std::runtime_error naming the key of project.json.
 */
void RequireNamedFiles(fs::path const& root, std::vector<NamedFile> const& named, std::vector<fs::path> const& excluded)
{
    for (NamedFile const& file : named)
    {
        std::string const what = "project.json \"" + file.key + "\" names " + file.path.generic_string();
        fs::path const dangling = DanglingLinkOn(root, file.path);
        if (!dangling.empty())
        {
            throw std::runtime_error(what + ", but " + dangling.string() + " is a link to nothing: a copy of the "
                + "project cannot hold it; restore what it points to, or change the path");
        }
        std::error_code missing;
        if (fs::exists(root / file.path, missing) && WithinAny(root / file.path, excluded))
        {
            throw std::runtime_error(what + ", which lies in a folder every copy of the project leaves out (its "
                + "checkpoints): the runs could not read it; move it elsewhere in the project");
        }
    }
}

/**
 * @brief Refuses a throw-away copy of a project whose trainings or evaluations would write
 *        outside it: its checkpoints folder, training checkpoint, policies, journal and
 *        curriculum progress must all resolve inside the copy.
 * @details project.json names them relative to the project; one that climbs out with ".."
 * (or a root without drive on Windows) would write into whatever lies there from the copy,
 * the original project included.
 * @throws std::runtime_error naming the key of project.json.
 */
void RequireWritesInside(schema::Project const& copy)
{
    std::vector<std::pair<char const*, fs::path>> written{{"checkpoints.root", copy.Checkpoints()},
        {"checkpoints.training", copy.LatestCheckpoint()}, {"checkpoints.policy", copy.Policy()},
        {"checkpoints.training_policy", copy.TrainingPolicy()}, {"journal", copy.Journal()}};
    if (!copy.externalCurriculumProgress.empty())
    {
        written.emplace_back("externalCurriculumProgress", copy.root / copy.externalCurriculumProgress);
    }
    for (auto const& [key, path] : written)
    {
        if (!Within(path, copy.root))
        {
            throw std::runtime_error(std::string("project.json \"") + key + "\" leads outside the project ("
                + path.lexically_relative(copy.root).generic_string() + "): a copy of it would write outside "
                + "itself, into the original or the other runs; keep the files of a run inside the project folder");
        }
    }
}

/** @brief A path written in a file of the project or of a companion. */
struct Mention final
{
    /** @brief What names it: a JSON file, or a key of project.json. */
    std::string where;
    std::string value;
    /** @brief The "../..." value of the same JSON object: a game often names a folder there, then its files; empty without one. */
    std::string beside;
};

/** @brief Where a relative path leads, seen from the folder of a project. */
struct Destination final
{
    enum class Kind { Inside, Companion, Further, Absolute };
    Kind kind = Kind::Inside;
    /** @brief The name of the companion. */
    fs::path companion;
    /** @brief The path in the project (Inside) or in the companion; empty for the folder itself. */
    fs::path rest;
};

/** @brief @param value A path as a file of the project writes it. */
Destination LeadsTo(std::string const& value)
{
    fs::path const normal = fs::path(value).lexically_normal();
    if (normal.has_root_path()) return {Destination::Kind::Absolute, {}, normal};
    auto part = normal.begin();
    if (part == normal.end() || *part != "..") return {Destination::Kind::Inside, {}, normal};
    if (++part == normal.end() || part->empty() || *part == "..") return {Destination::Kind::Further, {}, normal};
    Destination companion{Destination::Kind::Companion, *part, {}};
    while (++part != normal.end()) companion.rest /= *part;
    return companion;
}

/** @brief Adds the strings of a JSON value to `mentions`. */
void AddMentions(Json const& value, std::string const& where, std::string const& beside, std::vector<Mention>& mentions)
{
    if (value.is_string())
    {
        std::string const& text = value.get_ref<std::string const&>();
        if (!text.empty()) mentions.push_back({where, text, beside == text ? std::string() : beside});
        return;
    }
    if (!value.is_structured()) return;
    std::string named;
    if (value.is_object())
    {
        for (Json const& item : value)
        {
            if (named.empty() && item.is_string() && StartsWith(item.get_ref<std::string const&>(), "../"))
                named = item.get<std::string>();
        }
    }
    for (Json const& item : value) AddMentions(item, where, named, mentions);
}

/** @brief What a copy holds of one folder: the project, or one of its companions. */
struct Member final
{
    /** @brief Its name in the folder of the copy. */
    fs::path name;
    /** @brief Where it is, links resolved. */
    fs::path root;
    /** @brief The folder is a project. */
    std::optional<schema::Project> project;
    std::vector<fs::path> excluded;
    std::vector<TreeEntry> entries;
    std::vector<Mention> mentions;
};

/** @brief Whether a file or a folder of this name usually holds passwords or keys, or a history that may: no other computer receives it. */
bool IsSecretName(std::string name)
{
    for (char& character : name)
        if (character >= 'A' && character <= 'Z') character = static_cast<char>(character - 'A' + 'a');
    for (std::string_view const whole : {".env", ".git", ".svn", ".hg", ".ssh", ".gnupg", ".aws", ".netrc", "_netrc", ".npmrc", ".pypirc", ".git-credentials"})
        if (name == whole) return true;
    for (std::string_view const start : {".env.", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"})
        if (StartsWith(name, start)) return true;
    for (std::string_view const end : {".pem", ".key", ".pfx", ".p12", ".ppk"})
        if (name.size() > end.size() && name.compare(name.size() - end.size(), end.size(), end) == 0) return true;
    return false;
}

/** @brief How a message calls a file of a member. */
std::string FileOf(Member const& member, fs::path const& relative)
{
    return (member.name / relative).generic_string();
}

/** @brief Reads the paths that the JSON files of the member and its project.json name. */
void ReadMentions(Member& member)
{
    if (member.project)
    {
        for (NamedFile const& file : EveryFileNamedBy(*member.project))
            member.mentions.push_back({FileOf(member, member.project->Manifest().filename()) + " (" + file.key + ")",
                file.path.generic_string(), {}});
    }
    for (TreeEntry const& entry : member.entries)
    {
        // project.json was read above: it also names the program and the checkpoints, which no copy takes.
        bool const manifest = member.project
            && (entry.relative == "project.json" || entry.relative == member.project->Manifest().filename());
        if (entry.folder || manifest || entry.source.extension() != ".json") continue;
        std::ifstream in(entry.source, std::ios::binary);
        Json const document = Json::parse(in, nullptr, false, true);
        // A file that does not read is for the run to refuse, if it reads it at all.
        if (!document.is_discarded()) AddMentions(document, FileOf(member, entry.relative), {}, member.mentions);
    }
}

/**
 * @brief Reads the project to copy.
 * @throws std::runtime_error when the copy could not hold a file it names (RequireNamedFiles), or a link loops.
 */
Member ReadProject(schema::Project const& source, fs::path const& target)
{
    Member member;
    member.root = Canonical(source.root);
    member.name = member.root.filename();
    member.project = source;
    std::vector<NamedFile> const named = FilesNamedBy(source);
    member.excluded = LeftOut(source.root, member.project, target, named);
    RequireNamedFiles(source.root, named, member.excluded);
    std::vector<fs::path> listing{member.root};
    ListResolved(member.root, {}, member.excluded, listing, member.entries);
    ReadMentions(member);
    return member;
}

/** @brief Reads the companion `name`, a folder or a file at `path`. */
Member ReadCompanion(fs::path const& name, fs::path const& path, fs::path const& target)
{
    Member member;
    member.name = name;
    member.root = Canonical(path);
    if (fs::is_regular_file(path))
    {
        member.entries.push_back({member.root, {}, false});
        return member;
    }
    if (fs::exists(path / "project.json")) member.project = schema::LoadProject(path);
    member.excluded = LeftOut(path, member.project, target,
        member.project ? FilesNamedBy(*member.project) : std::vector<NamedFile>{});
    // A build tree beside the project: only the files named in it (AddNamedFile).
    if (LeftOutOfCopies(fs::directory_entry(path))) member.excluded.push_back(member.root);
    else
    {
        std::vector<fs::path> listing{member.root};
        ListResolved(member.root, {}, member.excluded, listing, member.entries);
    }
    ReadMentions(member);
    return member;
}

/** @brief Adds to `member` a file or a folder of it that the copy would leave out, folders above it included. */
void AddNamedFile(Member& member, fs::path const& relative)
{
    std::error_code error;
    fs::path const source = Canonical(member.root / relative);
    // The checkpoints or a build tree as a whole: nobody reads all of it.
    bool const whole = std::find(member.excluded.begin(), member.excluded.end(), source) != member.excluded.end();
    if (!fs::exists(source, error) || whole || !WithinAny(source, member.excluded)) return;
    fs::path above;
    for (fs::path const& part : relative.parent_path())
    {
        above /= part;
        member.entries.push_back({Canonical(member.root / above), above, true});
    }
    bool const folder = fs::is_directory(source);
    member.entries.push_back({source, relative, folder});
    if (!folder) return;
    std::vector<fs::path> listing{source};
    ListResolved(source, relative, {}, listing, member.entries);
}

/** @brief The project and everything it reads beside it. */
class Collection final
{
public:
    Collection(schema::Project const& source, fs::path const& target, bool otherComputer)
        : target_(target), beside_(Canonical(source.root).parent_path())
    {
        members_.push_back(ReadProject(source, target));
        // The list grows while it is read: a companion may have its own.
        for (std::size_t index = 0; index < members_.size(); ++index)
        {
            AddCompanionsOf(index);
            if (otherComputer) RequireNoAbsolutePath(members_[index]);
        }
        // Once every member is known: the project may name a file in the checkpoints of a companion.
        for (std::size_t index = 0; !Alone() && index < members_.size(); ++index) AddNamedFilesOf(index);
        if (otherComputer)
            for (Member& member : members_) KeepSecretsHere(member);
    }

    bool Alone() const noexcept { return members_.size() == 1; }
    std::string const& Notes() const noexcept { return notes_; }
    fs::path const& ProjectName() const noexcept { return members_.front().name; }

    /** @brief Copies every member into `folder`: the project itself when it is alone, else each one under its name. */
    void CopyInto(fs::path const& folder) const
    {
        fs::create_directories(folder);
        for (Member const& member : members_)
        {
            fs::path const place = Alone() ? folder : folder / member.name;
            bool const file = member.entries.size() == 1 && member.entries.front().relative.empty();
            if (!file) fs::create_directory(place);
            for (TreeEntry const& entry : member.entries)
            {
                fs::path const to = file ? place : place / entry.relative;
                if (entry.folder) fs::create_directory(to);
                else fs::copy_file(entry.source, to, fs::copy_options::overwrite_existing);
            }
        }
    }

private:
    Member* Find(fs::path const& name)
    {
        // Two names of one folder are one companion, whatever their case where case does not count.
        auto const same = [&](Member const& member) {
            std::error_code error;
            return member.name == name || (fs::equivalent(member.root, beside_ / name, error) && !fs::is_symlink(beside_ / name, error));
        };
        auto const found = std::find_if(members_.begin(), members_.end(), same);
        return found == members_.end() ? nullptr : &*found;
    }

    /** @brief Where a path into a companion leads. */
    fs::path PathOf(Destination const& to) const
    {
        // A companion that is a file has nothing below it, not even an empty name.
        fs::path const companion = beside_ / to.companion;
        return to.rest.empty() ? companion : companion / to.rest;
    }

    void AddCompanionsOf(std::size_t index)
    {
        std::optional<std::vector<std::string>> const declared =
            members_[index].project ? members_[index].project->companions : std::nullopt;
        std::string const manifest = members_[index].project
            ? FileOf(members_[index], members_[index].project->Manifest().filename()) : std::string();
        if (declared)
        {
            for (std::string const& value : *declared)
            {
                if (!fs::exists(beside_ / LeadsTo(value).companion))
                    throw std::runtime_error(manifest + ": \"companions\" names " + value + ", which does not exist: put it beside "
                        + "the project, or take it out of the list");
                AddCompanion(index, manifest, value, true);
            }
            return;
        }
        std::vector<Mention> const mentions = members_[index].mentions;
        for (Mention const& mention : mentions)
        {
            Destination const to = LeadsTo(mention.value);
            std::error_code error;
            if (to.kind == Destination::Kind::Companion && fs::exists(PathOf(to), error))
                AddCompanion(index, mention.where, mention.value, false);
            else if (to.kind == Destination::Kind::Further && fs::exists(members_[index].root / to.rest, error))
                throw std::runtime_error(mention.where + " reads " + mention.value + ", further than the folders beside the "
                    + "project: a copy of the project cannot hold it. Put it inside the project or beside it, and change that path");
        }
    }

    void AddCompanion(std::size_t index, std::string const& where, std::string const& value, bool declared)
    {
        fs::path const name = LeadsTo(value).companion;
        if (Find(name) != nullptr) return;
        // Seen from a link, ".." is the folder that holds what the link points to.
        if (members_[index].root.parent_path() != beside_)
            throw std::runtime_error(where + " reads " + value + ", but " + members_[index].name.string()
                + " is a link to a folder elsewhere: put that folder itself beside the project");
        members_.push_back(ReadCompanion(name, beside_ / name, target_));
        if (declared) return;
        std::string const folder = "../" + name.generic_string();
        notes_ += "Note: " + where + " reads " + folder + ", beside the project: the copy holds it too. To say it in "
            + "project.json: \"companions\": [\"" + folder + "\"]\n";
    }

    void AddNamedFilesOf(std::size_t index)
    {
        // The policy of a companion is what another project usually wants of it.
        if (index > 0 && members_[index].project)
        {
            schema::Project const& project = *members_[index].project;
            for (fs::path const& policy : {project.Policy(), project.TrainingPolicy()})
                AddNamedFile(members_[index], policy.lexically_relative(project.root));
            for (NamedFile const& file : FilesNamedBy(project)) AddNamedFile(members_[index], file.path);
        }
        std::vector<Mention> const mentions = members_[index].mentions;
        for (Mention const& mention : mentions)
        {
            Destination const to = LeadsTo(mention.value);
            if (to.kind == Destination::Kind::Companion && !to.rest.empty()) AddNamedFileOfMember(mention, to);
            // A name without its folder: the file may be in any companion.
            if (to.kind == Destination::Kind::Inside)
            {
                for (std::size_t other = 1; other < members_.size(); ++other) AddNamedFile(members_[other], to.rest);
                NoteMissing(members_[index], mention, to.rest);
            }
        }
    }

    void AddNamedFileOfMember(Mention const& mention, Destination const& to)
    {
        Member* const member = Find(to.companion);
        if (member == nullptr) return;
        std::error_code error;
        if (member == &members_.front() && fs::exists(member->root / to.rest, error)
            && WithinAny(member->root / to.rest, member->excluded))
            throw std::runtime_error(mention.where + " reads " + mention.value + ", which lies in a folder every copy of the "
                + "project leaves out (its checkpoints or a build tree): move it elsewhere in the project");
        AddNamedFile(*member, to.rest);
    }

    /** @brief Says that a file named beside a companion project, in the checkpoints of that one, does not exist. */
    void NoteMissing(Member const& member, Mention const& mention, fs::path const& relative)
    {
        Destination const beside = LeadsTo(mention.beside);
        Member const* const companion = beside.kind == Destination::Kind::Companion ? Find(beside.companion) : nullptr;
        std::error_code error;
        if (companion == nullptr || !companion->project || !relative.has_parent_path()
            || fs::exists(companion->root / relative, error) || fs::exists(member.root / relative, error)
            || !Within(companion->root / relative, companion->project->Checkpoints()))
            return;
        notes_ += "Note: " + mention.where + " names " + mention.value + ", which " + mention.beside
            + " does not hold: train that project first if the game needs it.\n";
    }

    /** @brief Leaves out what IsSecretName tells, with a note for each file or folder. */
    void KeepSecretsHere(Member& member)
    {
        auto const secret = [&](TreeEntry const& entry) {
            // The folder of the project itself may have any name.
            fs::path const place = entry.relative.empty() ? member.name : entry.relative;
            if (!MayBeSecret(place)) return false;
            if (IsSecretName(place.filename().u8string()))
                notes_ += "Note: " + FileOf(member, entry.relative) + " may hold a secret: it is not sent to another computer.\n";
            return true;
        };
        member.entries.erase(std::remove_if(member.entries.begin(), member.entries.end(), secret), member.entries.end());
    }

    static void RequireNoAbsolutePath(Member const& member)
    {
        for (Mention const& mention : member.mentions)
        {
            Destination const to = LeadsTo(mention.value);
            std::error_code error;
            if (to.kind == Destination::Kind::Absolute && to.rest.has_filename() && fs::exists(to.rest, error))
                throw std::runtime_error(mention.where + " reads " + mention.value + ", an absolute path: another computer does "
                    + "not have it. Put it inside the project or beside it, and name it from the folder of the project");
        }
    }

    fs::path target_;
    /** @brief The folder that holds the project and its companions. */
    fs::path beside_;
    std::vector<Member> members_;
    std::string notes_;
};

/** @brief Puts beside `packed`'s project.json the libraries that `source` finds outside it, which another computer may not have. */
void AddLibrariesFoundElsewhere(schema::Project const& source, PackedProject const& packed)
{
    for (std::string const& name : {source.environmentLibrary, source.networkLibrary})
    {
        if (name.empty() || fs::path(name).has_parent_path() || !schema::FindLibrary(source, name, {}).empty()) continue;
        fs::path const found = schema::FindLibrary(source, name, component::KnownNativeModules());
        if (found.empty()) continue;
        fs::path place = packed.loaded.root / name;
        if (!place.has_extension()) place += found.extension();
        fs::copy_file(found, place, fs::copy_options::overwrite_existing);
    }
}

PackedProject Copy(fs::path const& project, fs::path const& target, bool otherComputer)
{
    schema::Project const source = schema::LoadProject(project);
    Collection const collection(source, target, otherComputer);
    collection.CopyInto(target);
    PackedProject packed{target, collection.Alone() ? fs::path(".") : collection.ProjectName(), {}, collection.Notes()};
    fs::path const root = collection.Alone() ? target : target / packed.project;
    packed.loaded = schema::LoadProject(source.manifestName.empty() ? root : root / source.manifestName);
    RequireWritesInside(packed.loaded);
    // A copy leaves the .venv of the project out: its game still runs with that Python.
    if (environment::IsPythonGame(source.environmentLibrary))
    {
        fs::path const python = environment::FindPython(source.root);
        if (!python.empty()) environment::UsePython(python);
    }
    return packed;
}

} // namespace

bool MayBeSecret(fs::path const& relative)
{
    return std::any_of(relative.begin(), relative.end(), [](fs::path const& part) { return IsSecretName(part.u8string()); });
}

bool Within(fs::path const& path, fs::path const& folder)
{
    fs::path const inner = Canonical(path);
    fs::path const outer = Canonical(folder);
    auto const [end, unused] = std::mismatch(outer.begin(), outer.end(), inner.begin(), inner.end());
    (void)unused;
    return end == outer.end();
}

std::vector<NamedFile> FilesNamedBy(schema::Project const& project)
{
    std::vector<NamedFile> named = EveryFileNamedBy(project);
    named.erase(std::remove_if(named.begin(), named.end(), [](NamedFile const& file) { return *file.path.begin() == ".."; }),
        named.end());
    return named;
}

PackedProject CopyProject(fs::path const& project, fs::path const& target)
{
    return Copy(project, target, false);
}

PackedProject PackProject(fs::path const& project, fs::path const& folder)
{
    PackedProject packed = Copy(project, folder, true);
    AddLibrariesFoundElsewhere(schema::LoadProject(project), packed);
    return packed;
}

fs::path ProjectIn(fs::path const& copy, fs::path const& project)
{
    std::error_code error;
    if (fs::exists(copy / "project.json", error)) return copy;
    fs::path const folder = fs::is_regular_file(project, error) ? Canonical(project).parent_path() : Canonical(project);
    fs::path const inside = copy / folder.filename();
    return fs::is_directory(inside, error) ? inside : copy;
}

} // namespace ppokit::tools
