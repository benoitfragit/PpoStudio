// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Tools/tests/run/project_copy_tests.cpp
 * @brief The copies of a project that reads folders beside its own (Tools/run/project_copy.hpp).
 */
#include "project_copy.hpp"

#include "ppokit/component/native_module.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (condition) return;
    std::cerr << "FAILED: " << description << '\n';
    ++failures;
}

bool Contains(std::string const& text, std::string const& part)
{
    return text.find(part) != std::string::npos;
}

void Write(fs::path const& file, std::string const& text)
{
    fs::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << text;
}

/** @brief What `call` throws; empty when it does not. */
std::string FailureOf(std::function<void()> const& call)
{
    try
    {
        call();
    }
    catch (std::exception const& failure)
    {
        return failure.what();
    }
    return {};
}

/** @brief Every file below `folder` and its content. */
std::map<std::string, std::string> FilesOf(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::recursive_directory_iterator(folder))
    {
        if (!entry.is_regular_file()) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        files[entry.path().lexically_relative(folder).generic_string()] =
            std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    return files;
}

/**
 * @brief Two projects side by side, as a mission and the pilot that flies it: the mission names
 *        the pilot and a policy in its checkpoints, the pilot names the mission back.
 */
fs::path MakePair(fs::path const& folder)
{
    Write(folder / "Mission" / "project.json", R"({"schema": "ppokit.project/1", "name": "Mission"})");
    Write(folder / "Mission" / "config" / "control.json",
        R"({"pilot": {"kind": "neural", "project": "../Pilot", "policy": "checkpoints/latest/policy.ppokit"}})");
    Write(folder / "Mission" / "checkpoints" / "latest.ppokit", "the training of the mission");
    Write(folder / "Pilot" / "project.json", R"({"schema": "ppokit.project/1", "name": "Pilot",
        "checkpoints": {"training": "checkpoints/latest/training.ppokit", "policy": "checkpoints/latest/policy.ppokit"}})");
    Write(folder / "Pilot" / "config" / "pilot.json", R"({"game": "../Mission", "table": "../tables.json"})");
    Write(folder / "Pilot" / "checkpoints" / "latest" / "policy.ppokit", "the policy");
    Write(folder / "Pilot" / "checkpoints" / "latest" / "training.ppokit", "heavy");
    Write(folder / "Pilot" / "checkpoints" / "best" / "old.ppokit", "heavy");
    Write(folder / "Pilot" / "build" / "objects.o", "heavy");
    Write(folder / "tables.json", R"([1, 2, 3])");
    Write(folder / "Unrelated" / "notes.txt", "nobody names it");
    return folder / "Mission";
}

/** @brief A project that reads nothing beside it keeps the layout it always had, and says nothing. */
void AProjectAloneIsCopiedAsItIs(fs::path const& root)
{
    fs::path const project = root / "alone" / "Game";
    Write(project / "project.json", R"({"schema": "ppokit.project/1", "name": "Game"})");
    Write(project / "eval" / "smoke.json", R"({"note": "../nothing-there", "folder": "eval"})");
    tools::PackedProject const copy = tools::CopyProject(project, root / "alone-copy");
    Check(copy.project == "." && copy.loaded.root == copy.folder && copy.notes.empty() && FilesOf(copy.folder) == FilesOf(project),
        "a project alone is copied into the folder itself");
    Check(tools::ProjectIn(copy.folder, project) == copy.folder, "a project alone is found in its copy");
}

/** @brief The folders beside the project come with it, also through one another, and the copy needs nothing else. */
void CompanionsComeAlong(fs::path const& root)
{
    fs::path const project = MakePair(root / "pair");
    auto const before = FilesOf(root / "pair");
    tools::PackedProject const copy = tools::CopyProject(project, root / "pair-copy");
    std::map<std::string, std::string> expected = before;
    for (char const* const leftOut : {"Mission/checkpoints/latest.ppokit", "Pilot/checkpoints/latest/training.ppokit",
             "Pilot/checkpoints/best/old.ppokit", "Pilot/build/objects.o", "Unrelated/notes.txt"})
        expected.erase(leftOut);
    Check(FilesOf(copy.folder) == expected, "the copy holds the project, its companions and the policy they name, nothing heavy");
    Check(copy.project == "Mission" && copy.loaded.root == copy.folder / "Mission"
            && tools::ProjectIn(copy.folder, project) == copy.loaded.root,
        "the project keeps the name its companions know it by");
    Check(Contains(copy.notes, "Mission/config/control.json reads ../Pilot") && Contains(copy.notes, "\"companions\": [\"../Pilot\"]")
            && Contains(copy.notes, "Pilot/config/pilot.json reads ../tables.json"),
        "each companion that was found is named, with the line that declares it: " + copy.notes);
    // The runs of a sweep copy the snapshot, each into its own folder.
    tools::PackedProject const first = tools::CopyProject(copy.loaded.root, root / "run1" / "project");
    tools::PackedProject const second = tools::CopyProject(copy.loaded.root, root / "run2" / "project");
    Write(first.loaded.root / ".." / "Pilot" / "written.txt", "by a run");
    Check(FilesOf(second.folder) == expected && FilesOf(copy.folder) == expected && FilesOf(root / "pair") == before,
        "what a run writes beside its project reaches no other copy, nor the original");
    fs::rename(root / "pair", root / "pair-moved");
    Check(FilesOf(tools::CopyProject(copy.loaded.root, root / "copy-of-copy").folder) == expected,
        "a copy needs nothing of the original");
}

/** @brief What project.json declares is taken as it is said. */
void DeclaredCompanionsAreTheOnes(fs::path const& root)
{
    fs::path const project = MakePair(root / "declared");
    Write(project / "project.json",
        R"({"schema": "ppokit.project/1", "name": "Mission", "companions": ["../Pilot", "../Unrelated", "../tables.json"]})");
    tools::PackedProject const copy = tools::CopyProject(project, root / "declared-copy");
    Check(copy.notes.empty() && fs::exists(copy.folder / "Unrelated" / "notes.txt") && fs::exists(copy.folder / "tables.json")
            && fs::exists(copy.folder / "Pilot" / "checkpoints" / "latest" / "policy.ppokit"),
        "the declared folders are copied without a word: " + copy.notes);
    Write(project / "project.json", R"({"schema": "ppokit.project/1", "name": "Mission", "companions": []})");
    Check(tools::CopyProject(project, root / "declared-none").project == ".", "an empty list says that there is none");
    Write(project / "project.json", R"({"schema": "ppokit.project/1", "name": "Mission", "companions": ["../Gone"]})");
    std::string const missing = FailureOf([&] { (void)tools::CopyProject(project, root / "declared-gone"); });
    Check(Contains(missing, "../Gone") && Contains(missing, "does not exist") && !fs::exists(root / "declared-gone"),
        "a declared folder that is not there is named: " + missing);
}

/** @brief A copy never goes further than the folders beside the project, and says which file asked for it. */
void NothingFurtherIsCopied(fs::path const& root)
{
    fs::path const project = MakePair(root / "far" / "projects");
    Write(root / "far" / "shared" / "table.json", "{}");
    Write(project / "config" / "far.json", R"({"table": "../../shared/table.json"})");
    std::string const further = FailureOf([&] { (void)tools::CopyProject(project, root / "far-copy"); });
    Check(Contains(further, "Mission/config/far.json reads ../../shared/table.json") && Contains(further, "beside it")
            && !fs::exists(root / "far-copy"),
        "a path that climbs higher is refused before anything is copied: " + further);
    Write(project / "config" / "far.json", R"({"table": ")" + (root / "far" / "shared" / "table.json").generic_string() + "\"}");
    Check(FailureOf([&] { (void)tools::CopyProject(project, root / "absolute-copy"); }).empty(),
        "an absolute path still leads to its file from a copy on this computer");
    std::string const absolute = FailureOf([&] { (void)tools::PackProject(project, root / "absolute-pack"); });
    Check(Contains(absolute, "Mission/config/far.json") && Contains(absolute, "another computer") && !fs::exists(root / "absolute-pack"),
        "a project for another computer names no absolute path: " + absolute);
    fs::remove(project / "config" / "far.json");
    tools::PackedProject const packed = tools::PackProject(project, root / "pack");
    Check(packed.folder == root / "pack" && packed.project == "Mission" && fs::exists(root / "pack" / "Pilot" / "project.json"),
        "a project is packed with its companions for another computer");

    Write(root / "far" / "projects" / "Pilot" / "config" / "back.json", R"({"trained": "../Mission/checkpoints/latest.ppokit"})");
    std::string const own = FailureOf([&] { (void)tools::CopyProject(project, root / "own-copy"); });
    Check(Contains(own, "Pilot/config/back.json") && Contains(own, "leaves out"),
        "a companion that reads the checkpoints of the project, which no copy has, is refused: " + own);
}

/** @brief A file the project names and nobody has is told, whatever becomes of the runs. */
void MissingFilesAreNamed(fs::path const& root)
{
    fs::path const project = MakePair(root / "untrained");
    fs::remove_all(root / "untrained" / "Pilot" / "checkpoints");
    std::string const notes = tools::CopyProject(project, root / "untrained-copy").notes;
    Check(Contains(notes, "Mission/config/control.json names checkpoints/latest/policy.ppokit, which ../Pilot does not hold"),
        "the policy that is missing is named: " + notes);
}

/** @brief Files that project.json names beside the project: a library of a build tree, a common curriculum. */
void NamedFilesBesideTheProject(fs::path const& root)
{
    fs::path const folder = root / "named";
    Write(folder / "Game" / "project.json", R"({"schema": "ppokit.project/1", "name": "Game",
        "libraries": {"environment": "../build/game.library"}, "externalCurriculum": "../curriculum.json"})");
    Write(folder / "build" / "game.library", "the library");
    Write(folder / "build" / "objects.o", "heavy");
    Write(folder / "curriculum.json", "{}");
    tools::PackedProject const copy = tools::CopyProject(folder / "Game", root / "named-copy");
    Check(FilesOf(copy.folder).size() == 3 && fs::exists(copy.folder / "build" / "game.library")
            && fs::exists(copy.folder / "curriculum.json"),
        "of a build tree beside the project, only the library is copied");
}

/** @brief A library that the build of this computer knows is not on another one: it comes along. */
void KnownLibrariesComeAlong(fs::path const& root)
{
    fs::path const project = root / "known" / "Game";
    Write(project / "project.json", R"({"schema": "ppokit.project/1", "name": "Game",
        "libraries": {"environment": "game", "network": "network"}})");
    Write(project / "network.library", "not the network");
    Write(root / "build" / "libgame.so", "the game");
    component::SetKnownModules({root / "build" / "libgame.so"});
    tools::PackedProject const packed = tools::PackProject(project, root / "known-pack");
    component::SetKnownModules({});
    Check(FilesOf(packed.folder).size() == 3 && fs::exists(packed.folder / "game.so"), "a library of the build is packed under the name the project gives");
    Check(FilesOf(tools::CopyProject(project, root / "known-copy").folder).size() == 2, "a copy for this computer finds it where it is");
}

/** @brief What is secret in a project stays on this computer, wherever it lies, and it is said. */
void SecretsStayHere(fs::path const& root)
{
    fs::path const project = MakePair(root / "secret");
    std::string const plain = FailureOf([&] { (void)tools::PackProject(project, root / "plain-pack"); });
    for (char const* const secret : {"Mission/.env", "Mission/config/.env.local", "Mission/tools/.git/config", "Mission/tools/server.PEM",
             "Pilot/.ssh/id_ed25519", "Pilot/config/id_rsa"})
        Write(root / "secret" / secret, "secret");
    tools::PackedProject const packed = tools::PackProject(project, root / "secret-pack");
    auto expected = FilesOf(root / "plain-pack");
    Check(plain.empty() && FilesOf(packed.folder) == expected, "no secret is packed for another computer, and nothing else is missing");
    Check(Contains(packed.notes, "Mission/config/.env.local") && Contains(packed.notes, "Pilot/config/id_rsa"), "what stays is said: " + packed.notes);
    Check(fs::exists(tools::CopyProject(project, root / "secret-copy").folder / "Mission" / ".env"), "a copy on this computer keeps them");
}

} // namespace

int main()
{
    fs::path const root = fs::temp_directory_path() / "ppokit_project_copy_tests";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    try
    {
        AProjectAloneIsCopiedAsItIs(root);
        CompanionsComeAlong(root);
        DeclaredCompanionsAreTheOnes(root);
        NothingFurtherIsCopied(root);
        SecretsStayHere(root);
        MissingFilesAreNamed(root);
        NamedFilesBesideTheProject(root);
        KnownLibrariesComeAlong(root);
    }
    catch (std::exception const& failure)
    {
        std::cerr << "FAILED: " << failure.what() << '\n';
        ++failures;
    }
    fs::remove_all(root, ignored);
    if (failures == 0) std::cout << "project copy tests passed\n";
    return failures == 0 ? 0 : 1;
}
