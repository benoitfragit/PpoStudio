// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file evaluation_document_tests.cpp
 * @brief The files of the evaluation suites: which ones a save writes, renames and removes.
 */
#include "ppokit/editor/evaluation_document.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <string>

namespace {

namespace fs = std::filesystem;
using ppokit::editor::EvaluationDocument;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief The files of a folder, by name. */
std::map<std::string, std::string> Files(fs::path const& folder)
{
    std::map<std::string, std::string> files;
    for (fs::directory_entry const& entry : fs::directory_iterator(folder))
    {
        if (!entry.is_regular_file()) continue;
        std::ifstream in(entry.path(), std::ios::binary);
        files[entry.path().filename().u8string()] = std::string(std::istreambuf_iterator<char>(in), {});
    }
    return files;
}

/** @brief A suite as someone writes it by hand: not laid out as the Studio does. */
std::string ByHand(std::string const& name)
{
    return R"({ "schema": "ppokit.eval/1", "suite": ")" + name
        + R"(", "seeds": [2001, 2002, 2003], "episodes": 4, "gates": { "success_rate": ">= 0.95" } })";
}

/** @brief A project whose suites are not named as their files, as the examples do. */
void Project(fs::path const& folder)
{
    fs::remove_all(folder);
    fs::create_directories(folder);
    std::ofstream(folder / "confirmation.json", std::ios::binary) << ByHand("game_confirmation");
    std::ofstream(folder / "validation.json", std::ios::binary) << ByHand("game_validation");
}

std::string Names(std::map<std::string, std::string> const& files)
{
    std::string names;
    for (auto const& [name, text] : files) names += name + " ";
    return names;
}

void AChangeStaysInItsFile(fs::path const& folder)
{
    Project(folder);
    auto const before = Files(folder);
    EvaluationDocument document(folder, {});
    std::string error;
    document.Suite(1).gates.at(0).threshold = 0.9;
    bool const saved = document.Save(error);
    Check(saved && !document.Dirty() && !document.ChangedOnDisk(), "a threshold is saved: " + error);
    auto const after = Files(folder);
    Check(Names(after) == "confirmation.json validation.json ", "no file is renamed: " + Names(after));
    Check(after.count("validation.json") != 0 && after.at("validation.json").find("0.9") != std::string::npos
            && after.at("validation.json") != before.at("validation.json"),
        "the suite is written back into its file");
    Check(after.count("confirmation.json") != 0 && after.at("confirmation.json") == before.at("confirmation.json"),
        "a suite that was not changed is not written again");

    // Read again, saved again: still the same two files.
    document.Revert();
    document.Suite(0).episodesPerSeed = 2;
    bool const again = document.Save(error);
    Check(again && Names(Files(folder)) == "confirmation.json validation.json ", "nor at the next save: " + error);
}

void ANameChangedOnThePageRenamesItsFile(fs::path const& folder)
{
    Project(folder);
    EvaluationDocument document(folder, {});
    std::string error;
    document.Suite(1).name = "game_check";
    bool const renamed = document.Save(error);
    Check(renamed && Names(Files(folder)) == "confirmation.json game_check.json ",
        "the file follows the new name, the former one goes: " + error + " " + Names(Files(folder)));

    // A copy and a new suite have files of their own, even when their names are those of files that others keep.
    std::size_t const copy = document.Duplicate(0);
    document.Suite(document.Add()).name = "confirmation";
    bool const added = document.Save(error);
    Check(added, "a copy and a new suite are saved: " + error);
    document.Revert();
    std::map<std::string, std::string> files;
    for (auto const& suite : document.Suites()) files[suite.name] = "";
    Check(Names(files) == "confirmation game_check game_confirmation game_confirmation_copy " && copy == 1
            && Files(folder).size() == 4 && Files(folder).at("confirmation.json").find("game_confirmation") != std::string::npos,
        "none takes the file of another: " + Names(files) + "in " + Names(Files(folder)));

    document.Remove(0);
    bool const removed = document.Save(error);
    Check(removed && Files(folder).size() == 3, "a suite removed on the page takes its file with it: " + error);
}

/** @brief A save that fails halfway leaves part of the page in the files: it is not saved, even once its changes are undone. */
void ASaveThatFailsHalfwaySavesNothing(fs::path const& folder)
{
    Project(folder);
    EvaluationDocument document(folder, {});
    std::string error;
    // A folder takes the name of the second file: nothing can be written there.
    fs::create_directories(folder / "game_check.json" / "in the way");
    document.Suite(0).gates.at(0).threshold = 0.5;
    document.Suite(1).name = "game_check";
    bool const complete = document.Save(error);
    Check(!complete && document.Dirty() && Files(folder).at("confirmation.json").find("0.5") != std::string::npos,
        "the first file is written, not the second one: " + error);
    document.Suite(0).gates.at(0).threshold = 0.95;
    document.Suite(1).name = "game_validation";
    Check(document.Dirty(), "the first file still has what was undone on the page");
    bool const saved = document.Save(error);
    Check(saved && !document.Dirty() && Files(folder).at("confirmation.json").find("0.95") != std::string::npos
            && Files(folder).at("validation.json") == ByHand("game_validation"),
        "the next save writes it back: " + error);

    // "a" takes the file of "b", whose new file cannot be written. With both names back, each suite is in its file again.
    fs::remove_all(folder);
    fs::create_directories(folder);
    std::ofstream(folder / "a.json", std::ios::binary) << ByHand("a");
    std::ofstream(folder / "b.json", std::ios::binary) << ByHand("b");
    document = EvaluationDocument(folder, {});
    fs::create_directories(folder / "c.json" / "in the way");
    document.Suite(0).gates.at(0).threshold = 0.5;
    document.Suite(0).name = "b";
    document.Suite(1).name = "c";
    bool const renamed = document.Save(error);
    document.Suite(0).name = "a";
    document.Suite(1).name = "b";
    bool const back = document.Save(error);
    Check(!renamed && back && Files(folder).at("a.json").find("0.5") != std::string::npos
            && Files(folder).at("b.json").find("0.95") != std::string::npos,
        "the suite whose file was taken is written again: " + error + Files(folder).at("b.json"));
}

/** @brief A former file that cannot be removed still names a suite, which ppokit-run would read twice: the save says it. */
void AFileThatStaysIsReported(fs::path const& folder)
{
#if defined(_WIN32)
    Project(folder);
    EvaluationDocument document(folder, {});
    std::string error;
    document.Suite(1).name = "game_check";
    {
        std::ifstream const reader(folder / "validation.json");
        bool const complete = document.Save(error);
        Check(!complete && error.find("validation.json") != std::string::npos && document.Dirty(),
            "a file held by another program is named: " + error);
        document.Suite(1).name = "game_validation";
        Check(document.Dirty(), "with its former name back, the file of the new one is there too");
        document.Suite(1).name = "game_check";
    }
    bool const saved = document.Save(error);
    Check(saved && Names(Files(folder)) == "confirmation.json game_check.json " && !document.Dirty(),
        "the next save removes it: " + error);
#else
    // Elsewhere a file that is open can be removed.
    (void)folder;
#endif
}

} // namespace

int main()
{
    fs::path const folder = fs::temp_directory_path() / "ppokit_evaluation_document";
    AChangeStaysInItsFile(folder);
    ANameChangedOnThePageRenamesItsFile(folder);
    ASaveThatFailsHalfwaySavesNothing(folder);
    AFileThatStaysIsReported(folder);
    fs::remove_all(folder);
    if (failures != 0)
    {
        std::cerr << failures << " evaluation document check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "evaluation document checks passed\n";
    return EXIT_SUCCESS;
}
