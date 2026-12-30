// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/fuzz_target.cpp
 * @brief The files the targets start from, and the folder they write in.
 */
#include "fuzz_target.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <new>
#include <random>
#include <stdexcept>
#include <system_error>

namespace ppokit::fuzz {
namespace {

namespace fs = std::filesystem;

/** @brief Its paths are read in order: the seeds, so the tries, are the same at each run. */
template<typename Iterator>
std::vector<fs::path> FilesOf(fs::path const& folder)
{
    std::vector<fs::path> files;
    for (fs::directory_entry const& entry : Iterator(folder))
        if (entry.is_regular_file()) files.push_back(entry.path());
    std::sort(files.begin(), files.end(), [](fs::path const& a, fs::path const& b) { return a.generic_u8string() < b.generic_u8string(); });
    return files;
}

struct ScratchFolder final
{
    ScratchFolder() : path(fs::temp_directory_path() / ("ppokit-fuzz-" + std::to_string(std::random_device{}()))) { fs::create_directories(path); }
    ~ScratchFolder()
    {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    fs::path path;
};

} // namespace

std::vector<Target> const& Targets()
{
    static std::vector<Target> const all = [] {
        std::vector<Target> targets;
        for (auto const& group : {ProjectTargets(), RecordTargets(), StudioTargets(), LearnerTargets()})
            targets.insert(targets.end(), group.begin(), group.end());
#if PPOSTUDIO_DISTRIBUTED
        std::vector<Target> const distributed = DistributedTargets();
        targets.insert(targets.end(), distributed.begin(), distributed.end());
#endif
        return targets;
    }();
    return all;
}

std::string Refusal(Target const& target, std::string const& content)
{
    try
    {
        target.run(content);
    }
    catch (std::bad_alloc const&)
    {
        Broken("a size is checked before the memory is asked for");
    }
    catch (std::length_error const&)
    {
        Broken("a size is checked before the memory is asked for");
    }
    catch (std::exception const& error)
    {
        std::string const refusal = error.what();
        if (refusal.empty()) Broken("a refusal says why");
        return refusal;
    }
    return {};
}

void Broken(std::string const& promise)
{
    std::fprintf(stderr, "BROKEN: %s\n", promise.c_str());
    std::fflush(stderr);
    std::abort();
}

fs::path Sources() { return fs::u8path(PPOKIT_SOURCE_DIR); }

fs::path const& Scratch()
{
    static ScratchFolder const folder;
    return folder.path;
}

std::string ReadFile(fs::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot read " + file.u8string());
    return {std::istreambuf_iterator<char>(stream), {}};
}

fs::path const& WriteFile(fs::path const& file, std::string_view content)
{
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    stream.write(content.data(), static_cast<std::streamsize>(content.size()));
    return file;
}

std::vector<std::string> FilesNamed(std::string const& name)
{
    std::vector<std::string> contents;
    for (char const* folder : {"examples", "tests/fixtures"})
        for (fs::path const& file : FilesOf<fs::recursive_directory_iterator>(Sources() / folder))
            if (file.filename() == name) contents.push_back(ReadFile(file));
    return contents;
}

std::string WithoutLibraries(std::string const& network)
{
    nlohmann::ordered_json graphs = nlohmann::ordered_json::parse(network);
    graphs.erase("components");
    graphs.erase("observers");
    return graphs.dump(1);
}

std::vector<std::string> Networks()
{
    std::vector<std::string> networks;
    for (char const* name : {"network.json", "graph_blocks.json", "shared_graph.json"})
        for (std::string const& network : FilesNamed(name)) networks.push_back(WithoutLibraries(network));
    return networks;
}

std::vector<std::string> Seeds(std::string const& folder)
{
    std::vector<std::string> contents;
    for (fs::path const& file : FilesOf<fs::directory_iterator>(Sources() / "tests/fuzz/seeds" / folder)) contents.push_back(ReadFile(file));
    return contents;
}

std::string ShownTanks(char separator, char decimalMark)
{
    std::string text = "episode";
    for (char const* field : {"level1", "level2", "level3", "level4", "setpoint1", "setpoint2", "error1", "error2", "integral1", "integral2",
             "command1", "command2"})
        text += separator + std::string("observation.plant.") + field;
    for (char const* name : {"action.pumps.pump1", "action.pumps.pump2", "reward", "end"}) text += separator + std::string(name);
    constexpr int Steps = 4;
    for (int line = 0; line < 3 * Steps; ++line)
    {
        text += "\n" + std::to_string(line / Steps);
        // Twelve observations, two commands and a reward.
        for (int column = 0; column < 15; ++column)
        {
            int const hundredths = (line * 37 + column * 53) % 199 - 99;
            text += separator + std::string(hundredths < 0 ? "-0" : "0") + decimalMark + (std::abs(hundredths) < 10 ? "0" : "")
                + std::to_string(std::abs(hundredths));
        }
        text += separator + std::string(line % Steps == Steps - 1 ? "1" : "0");
    }
    return text + "\n";
}

Parts Split(std::string const& content)
{
    std::size_t const cut = content.find(Separator);
    if (cut == std::string::npos) return {content, {}, false};
    return {content.substr(0, cut), content.substr(cut + Separator.size()), true};
}

} // namespace ppokit::fuzz
