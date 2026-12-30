// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/tests/support/computers_program.cpp
 * @brief A ppokit-run without a network, for the tests of the studio: the commands `computers` of
 *        docs/reference/computers.md, played from the files of PPOKIT_COMPUTERS_DIR.
 * @details network.json: the computers that would be seen, and "problem". computers.json: those added, in the format of
 *          ppokit-run. estimate.json: the answer of `estimate`. calls.log: every command received, one per line. With the
 *          file no_computers there, it is a ppokit-run built without these commands. Any other command ends at once.
 */
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Json = nlohmann::ordered_json;

fs::path Folder()
{
    char const* const folder = std::getenv("PPOKIT_COMPUTERS_DIR");
    return folder == nullptr ? fs::path(".") : fs::path(folder);
}

/** @brief The object of a file; an empty one while it is missing or being written. */
Json Read(char const* name)
{
    std::ifstream in(Folder() / name);
    Json root = Json::parse(in, nullptr, false);
    return root.is_object() ? root : Json::object();
}

int Fail(std::string const& message)
{
    std::cerr << "ppokit-run: " << message << '\n';
    return 1;
}

/** @brief The line `watch --json` would write now. */
std::string Seen()
{
    Json const network = Read("network.json");
    Json const list = Read("computers.json");
    Json computers = Json::array();
    for (Json const& added : list.value("computers", Json::array()))
    {
        Json entry{{"id", added["id"]}, {"name", added["name"]}, {"state", "offline"}, {"advice", ""}, {"added", true}, {"enabled", added["enabled"]},
            {"threads", added["threads"]}, {"offered_threads", 0}, {"address", ""}, {"variant", ""}, {"version", ""}};
        for (Json const& there : network.value("computers", Json::array()))
            if (there["id"] == added["id"])
                for (char const* key : {"state", "advice", "offered_threads", "address", "variant", "version"})
                    if (there.contains(key)) entry[key] = there[key];
        computers.push_back(entry);
    }
    for (Json there : network.value("computers", Json::array()))
    {
        bool known = false;
        for (Json const& computer : computers) known = known || computer["id"] == there["id"];
        if (known) continue;
        there["state"] = "not_added";
        there["added"] = false;
        there["enabled"] = false;
        there.erase("code");
        computers.push_back(there);
    }
    return Json{{"schema", "ppokit.computers/1"}, {"event", "state"}, {"computers", computers},
        {"addresses", network.value("addresses", Json::array())}, {"problem", network.value("problem", "")}}
        .dump();
}

int Watch()
{
    std::string shown;
    while (std::cout)
    {
        if (std::string const line = Seen(); line != shown)
        {
            std::cout << line << std::endl;
            shown = line;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return 0;
}

int Add(std::string const& code, Json list)
{
    for (Json const& there : Read("network.json").value("computers", Json::array()))
    {
        if (there.value("code", "") != code) continue;
        list["schema"] = "ppokit.paired_computers/1";
        list["computers"].push_back({{"id", there["id"]}, {"name", there["name"]}, {"code", code}, {"enabled", true}, {"threads", 0}});
        std::ofstream(Folder() / "computers.json") << list.dump(2);
        std::cout << there["name"].get<std::string>() << " is added.\n";
        return 0;
    }
    return Fail("none of the computers seen (PC-Salon) has this code: check it on the computer to add");
}

int Change(std::string const& command, std::vector<std::string> const& words, Json list)
{
    for (std::size_t index = 0; index < list["computers"].size(); ++index)
    {
        Json& computer = list["computers"][index];
        if (computer["id"] != words.at(0)) continue;
        if (command == "test")
        {
            std::cout << computer["name"].get<std::string>() << ": 0.42 ms round trip, 108 MiB/s sent, 109 MiB/s received\n";
            return 0;
        }
        if (command == "remove") list["computers"].erase(index);
        else if (command == "rename")
        {
            if (words.at(1) == "taken") return Fail("another computer is already named 'taken'");
            computer["name"] = words.at(1);
        }
        else if (command == "threads") computer["threads"] = words.at(1) == "all" ? 0 : std::stoi(words.at(1));
        else computer["enabled"] = command == "enable";
        std::ofstream(Folder() / "computers.json") << list.dump(2);
        std::cout << "Done.\n";
        return 0;
    }
    return Fail("no computer is named '" + words.at(0) + "'");
}

} // namespace

int main(int argc, char** argv)
{
    std::vector<std::string> words(argv + 1, argv + argc);
    std::ofstream log(Folder() / "calls.log", std::ios::app);
    for (std::string const& word : words) log << word << ' ';
    log << std::endl;
    bool const offered = !fs::exists(Folder() / "no_computers");
    if (words.empty() || words[0] == "--help")
    {
        std::cout << "ppokit-run train --project DIR\n" << (offered ? "ppokit-run computers list | watch [--json]\n" : "");
        return 0;
    }
    if (words[0] != "computers") return 0;
    if (!offered || words.size() < 2) return Fail("unknown command 'computers'");
    std::string const command = words[1];
    words.erase(words.begin(), words.begin() + 2);
    if (command == "watch") return Watch();
    if (command == "add") return Add(words.at(0), Read("computers.json"));
    if (command == "estimate")
    {
        Json const answer = Read("estimate.json");
        if (answer.empty()) return Fail("the game does not start");
        std::cout << "Playing a little on each computer...\n" << answer.dump() << std::endl;
        return 0;
    }
    return Change(command, words, Read("computers.json"));
}
