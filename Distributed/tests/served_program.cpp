// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/served_program.cpp
 * @brief Stands for ppokit-run beside ppokit-worker: sends back each message, or does what it asks.
 */
#include "ppokit/distributed/program_messages.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace {

using ppokit::distributed::Bytes;

Bytes Said(std::string const& text) { return {text.begin(), text.end()}; }

} // namespace

int main(int argc, char** argv)
{
    ppokit::distributed::ProgramMessages messages;
    std::string const project = argc > 3 ? argv[3] : "";
    while (auto const message = messages.Receive())
    {
        std::string const text(message->begin(), message->end());
        std::string const word = text.substr(0, text.find(' '));
        std::string const rest = word.size() < text.size() ? text.substr(word.size() + 1) : "";
        if (word == "arguments")
        {
            std::string all;
            for (int index = 1; index < argc; ++index) all += std::string(index > 1 ? "|" : "") + argv[index];
            messages.Send(Said(all));
        }
        else if (word == "folder") messages.Send(Said(std::filesystem::current_path().u8string()));
        else if (word == "process") messages.Send(Said(std::to_string(getpid())));
        else if (word == "read")
        {
            std::ifstream stream(std::filesystem::u8path(project) / std::filesystem::u8path(rest), std::ios::binary);
            messages.Send(Bytes{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()});
        }
        else if (word == "print")
        {
            std::cout << "a line that is not a message" << std::endl;
            messages.Send(Said("printed"));
        }
        else if (word == "many")
        {
            for (int number = 0; number < std::stoi(rest); ++number) messages.Send(Said(std::to_string(number)));
        }
        else if (word == "size") messages.Send(Bytes(std::stoul(rest), 7));
        else if (word == "exit")
        {
            std::cerr << "a last word before " << rest << std::endl;
            return std::stoi(rest);
        }
        else if (word == "crash") std::abort();
        else messages.Send(*message);
    }
    return EXIT_SUCCESS;
}
