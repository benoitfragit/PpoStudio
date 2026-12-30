// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/options.cpp
 * @brief Reading the command line.
 */
#include "worker/options.hpp"

#include <charconv>
#include <stdexcept>

namespace ppokit::distributed::worker {

char const* const Usage =
    "ppokit-worker: lends this computer to the trainings of another one.\n"
    "\n"
    "  ppokit-worker [options]\n"
    "\n"
    "It shows a code. Type it once in Studio (Computers), or give it to `ppokit-run computers add`, on the main computer.\n"
    "\n"
    "  --name NAME             the name of this computer for the others (kept)\n"
    "  --threads N             threads lent, 0 for all (kept)\n"
    "  --connect ADDRESS       call the main computer at this address, when it does not see this one\n"
    "  --new-code              draw another code: every main computer is forgotten\n"
    "  --allow-project ask     ask before a project of a main computer runs here (default). Without a terminal nor a window\n"
    "                          nobody can answer: only what was allowed before runs\n"
    "  --allow-project always  run everything that a computer with the code sends, without a question\n"
    "  --no-window             use the terminal (Windows)\n"
    "  --config DIR            keep the code, the permissions and the projects in DIR\n"
    "  --version, --help\n";

Options ParseOptions(std::vector<std::string> const& arguments)
{
    Options options;
    for (std::size_t index = 0; index < arguments.size(); ++index)
    {
        std::string const& argument = arguments[index];
        auto const value = [&]() -> std::string const& {
            if (index + 1 >= arguments.size() || arguments[index + 1].empty()) throw std::invalid_argument(argument + " needs a value");
            return arguments[++index];
        };
        if (argument == "--help" || argument == "-h") options.help = true;
        else if (argument == "--version") options.version = true;
        else if (argument == "--no-window") options.window = false;
        else if (argument == "--new-code") options.newCode = true;
        else if (argument == "--connect") options.address = value();
        else if (argument == "--name") options.name = value();
        else if (argument == "--config") options.folder = std::filesystem::u8path(value());
        else if (argument == "--threads")
        {
            std::string const& text = value();
            std::size_t threads = 0;
            auto const read = std::from_chars(text.data(), text.data() + text.size(), threads);
            if (read.ec != std::errc() || read.ptr != text.data() + text.size() || threads > 65535)
                throw std::invalid_argument("--threads expects a number, not '" + text + "'");
            options.threads = threads;
        }
        else if (argument == "--allow-project")
        {
            std::string const& text = value();
            if (text != "ask" && text != "always") throw std::invalid_argument("--allow-project expects ask or always, not '" + text + "'");
            options.allowAll = text == "always";
        }
        else throw std::invalid_argument("unknown option '" + argument + "'");
    }
    return options;
}

} // namespace ppokit::distributed::worker
