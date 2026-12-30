// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/terminal.cpp
 * @brief Lines out, one letter in.
 */
#include "worker/terminal.hpp"

#include "stop_request.hpp"
#include "worker/view.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#if defined(_WIN32)
#include <conio.h>
#include <io.h>
#include <cstdio>
#else
#include <poll.h>
#include <unistd.h>
#endif

namespace ppokit::distributed::worker {
namespace {

/** @brief What was typed since the last call, without waiting: a line on Linux, a key on Windows. */
std::string Typed()
{
#if defined(_WIN32)
    if (_kbhit() == 0) return {};
    int const key = _getch();
    // An arrow or a function key comes in two parts, and says nothing.
    if (key == 0 || key == 0xE0)
    {
        _getch();
        return {};
    }
    return std::string(1, static_cast<char>(key));
#else
    pollfd input{STDIN_FILENO, POLLIN, 0};
    if (::poll(&input, 1, 0) <= 0) return {};
    char text[64];
    ssize_t const count = ::read(STDIN_FILENO, text, sizeof text);
    return count > 0 ? std::string(text, static_cast<std::size_t>(count)) : std::string();
#endif
}

} // namespace

bool TerminalIsInteractive() noexcept
{
#if defined(_WIN32)
    return _isatty(_fileno(stdin)) != 0;
#else
    return ::isatty(STDIN_FILENO) != 0;
#endif
}

void RunTerminal(Service& service, Desk& desk)
{
    tools::StopSignals const signals("Closing...\n");
    View shown;
    while (!tools::StopSignals::Requested())
    {
        View const view = MakeView(service.Now());
        if (view.name != shown.name || view.code != shown.code) std::cout << view.name << "\nCode: " << view.code << "\n";
        if (view.state != shown.state) std::cout << view.state << "\n";
        if (view.problem != shown.problem && !view.problem.empty()) std::cout << view.problem << "\n";
        if (view.questionNumber != shown.questionNumber && view.questionNumber != 0) std::cout << "\n" << view.question << "\n[y]es, [a]lways, [n]o: ";
        std::cout.flush();
        shown = view;
        if (desk.Asked() == Permission::Ask)
        {
            auto const decision = ParseDecision(Typed());
            if (view.questionNumber != 0 && decision)
            {
                desk.Answer(view.questionNumber, *decision);
                std::cout << "\n";
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

} // namespace ppokit::distributed::worker
