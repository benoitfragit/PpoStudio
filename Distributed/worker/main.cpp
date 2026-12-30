// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/main.cpp
 * @brief ppokit-worker: this computer helps the trainings of another one.
 */
#include "host/this_computer.hpp"
#include "ppokit/runtime/user_folders.hpp"
#include "ppokit/runtime/writer_lock.hpp"
#include "ppokit/schema/program_folder.hpp"
#include "worker/options.hpp"
#include "worker/service.hpp"
#include "worker/terminal.hpp"
#if defined(_WIN32)
#include "worker/window.hpp"
#endif

#include <cstdlib>
#include <iostream>

namespace {

namespace fs = std::filesystem;
using namespace ppokit;
using namespace ppokit::distributed;

/** @brief A variable for the programs it starts. */
void Tell(char const* name, fs::path const& value)
{
#if defined(_WIN32)
    _wputenv_s(fs::path(name).c_str(), value.c_str());
#else
    ::setenv(name, value.c_str(), 1);
#endif
}

void PrepareForProjects(fs::path const& projects)
{
    // A project is compared with what was sent each time: Python must not write its caches beside the sources.
    Tell("PYTHONDONTWRITEBYTECODE", "1");
    // Data that changes asks no question: it may name the libraries that came with a project, and no other of this computer,
    // nor of the network. Those of PPOStudio are the user's own: a Python game of another system takes its network library there.
    fs::path folders = projects;
    folders += "\n";
    folders += schema::ProgramFolder().native();
    Tell("PPOKIT_LIBRARIES_INSIDE", folders);
}

void Work(worker::Options const& options, bool window)
{
    fs::path const folder = options.folder.empty() ? runtime::UserConfigurationFolder() / "worker" : fs::absolute(options.folder);
    runtime::CreatePrivateFolder(folder);
    std::optional<runtime::WriterLock> alone;
    try
    {
        alone.emplace(std::vector<fs::path>{folder / "worker.json"});
    }
    catch (runtime::WriterLockHeld const&)
    {
        throw std::runtime_error("ppokit-worker already runs on this computer. Look for its window, or give another folder with --config.");
    }
    PrepareForProjects(folder / "projects");
    worker::Notebook notebook(folder);
    if (!options.name.empty()) notebook.SetName(options.name);
    if (options.threads) notebook.SetThreads(*options.threads);
    if (options.newCode) notebook.NewCode();

    worker::Permission permission = worker::Permission::Ask;
    if (options.allowAll) permission = worker::Permission::Always;
    else if (!window && !worker::TerminalIsInteractive()) permission = worker::Permission::Nobody;
    worker::Desk desk(permission);
    worker::Service::Settings settings;
    settings.program = schema::ProgramFolder() / fs::u8path(host::ProgramFile("ppokit-run"));
    settings.network = transport::NetworkFromEnvironment();
    worker::Service service(notebook, desk, std::move(settings));
    service.ConnectTo(options.address);
#if defined(_WIN32)
    if (window) return worker::RunWindow(service, desk);
#endif
    worker::RunTerminal(service, desk);
}

} // namespace

int main(int argc, char** argv)
{
    bool window = false;
    try
    {
        worker::Options const options = worker::ParseOptions({argv + 1, argv + argc});
        if (options.help)
        {
            std::cout << worker::Usage;
            return EXIT_SUCCESS;
        }
        if (options.version)
        {
            std::cout << "ppokit-worker " << host::Version() << "\n";
            return EXIT_SUCCESS;
        }
#if defined(_WIN32)
        window = options.window;
        if (window) worker::LeaveOwnConsole();
#endif
        Work(options, window);
        return EXIT_SUCCESS;
    }
    catch (std::invalid_argument const& error)
    {
        std::cerr << "error: " << error.what() << "\n\n" << worker::Usage;
        return 2;
    }
    catch (std::exception const& error)
    {
        std::cerr << "error: " << error.what() << "\n";
#if defined(_WIN32)
        if (window) worker::ShowProblem(error.what());
#endif
        return EXIT_FAILURE;
    }
}
