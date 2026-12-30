// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/host/this_computer.cpp
 * @brief Asking the system about itself.
 */
#include "host/this_computer.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <climits>
#include <unistd.h>
#endif

namespace ppokit::distributed::host {
namespace {

#if defined(_WIN32)

std::string Narrow(std::wstring const& text) { return std::filesystem::path(text).u8string(); }

std::string Processor()
{
    wchar_t name[256]{};
    DWORD bytes = sizeof name;
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", L"ProcessorNameString", RRF_RT_REG_SZ, nullptr, name, &bytes)
        != ERROR_SUCCESS)
        return {};
    return Narrow(name);
}

std::string System() { return "Windows"; }

#else

/** @brief The value of the first line that starts with `key`, after `separator`. */
std::string ValueIn(char const* file, std::string const& key, char separator)
{
    std::ifstream stream(file);
    for (std::string line; std::getline(stream, line);)
    {
        if (line.compare(0, key.size(), key) != 0) continue;
        std::size_t const at = line.find(separator);
        if (at == std::string::npos) continue;
        std::string const value = line.substr(at + 1);
        std::size_t const first = value.find_first_not_of(" \t\"");
        if (first == std::string::npos) return {};
        return value.substr(first, value.find_last_not_of(" \t\"") - first + 1);
    }
    return {};
}

std::string Processor() { return ValueIn("/proc/cpuinfo", "model name", ':'); }

std::string System()
{
    std::string const name = ValueIn("/etc/os-release", "PRETTY_NAME", '=');
    return name.empty() ? "Linux" : name;
}

/** @brief A line of /proc/meminfo, in KiB there. */
std::uint64_t Memory(char const* key)
{
    std::string const text = ValueIn("/proc/meminfo", key, ':');
    std::uint64_t kibibytes = 0;
    for (char const digit : text)
    {
        if (digit < '0' || digit > '9') break;
        kibibytes = kibibytes * 10 + static_cast<std::uint64_t>(digit - '0');
    }
    return kibibytes * 1024;
}

#endif

} // namespace

std::string ComputerName()
{
    std::string name;
#if defined(_WIN32)
    wchar_t text[256]{};
    DWORD size = 256;
    if (GetComputerNameExW(ComputerNameDnsHostname, text, &size)) name = Narrow(text);
#else
    char text[256]{};
    if (::gethostname(text, sizeof text - 1) == 0) name = text;
    name = name.substr(0, name.find('.'));
#endif
    return name.empty() ? "This computer" : name;
}

std::string Variant()
{
#if defined(_WIN32)
    std::string const system = "windows-";
#elif defined(__linux__)
    std::string const system = "linux-";
#else
    std::string const system = "other-";
#endif
#if defined(__x86_64__) || defined(_M_X64)
    return system + "x64";
#elif defined(__i386__) || defined(_M_IX86)
    return system + "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return system + "arm64";
#else
    return system + std::to_string(sizeof(void*) * 8);
#endif
}

std::string Version() { return PPOSTUDIO_VERSION; }

std::size_t Processors() noexcept { return std::max(1U, std::thread::hardware_concurrency()); }

std::uint64_t FreeMemory() noexcept
{
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    return GlobalMemoryStatusEx(&status) ? std::min(status.ullAvailPhys, status.ullAvailVirtual) : 0;
#else
    try
    {
        return Memory("MemAvailable");
    }
    catch (std::exception const&)
    {
        return 0;
    }
#endif
}

ComputerDescription Describe()
{
    ComputerDescription self;
    self.name = ComputerName();
    self.system = System();
    self.processor = Processor();
    self.variant = Variant();
    self.version = Version();
    self.threads = Processors();
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof status;
    if (GlobalMemoryStatusEx(&status)) self.memoryBytes = status.ullTotalPhys;
#else
    self.memoryBytes = Memory("MemTotal");
#endif
    return self;
}

std::string ProgramFile(std::string const& name)
{
#if defined(_WIN32)
    return name + ".exe";
#else
    return name;
#endif
}

} // namespace ppokit::distributed::host
