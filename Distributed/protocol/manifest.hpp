// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protocol/manifest.hpp
 * @brief The files of a project: their paths, sizes and SHA-256, before any of their contents.
 */
#pragma once

#include "ppokit/distributed/bytes.hpp"
#include "protocol/wire.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::distributed::protocol {

/** @brief A project that is not accepted, with the file and the reason. */
class ManifestRefused final : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

struct ManifestFile final
{
    /** @brief Relative, with '/' between the folders, in UTF-8. */
    std::string path;
    std::uint64_t size = 0;
    std::array<std::uint8_t, 32> digest{};
    /** @brief It may be started as a program (the x of Linux). */
    bool executable = false;
};

struct Manifest final
{
    /** @brief Sorted by path, each path once. */
    std::vector<ManifestFile> files;
};

/** @brief What a computer accepts to receive for one project. */
struct ManifestLimits final
{
    std::size_t files = 20000;
    std::uint64_t fileBytes = std::uint64_t{2} << 30U;
    std::uint64_t totalBytes = std::uint64_t{4} << 30U;
};

/** @brief The longest path of a file in a project, in bytes. */
inline constexpr std::size_t MaximumPath = 240;
/** @brief Folders around a file at most. */
inline constexpr std::size_t MaximumDepth = 32;

/**
 * @brief Why `path` is not the path of a file inside a folder, on Windows as on Linux; empty for a sound one.
 * @details Refused: absolute, with a drive or a server, with "..", "." or an empty part, with a backslash or a character that
 * Windows reserves, a name of a device (NUL, COM1, with any extension), a short name (NAME~1), a part that ends with a dot or a space, which
 * Windows drops, bytes that are not UTF-8, more than MaximumPath bytes or
 * MaximumDepth folders.
 */
std::string PathProblem(std::string_view path);

/**
 * @brief Refuses a manifest that this computer would not hold.
 * @details Beyond each path and the limits: two files, or a file and a folder, whose names differ only by capitals are one
 * for Windows, so they are refused everywhere.
 * @throws ManifestRefused
 */
void CheckManifest(Manifest const& manifest, ManifestLimits const& limits);

void Write(WireWriter& writer, Manifest const& manifest);
/** @brief Reads it; CheckManifest is for the caller. @throws MalformedMessage */
Manifest ReadManifest(WireReader& reader);

} // namespace ppokit::distributed::protocol
