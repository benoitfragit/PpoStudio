// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/atomic_file_tests.cpp
 * @brief Regressions of the transactional file replacement shared by the examples.
 */
#include "ppokit/artifacts/atomic_file.hpp"

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <system_error>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using ppokit::artifacts::AtomicWriteOptions;
using ppokit::artifacts::ArtifactWriteError;
using ppokit::artifacts::WriteFileAtomically;

int failures = 0;

void Check(bool condition, char const* description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

std::string ReadAll(std::filesystem::path const& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

void WriteText(std::filesystem::path const& path, std::string const& text, AtomicWriteOptions const& options)
{
    WriteFileAtomically(path, [&text](std::ostream& stream) { stream << text; }, options, "test artifact");
}

/** @brief A fresh scratch directory per test, removed on destruction. */
class ScratchDirectory final
{
public:
    explicit ScratchDirectory(char const* name)
        : path_(std::filesystem::temp_directory_path() / "ppokit_atomic_file_tests" / name)
    {
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~ScratchDirectory()
    {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    ScratchDirectory(ScratchDirectory const&) = delete;
    ScratchDirectory& operator=(ScratchDirectory const&) = delete;
    std::filesystem::path const& Path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

void CreatesMissingParentDirectories()
{
    ScratchDirectory scratch("parents");
    auto const path = scratch.Path() / "a" / "b" / "model.txt";
    WriteText(path, "first", AtomicWriteOptions{});
    Check(ReadAll(path) == "first", "new file written through created parents");
    Check(!std::filesystem::exists(path.string() + ".tmp"), "no temporary left after a commit");
    Check(!std::filesystem::exists(path.string() + ".bak"), "no backup for a first generation");
}

void RemovesBackupByDefault()
{
    ScratchDirectory scratch("remove_backup");
    auto const path = scratch.Path() / "model.txt";
    WriteText(path, "first", AtomicWriteOptions{});
    WriteText(path, "second", AtomicWriteOptions{});
    Check(ReadAll(path) == "second", "second generation replaces the first");
    Check(!std::filesystem::exists(path.string() + ".bak"), "RemoveAfterCommit deletes the backup");
}

void KeepsPreviousGenerationWhenRequested()
{
    ScratchDirectory scratch("keep_previous");
    auto const path = scratch.Path() / "model.txt";
    auto const options = AtomicWriteOptions::KeepingPrevious(".previous");
    WriteText(path, "first", options);
    Check(!std::filesystem::exists(path.string() + ".previous"), "first generation has no previous");
    WriteText(path, "second", options);
    WriteText(path, "third", options);
    Check(ReadAll(path) == "third", "latest generation committed");
    Check(ReadAll(path.string() + ".previous") == "second", "only the immediately previous generation is kept");
}

void FailingWriterLeavesArtifactUntouched()
{
    ScratchDirectory scratch("failing_writer");
    auto const path = scratch.Path() / "model.txt";
    WriteText(path, "valid", AtomicWriteOptions{});
    bool thrown = false;
    try
    {
        WriteFileAtomically(path, [](std::ostream& stream) {
            stream << "partial";
            throw std::invalid_argument("serialization refused");
        }, AtomicWriteOptions{}, "test artifact");
    }
    catch (std::invalid_argument const&)
    {
        thrown = true;
    }
    Check(thrown, "writer exception propagates unchanged");
    Check(ReadAll(path) == "valid", "a failed write keeps the previous artifact");
    Check(!std::filesystem::exists(path.string() + ".tmp"), "a failed write removes its temporary");
}

void NestedWritesUseDistinctTemporaries()
{
    ScratchDirectory scratch("nested_writes");
    auto const path = scratch.Path() / "model.txt";
    WriteFileAtomically(path, [&](std::ostream& outer) {
        outer << "outer generation";
        WriteText(path, "inner generation", AtomicWriteOptions{});
    }, AtomicWriteOptions{}, "outer test artifact");
    Check(ReadAll(path) == "outer generation", "nested writes never share or truncate a temporary file");
}

void ConcurrentWritesCommitOnlyCompleteGenerations()
{
    ScratchDirectory scratch("concurrent_writes");
    auto const path = scratch.Path() / "model.txt";
    constexpr std::size_t WriterCount = 6;
    constexpr std::size_t WritesPerThread = 4;
    std::vector<std::string> payloads;
    for (std::size_t index = 0; index < WriterCount; ++index)
    {
        payloads.push_back("generation-" + std::to_string(index) + "\n"
            + std::string(64 * 1024, static_cast<char>('A' + index)));
    }
    std::atomic<bool> start{false};
    std::atomic<int> writeFailures{0};
    std::vector<std::thread> writers;
    for (std::size_t index = 0; index < WriterCount; ++index)
    {
        writers.emplace_back([&, index] {
            while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
            try
            {
                for (std::size_t write = 0; write < WritesPerThread; ++write)
                    WriteText(path, payloads[index], AtomicWriteOptions::Binary());
            }
            catch (std::exception const&)
            {
                writeFailures.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    start.store(true, std::memory_order_release);
    for (auto& writer : writers) writer.join();
    std::string const committed = ReadAll(path);
    Check(writeFailures.load(std::memory_order_relaxed) == 0, "concurrent writers all complete successfully");
    Check(std::find(payloads.begin(), payloads.end(), committed) != payloads.end(),
        "the final file is one complete concurrent generation");
}

void UnicodePathRoundTrips()
{
    ScratchDirectory scratch("unicode");
    auto const path = scratch.Path() / std::filesystem::path(u8"données_日本")
        / std::filesystem::path(u8"modèle é.txt");
    WriteText(path, "unicode path payload", AtomicWriteOptions{});
    Check(ReadAll(path) == "unicode path payload", "UTF-8 and UTF-16 path components round-trip");
}

void InvalidTemporarySuffixKeepsArtifact()
{
    ScratchDirectory scratch("invalid_suffix");
    auto const path = scratch.Path() / "model.txt";
    WriteText(path, "valid", AtomicWriteOptions{});
    AtomicWriteOptions options;
    options.temporarySuffix = "";
    bool thrown = false;
    try
    {
        WriteText(path, "lost", options);
    }
    catch (ArtifactWriteError const& error)
    {
        thrown = std::string(error.what()).find("suffix") != std::string::npos;
    }
    Check(thrown, "an invalid temporary suffix is reported");
    Check(ReadAll(path) == "valid", "invalid temporary configuration keeps the previous artifact");
}

void BlockedBackupKeepsArtifact()
{
    ScratchDirectory scratch("blocked_backup");
    auto const path = scratch.Path() / "model.txt";
    WriteText(path, "valid", AtomicWriteOptions{});
    // A non-empty directory squatting the backup path makes checked cleanup fail.
    std::filesystem::create_directories(scratch.Path() / "model.txt.bak" / "occupied");
    bool thrown = false;
    try
    {
        WriteText(path, "lost", AtomicWriteOptions{});
    }
    catch (ArtifactWriteError const& error)
    {
        thrown = std::string(error.what()).find("remove stale backup") != std::string::npos;
    }
    Check(thrown, "a failed commit raises ArtifactWriteError");
    Check(ReadAll(path) == "valid", "a failed commit keeps the previous artifact");
    Check(!std::filesystem::exists(path.string() + ".tmp"), "a failed commit removes its temporary");
}

void LeavesAForeignBackupAlone()
{
    ScratchDirectory scratch("foreign_backup");
    auto const path = scratch.Path() / "policy.h";
    std::ofstream(path.string() + ".bak", std::ios::binary) << "the user's own copy";
    AtomicWriteOptions options = AtomicWriteOptions::Binary();
    options.backupPolicy = ppokit::artifacts::BackupPolicy::LeaveBackupAlone;
    WriteText(path, "first", options);
    WriteText(path, "second", options);
    Check(ReadAll(path) == "second" && ReadAll(path.string() + ".bak") == "the user's own copy",
        "LeaveBackupAlone replaces the file and neither writes nor removes a file named like its backup");
}

/** @brief An operation that fails `failing` times with `error`, then succeeds; counts its calls. */
struct FlakyOperation final
{
    int failing = 0;
    std::error_code error;
    int calls = 0;

    std::error_code operator()()
    {
        ++calls;
        return calls <= failing ? error : std::error_code();
    }
};

void RetriesWhatAnotherProcessHolds()
{
    using ppokit::artifacts::RetryWhileHeld;
    auto const always = [](std::error_code const&) { return true; };
    auto const never = [](std::error_code const&) { return false; };
    std::error_code const busy = std::make_error_code(std::errc::device_or_resource_busy);
    std::chrono::milliseconds const pause(0);

    FlakyOperation held{3, busy};
    Check(!RetryWhileHeld(std::ref(held), always, 10, pause) && held.calls == 4,
        "a failure that may pass is tried again until the operation succeeds");
    FlakyOperation stuck{100, busy};
    Check(RetryWhileHeld(std::ref(stuck), always, 10, pause) == busy && stuck.calls == 10,
        "the tries are bounded, and the last error is returned");
    FlakyOperation refused{1, std::make_error_code(std::errc::no_such_file_or_directory)};
    Check(RetryWhileHeld(std::ref(refused), never, 10, pause) == refused.error && refused.calls == 1,
        "a failure that cannot pass is not tried again");
    FlakyOperation fine{0, busy};
    Check(!RetryWhileHeld(std::ref(fine), always) && fine.calls == 1, "a success is not repeated");
}

/** @brief Only a failure that another process causes for a moment is tried again; a permanent one is final at once. */
void RetriesOnlyHeldFailures()
{
    using ppokit::artifacts::HeldForAMoment;
    std::error_code const permanent[] = {std::make_error_code(std::errc::no_such_file_or_directory),
        std::make_error_code(std::errc::file_exists), std::make_error_code(std::errc::directory_not_empty),
        std::make_error_code(std::errc::cross_device_link)};
    Check(std::none_of(std::begin(permanent), std::end(permanent), HeldForAMoment),
        "a missing source, an existing or non-empty target and another volume are never tried again");
#if defined(_WIN32)
    // ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION, ERROR_ACCESS_DENIED, ERROR_UNABLE_TO_REMOVE_REPLACED.
    for (int const held : {32, 33, 5, 1175})
    {
        Check(HeldForAMoment(std::error_code(held, std::system_category())),
            "a file held by another process is tried again");
    }
    // ERROR_FILE_NOT_FOUND, ERROR_ALREADY_EXISTS, ERROR_DIR_NOT_EMPTY.
    for (int const permanentCode : {2, 183, 145})
    {
        Check(!HeldForAMoment(std::error_code(permanentCode, std::system_category())),
            "a permanent Windows failure is final");
    }
#else
    Check(!HeldForAMoment(std::make_error_code(std::errc::device_or_resource_busy))
            && !HeldForAMoment(std::make_error_code(std::errc::permission_denied)),
        "on POSIX an open file never blocks a rename: nothing is tried again");
#endif

    ScratchDirectory scratch("rename");
    auto const started = std::chrono::steady_clock::now();
    bool refused = false;
    try
    {
        ppokit::artifacts::RenameWhileHeld(scratch.Path() / "missing", scratch.Path() / "target");
    }
    catch (std::filesystem::filesystem_error const& error)
    {
        refused = error.code() == std::errc::no_such_file_or_directory && error.path1() == scratch.Path() / "missing";
    }
    auto const waited = std::chrono::steady_clock::now() - started;
    Check(refused && waited < ppokit::artifacts::HeldAttempts * ppokit::artifacts::HeldPause / 2,
        "a rename that cannot succeed fails at once, naming its paths, instead of being tried for two seconds");
}

/** @brief ReplaceFileW's failures read as Microsoft documents them (pure: checked on every platform). */
void ReadsReplaceFileFailures()
{
    using ppokit::artifacts::detail::ReplaceFileLeft;
    using ppokit::artifacts::detail::WhereReplaceFileLeft;
    Check(WhereReplaceFileLeft(ppokit::artifacts::detail::UnableToMoveReplacement) == ReplaceFileLeft::TargetNameFree,
        "ERROR_UNABLE_TO_MOVE_REPLACEMENT: the replaced file is gone, the replacement is the only copy");
    Check(WhereReplaceFileLeft(ppokit::artifacts::detail::UnableToMoveReplacement2) == ReplaceFileLeft::TargetNameFree,
        "ERROR_UNABLE_TO_MOVE_REPLACEMENT_2: the replaced file has another name, the replacement is the only copy");
    Check(WhereReplaceFileLeft(ppokit::artifacts::detail::UnableToRemoveReplaced) == ReplaceFileLeft::BothInPlace,
        "ERROR_UNABLE_TO_REMOVE_REPLACED: both files keep their names");
    // ERROR_SHARING_VIOLATION, ERROR_ACCESS_DENIED, ERROR_INVALID_PARAMETER.
    for (std::uint32_t const other : {32U, 5U, 87U})
    {
        Check(WhereReplaceFileLeft(other) == ReplaceFileLeft::BothInPlace, "any other failure keeps both names");
    }
}

void HonoursBinaryMode()
{
    ScratchDirectory scratch("binary");
    auto const path = scratch.Path() / "model.bin";
    WriteText(path, std::string("a\nb\0c", 5), AtomicWriteOptions::Binary());
    Check(ReadAll(path) == std::string("a\nb\0c", 5), "binary mode writes bytes unchanged");
}

} // namespace

int main()
{
    CreatesMissingParentDirectories();
    RemovesBackupByDefault();
    KeepsPreviousGenerationWhenRequested();
    FailingWriterLeavesArtifactUntouched();
    NestedWritesUseDistinctTemporaries();
    ConcurrentWritesCommitOnlyCompleteGenerations();
    UnicodePathRoundTrips();
    InvalidTemporarySuffixKeepsArtifact();
    BlockedBackupKeepsArtifact();
    HonoursBinaryMode();
    LeavesAForeignBackupAlone();
    RetriesWhatAnotherProcessHolds();
    RetriesOnlyHeldFailures();
    ReadsReplaceFileFailures();
    if (failures != 0)
    {
        std::cerr << failures << " atomic file check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit atomic file tests passed\n";
    return EXIT_SUCCESS;
}
