// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/coordinator/paired_computers.cpp
 * @brief Reading and writing computers.json (ppokit.paired_computers/1).
 */
#include "ppokit/distributed/paired_computers.hpp"

#include "json_validation.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/runtime/user_folders.hpp"
#include "protection/protection.hpp"
#include "protocol/wire.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace ppokit::distributed {
namespace {

namespace fs = std::filesystem;
using schema::detail::Json;
using Paired = std::vector<PairedComputer>;

constexpr char Schema[] = "ppokit.paired_computers/1";

struct Book final
{
    std::string self;
    Paired computers;
};

template<std::size_t Size>
std::string RequireHex(Json const& value, std::string const& path, schema::detail::ErrorReporter const& errors)
{
    std::string text = schema::detail::RequireString(value, path, errors);
    std::array<std::uint8_t, Size> bytes;
    if (!protocol::FromHex(text, bytes)) errors.Fail(path, "expected " + std::to_string(2 * Size) + " hexadecimal characters");
    return text;
}

Book Read(fs::path const& file)
{
    std::error_code error;
    if (!fs::exists(file, error)) return {};
    schema::detail::ErrorReporter const errors(file.u8string());
    Json const root = schema::detail::ParseRootObject(schema::detail::ReadTextFile(file), errors);
    if (root.value("schema", Json()) != Schema) errors.Fail("schema", std::string("expected \"") + Schema + "\"");
    Book book;
    book.self = RequireHex<16>(root.value("self", Json()), "self", errors);
    Json const computers = root.value("computers", Json());
    if (!computers.is_array()) errors.Fail("computers", "expected a list");
    for (std::size_t index = 0; index < computers.size(); ++index)
    {
        std::string const path = "computers[" + std::to_string(index) + "]";
        Json const& entry = computers[index];
        schema::detail::RequireObject(entry, path, errors);
        PairedComputer computer;
        computer.id = RequireHex<16>(entry.value("id", Json()), path + ".id", errors);
        computer.name = schema::detail::RequireString(entry.value("name", Json()), path + ".name", errors);
        try
        {
            computer.code = protection::PairingCode::Parse(schema::detail::RequireString(entry.value("code", Json()), path + ".code", errors)).Text();
        }
        catch (std::invalid_argument const& problem)
        {
            errors.Fail(path + ".code", problem.what());
        }
        computer.ticket = RequireHex<32>(entry.value("ticket", Json()), path + ".ticket", errors);
        Json const serial = entry.value("code_serial", Json());
        Json const enabled = entry.value("enabled", Json());
        Json const threads = entry.value("threads", Json());
        if (!serial.is_number_unsigned() || serial.get<std::uint64_t>() > UINT32_MAX) errors.Fail(path + ".code_serial", "expected a 32-bit number");
        if (!enabled.is_boolean()) errors.Fail(path + ".enabled", "expected true or false");
        if (!threads.is_number_unsigned() || threads.get<std::uint64_t>() > 65535) errors.Fail(path + ".threads", "expected a number of threads, 0 for all");
        computer.codeSerial = serial.get<std::uint32_t>();
        computer.enabled = enabled.get<bool>();
        computer.threads = threads.get<std::size_t>();
        book.computers.push_back(std::move(computer));
    }
    return book;
}

void Write(fs::path const& file, Book const& book)
{
    Json root{{"schema", Schema}, {"self", book.self}, {"computers", Json::array()}};
    for (PairedComputer const& computer : book.computers)
        root["computers"].push_back({{"id", computer.id}, {"name", computer.name}, {"code", computer.code}, {"code_serial", computer.codeSerial},
            {"ticket", computer.ticket}, {"enabled", computer.enabled}, {"threads", computer.threads}});
    runtime::WritePrivateFile(file, root.dump(2) + "\n");
}

std::string Lower(std::string text)
{
    for (char& character : text)
        if (character >= 'A' && character <= 'Z') character = static_cast<char>(character - 'A' + 'a');
    return text;
}

Paired::iterator Search(Paired& computers, std::string const& nameOrId)
{
    auto const found = std::find_if(computers.begin(), computers.end(),
        [&](PairedComputer const& computer) { return computer.id == nameOrId || Lower(computer.name) == Lower(nameOrId); });
    if (found != computers.end()) return found;
    std::string message = "no computer is named '" + nameOrId + "'";
    if (computers.empty()) message += ": none was added yet";
    for (std::size_t index = 0; index < computers.size(); ++index) message += (index == 0 ? ". Those added: " : ", ") + computers[index].name;
    throw std::runtime_error(message);
}

bool Taken(Paired const& computers, PairedComputer const& computer, std::string const& name)
{
    return std::any_of(computers.begin(), computers.end(),
        [&](PairedComputer const& other) { return other.id != computer.id && Lower(other.name) == Lower(name); });
}

/** @brief Reads, changes and writes the file, while no other program does. */
template<typename Change>
auto Update(fs::path const& file, Change&& change)
{
    runtime::CreatePrivateFolder(file.parent_path());
    // On the folder: writing the file takes the lock of the file.
    artifacts::detail::ScopedPathLock const lock(file.parent_path(), "the list of computers");
    Book book = Read(file);
    if (book.self.empty()) book.self = protocol::Hex(protection::SodiumProtection().Random<16>());
    auto result = change(book);
    Write(file, book);
    return result;
}

} // namespace

PairedComputers::PairedComputers(fs::path folder) : file_(std::move(folder) / "computers.json") {}

fs::path PairedComputers::DefaultFolder()
{
#if defined(_WIN32)
    wchar_t const* const asked = _wgetenv(L"PPOKIT_COMPUTERS_DIR");
    if (asked != nullptr && asked[0] != L'\0') return asked;
#else
    char const* const asked = std::getenv("PPOKIT_COMPUTERS_DIR");
    if (asked != nullptr && asked[0] != '\0') return asked;
#endif
    return runtime::UserConfigurationFolder() / "computers";
}

std::string PairedComputers::Self()
{
    Book const book = Read(file_);
    if (!book.self.empty()) return book.self;
    return Update(file_, [](Book const& created) { return created.self; });
}

std::vector<PairedComputer> PairedComputers::List() const { return Read(file_).computers; }

PairedComputer PairedComputers::Find(std::string const& nameOrId) const
{
    Paired computers = List();
    return *Search(computers, nameOrId);
}

PairedComputer PairedComputers::Put(PairedComputer computer)
{
    return Update(file_, [&](Book& book) {
        std::string const wanted = computer.name.empty() ? "Computer" : computer.name;
        computer.name = wanted;
        for (int number = 2; Taken(book.computers, computer, computer.name); ++number) computer.name = wanted + " " + std::to_string(number);
        auto const known = std::find_if(book.computers.begin(), book.computers.end(), [&](PairedComputer const& other) { return other.id == computer.id; });
        if (known != book.computers.end()) *known = computer;
        else book.computers.push_back(computer);
        return computer;
    });
}

PairedComputer PairedComputers::Change(std::string const& nameOrId, std::function<void(PairedComputer&)> const& change)
{
    return Update(file_, [&](Book& book) {
        PairedComputer& computer = *Search(book.computers, nameOrId);
        std::string const id = computer.id;
        change(computer);
        computer.id = id;
        if (computer.name.empty() || protocol::Shown(computer.name) != computer.name) throw std::runtime_error("this is not a name for a computer");
        if (Taken(book.computers, computer, computer.name)) throw std::runtime_error("another computer is already named '" + computer.name + "'");
        return computer;
    });
}

void PairedComputers::Remove(std::string const& nameOrId)
{
    Update(file_, [&](Book& book) {
        book.computers.erase(Search(book.computers, nameOrId));
        return true;
    });
}

} // namespace ppokit::distributed
