// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/protocol_tests.cpp
 * @brief The messages come back as they were written, and never otherwise; the paths of a project stay inside its folder.
 */
#include "check.hpp"
#include "protocol/greeting.hpp"
#include "protocol/manifest.hpp"
#include "protocol/messages.hpp"
#include "protocol/wire.hpp"

#include <functional>

namespace {

using namespace ppokit::distributed;
using namespace ppokit::distributed::protocol;
using test::Check;
using test::CheckRefused;

void Texts()
{
    Check(Shown("PC-Salon été 测试") == "PC-Salon été 测试", "a sound text is shown as it is");
    Check(Shown("a\nb\x1b[2J\x7f") == "a?b?[2J?", "control characters do not reach the screen");
    Check(Shown("a\xE2\x80\xAE" "b") == "a?b", "nor the marks that reverse a text");
    Check(Shown("Cloud\xE2\x80\x8B" "break\xEF\xBB\xBF\xF3\xA0\x81\x81") == "Cloud?break??", "nor characters that nobody sees");
    Check(Shown("\xFF\xC3") == "??" && Shown("\xED\xA0\x80") == "???" && Shown("\xC0\x80") == "??", "nor broken UTF-8");
    Check(Shown("éé", 3) == "é", "a long text is cut between two characters");
    Bytes const written = WireWriter().Text("éé", 3).Take();
    WireReader reader(written);
    Check(reader.Text() == "é", "also when it is written");
    CheckRefused<MalformedMessage>([] { Bytes const two{1, 2}; WireReader(two).Number<std::uint32_t>(); }, "cut", "nothing is read past the end");
    std::array<std::uint8_t, 2> bytes{};
    Check(FromHex("0aff", bytes) && bytes[0] == 10 && bytes[1] == 255 && Hex(bytes) == "0aff", "hexadecimal goes both ways");
    Check(!FromHex("0aFF", bytes) && !FromHex("0af", bytes) && !FromHex("0afg", bytes), "and only one way of writing it is read");
}

void Paths()
{
    for (char const* path : {"project.json", "a/b/c.so", "été/测试.bin", "a b/c", ".hidden/x", "a..b", "com/lpt", "COM", "COM12", "console.txt", "nul_/a", "file.txt~", "~1", "a~b", "a long name~1.txt"})
        Check(PathProblem(path).empty(), std::string("a sound path is accepted: ") + path);
    for (char const* path : {"", "/etc/passwd", "../x", "a/../../x", "a/..", "./a", "a//b", "a/", "C:/x", "C:x", "\\\\server\\share", "//server/share", "a\\b",
             "a:stream", "NUL", "nul.txt", "a/CON", "com1.log", "LPT\xC2\xB9", "COM0", "CONIN$", "aux .txt", "GAMELI~1.DLL", "a/b~12", "a.", "a ", "a./b", "a\nb", "a?b", "a*b", "a|b",
             "\xFF", "a\x7F", "\xC0\xAE\xC0\xAE/x"})
        Check(!PathProblem(path).empty(), std::string("a path that could leave the folder, or that Windows changes, is refused: ") + path);
    Check(!PathProblem(std::string("a\0b", 3)).empty(), "a zero is refused");
    std::string deep = "a";
    for (int folder = 0; folder < 100; ++folder) deep += "/a";
    Check(!PathProblem(deep).empty(), "folders inside folders without an end are refused: each one takes memory");
    Check(PathProblem(std::string(MaximumPath, 'a')).empty() && !PathProblem(std::string(MaximumPath + 1, 'a')).empty(), "a path has a longest size");
}

Manifest Files(std::vector<std::string> const& paths, std::uint64_t size = 10)
{
    Manifest manifest;
    for (std::string const& path : paths) manifest.files.push_back({path, size, {}, false});
    return manifest;
}

void Manifests()
{
    ManifestLimits const limits;
    CheckManifest(Files({"a", "a.b", "b/c", "b/d", "b/e/f"}), limits);
    CheckRefused<ManifestRefused>([&] { CheckManifest({}, limits); }, "no file", "an empty project is refused");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a", "../b"}), limits); }, "'..'", "each path is checked");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"../b"}), limits); }, "'..'", "each path is checked");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"b", "a"}), limits); }, "its place", "the files are sorted");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a", "a"}), limits); }, "its place", "a file is there once");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"A", "a"}), limits); }, "same name for Windows", "capitals make no other file");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"Data/a", "data/b"}), limits); }, "same name for Windows", "nor another folder");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"\xC3\x89t\xC3\xA9", "\xC3\xA9t\xC3\xA9"}), limits); }, "same name for Windows", "with accents too");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a", "a/b"}), limits); }, "same name", "a file is not a folder");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a"}, limits.fileBytes + 1), limits); }, "larger than", "a file has a largest size");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a", "b", "c"}, limits.fileBytes), limits); }, "the project is larger", "a project too");
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a", "b"}, UINT64_MAX), limits); }, "larger than", "even when the sum overflows");
    ManifestLimits few;
    few.files = 2;
    CheckRefused<ManifestRefused>([&] { CheckManifest(Files({"a", "b", "c"}), few); }, "3 files", "a project has a largest number of files");

    Bytes const huge = WireWriter().Number(std::uint32_t{0xFFFFFFFFU}).Take();
    CheckRefused<MalformedMessage>([&] { WireReader reader(huge); ReadManifest(reader); }, "cut", "a count that the message cannot hold asks for no memory");
}

/** @brief `decode` reads `sound`, and refuses it cut anywhere, or with something behind. */
void Whole(char const* what, Bytes const& sound, std::function<void(Bytes const&)> const& decode, bool open = false)
{
    try
    {
        decode(sound);
    }
    catch (std::exception const& error)
    {
        Check(false, std::string(what) + " is read back: " + error.what());
    }
    for (std::size_t size = 0; size < sound.size(); ++size)
    {
        if (open && size >= 5) break;
        CheckRefused<MalformedMessage>([&] { decode(Bytes(sound.begin(), sound.begin() + static_cast<std::ptrdiff_t>(size))); }, "", std::string(what) + " is refused when it is cut");
    }
    if (open) return;
    Bytes longer = sound;
    longer.push_back(0);
    CheckRefused<MalformedMessage>([&] { decode(longer); }, "", std::string(what) + " is refused with something behind");
}

void Messages()
{
    Announcement self;
    self.tag.fill(3);
    self.worker.fill(7);
    self.codeSerial = 0xDEADBEEF;
    self.busy = true;
    self.threads = 12;
    self.name = "PC-Salon";
    self.variant = "windows-x64";
    self.version = "2.10.0";
    Bytes const announced = Encode(self);
    auto const heard = DecodeAnnouncement(announced.data(), announced.size());
    Check(heard && heard->tag == self.tag && heard->worker == self.worker && heard->codeSerial == self.codeSerial && heard->busy && heard->threads == 12
            && heard->name == self.name && heard->variant == self.variant && heard->version == self.version,
        "an announcement is heard as it was said");
    Check(!DecodeAnnouncement(announced.data(), announced.size() - 1), "not when it is cut");
    self.protocol = 9;
    self.name = std::string(500, 'x');
    Bytes other = Encode(self);
    Check(other.size() <= MaximumGreeting, "a long name is cut");
    other.resize(other.size() + 40);
    auto const newer = DecodeAnnouncement(other.data(), other.size());
    Check(newer && newer->protocol == 9 && newer->version == "2.10.0", "a computer of another protocol still says its version");

    Offer offer;
    offer.tag.fill(1);
    offer.main.fill(2);
    offer.program.fill(4);
    offer.port = 47811;
    Bytes const offered = Encode(offer);
    auto const got = DecodeOffer(offered.data(), offered.size());
    Check(got && got->tag == offer.tag && got->main == offer.main && got->program == offer.program && got->port == offer.port, "an offer comes back");
    Check(!DecodeOffer(announced.data(), announced.size()) && !DecodeAnnouncement(offered.data(), offered.size()), "one is not the other");
    Check(DecodeFarewell(Encode(Farewell::WrongCode)) == Farewell::WrongCode && !DecodeFarewell(offered) && !DecodeFarewell({'P', 'P', 'K', 'F', 9}),
        "a farewell is a known one");
    Whole("the greeting of a worker", Encode(WorkerGreeting{{}, *heard}), [](Bytes const& bytes) { DecodeWorkerGreeting(bytes); });
    Whole("the greeting of a main computer", Encode(MainGreeting{}), [](Bytes const& bytes) { DecodeMainGreeting(bytes); });

    Introduction introduction;
    introduction.purpose = Purpose::Work;
    introduction.name = "PC-Bureau";
    Whole("an introduction", Encode(introduction), [](Bytes const& bytes) { Check(DecodeIntroduction(bytes).name == "PC-Bureau", "with its name"); });
    Welcome welcome;
    welcome.self = {std::string(32, 'a'), "PC-Salon", "Linux", "a processor", "linux-x64", "2.10.0", 8, std::uint64_t{16} << 30U};
    Whole("a welcome", Encode(welcome), [](Bytes const& bytes) {
        ComputerDescription const read = DecodeWelcome(bytes).self;
        Check(read.threads == 8 && read.memoryBytes == std::uint64_t{16} << 30U && read.system == "Linux", "with its description");
    });
    welcome.self.id = "../../x";
    CheckRefused<MalformedMessage>([&] { DecodeWelcome(Encode(welcome)); }, "identity", "an identity is one");
    Whole("a status", Encode(Status{true, 3}), [](Bytes const& bytes) { Check(DecodeStatus(bytes).busy, "with what it says"); });
    Whole("a refusal", Encode(Refusal{RefusalReason::NotAllowed, "no"}), [](Bytes const& bytes) { Check(DecodeRefusal(bytes).text == "no", "with its reason"); });
    Project project;
    project.name = "Cloudbreak";
    project.folder = "game";
    project.manifest = Files({"game/a.so", "game/project.json"});
    project.manifest.files[0].executable = true;
    Whole("a project", Encode(project), [](Bytes const& bytes) {
        Project const read = DecodeProject(bytes);
        Check(read.manifest.files.size() == 2 && read.manifest.files[0].executable && !read.manifest.files[1].executable
                && read.manifest.files[1].path == "game/project.json" && read.manifest.files[1].size == 10,
            "with its files");
    });
    Whole("a list of files", Encode(Missing{{4, 5}}), [](Bytes const& bytes) { Check(DecodeMissing(bytes).files == std::vector<std::uint32_t>({4, 5}), "in order"); });
    Whole("a key", Encode(Ready{"0123"}), [](Bytes const& bytes) { Check(DecodeReady(bytes).key == "0123", "as it is"); });
    Whole("a command", Encode(Start{3, "0123", "serve-episodes", {"--suite", "été"}, 4}), [](Bytes const& bytes) {
        Start const read = DecodeStart(bytes);
        Check(read.program == 3 && read.command == "serve-episodes" && read.arguments == std::vector<std::string>({"--suite", "été"}) && read.threads == 4, "with its arguments");
    });
    CheckRefused<MalformedMessage>([] { DecodeStart(Encode(Start{1, "k", "serve-trial", {std::string("a\0b", 3)}, 1})); }, "not a text", "an argument holds no zero");
    CheckRefused<MalformedMessage>([] { DecodeStart(Encode(Start{1, "k", "serve-trial", std::vector<std::string>(65, "a"), 1})); }, "too many", "nor are there too many");
    Whole("a stop", EncodeStop(7), [](Bytes const& bytes) { Check(DecodeProgram(bytes) == 7, "with its program"); });
    Whole("a message of a program", EncodeProgram(7), [](Bytes const& bytes) { Check(DecodeProgram(bytes) == 7, "with its program"); }, true);
    Whole("an end", Encode(Ended{7, 1, "line\r\nother\x1b"}), [](Bytes const& bytes) { Check(DecodeEnded(bytes).log == "line\nother?", "with its last lines"); });
    Check(DecodeEnded(Encode(Ended{1, 1, std::string(100000, 'a') + "end"})).log.size() == 60000, "a long log keeps its end");
    Bytes const content{1, 2, 3};
    Bytes const part = Encode(FilePart{2, 5, content.data(), content.size()});
    FilePart const read = DecodeFilePart(part);
    Check(read.file == 2 && read.offset == 5 && Bytes(read.bytes, read.bytes + read.size) == content, "a part of a file comes back");
    Check(DecodeEcho(Encode(Echo{5, 6})).size == 6, "an echo comes back");
    CheckRefused<MalformedMessage>([] { DecodeEcho(Encode(Echo{0xFFFFFFFFU, 0})); }, "too long", "an echo asks for little");
    CheckRefused<MalformedMessage>([] { KindOf({}); }, "unknown", "an empty message is refused");
    CheckRefused<MalformedMessage>([] { KindOf({200}); }, "unknown", "an unknown one too");
    CheckRefused<MalformedMessage>([&] { DecodeStatus(part); }, "unexpected", "a message is not taken for another");
}

} // namespace

int main()
{
    Texts();
    Paths();
    Manifests();
    Messages();
    return test::Report("protocol");
}
