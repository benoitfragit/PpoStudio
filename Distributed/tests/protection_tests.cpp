// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/protection_tests.cpp
 * @brief The code of a worker, and what a protected channel refuses. The same refusals are asked of the fake protection,
 *        which stands for the real one in the tests of the transport.
 */
#include "check.hpp"
#include "fake_protection.hpp"
#include "protection/protection.hpp"

#include <set>
#include <string>

namespace {

using namespace ppokit::distributed;
using namespace ppokit::distributed::protection;
using test::Check;
using test::CheckRefused;

Bytes ToBytes(std::string const& text) { return {text.begin(), text.end()}; }

void Codes()
{
    PairingCode const code = PairingCode::Parse("K7QM-4TXB-9RWD-2HPC");
    Check(code.Text() == "K7QM4TXB9RWD2HPC" && code.Shown() == "K7QM-4TXB-9RWD-2HPC", "a code is read and shown");
    Check(PairingCode::Parse(" k7qm 4txb9rwd--2hpc\r\n") == code, "case, spaces and dashes do not count");
    CheckRefused<std::invalid_argument>([] { PairingCode::Parse("K7QM-4TXB"); }, "8 characters instead of 16", "a short code says so");
    CheckRefused<std::invalid_argument>([] { PairingCode::Parse(""); }, "0 characters", "an empty code is refused");
    CheckRefused<std::invalid_argument>([] { PairingCode::Parse("K7QM-4TXB-9RWD-2HPC-A"); }, "too long", "a long code says so");
    CheckRefused<std::invalid_argument>([] { PairingCode::Parse("O7QM-4TXB-9RWD-2HPC"); }, "no 0, 1, I nor O", "an ambiguous character is explained");
    CheckRefused<std::invalid_argument>([] { PairingCode::Parse(std::string("K7QM-4TXB-9RWD-2HP\0", 19)); }, "letters and digits", "a control character is refused");
    CheckRefused<std::invalid_argument>([] { PairingCode::Parse("K7QM-4TXB-9RWD-2HP\xC3\x89"); }, "letters and digits", "a letter with an accent is refused");

    Check(PairingCode(std::array<std::uint8_t, 10>{}).Text() == "2222222222222222", "the bits spell the characters");
    std::array<std::uint8_t, 10> full;
    full.fill(0xFF);
    Check(PairingCode(full).Text() == "ZZZZZZZZZZZZZZZZ", "up to the last one");
    // Each of the 80 bits changes one character: none is lost.
    std::set<std::string> seen;
    for (std::size_t bit = 0; bit < 80; ++bit)
    {
        std::array<std::uint8_t, 10> one{};
        one[bit / 8] = static_cast<std::uint8_t>(1U << (bit % 8));
        seen.insert(PairingCode(one).Text());
    }
    Check(seen.size() == 80, "a code holds 80 bits");
    std::set<std::string> drawn;
    for (int count = 0; count < 200; ++count)
    {
        PairingCode const fresh = SodiumProtection().NewCode();
        Check(PairingCode::Parse(fresh.Shown()) == fresh, "a drawn code can be typed");
        drawn.insert(fresh.Text());
    }
    Check(drawn.size() == 200, "codes are never the same");
}

SessionTerms Terms(Side side)
{
    SessionTerms terms{PairingCode::Parse("K7QM4TXB9RWD2HPC")};
    terms.side = side;
    terms.protocol = 7;
    for (std::uint8_t index = 0; index < 16; ++index)
    {
        terms.main[index] = index;
        terms.worker[index] = static_cast<std::uint8_t>(100 + index);
    }
    for (std::uint8_t index = 0; index < 32; ++index)
    {
        terms.mainNonce[index] = index;
        terms.workerNonce[index] = static_cast<std::uint8_t>(200 + index);
    }
    return terms;
}

struct Pair final
{
    std::unique_ptr<Session> main;
    std::unique_ptr<Session> worker;
};

Pair Open(Protection const& protection) { return {protection.OpenSession(Terms(Side::Main)), protection.OpenSession(Terms(Side::Worker))}; }

Bytes Seal(Session& session, std::string const& text)
{
    Bytes const message = ToBytes(text);
    Bytes sealed;
    session.Seal(message.data(), message.size(), sealed);
    Check(sealed.size() <= message.size() + session.Overhead(), "the overhead is what was announced");
    return sealed;
}

bool Opens(Session& session, Bytes const& sealed, std::string const& text)
{
    Bytes message;
    return session.Open(sealed.data(), sealed.size(), message) && message == ToBytes(text);
}

bool Refuses(Session& session, Bytes const& sealed)
{
    Bytes message;
    return !session.Open(sealed.data(), sealed.size(), message);
}

void Channel(Protection const& protection)
{
    {
        Pair pair = Open(protection);
        Bytes const one = Seal(*pair.main, "one"), two = Seal(*pair.main, ""), answer = Seal(*pair.worker, "answer");
        Check(Opens(*pair.worker, one, "one") && Opens(*pair.worker, two, "") && Opens(*pair.main, answer, "answer"), "messages pass both ways");
        Check(Refuses(*pair.worker, two), "a repeated message does not open");
        Check(Refuses(*pair.worker, Seal(*pair.main, "three")), "and nothing opens after it");
    }
    {
        Pair pair = Open(protection);
        Seal(*pair.main, "one");
        Check(Refuses(*pair.worker, Seal(*pair.main, "two")), "a missing message is noticed");
    }
    {
        Pair pair = Open(protection);
        Bytes const first = Seal(*pair.main, "first");
        Check(Opens(*pair.worker, first, "first"), "the first message opens");
        Bytes const second = Seal(*pair.main, "second"), third = Seal(*pair.main, "third");
        Check(Refuses(*pair.worker, third) && Refuses(*pair.worker, second), "messages in another order do not open");
    }
    {
        Pair pair = Open(protection);
        Check(Refuses(*pair.main, Seal(*pair.main, "mine")), "a message sent back to its author does not open");
    }
    {
        Bytes const old = Seal(*Open(protection).main, "one");
        SessionTerms terms = Terms(Side::Worker);
        terms.workerNonce[0] ^= 1U;
        Check(Refuses(*protection.OpenSession(terms), old), "a message of another session does not open");
    }
    Bytes const sound = Seal(*Open(protection).main, "a message");
    for (std::size_t size = 0; size < sound.size(); ++size)
        Check(Refuses(*Open(protection).worker, Bytes(sound.begin(), sound.begin() + static_cast<std::ptrdiff_t>(size))), "a cut message does not open");
    for (std::size_t bit = 0; bit < 8 * sound.size(); ++bit)
    {
        Bytes changed = sound;
        changed[bit / 8] ^= static_cast<std::uint8_t>(1U << (bit % 8));
        Check(Refuses(*Open(protection).worker, changed), "a changed message does not open");
    }
    // Every term counts.
    auto const other = [&](char const* what, auto change) {
        SessionTerms terms = Terms(Side::Worker);
        change(terms);
        Check(Refuses(*protection.OpenSession(terms), sound), std::string("both ends agree on ") + what);
    };
    other("the code", [](SessionTerms& terms) { terms.code = PairingCode::Parse("K7QM4TXB9RWD2HPD"); });
    other("the protocol", [](SessionTerms& terms) { ++terms.protocol; });
    other("the main computer", [](SessionTerms& terms) { ++terms.main[15]; });
    other("the worker", [](SessionTerms& terms) { ++terms.worker[0]; });
    other("the first nonce", [](SessionTerms& terms) { ++terms.mainNonce[31]; });
    other("the second nonce", [](SessionTerms& terms) { ++terms.workerNonce[31]; });
}

Bytes FromHex(std::string const& text)
{
    Bytes bytes;
    for (std::size_t at = 0; at < text.size(); at += 2) bytes.push_back(static_cast<std::uint8_t>(std::stoul(text.substr(at, 2), nullptr, 16)));
    return bytes;
}

/**
 * @brief The same messages sealed by another program: the keys with hashlib.blake2b of Python, the stream written from the
 * description of crypto_secretstream over ChaCha20 and Poly1305 of the Python package cryptography 50.0.1.
 */
void AnotherImplementation()
{
    Pair pair = Open(SodiumProtection());
    Check(Opens(*pair.worker,
              FromHex("32333435363738393a3b3c3d3e3f40414243444546474849d23f8d624b647ffa992ff91a245b099599742380f80c54d4ddcf673c36"),
              "hello worker"),
        "the key from the main computer is the documented one");
    Check(Opens(*pair.main,
              FromHex("32333435363738393a3b3c3d3e3f40414243444546474849319c2815a6f55a1268237fab554e7fafca765f7ad0ad0c3a31972c"),
              "hello main"),
        "the key from the worker is the documented one");
}

} // namespace

int main()
{
    Codes();
    Channel(SodiumProtection());
    Channel(test::FakeProtection());
    AnotherImplementation();
    return test::Report("protection");
}
