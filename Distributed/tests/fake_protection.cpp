// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/fake_protection.cpp
 * @brief Messages in the clear, signed by their place in the session.
 */
#include "fake_protection.hpp"

#include "ppokit/artifacts/sha256.hpp"

#include <algorithm>
#include <mutex>
#include <random>
#include <string>

namespace ppokit::distributed::test {
namespace {

using namespace protection;

constexpr std::size_t SignatureSize = 64;

class FakeSession final : public Session
{
public:
    explicit FakeSession(SessionTerms const& terms) : main_(terms.side == Side::Main), terms_(terms.code.Text())
    {
        terms_ += std::to_string(terms.protocol);
        for (auto const* part : {terms.main.data(), terms.worker.data()}) terms_.append(reinterpret_cast<char const*>(part), terms.main.size());
        for (auto const* part : {terms.mainNonce.data(), terms.workerNonce.data()})
            terms_.append(reinterpret_cast<char const*>(part), terms.mainNonce.size());
    }

    std::size_t Overhead() const noexcept override { return SignatureSize; }

    void Seal(std::uint8_t const* message, std::size_t size, Bytes& sealed) override
    {
        std::string const signature = Sign(main_, sealed_++, message, size);
        sealed.insert(sealed.end(), message, message + size);
        sealed.insert(sealed.end(), signature.begin(), signature.end());
    }

    bool Open(std::uint8_t const* sealed, std::size_t size, Bytes& message) override
    {
        if (broken_ || size < SignatureSize) return false;
        std::string const signature = Sign(!main_, opened_++, sealed, size - SignatureSize);
        broken_ = !std::equal(signature.begin(), signature.end(), sealed + (size - SignatureSize));
        if (!broken_) message.assign(sealed, sealed + (size - SignatureSize));
        return !broken_;
    }

private:
    std::string Sign(bool fromMain, std::uint64_t number, std::uint8_t const* message, std::size_t size) const
    {
        artifacts::Sha256 hasher;
        std::string const place = terms_ + (fromMain ? ">" : "<") + std::to_string(number);
        hasher.Update(place.data(), place.size());
        hasher.Update(message, size);
        return hasher.HexDigest();
    }

    bool main_;
    std::string terms_;
    std::uint64_t sealed_ = 0;
    std::uint64_t opened_ = 0;
    bool broken_ = false;
};

class Fake final : public Protection
{
public:
    void Random(std::uint8_t* bytes, std::size_t count) const override
    {
        static std::mutex mutex;
        static std::mt19937 random{std::random_device{}()};
        std::lock_guard<std::mutex> const lock(mutex);
        std::generate_n(bytes, count, [] { return static_cast<std::uint8_t>(random()); });
    }
    std::unique_ptr<Session> OpenSession(SessionTerms const& terms) const override { return std::make_unique<FakeSession>(terms); }
};

} // namespace

Protection const& FakeProtection()
{
    static Fake const protection;
    return protection;
}

} // namespace ppokit::distributed::test
