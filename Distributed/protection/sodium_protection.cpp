// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/protection/sodium_protection.cpp
 * @brief The only file that includes libsodium (tests/distributed_includes.py checks it).
 * @details keys = BLAKE2b-512(key = the 16 characters of the code,
 *                             label | protocol | main | worker | nonce of main | nonce of worker)
 * The first half is the key from the main computer to the worker, the second one the key back. Each direction is then one
 * crypto_secretstream_xchacha20poly1305, whose header goes in front of its first message. Each field has a fixed size, so
 * that two different sets of terms never give the same bytes. The code has 80 random bits: no slow hash is needed.
 */
#include "protection/protection.hpp"

#include <sodium.h>

#include <algorithm>
#include <stdexcept>

namespace ppokit::distributed::protection {
namespace {

constexpr char Label[] = "PPOStudio computers, session keys";
constexpr std::size_t KeySize = crypto_secretstream_xchacha20poly1305_KEYBYTES;
constexpr std::size_t HeaderSize = crypto_secretstream_xchacha20poly1305_HEADERBYTES;
constexpr std::size_t TagSize = crypto_secretstream_xchacha20poly1305_ABYTES;
static_assert(PairingCode::Characters >= crypto_generichash_KEYBYTES_MIN && 2 * KeySize == crypto_generichash_BYTES_MAX,
    "the code is a key of BLAKE2b, whose longest digest is two keys");

/** @brief Bytes wiped when they go away. */
template<std::size_t Size>
struct Secret final
{
    Secret() = default;
    ~Secret() { sodium_memzero(bytes.data(), bytes.size()); }
    Secret(Secret const&) = delete;
    Secret& operator=(Secret const&) = delete;
    std::array<std::uint8_t, Size> bytes{};
};

void DeriveKeys(SessionTerms const& terms, Secret<2 * KeySize>& keys)
{
    crypto_generichash_state state;
    std::uint8_t const protocol[2] = {static_cast<std::uint8_t>(terms.protocol & 0xFFU), static_cast<std::uint8_t>(terms.protocol >> 8U)};
    std::string const& code = terms.code.Text();
    bool const derived =
        crypto_generichash_init(&state, reinterpret_cast<unsigned char const*>(code.data()), code.size(), keys.bytes.size()) == 0
        && crypto_generichash_update(&state, reinterpret_cast<unsigned char const*>(Label), sizeof Label) == 0
        && crypto_generichash_update(&state, protocol, sizeof protocol) == 0
        && crypto_generichash_update(&state, terms.main.data(), terms.main.size()) == 0
        && crypto_generichash_update(&state, terms.worker.data(), terms.worker.size()) == 0
        && crypto_generichash_update(&state, terms.mainNonce.data(), terms.mainNonce.size()) == 0
        && crypto_generichash_update(&state, terms.workerNonce.data(), terms.workerNonce.size()) == 0
        && crypto_generichash_final(&state, keys.bytes.data(), keys.bytes.size()) == 0;
    sodium_memzero(&state, sizeof state);
    if (!derived) throw std::runtime_error("the keys of the session cannot be derived");
}

class SodiumSession final : public Session
{
public:
    explicit SodiumSession(SessionTerms const& terms)
    {
        Secret<2 * KeySize> keys;
        DeriveKeys(terms, keys);
        bool const main = terms.side == Side::Main;
        std::copy_n(keys.bytes.begin() + (main ? 0 : KeySize), KeySize, sealKey_.bytes.begin());
        std::copy_n(keys.bytes.begin() + (main ? KeySize : 0), KeySize, openKey_.bytes.begin());
    }

    ~SodiumSession() override
    {
        sodium_memzero(&sealing_, sizeof sealing_);
        sodium_memzero(&opening_, sizeof opening_);
    }

    std::size_t Overhead() const noexcept override { return HeaderSize + TagSize; }

    void Seal(std::uint8_t const* message, std::size_t size, Bytes& sealed) override
    {
        std::size_t at = sealed.size();
        sealed.resize(at + (sealed_ ? 0 : HeaderSize) + size + TagSize);
        if (!sealed_)
        {
            if (crypto_secretstream_xchacha20poly1305_init_push(&sealing_, sealed.data() + at, sealKey_.bytes.data()) != 0)
                throw std::runtime_error("the channel cannot be protected");
            at += HeaderSize;
            sealed_ = true;
        }
        if (crypto_secretstream_xchacha20poly1305_push(&sealing_, sealed.data() + at, nullptr, message, size, nullptr, 0,
                crypto_secretstream_xchacha20poly1305_TAG_MESSAGE) != 0)
            throw std::runtime_error("the message cannot be protected");
    }

    bool Open(std::uint8_t const* sealed, std::size_t size, Bytes& message) override
    {
        if (broken_) return false;
        broken_ = true;
        if (!opened_)
        {
            if (size < HeaderSize || crypto_secretstream_xchacha20poly1305_init_pull(&opening_, sealed, openKey_.bytes.data()) != 0)
                return false;
            sealed += HeaderSize;
            size -= HeaderSize;
            opened_ = true;
        }
        if (size < TagSize) return false;
        // One byte more, so that even an empty message has an address.
        message.resize(size - TagSize + 1);
        unsigned char tag = 0;
        if (crypto_secretstream_xchacha20poly1305_pull(&opening_, message.data(), nullptr, &tag, sealed, size, nullptr, 0) != 0)
        {
            message.clear();
            return false;
        }
        message.pop_back();
        broken_ = false;
        return true;
    }

private:
    Secret<KeySize> sealKey_;
    Secret<KeySize> openKey_;
    crypto_secretstream_xchacha20poly1305_state sealing_{};
    crypto_secretstream_xchacha20poly1305_state opening_{};
    bool sealed_ = false;
    bool opened_ = false;
    bool broken_ = false;
};

class Sodium final : public Protection
{
public:
    Sodium()
    {
        if (sodium_init() < 0) throw std::runtime_error("libsodium cannot start: this computer gives no random numbers");
    }
    void Random(std::uint8_t* bytes, std::size_t count) const override { randombytes_buf(bytes, count); }
    std::unique_ptr<Session> OpenSession(SessionTerms const& terms) const override { return std::make_unique<SodiumSession>(terms); }
};

} // namespace

Protection const& SodiumProtection()
{
    static Sodium const protection;
    return protection;
}

} // namespace ppokit::distributed::protection
