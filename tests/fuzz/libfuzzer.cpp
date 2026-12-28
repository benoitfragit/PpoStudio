// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/fuzz/libfuzzer.cpp
 * @brief The same targets for libFuzzer, which looks for contents that reach new code. PPOKIT_FUZZ_TARGET names the target.
 */
#include "damage.hpp"
#include "fuzz_target.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" std::size_t LLVMFuzzerMutate(std::uint8_t* data, std::size_t size, std::size_t largest);

namespace {

using namespace ppokit;

fuzz::Target const& Chosen()
{
    static fuzz::Target const& chosen = []() -> fuzz::Target const& {
        char const* const name = std::getenv("PPOKIT_FUZZ_TARGET");
        for (fuzz::Target const& target : fuzz::Targets())
            if (name != nullptr && target.name == name) return target;
        std::fprintf(stderr, "PPOKIT_FUZZ_TARGET must name one of these:\n");
        for (fuzz::Target const& target : fuzz::Targets()) std::printf("%s\n", target.name.c_str());
        std::exit(1);
    }();
    return chosen;
}

fuzz::Damage const& Damages()
{
    static fuzz::Damage const damages(Chosen().seeds(), Chosen().pieces == nullptr ? std::vector<std::string>() : Chosen().pieces(),
        Chosen().gentle);
    return damages;
}

} // namespace

extern "C" int LLVMFuzzerInitialize(int*, char***)
{
    (void)Damages();
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(std::uint8_t const* data, std::size_t size)
{
    (void)fuzz::Refusal(Chosen(), std::string(reinterpret_cast<char const*>(data), size));
    return 0;
}

extern "C" std::size_t LLVMFuzzerCustomMutator(std::uint8_t* data, std::size_t size, std::size_t largest, unsigned seed)
{
    // Half of its own changes, which follow what the code compares; half of ours, which know the words of the files.
    if (seed % 2 == 0) return LLVMFuzzerMutate(data, size, largest);
    std::string content(reinterpret_cast<char const*>(data), size);
    auto const& sound = Damages().Sound();
    // A sound content now and then: libFuzzer starts from nothing.
    if (size < 2 || seed % 64 == 1) content = sound[seed / 64 % sound.size()];
    Damages()(content, seed);
    std::size_t const kept = content.size() < largest ? content.size() : largest;
    std::memcpy(data, content.data(), kept);
    return kept;
}
