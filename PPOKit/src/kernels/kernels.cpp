// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Which level of the loops of ppokit/graph/kernels.hpp this processor runs.
#include "levels.hpp"

#include <cstdlib>
#include <cstring>
#include <initializer_list>

#if PPOKIT_KERNELS_X86 && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ppokit::graph::kernels {
namespace {

/** @brief The processor has the instructions of a level and the system saves its registers. */
bool Runs(Level level) noexcept
{
    if (level == Level::Baseline)
    {
        return true;
    }
#if PPOKIT_KERNELS_X86 && defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7)
    {
        return false;
    }
    __cpuid(registers, 1);
    constexpr int SavesRegisters = 1 << 27;
    if ((registers[2] & SavesRegisters) == 0)
    {
        return false;
    }
    unsigned long long const saved = _xgetbv(0);
    __cpuidex(registers, 7, 0);
    if (level == Level::Avx2)
    {
        return (registers[1] & (1 << 5)) != 0 && (saved & 0x6U) == 0x6U;
    }
    return (registers[1] & (1 << 16)) != 0 && (saved & 0xE6U) == 0xE6U;
#elif PPOKIT_KERNELS_X86
    __builtin_cpu_init();
    return level == Level::Avx2 ? __builtin_cpu_supports("avx2") != 0 : __builtin_cpu_supports("avx512f") != 0;
#else
    return false;
#endif
}

/** @brief Widest(), or the lower level the environment asks for. */
Table const* Choose() noexcept
{
    Level level = Widest();
    char const* const asked = std::getenv("PPOKIT_SIMD");
    if (asked != nullptr && std::strcmp(asked, "baseline") == 0)
    {
        level = Level::Baseline;
    }
    else if (asked != nullptr && std::strcmp(asked, "avx2") == 0 && At(Level::Avx2) != nullptr)
    {
        level = Level::Avx2;
    }
    return At(level);
}

} // namespace

Table const* At(Level level) noexcept
{
    if (!Runs(level))
    {
        return nullptr;
    }
    switch (level)
    {
    case Level::Avx512:
        return detail::Avx512Table();
    case Level::Avx2:
        return detail::Avx2Table();
    case Level::Baseline:
        break;
    }
    return detail::BaselineTable();
}

Level Widest() noexcept
{
    for (Level const level : {Level::Avx512, Level::Avx2})
    {
        if (At(level) != nullptr)
        {
            return level;
        }
    }
    return Level::Baseline;
}

Table const& Active() noexcept
{
    static Table const& chosen = *Choose();
    return chosen;
}

} // namespace ppokit::graph::kernels
