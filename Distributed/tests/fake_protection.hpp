// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/tests/fake_protection.hpp
 * @brief A Protection that hides nothing, so that the tests of the transport do not depend on the cipher.
 * @details Only here: ppokit_test_protection is a library of the tests, and no program names it
 * (tests/distributed_includes.py). It keeps the promises the transport relies on (order, integrity, both ends know the
 * code) without any secrecy: each message is followed by the SHA-256 of the terms, the direction, its number and itself.
 */
#pragma once

#include "protection/protection.hpp"

namespace ppokit::distributed::test {

protection::Protection const& FakeProtection();

} // namespace ppokit::distributed::test
