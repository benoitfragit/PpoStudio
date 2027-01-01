# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The templates through the library: the list, the refusals, files that load.
ppokit_add_test(PPOKitScaffoldTests SOURCES scaffold_tests.cpp LIBRARIES PPOKit::Schema PPOKit::Scaffold PPOKit::Engine)
