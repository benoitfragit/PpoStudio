# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
ppokit_distributed_module(protection Protection pairing_code.cpp sodium_protection.cpp)
target_link_libraries(ppokit_distributed_protection PRIVATE ppostudio_sodium)
