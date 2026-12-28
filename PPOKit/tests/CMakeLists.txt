# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
include(Core.cmake)
include(Graph.cmake)
include(Runtime.cmake)
include(Schema.cmake)
include(Compute.cmake)

# Decoded images, frame history and UTF-8 bytes from a game, with the public headers alone.
add_executable(PPOKitMediaTests environment/media_tests.cpp)
target_link_libraries(PPOKitMediaTests PRIVATE PPOKit::Core)
add_test(NAME PPOKitMediaTests COMMAND PPOKitMediaTests)
