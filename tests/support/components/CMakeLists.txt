# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Component DLLs built with the SDK, loaded by the component tests.
add_library(ppokit_test_components MODULE test_components.cpp)
target_link_libraries(ppokit_test_components PRIVATE PPOKit::ComponentSdk)
add_library(ppokit_not_a_component MODULE not_a_component.cpp)
target_link_libraries(ppokit_not_a_component PRIVATE PPOKit::ComponentSdk)

# A Visualiseur DLL (observer + view) and the viewer session, without a window.
add_library(ppokit_test_view MODULE test_view.cpp)
target_link_libraries(ppokit_test_view PRIVATE PPOKit::ComponentSdk PPOKit::Live)
