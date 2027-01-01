# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::component : black-box component DLLs (C ABI, loader, C++ client) ---
add_library(ppokit_component STATIC library.cpp native_module.cpp)
add_library(PPOKit::Component ALIAS ppokit_component)
target_include_directories(ppokit_component PUBLIC ${PPOKIT_INCLUDE_DIRS} PRIVATE "${PPOKIT_ENGINE_DIR}")
target_compile_features(ppokit_component PUBLIC cxx_std_17)
target_link_libraries(ppokit_component PUBLIC ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json)
# Component DLLs only need the C ABI and the header-only SDK.
add_library(ppokit_component_sdk INTERFACE)
add_library(PPOKit::ComponentSdk ALIAS ppokit_component_sdk)
target_include_directories(ppokit_component_sdk INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_component_sdk INTERFACE cxx_std_17)
