# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# --- ppokit::view : Visualiseur views fed in UDP, for ppokit-viewer (no graphics library) ---
add_library(ppokit_view STATIC view_library.cpp)
add_library(PPOKit::View ALIAS ppokit_view)
target_include_directories(ppokit_view PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_view PUBLIC cxx_std_17)
target_link_libraries(ppokit_view PUBLIC PPOKit::Live PPOKit::Component)
