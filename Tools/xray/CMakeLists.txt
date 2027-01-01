# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Decision X-ray: ppokit.xray/1 files (PPOKit/engine/ppokit/view/xray.hpp, header-only + nlohmann_json) and the host-side
# shadow of a played policy. ppokit-run links it for `eval --replay --xray` and `timeline --xray`; the panel model of the
# viewer is in Viewer/xray.
add_library(ppokit_xray_probe STATIC assistant_xray.cpp xray_probe.cpp xray_shift.cpp)
add_library(PPOKit::XrayProbe ALIAS ppokit_xray_probe)
target_include_directories(ppokit_xray_probe PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(ppokit_xray_probe PUBLIC cxx_std_17)
# PPOKit::Editor: the command the assistant prints is quoted as the Console of Studio quotes its own.
target_link_libraries(ppokit_xray_probe PUBLIC PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts
    PPOKit::Editor nlohmann_json::nlohmann_json)
