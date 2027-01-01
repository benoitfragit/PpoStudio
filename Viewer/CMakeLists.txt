# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The models of the playback and of the X-ray have no window: the headless tests run them too.
add_subdirectory(playback)
add_subdirectory(xray)
add_subdirectory(window)
if (PPOSTUDIO_BUILD_DESKTOP)
    add_subdirectory(render)

    add_executable(ppokit-viewer main.cpp)
    ppokit_use_utf8_paths(ppokit-viewer)
    target_link_libraries(ppokit-viewer PRIVATE PPOStudio::ViewerRender PPOStudio::ViewerPlayback PPOStudio::ViewerXray
        PPOStudio::DesktopWindow PPOKit::View PPOKit::XrayProbe raylib nlohmann_json::nlohmann_json)
    target_compile_definitions(ppokit-viewer PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
    ppokit_register_program(ppokit-viewer)
endif()
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
