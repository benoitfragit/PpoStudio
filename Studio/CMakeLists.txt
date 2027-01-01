# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
add_subdirectory(editor)
if (PPOSTUDIO_BUILD_DESKTOP)
    # PPOStudio: block graph editor, training dashboard and PPO settings (ImGui views, raylib window).
    # cmake/Dependencies.cmake provides imgui, imnodes, implot, raylib and rlImGui.
    # One library for the folders of the window, which include each other: each folder adds its own sources.
    add_library(ppokit_studio_view STATIC)
    add_library(PPOStudio::StudioView ALIAS ppokit_studio_view)
    target_link_libraries(ppokit_studio_view PUBLIC PPOKit::Editor PPOKit::Live PPOKit::Artifacts PPOKit::Scaffold
        PPOKit::Network PPOKit::XrayProbe imgui imnodes implot)
    if (WIN32)
        # Native folder and file pickers (IFileOpenDialog).
        target_link_libraries(ppokit_studio_view PRIVATE ole32 shell32)
    endif()
    target_compile_features(ppokit_studio_view PUBLIC cxx_std_17)
    add_subdirectory(app)
    add_subdirectory(views)
    add_subdirectory(training)
    add_subdirectory(ui)
    # The one-click Pong demo: the task and the network of the example, with settings of its own.
    set(_pong "${PROJECT_SOURCE_DIR}/examples/pong")
    ppokit_embed_files(TARGET ppokit_studio_view HEADER pong_demo_files.hpp NAMESPACE ppokit::studio::pong_demo FILES
        ProjectJson ${_pong}/demo/project.json
        TrainingJson ${_pong}/demo/training.json
        ValidationJson ${_pong}/demo/validation.json
        TaskJson ${_pong}/project/task.json
        NetworkJson ${_pong}/project/network.json
        ConfirmationJson ${_pong}/project/eval/confirmation.json)

    add_executable(ppokit-studio main.cpp)
    ppokit_use_utf8_paths(ppokit-studio)
    target_link_libraries(ppokit-studio PRIVATE PPOStudio::StudioView PPOStudio::DesktopWindow raylib rlImGui)
    # Where the studio finds the programs of the projects (ppokit_register_program).
    target_compile_definitions(ppokit-studio PRIVATE
        PPOKIT_PROGRAM_REGISTRY="${PPOSTUDIO_PROGRAM_REGISTRY}")
    # Where an installed studio finds the built Pong example, from its own folder (examples/pong/CMakeLists.txt).
    file(RELATIVE_PATH _bin_to_pong "/prefix/${CMAKE_INSTALL_BINDIR}" "/prefix/${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/pong")
    target_compile_definitions(ppokit-studio PRIVATE PPOSTUDIO_INSTALLED_PONG="${_bin_to_pong}")
endif()
if (PPOSTUDIO_BUILD_TESTS)
    add_subdirectory(tests)
endif()
