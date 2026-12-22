add_subdirectory(editor)
if (NOT PPOSTUDIO_BUILD_DESKTOP)
    return()
endif()

# PPOStudio: block graph editor, training dashboard and PPO settings (ImGui views, raylib window).
# Built with PPOSTUDIO_BUILD_DESKTOP; cmake/Dependencies.cmake provides imgui, imnodes, implot, raylib and rlImGui.

add_library(ppokit_studio_view STATIC
    app/studio_app.cpp
    app/start_view.cpp
    app/project_window.cpp
    app/file_dialogs.cpp
    views/overview_view.cpp
    views/graph_editor_view.cpp
    views/scenario_view.cpp
    views/evaluation_view.cpp
    views/time_machine_view.cpp
    views/input_shift_panel.cpp
    training/training_dashboard_view.cpp
    training/train_settings_view.cpp
    training/launch_settings.cpp
    training/tune_panel.cpp
    training/seed_trial_panel.cpp
    ui/studio_icons.cpp
    ui/studio_theme.cpp
    ui/view_layout.cpp
    ui/help_tooltip.cpp
    ui/open_file.cpp
    ui/settings_form.cpp)
target_include_directories(ppokit_studio_view PUBLIC app views training ui)
target_link_libraries(ppokit_studio_view PUBLIC PPOKit::Editor PPOKit::Live PPOKit::Artifacts PPOKit::Scaffold PPOKit::Network imgui imnodes implot)
if (WIN32)
    # Native folder and file pickers (IFileOpenDialog).
    target_link_libraries(ppokit_studio_view PRIVATE ole32 shell32)
endif()
target_link_libraries(ppokit_studio_view PUBLIC PPOKit::XrayProbe)
target_compile_features(ppokit_studio_view PUBLIC cxx_std_17)

add_executable(ppokit-studio main.cpp "${PROJECT_SOURCE_DIR}/Viewer/render/desktop_window.cpp")
target_include_directories(ppokit-studio PRIVATE "${PROJECT_SOURCE_DIR}/Viewer/render")
target_link_libraries(ppokit-studio PRIVATE ppokit_studio_view raylib rlImGui)
# Where the studio finds the programs of the projects (ppokit_register_program).
target_compile_definitions(ppokit-studio PRIVATE
    PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
