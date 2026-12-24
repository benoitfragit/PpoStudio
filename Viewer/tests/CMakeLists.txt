# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Command line, replay switching and logical viewport metrics, without a window.
add_executable(PPOKitViewerOptionsTests viewer_options_tests.cpp "${PROJECT_SOURCE_DIR}/Viewer/playback/viewer_options.cpp"
    "${PROJECT_SOURCE_DIR}/Viewer/playback/replay_switch.cpp")
target_include_directories(PPOKitViewerOptionsTests PRIVATE
    "${PROJECT_SOURCE_DIR}/Viewer/playback" "${PROJECT_SOURCE_DIR}/Viewer/render")
target_link_libraries(PPOKitViewerOptionsTests PRIVATE PPOKit::View)
add_test(NAME PPOKitViewerOptionsTests COMMAND PPOKitViewerOptionsTests)
if(TARGET pong_visualiser)
    add_dependencies(PPOKitViewerOptionsTests pong_visualiser)
    add_test(NAME PPOKitPongReplaySwitchTests COMMAND PPOKitViewerOptionsTests "$<TARGET_FILE:pong_visualiser>")
endif()

add_executable(PPOKitXrayTests xray_tests.cpp)
target_link_libraries(PPOKitXrayTests PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
add_test(NAME PPOKitXrayTests COMMAND PPOKitXrayTests)

add_executable(PPOKitXrayPanelTests xray_panel_tests.cpp "${PROJECT_SOURCE_DIR}/Viewer/xray/xray_panel.cpp")
target_include_directories(PPOKitXrayPanelTests PRIVATE "${PROJECT_SOURCE_DIR}/Viewer/xray")
target_link_libraries(PPOKitXrayPanelTests PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
add_test(NAME PPOKitXrayPanelTests COMMAND PPOKitXrayPanelTests)

add_executable(PPOKitShiftControllerTests shift_controller_tests.cpp
    "${PROJECT_SOURCE_DIR}/Viewer/xray/shift_controller.cpp")
target_include_directories(PPOKitShiftControllerTests PRIVATE
    "${PROJECT_SOURCE_DIR}/Viewer/xray" "${PROJECT_SOURCE_DIR}/Viewer/playback")
target_link_libraries(PPOKitShiftControllerTests PRIVATE PPOKit::XrayProbe PPOKit::View)
add_test(NAME PPOKitShiftControllerTests COMMAND PPOKitShiftControllerTests)
set_tests_properties(PPOKitShiftControllerTests PROPERTIES TIMEOUT 20)
