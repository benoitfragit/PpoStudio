# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Command line, replay switching and logical viewport metrics, without a window.
ppokit_add_test(PPOKitViewerOptionsTests
    SOURCES viewer_options_tests.cpp
    LIBRARIES PPOStudio::ViewerPlayback PPOStudio::WindowFit PPOKit::View
    DEPENDS pong_visualiser)
ppokit_add_command_test(PPOKitPongReplaySwitchTests COMMAND PPOKitViewerOptionsTests "$<TARGET_FILE:pong_visualiser>")

ppokit_add_test(PPOKitXrayTests
    SOURCES xray_tests.cpp
    LIBRARIES PPOKit::Core PPOKit::Engine nlohmann_json::nlohmann_json)
ppokit_add_test(PPOKitXrayPanelTests
    SOURCES xray_panel_tests.cpp
    LIBRARIES PPOStudio::ViewerXray PPOKit::Core nlohmann_json::nlohmann_json)
ppokit_add_test(PPOKitShiftControllerTests
    SOURCES shift_controller_tests.cpp
    LIBRARIES PPOStudio::ViewerXray PPOKit::XrayProbe PPOKit::View
    TIMEOUT 20)
