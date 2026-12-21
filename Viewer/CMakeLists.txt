# Playback and X-ray models also run in the headless test suite.
add_executable(ppokit-viewer main.cpp
    playback/viewer_options.cpp playback/replay_switch.cpp
    render/raylib_draw.cpp render/xray_panel_draw.cpp
    xray/xray_panel.cpp xray/shift_controller.cpp)
target_include_directories(ppokit-viewer PRIVATE playback render xray)
target_link_libraries(ppokit-viewer PRIVATE PPOKit::View PPOKit::XrayProbe raylib nlohmann_json::nlohmann_json)
target_compile_features(ppokit-viewer PRIVATE cxx_std_17)
ppokit_register_program(ppokit-viewer)
