# ppokit-viewer: a window on the world of a run (Visualiseur views fed in UDP), with raylib.
# Built with the desktop application, which provides raylib.
# viewer_options.cpp and replay_switch.cpp are pure (also built by PPOKitViewerOptionsTests).
add_executable(ppokit-viewer main.cpp raylib_draw.cpp raylib_draw.hpp viewer_options.cpp viewer_options.hpp
    replay_switch.cpp replay_switch.hpp)
target_link_libraries(ppokit-viewer PRIVATE PPOKit::View raylib)
# The decision X-ray panel: xray_panel.cpp is the pure model (also built by PPOKitXrayPanelTests), xray_panel_draw.cpp its raylib drawing.
target_sources(ppokit-viewer PRIVATE xray_panel.cpp xray_panel_draw.cpp xray_panel.hpp)
target_link_libraries(ppokit-viewer PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(ppokit-viewer PRIVATE cxx_std_17)
# The studio launches it from an observer's "View" button.
ppokit_register_program(ppokit-viewer)
