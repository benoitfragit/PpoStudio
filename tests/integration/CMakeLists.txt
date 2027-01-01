# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Existing networks keep their identity and their numbers when blocks are added.
# network.json of Pong names its Visualiseur (the observer of its world): the test finds it in the build.
# The frozen fingerprints use repository-relative paths. Stage only their JSON
# inputs under the original names alongside the generated Reach project.
file(GLOB _fixture_json CONFIGURE_DEPENDS RELATIVE "${PPOKIT_TEST_FIXTURES}" "${PPOKIT_TEST_FIXTURES}/*/task.json"
    "${PPOKIT_TEST_FIXTURES}/*/*graph*.json" "${PPOKIT_TEST_FIXTURES}/*/network.json")
foreach (_file IN LISTS _fixture_json)
    configure_file("${PPOKIT_TEST_FIXTURES}/${_file}" "${PROJECT_BINARY_DIR}/tests/fixtures/${_file}" COPYONLY)
endforeach()
foreach (_file task.json network.json)
    configure_file("${PPOKIT_TEST_PONG}/${_file}" "${PROJECT_BINARY_DIR}/games/pong/${_file}" COPYONLY)
endforeach()
ppokit_add_test(PPOKitNetworkIdentityTests
    SOURCES network_identity_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Engine
    DEFINITIONS
        PPOKIT_SOURCE_DIR="${PROJECT_BINARY_DIR}"
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
    DEPENDS pong_visualiser generate_reach)

ppokit_add_test(PPOKitComponentTests
    SOURCES component_tests.cpp
    LIBRARIES PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Engine
    DEFINITIONS
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
        PPOKIT_TEST_COMPONENTS_NAME="ppokit_test_components"
        PPOKIT_NOT_A_COMPONENT="$<TARGET_FILE:ppokit_not_a_component>"
        PPOKIT_SAMPLE_TASK="${PPOKIT_TEST_FIXTURES}/tasks/sample_task.json"
        PPOKIT_OBSERVER_TASK="${PPOKIT_TEST_FIXTURES}/tasks/observer_task.json"
        PPOKIT_CORRIDOR_TASK="${PPOKIT_TEST_FIXTURES}/corridor/task.json"
    DEPENDS ppokit_test_components ppokit_not_a_component)

ppokit_add_test(PPOKitViewTests
    SOURCES view_tests.cpp
    LIBRARIES PPOKit::View
    DEFINITIONS PPOKIT_TEST_VIEW="$<TARGET_FILE:ppokit_test_view>"
    DEPENDS ppokit_test_view)

# The network tests recursively clone their input for destructive checks.
# Give them runtime data only, keeping generated C++ out of the scratch projects.
set(_reach "${PPOKIT_TEST_REACH_DIR}")
set(_reach_data "${CMAKE_CURRENT_BINARY_DIR}/reach_data")
add_custom_command(OUTPUT "${_reach_data}/task.json" "${_reach_data}/network.json" "${_reach_data}/training.json"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${_reach_data}"
    COMMAND "${CMAKE_COMMAND}" -E copy "${_reach}/task.json" "${_reach}/network.json" "${_reach}/training.json" "${_reach_data}"
    DEPENDS generate_reach "${_reach}/task.json" "${_reach}/network.json" "${_reach}/training.json"
    VERBATIM)
ppokit_add_test(PPOKitNetworkLibraryTests
    SOURCES network_library_tests.cpp "${_reach_data}/task.json"
    LIBRARIES PPOKit::Network PPOKit::Core PPOKit::Schema PPOKit::Training PPOKit::Live PPOKit::Engine
    DEFINITIONS
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_REACH_DIR="${_reach_data}"
        PPOKIT_TEAM_LINE_NETWORK="$<TARGET_FILE:team_line_network>"
        PPOKIT_REACH_NETWORK="$<TARGET_FILE:reach_network>"
        PPOKIT_NOT_A_NETWORK="$<TARGET_FILE:ppokit_not_a_component>"
        PPOKIT_SAMPLE_TASK="${PPOKIT_TEST_FIXTURES}/tasks/sample_task.json"
    DEPENDS reach_network ppokit_graph_network ppokit_not_a_component team_line_network)
target_include_directories(PPOKitNetworkLibraryTests PRIVATE "${_reach}")
ppokit_generate_task_layout(TARGET PPOKitNetworkLibraryTests TASK "${PPOKIT_TEST_REACH_TASK}" HEADER reach_layout.hpp)

add_subdirectory(ppokit_run)

ppokit_add_test(PPOKitRewardProbeTests
    SOURCES reward_probe_tests.cpp
    LIBRARIES PPOKit::Editor
    DEFINITIONS
        PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        PPOKIT_STRICT_GAME_TASK="${PPOKIT_TEST_FIXTURES}/tasks/strict_game_task.json"
        PPOKIT_STRICT_GAME_ENVIRONMENT="$<TARGET_FILE:strict_game_environment>"
    DEPENDS ppokit-run strict_game_environment
    UTF8_PATHS)

# --- Projects that can be watched: world, environment, observer and view agree -----------
add_executable(PPOKitWatchableTests watchable_project_tests.cpp)
target_link_libraries(PPOKitWatchableTests PRIVATE PPOKit::TestSupport PPOKit::Network PPOKit::Schema PPOKit::View PPOKit::Core
    PPOKit::Engine)
# ppokit_add_watchable_test(<name> <project folder> <environment target> <Visualiseur target>)
function(ppokit_add_watchable_test name project environment visualiser)
    add_dependencies(PPOKitWatchableTests ${environment} ${visualiser})
    ppokit_add_command_test(PPOKitWatchable_${name}
        COMMAND PPOKitWatchableTests "${project}" "$<TARGET_FILE:${environment}>" "$<TARGET_FILE:${visualiser}>")
endfunction()
if (PPOSTUDIO_BUILD_GAMES)
    ppokit_add_watchable_test(pong "${PPOKIT_TEST_PONG}" pong_environment pong_visualiser)
endif()
foreach (_name pong_template team memory)
    ppokit_add_watchable_test(scaffold_${_name} "${PPOKIT_TEST_SCAFFOLD_DIR}/${_name}"
        ${_name}_environment ${_name}_visualiser)
endforeach()

# Build the installed example as a user would. No network, external images or Python modules.
if (PPOKIT_TEST_INSTALLATION AND PPOSTUDIO_BUILD_GAMES AND Python3_FOUND)
    ppokit_add_command_test(PPOKitPlates
        COMMAND "${CMAKE_COMMAND}" -E env "CXX=${CMAKE_CXX_COMPILER}" "CXXFLAGS=${CMAKE_CXX_FLAGS}"
            "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/plates.py"
            "${PPOKIT_TEST_INSTALLED_DIR}" "${CMAKE_INSTALL_DATAROOTDIR}" "$<TARGET_FILE:PPOKitWatchableTests>"
            "${CMAKE_COMMAND}" "$<CONFIG>" "${CMAKE_SHARED_LIBRARY_SUFFIX}" "${CMAKE_SHARED_MODULE_SUFFIX}")
    set_tests_properties(PPOKitPlates PROPERTIES FIXTURES_REQUIRED ppokit_installed)

    # The optional augmenter only needs a local font and the three Python packages.
    ppokit_add_command_test(PPOKitPlatesAugment
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/plates_augment.py"
            "${PPOKIT_TEST_INSTALLED_DIR}/${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/plates/augment.py"
            "${CMAKE_COMMAND}"
        SKIP_CODE 77)
    set_tests_properties(PPOKitPlatesAugment PROPERTIES FIXTURES_REQUIRED ppokit_installed)
endif()
