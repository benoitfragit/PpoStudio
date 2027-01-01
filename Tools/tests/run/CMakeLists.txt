# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The campaigns on several threads, with the reach game and scripted policies.
ppokit_add_test(PPOKitCampaignPlayerTests
    SOURCES campaign_player_tests.cpp
    LIBRARIES PPOKit::RunCore PPOKit::XrayProbe PPOKit::Network PPOKit::Live
    DEFINITIONS
        PPOKIT_REACH_DIR="${PPOKIT_TEST_REACH_DIR}"
        PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
        PPOKIT_REACH_SERIAL_ENVIRONMENT="$<TARGET_FILE:reach_serial_environment>"
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
    DEPENDS generate_reach ppokit_graph_network reach_test_environment reach_serial_environment)

# The opponents of self-play, with the duel.
if (PPOSTUDIO_BUILD_GAMES)
    ppokit_add_test(PPOKitOpponentsTests
        SOURCES opponents_tests.cpp
        LIBRARIES
            PPOKit::RunCore PPOKit::Schema PPOKit::Network PPOKit::Artifacts nlohmann_json::nlohmann_json Threads::Threads
        DEFINITIONS
            PPOKIT_DUEL_PROJECT="${PROJECT_SOURCE_DIR}/examples/duel/project"
            PPOKIT_DUEL_ENVIRONMENT="$<TARGET_FILE:duel_environment>"
            PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        DEPENDS ppokit_graph_network duel_environment)
endif()

if (PPOSTUDIO_BUILD_DISTRIBUTED)
    # The same campaigns shared with programs that answer well, badly or no more; and ppokit-run with two real workers.
    ppokit_add_test(PPOKitSharedCampaignTests
        SOURCES shared_campaign_tests.cpp
        LIBRARIES
            PPOKit::RunCore PPOKit::XrayProbe PPOKit::Network PPOKit::Live PPOStudio::DistributedCoordinator
            PPOStudio::DistributedScheduling
        DEFINITIONS
            PPOKIT_REACH_DIR="${PPOKIT_TEST_REACH_DIR}"
            PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
            PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        DEPENDS generate_reach ppokit_graph_network reach_test_environment)

    # The environments of a training played by such programs, late or damaged too.
    ppokit_add_test(PPOKitCollectionPlayerTests
        SOURCES collection_player_tests.cpp
        LIBRARIES
            PPOKit::RunCore PPOKit::XrayProbe PPOKit::Network PPOKit::Live PPOStudio::DistributedCoordinator
            PPOStudio::DistributedScheduling
        DEFINITIONS
            PPOKIT_REACH_DIR="${PPOKIT_TEST_REACH_DIR}"
            PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
            PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        DEPENDS generate_reach ppokit_graph_network reach_test_environment)

    ppokit_add_test(PPOKitTrialTests
        SOURCES trial_tests.cpp
        LIBRARIES PPOKit::RunCore PPOKit::Editor PPOKit::Network nlohmann_json::nlohmann_json)

    if (Python3_FOUND AND PPOSTUDIO_BUILD_GAMES)
        foreach (part eval trials)
            ppokit_add_command_test(PPOKitSharedWork_${part}
                COMMAND "${Python3_EXECUTABLE}" "${PPOKIT_TEST_DIR}/shared_work.py" "$<TARGET_FILE:ppokit-run>"
                    "$<TARGET_FILE:ppokit-worker>" "${PROJECT_SOURCE_DIR}/examples/duel/project" ${part})
        endforeach()
    endif()
endif()

# The options of ppokit-run against its help.
ppokit_add_test(PPOKitRunOptionsTests SOURCES run_options_tests.cpp LIBRARIES PPOKit::RunCore)

# The copy of a project, with the folders beside it that it reads.
ppokit_add_test(PPOKitProjectCopyTests
    SOURCES project_copy_tests.cpp
    LIBRARIES PPOKit::RunCore PPOKit::Schema PPOKit::Network nlohmann_json::nlohmann_json)
