# PPOStudio: the PPO and MAPPO toolkit (libraries, ppokit-run, ppokit-studio, ppokit-viewer,
# ppokit-new, ppokit-codegen, ppokit-artifact) and its SDK.
#
# The public headers live under include/ppokit and never expose a backend
# (rl_tools), a simulator or a GUI library.
# The examples live here: games/ (Pong, shipped as an example) and the templates of ppokit-new
# (src/tools/templates; tests/scaffold/<template> are their reference outputs, regenerated and
# compared by the tests). PPOTrial, a separate repository, holds larger projects that the studio
# tests also open when PPOSTUDIO_PPOTRIAL_DIR names a checkout.
cmake_minimum_required(VERSION 3.21)
project(PPOStudio VERSION 0.4.0 LANGUAGES C CXX)

option(PPOSTUDIO_BUILD_DESKTOP "Build the desktop programs (ppokit-studio, ppokit-viewer: ImGui, raylib)" ON)
option(PPOSTUDIO_BUILD_TESTS "Build the unit and integration tests (CTest)" OFF)
option(PPOSTUDIO_BUILD_GAMES "Build the mini-games (games/): environment DLLs trained by ppokit-run" ON)
option(PPOSTUDIO_BUILD_DOCS "Build the HTML documentation (Doxygen), installed in share/doc/PPOStudio/html" OFF)
set(PPOSTUDIO_PPOTRIAL_DIR "" CACHE PATH
    "Optional PPOTrial checkout: the studio tests then also open its shipped projects")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# The libraries also go into DLLs (network, environment and view libraries): position-independent code.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (MSVC)
    add_compile_options(/Zc:__cplusplus)
endif()
# Floating point as written: GNU mode lets GCC and Clang fuse a multiply and an add into one
# FMA (-ffp-contract=fast) wherever the target has FMA, differently in each copy of a formula.
# Bit-for-bit checks (GAE, Adam, the team update on the graph backend) then fail on an FMA
# runner only. MSVC does not contract by default; GCC and Clang must not either.
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-ffp-contract=off)
endif()
if (PPOSTUDIO_BUILD_TESTS)
    enable_testing()
endif()

set(PPOKIT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}" CACHE INTERNAL "PPOStudio sources, for its CMake helpers")
# Public headers: the source tree while building, include/ once installed.
set(PPOKIT_INCLUDE_DIRS "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
include(GNUInstallDirs)
include(cmake/Dependencies.cmake)
find_package(Threads REQUIRED)

# --- ppokit::core and ppokit::heads : algorithmic building blocks (header-only)
add_library(ppokit_core INTERFACE)
add_library(PPOKit::Core ALIAS ppokit_core)
target_include_directories(ppokit_core INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_core INTERFACE cxx_std_17)

# --- ppokit::schema and ppokit::eval : task, graph and evaluation files ------

# --- ppokit::component : black-box component DLLs (C ABI, loader, graph node) ---
add_library(ppokit_component STATIC src/component/library.cpp src/component/native_module.cpp)
add_library(PPOKit::Component ALIAS ppokit_component)
target_include_directories(ppokit_component PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_component PUBLIC cxx_std_17)
target_link_libraries(ppokit_component PUBLIC ${CMAKE_DL_LIBS} PRIVATE nlohmann_json::nlohmann_json)
# Component DLLs only need the C ABI and the header-only SDK.
add_library(ppokit_component_sdk INTERFACE)
add_library(PPOKit::ComponentSdk ALIAS ppokit_component_sdk)
target_include_directories(ppokit_component_sdk INTERFACE ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_component_sdk INTERFACE cxx_std_17)

add_library(ppokit_schema STATIC src/schema/json_validation.cpp src/schema/task_schema.cpp
    src/schema/task_codegen.cpp src/schema/network_schema.cpp src/schema/train_schema.cpp
    src/schema/block_graph_schema.cpp src/schema/project.cpp src/schema/policy_reference.cpp
    src/eval/evaluation.cpp src/eval/best_store.cpp)
add_library(PPOKit::Schema ALIAS ppokit_schema)
# Evaluation suites share the JSON validation of the schema files.
add_library(PPOKit::Evaluation ALIAS ppokit_schema)
target_include_directories(ppokit_schema PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_schema PUBLIC cxx_std_17)
target_link_libraries(ppokit_schema PUBLIC PPOKit::Component PPOKit::Artifacts PRIVATE nlohmann_json::nlohmann_json)

# --- ppokit::editor : editable block graphs behind the network editor (no GUI) ---
add_library(ppokit_editor STATIC src/editor/graph_document.cpp src/editor/ppo_help.cpp src/editor/run_series.cpp
    src/editor/train_settings_document.cpp src/editor/live_weights.cpp src/editor/probe_series.cpp
    src/editor/run_health.cpp src/editor/reward_analyzer.cpp src/editor/recent_projects.cpp
    src/editor/process.cpp src/editor/evaluation_document.cpp src/editor/loaded_model.cpp
    src/editor/settings_layout.cpp src/editor/train_start.cpp src/editor/task_actions.cpp
    src/editor/console_lines.cpp src/editor/run_report.cpp src/editor/learning_guide.cpp
    src/editor/timeline_document.cpp src/editor/tune_document.cpp)
add_library(PPOKit::Editor ALIAS ppokit_editor)
# The report of a run names the version that wrote it.
target_compile_definitions(ppokit_editor PRIVATE PPOSTUDIO_VERSION="${PROJECT_VERSION}")
target_link_libraries(ppokit_editor PUBLIC PPOKit::Schema PPOKit::Training PPOKit::Artifacts nlohmann_json::nlohmann_json
    Threads::Threads)

add_executable(ppokit-artifact tools/ppokit_artifact.cpp)
target_link_libraries(ppokit-artifact PRIVATE PPOKit::Schema)
target_compile_definitions(ppokit-artifact PRIVATE PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")

add_executable(ppokit-codegen codegen/main.cpp)
target_link_libraries(ppokit-codegen PRIVATE PPOKit::Schema PPOKit::Artifacts)

# ppokit-new <name> [--into DIR] [--template NAME] [--curriculum] and the studio's "New project": a project
# that already trains (tests/scaffold/<template> is the output of each template).
add_library(ppokit_scaffold STATIC src/tools/scaffold.cpp)
add_library(PPOKit::Scaffold ALIAS ppokit_scaffold)
target_include_directories(ppokit_scaffold PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_scaffold PUBLIC cxx_std_17)
add_executable(ppokit-new tools/ppokit_new.cpp)
target_link_libraries(ppokit-new PRIVATE PPOKit::Scaffold)

# ppokit_generate_task_layout(TARGET ... TASK ... HEADER ...)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/PPOKitTask.cmake")

# The templates of ppokit-new besides "reach" (--template pong|team|memory): their files, with
# @NAME@ and @TYPE@ for the project's name, are embedded in the scaffold library.
foreach(_template pong team memory)
    set(_files "src/tools/templates/${_template}")
    ppokit_embed_files(TARGET ppokit_scaffold HEADER scaffold_${_template}.hpp
        NAMESPACE ppokit::tools::${_template}_template FILES
            ProjectJson ${_files}/project.json
            TaskJson ${_files}/task.json
            NetworkJson ${_files}/network.json
            NetworkLayoutJson ${_files}/network.layout.json
            TrainingJson ${_files}/training.json
            CurriculumJson ${_files}/curriculum.json
            ValidationJson ${_files}/eval/validation.json
            ConfirmationJson ${_files}/eval/confirmation.json
            TaskHpp ${_files}/task.hpp
            WorldHpp ${_files}/world.hpp
            EnvironmentCpp ${_files}/environment.cpp
            VisualiserCpp ${_files}/visualiser.cpp
            CMakeListsTxt ${_files}/CMakeLists.txt
            ReadmeMd ${_files}/README.md
            GitIgnore ${_files}/gitignore)
endforeach()

# --- ppokit::runtime : curriculum (stages, promotion, persistence) -----------
add_library(ppokit_training STATIC src/runtime/curriculum.cpp src/runtime/run_log.cpp src/runtime/run_state.cpp src/runtime/writer_lock.cpp
    src/runtime/observers.cpp src/runtime/publication.cpp src/runtime/step_pool.cpp src/runtime/history.cpp)
add_library(PPOKit::Training ALIAS ppokit_training)
target_link_libraries(ppokit_training PUBLIC PPOKit::Schema PPOKit::Core
    PRIVATE PPOKit::Artifacts nlohmann_json::nlohmann_json Threads::Threads)

# --- ppokit::network : clients of the network and environment DLLs (stable C APIs) ---
add_library(ppokit_network STATIC src/network/network_library.cpp src/environment/environment_library.cpp)
add_library(PPOKit::Network ALIAS ppokit_network)
target_include_directories(ppokit_network PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_network PUBLIC cxx_std_17)
target_link_libraries(ppokit_network PUBLIC PPOKit::Component PRIVATE PPOKit::Schema)

# One graph backend for all declarative single-agent projects.
add_library(ppokit_graph_network SHARED src/network/graph_network_library.cpp)
target_compile_definitions(ppokit_graph_network PRIVATE PPOKIT_DYNAMIC_GRAPH=1
    PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
target_link_libraries(ppokit_graph_network PRIVATE PPOKit::Core PPOKit::Schema PPOKit::Training Threads::Threads)
set_target_properties(ppokit_graph_network PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON PREFIX "")
ppokit_register_program(ppokit_graph_network)

# --- ppokit::live : the studio watches and commands a run (loopback socket) ---
add_library(ppokit_live STATIC src/ipc/control.cpp src/live/datagram.cpp)
add_library(PPOKit::Live ALIAS ppokit_live)
target_include_directories(ppokit_live PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_live PUBLIC cxx_std_17)
target_link_libraries(ppokit_live PUBLIC PPOKit::Training PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
if (WIN32)
    target_link_libraries(ppokit_live PRIVATE ws2_32)
endif()

# --- ppokit::view : Visualiseur views fed in UDP, for ppokit-viewer (no graphics library) ---
add_library(ppokit_view STATIC src/view/view_library.cpp)
add_library(PPOKit::View ALIAS ppokit_view)
target_include_directories(ppokit_view PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_view PUBLIC cxx_std_17)
target_link_libraries(ppokit_view PUBLIC PPOKit::Live PPOKit::Component)

# --- ppokit::tools policy export : a trained actor as one self-contained C99 header ---
# (include/ppokit/tools/policy_export.hpp; `ppokit-run export`).
add_library(ppokit_policy_export STATIC src/tools/policy_export.cpp)
add_library(PPOKit::PolicyExport ALIAS ppokit_policy_export)
target_include_directories(ppokit_policy_export PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_policy_export PUBLIC cxx_std_17)
target_link_libraries(ppokit_policy_export PUBLIC PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts)

# ppokit-run: trains, evaluates and plays a project from its environment and network DLLs.
add_executable(ppokit-run tools/ppokit_run.cpp tools/ppokit_run_tools.cpp tools/stop_request.cpp)
target_link_libraries(ppokit-run PRIVATE nlohmann_json::nlohmann_json PPOKit::Network PPOKit::Live PPOKit::Training PPOKit::Schema
    PPOKit::Editor PPOKit::XrayProbe PPOKit::PolicyExport)
target_compile_definitions(ppokit-run PRIVATE PPOKIT_PROGRAM_REGISTRY="${CMAKE_BINARY_DIR}/ppokit_programs_$<CONFIG>.txt")
ppokit_register_program(ppokit-run)
add_dependencies(ppokit-run ppokit_graph_network)

# --- ppokit::backend::rltools : learner on generated networks ---------------
# rl_tools (header-only) comes from cmake/Dependencies.cmake.
add_library(ppokit_backend_rltools INTERFACE)
add_library(PPOKit::BackendRltools ALIAS ppokit_backend_rltools)
target_link_libraries(ppokit_backend_rltools INTERFACE PPOKit::Core RLtools::Core)

# --- ppokit::artifacts : transactional artifact files ------------------------
add_library(ppokit_artifacts STATIC src/artifacts/atomic_file.cpp src/artifacts/artifact.cpp src/artifacts/sha256.cpp)
add_library(PPOKit::Artifacts ALIAS ppokit_artifacts)
target_include_directories(ppokit_artifacts PUBLIC ${PPOKIT_INCLUDE_DIRS})
target_compile_features(ppokit_artifacts PUBLIC cxx_std_17)
target_link_libraries(ppokit_artifacts PRIVATE nlohmann_json::nlohmann_json)

if (PPOSTUDIO_BUILD_TESTS)
    add_executable(PPOKitAtomicFileTests tests/atomic_file_tests.cpp)
    target_link_libraries(PPOKitAtomicFileTests PRIVATE PPOKit::Artifacts Threads::Threads)
    add_test(NAME PPOKitAtomicFileTests COMMAND PPOKitAtomicFileTests)

    add_executable(PPOKitGaeTests tests/gae_tests.cpp)
    target_link_libraries(PPOKitGaeTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitGaeTests COMMAND PPOKitGaeTests)
    add_executable(PPOKitUpdateEngineTests tests/ppo_update_engine_tests.cpp)
    target_link_libraries(PPOKitUpdateEngineTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitUpdateEngineTests COMMAND PPOKitUpdateEngineTests)

    add_executable(PPOKitGraphBlocksTests tests/graph_blocks_tests.cpp)
    target_link_libraries(PPOKitGraphBlocksTests PRIVATE PPOKit::Core Threads::Threads)
    add_test(NAME PPOKitGraphBlocksTests COMMAND PPOKitGraphBlocksTests)

    add_executable(PPOKitGraphEngineTests tests/graph_engine_tests.cpp)
    target_link_libraries(PPOKitGraphEngineTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitGraphEngineTests COMMAND PPOKitGraphEngineTests)

    add_executable(PPOKitTeamRolloutTests tests/team_rollout_tests.cpp)
    target_link_libraries(PPOKitTeamRolloutTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitTeamRolloutTests COMMAND PPOKitTeamRolloutTests)

    add_executable(PPOKitHostedTrainerTests tests/hosted_trainer_tests.cpp)
    target_link_libraries(PPOKitHostedTrainerTests PRIVATE PPOKit::Schema PPOKit::Core)
    target_compile_definitions(PPOKitHostedTrainerTests PRIVATE
        PPOKIT_TEAM_REACH_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_reach/task.json"
        PPOKIT_TEAM_REACH_GRAPH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_reach/graph.json")
    add_test(NAME PPOKitHostedTrainerTests COMMAND PPOKitHostedTrainerTests)

    add_executable(PPOKitRuntimeTests tests/runtime_tests.cpp)
    target_link_libraries(PPOKitRuntimeTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitRuntimeTests COMMAND PPOKitRuntimeTests)

    add_executable(PPOKitStepPoolTests tests/step_pool_tests.cpp)
    target_link_libraries(PPOKitStepPoolTests PRIVATE PPOKit::Training)
    add_test(NAME PPOKitStepPoolTests COMMAND PPOKitStepPoolTests)

    add_executable(PPOKitHeadsTests tests/heads_tests.cpp)
    target_link_libraries(PPOKitHeadsTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitHeadsTests COMMAND PPOKitHeadsTests)

    add_executable(PPOKitActionDistributionTests tests/action_distribution_tests.cpp)
    target_link_libraries(PPOKitActionDistributionTests PRIVATE PPOKit::Core)
    add_test(NAME PPOKitActionDistributionTests COMMAND PPOKitActionDistributionTests)

    add_executable(PPOKitTaskSchemaTests tests/task_schema_tests.cpp)
    target_link_libraries(PPOKitTaskSchemaTests PRIVATE PPOKit::Schema)
    target_compile_definitions(PPOKitTaskSchemaTests PRIVATE
        PPOKIT_SAMPLE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_task.json")
    ppokit_generate_task_layout(TARGET PPOKitTaskSchemaTests
        TASK tests/fixtures/sample_task.json HEADER sample_task_layout.hpp)
    add_test(NAME PPOKitTaskSchemaTests COMMAND PPOKitTaskSchemaTests)

    add_executable(PPOKitEvaluationTests tests/evaluation_tests.cpp)
    target_link_libraries(PPOKitEvaluationTests PRIVATE PPOKit::Evaluation PPOKit::Core)
    add_test(NAME PPOKitEvaluationTests COMMAND PPOKitEvaluationTests)

    add_executable(PPOKitBestStoreTests tests/best_store_tests.cpp)
    target_link_libraries(PPOKitBestStoreTests PRIVATE PPOKit::Evaluation PPOKit::Artifacts Threads::Threads)
    add_test(NAME PPOKitBestStoreTests COMMAND PPOKitBestStoreTests)

    add_executable(PPOKitBackendLearnerTests tests/backend_learner_tests.cpp)
    target_link_libraries(PPOKitBackendLearnerTests PRIVATE PPOKit::BackendRltools PPOKit::Evaluation)
    target_compile_definitions(PPOKitBackendLearnerTests PRIVATE
        PPOKIT_CORRIDOR_SMOKE_SUITE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/eval/smoke.json")
    ppokit_generate_networks(TARGET PPOKitBackendLearnerTests TASK tests/fixtures/corridor/task.json
        GRAPH tests/fixtures/corridor/graph.json HEADER corridor_networks.hpp)
    add_test(NAME PPOKitBackendLearnerTests COMMAND PPOKitBackendLearnerTests)

    add_executable(PPOKitCurriculumTests tests/curriculum_tests.cpp)
    target_link_libraries(PPOKitCurriculumTests PRIVATE PPOKit::Training)
    target_compile_definitions(PPOKitCurriculumTests PRIVATE
        PPOKIT_SAMPLE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_task.json")
    ppokit_generate_task_layout(TARGET PPOKitCurriculumTests
        TASK tests/fixtures/sample_task.json HEADER sample_task_layout.hpp)
    add_test(NAME PPOKitCurriculumTests COMMAND PPOKitCurriculumTests)

    add_executable(PPOKitPublicationTests tests/publication_tests.cpp)
    target_link_libraries(PPOKitPublicationTests PRIVATE PPOKit::Training Threads::Threads)
    add_test(NAME PPOKitPublicationTests COMMAND PPOKitPublicationTests)

    add_executable(PPOKitHistoryTests tests/history_tests.cpp)
    target_link_libraries(PPOKitHistoryTests PRIVATE PPOKit::Training nlohmann_json::nlohmann_json)
    add_test(NAME PPOKitHistoryTests COMMAND PPOKitHistoryTests)

    # The reader of the history and of the timelines, behind the Studio's time machine.
    add_executable(PPOKitTimelineDocumentTests tests/timeline_document_tests.cpp)
    target_link_libraries(PPOKitTimelineDocumentTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitTimelineDocumentTests COMMAND PPOKitTimelineDocumentTests)

    # "Find good settings": the search space, the halving, summary.json and the apply, without a training.
    add_executable(PPOKitTuneDocumentTests tests/tune_document_tests.cpp)
    target_link_libraries(PPOKitTuneDocumentTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitTuneDocumentTests COMMAND PPOKitTuneDocumentTests)

    # The command line of ppokit-viewer and its switch between replays, without a window.
    add_executable(PPOKitViewerOptionsTests tests/viewer_options_tests.cpp viewer/viewer_options.cpp
        viewer/replay_switch.cpp)
    target_include_directories(PPOKitViewerOptionsTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/viewer")
    target_link_libraries(PPOKitViewerOptionsTests PRIVATE PPOKit::View)
    add_test(NAME PPOKitViewerOptionsTests COMMAND PPOKitViewerOptionsTests)

    add_executable(PPOKitRunLogTests tests/run_log_tests.cpp)
    target_link_libraries(PPOKitRunLogTests PRIVATE PPOKit::Training)
    add_test(NAME PPOKitRunLogTests COMMAND PPOKitRunLogTests)

    add_executable(PPOKitRunSeriesTests tests/run_series_tests.cpp)
    target_link_libraries(PPOKitRunSeriesTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitRunSeriesTests COMMAND PPOKitRunSeriesTests)
    # A program the process tests start: echoes its arguments, waits or exits with a code.
    add_executable(ppokit_echo_program tests/support/echo_program.cpp)
    add_executable(PPOKitProcessTests tests/process_tests.cpp)
    target_link_libraries(PPOKitProcessTests PRIVATE PPOKit::Editor)
    target_compile_definitions(PPOKitProcessTests PRIVATE PPOKIT_ECHO_PROGRAM="$<TARGET_FILE:ppokit_echo_program>")
    add_dependencies(PPOKitProcessTests ppokit_echo_program)
    add_test(NAME PPOKitProcessTests COMMAND PPOKitProcessTests)
    add_executable(PPOKitProjectTests tests/project_tests.cpp)
    target_link_libraries(PPOKitProjectTests PRIVATE PPOKit::Schema PPOKit::Scaffold)
    add_test(NAME PPOKitProjectTests COMMAND PPOKitProjectTests)
    add_executable(PPOKitRunHealthTests tests/run_health_tests.cpp)
    target_link_libraries(PPOKitRunHealthTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitRunHealthTests COMMAND PPOKitRunHealthTests)
    add_executable(PPOKitRunReportTests tests/run_report_tests.cpp)
    target_link_libraries(PPOKitRunReportTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitRunReportTests COMMAND PPOKitRunReportTests)
    add_executable(PPOKitLearningGuideTests tests/learning_guide_tests.cpp)
    target_link_libraries(PPOKitLearningGuideTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitLearningGuideTests COMMAND PPOKitLearningGuideTests)
    add_executable(PPOKitConsoleLinesTests tests/console_lines_tests.cpp)
    target_link_libraries(PPOKitConsoleLinesTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitConsoleLinesTests COMMAND PPOKitConsoleLinesTests)
    add_executable(PPOKitLoadedModelTests tests/loaded_model_tests.cpp)
    target_link_libraries(PPOKitLoadedModelTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitLoadedModelTests COMMAND PPOKitLoadedModelTests)
    add_executable(PPOKitSettingsLayoutTests tests/settings_layout_tests.cpp)
    target_link_libraries(PPOKitSettingsLayoutTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitSettingsLayoutTests COMMAND PPOKitSettingsLayoutTests)
    add_executable(PPOKitTrainStartTests tests/train_start_tests.cpp)
    target_link_libraries(PPOKitTrainStartTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitTrainStartTests COMMAND PPOKitTrainStartTests)
    add_executable(PPOKitTaskActionsTests tests/task_actions_tests.cpp)
    target_link_libraries(PPOKitTaskActionsTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitTaskActionsTests COMMAND PPOKitTaskActionsTests)
    add_executable(PPOKitRecentProjectsTests tests/recent_projects_tests.cpp)
    target_link_libraries(PPOKitRecentProjectsTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitRecentProjectsTests COMMAND PPOKitRecentProjectsTests)
    add_executable(PPOKitLiveWeightsTests tests/live_weights_tests.cpp)
    target_link_libraries(PPOKitLiveWeightsTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitLiveWeightsTests COMMAND PPOKitLiveWeightsTests)
    add_executable(PPOKitTrainSettingsTests tests/train_settings_tests.cpp)
    target_link_libraries(PPOKitTrainSettingsTests PRIVATE PPOKit::Editor)
    add_test(NAME PPOKitTrainSettingsTests COMMAND PPOKitTrainSettingsTests)

    add_executable(PPOKitNetworkSchemaTests tests/network_schema_tests.cpp)
    target_link_libraries(PPOKitNetworkSchemaTests PRIVATE PPOKit::Schema)
    add_test(NAME PPOKitNetworkSchemaTests COMMAND PPOKitNetworkSchemaTests)

    # Block graphs are checked against the real example tasks they must cover.
    add_executable(PPOKitBlockGraphSchemaTests tests/block_graph_schema_tests.cpp)
    target_link_libraries(PPOKitBlockGraphSchemaTests PRIVATE PPOKit::Schema)
    target_compile_definitions(PPOKitBlockGraphSchemaTests PRIVATE
        PPOKIT_BLUE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_patrol/task.json"
        PPOKIT_FLIGHT_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flight/task.json"
        PPOKIT_BLUE_ATTENTION_GRAPH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_attention/graph.json")
    add_test(NAME PPOKitBlockGraphSchemaTests COMMAND PPOKitBlockGraphSchemaTests)

    # Existing networks keep their identity and their numbers when blocks are added.
    add_executable(PPOKitNetworkIdentityTests tests/network_identity_tests.cpp)
    target_link_libraries(PPOKitNetworkIdentityTests PRIVATE PPOKit::Schema)
    # games/pong/network.json names its Visualiseur (the observer of its world): the test finds it in the build.
    add_dependencies(PPOKitNetworkIdentityTests pong_visualiser)
    target_compile_definitions(PPOKitNetworkIdentityTests PRIVATE PPOKIT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>")
    add_test(NAME PPOKitNetworkIdentityTests COMMAND PPOKitNetworkIdentityTests)

    # The blocks and activations of ppokit/graph/blocks_extra.hpp, engine and schema together.
    add_executable(PPOKitGraphBlocksExtraTests tests/graph_blocks_extra_tests.cpp)
    target_link_libraries(PPOKitGraphBlocksExtraTests PRIVATE PPOKit::Editor PPOKit::Schema PPOKit::Core)
    target_compile_definitions(PPOKitGraphBlocksExtraTests PRIVATE
        PPOKIT_BLUE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_patrol/task.json")
    add_test(NAME PPOKitGraphBlocksExtraTests COMMAND PPOKitGraphBlocksExtraTests)

    add_executable(PPOKitGraphLearnerTests tests/graph_learner_tests.cpp)
    target_link_libraries(PPOKitGraphLearnerTests PRIVATE PPOKit::Schema PPOKit::Evaluation PPOKit::Core)
    target_compile_definitions(PPOKitGraphLearnerTests PRIVATE
        PPOKIT_CORRIDOR_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/graph_blocks.json"
        PPOKIT_CORRIDOR_SMOKE_SUITE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/eval/smoke.json"
        PPOKIT_SWITCH_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/switch/task.json"
        PPOKIT_SWITCH_GRAPH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/switch/graph.json"
        PPOKIT_SWITCH_SHARED_GRAPH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/switch/shared_graph.json"
        PPOKIT_BLUE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_patrol/task.json"
        PPOKIT_BLUE_ATTENTION_GRAPH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_attention/graph.json")
    add_test(NAME PPOKitGraphLearnerTests COMMAND PPOKitGraphLearnerTests)

    # Optional stabilizations: normalizations, schedules, value clipping, in PPO and MAPPO.
    add_executable(PPOKitStabilizationTests tests/stabilization_tests.cpp)
    target_link_libraries(PPOKitStabilizationTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Editor
        nlohmann_json::nlohmann_json)
    target_compile_definitions(PPOKitStabilizationTests PRIVATE
        PPOKIT_CORRIDOR_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/graph_blocks.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_graph")
    add_test(NAME PPOKitStabilizationTests COMMAND PPOKitStabilizationTests)

    # Networks with a memory (gru block): states, sequences, checkpoints and inference.
    add_executable(PPOKitGraphMemoryTests tests/graph_memory_tests.cpp)
    target_link_libraries(PPOKitGraphMemoryTests PRIVATE PPOKit::Schema PPOKit::Core)
    target_compile_definitions(PPOKitGraphMemoryTests PRIVATE
        PPOKIT_SWITCH_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/switch/task.json"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_line_graph")
    add_test(NAME PPOKitGraphMemoryTests COMMAND PPOKitGraphMemoryTests)

    # The same tests with an lstm block as the memory: learners, checkpoints and policy do not know which it is.
    add_executable(PPOKitGraphMemoryLstmTests tests/graph_memory_tests.cpp)
    target_link_libraries(PPOKitGraphMemoryLstmTests PRIVATE PPOKit::Schema PPOKit::Core)
    target_compile_definitions(PPOKitGraphMemoryLstmTests PRIVATE
        PPOKIT_MEMORY_BLOCK="lstm"
        PPOKIT_SWITCH_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/switch/task.json"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_line_graph")
    add_test(NAME PPOKitGraphMemoryLstmTests COMMAND PPOKitGraphMemoryLstmTests)

    add_executable(PPOKitCategoricalPolicyTests tests/categorical_policy_tests.cpp)
    target_link_libraries(PPOKitCategoricalPolicyTests PRIVATE PPOKit::Schema PPOKit::Core)
    add_test(NAME PPOKitCategoricalPolicyTests COMMAND PPOKitCategoricalPolicyTests)

    add_executable(PPOKitAllocationTests tests/allocation_tests.cpp)
    target_link_libraries(PPOKitAllocationTests PRIVATE PPOKit::Core PPOKit::Artifacts)
    add_test(NAME PPOKitAllocationTests COMMAND PPOKitAllocationTests)

    # Component DLLs built with the SDK, loaded by the component tests.
    add_library(ppokit_test_components MODULE tests/components/test_components.cpp)
    target_link_libraries(ppokit_test_components PRIVATE PPOKit::ComponentSdk)
    add_library(ppokit_not_a_component MODULE tests/components/not_a_component.cpp)
    target_link_libraries(ppokit_not_a_component PRIVATE PPOKit::ComponentSdk)
    add_executable(PPOKitComponentTests tests/component_tests.cpp)
    target_link_libraries(PPOKitComponentTests PRIVATE PPOKit::Schema PPOKit::Core PPOKit::Training)
    add_dependencies(PPOKitComponentTests ppokit_test_components ppokit_not_a_component)
    target_compile_definitions(PPOKitComponentTests PRIVATE
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>"
        PPOKIT_TEST_COMPONENTS_NAME="ppokit_test_components"
        PPOKIT_NOT_A_COMPONENT="$<TARGET_FILE:ppokit_not_a_component>"
        PPOKIT_SAMPLE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_task.json"
        PPOKIT_OBSERVER_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/observer_task.json"
        PPOKIT_CORRIDOR_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/task.json")
    add_test(NAME PPOKitComponentTests COMMAND PPOKitComponentTests)

    # A Visualiseur DLL (observer + view) and the viewer session, without a window.
    add_library(ppokit_test_view MODULE tests/components/test_view.cpp)
    target_link_libraries(ppokit_test_view PRIVATE PPOKit::ComponentSdk PPOKit::Live)
    add_executable(PPOKitViewTests tests/view_tests.cpp)
    target_link_libraries(PPOKitViewTests PRIVATE PPOKit::View)
    add_dependencies(PPOKitViewTests ppokit_test_view)
    target_compile_definitions(PPOKitViewTests PRIVATE PPOKIT_TEST_VIEW="$<TARGET_FILE:ppokit_test_view>")
    add_test(NAME PPOKitViewTests COMMAND PPOKitViewTests)

    add_executable(PPOKitArtifactTests tests/artifact_tests.cpp)
    target_link_libraries(PPOKitArtifactTests PRIVATE PPOKit::Schema PPOKit::Core)
    set(_ppokit_corridor "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor")
    target_compile_definitions(PPOKitArtifactTests PRIVATE
        PPOKIT_CORRIDOR_TASK="${_ppokit_corridor}/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${_ppokit_corridor}/graph_blocks.json"
        PPOKIT_CORRIDOR_CHECKPOINT="${_ppokit_corridor}/training.ppokit")
    add_test(NAME PPOKitArtifactTests COMMAND PPOKitArtifactTests)
    add_executable(PPOKitRandomStateTests tests/random_state_tests.cpp)
    target_include_directories(PPOKitRandomStateTests PRIVATE ${PPOKIT_INCLUDE_DIRS})
    add_test(NAME PPOKitRandomStateTests COMMAND PPOKitRandomStateTests)
    # The command line tool on the committed checkpoint.
    add_test(NAME PPOKitArtifactInspect COMMAND ppokit-artifact inspect "${_ppokit_corridor}/training.ppokit")
    set_tests_properties(PPOKitArtifactInspect PROPERTIES PASS_REGULAR_EXPRESSION "training checkpoint")
    add_test(NAME PPOKitArtifactCheck
        COMMAND ppokit-artifact check "${_ppokit_corridor}/training.ppokit" "${_ppokit_corridor}/task.json"
            "${_ppokit_corridor}/graph_blocks.json")
    set_tests_properties(PPOKitArtifactCheck PROPERTIES PASS_REGULAR_EXPRESSION "fits task.json and graph_blocks.json")

    add_executable(PPOKitProbesTests tests/probes_tests.cpp)
    target_link_libraries(PPOKitProbesTests PRIVATE PPOKit::Editor)
    target_compile_definitions(PPOKitProbesTests PRIVATE
        PPOKIT_CORRIDOR_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/task.json"
        PPOKIT_CORRIDOR_BLOCKS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/graph_blocks.json")
    add_test(NAME PPOKitProbesTests COMMAND PPOKitProbesTests)

    add_executable(PPOKitGraphDocumentTests tests/graph_document_tests.cpp)
    target_link_libraries(PPOKitGraphDocumentTests PRIVATE PPOKit::Editor)
    target_compile_definitions(PPOKitGraphDocumentTests PRIVATE
        PPOKIT_BLUE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_patrol/task.json"
        PPOKIT_BLUE_GRAPH_BLOCKS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_patrol/graph_blocks.json"
        PPOKIT_CORRIDOR_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/corridor/task.json"
        PPOKIT_OBSERVER_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/observer_task.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_graph"
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>")
    add_dependencies(PPOKitGraphDocumentTests ppokit_test_components)
    add_test(NAME PPOKitGraphDocumentTests COMMAND PPOKitGraphDocumentTests)
endif()

# --- What ppokit-new generates, built and tested like a user's project -----------
if (PPOSTUDIO_BUILD_TESTS)
    set(_ppokit_reach "${CMAKE_CURRENT_SOURCE_DIR}/tests/scaffold/reach")
    add_subdirectory(tests/scaffold/reach)
    # The committed example is exactly what `ppokit-new reach --curriculum` writes today.
    add_test(NAME PPOKitScaffold
        COMMAND "${CMAKE_COMMAND}" -DGENERATOR=$<TARGET_FILE:ppokit-new>
            -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/scaffold -DEXPECTED=${_ppokit_reach}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompareScaffold.cmake")
    # The other templates (--template pong|team|memory), each committed as a project named after
    # it (pong_template: the game games/pong already has the targets of a project named pong).
    # They are built here like reach, compared with what ppokit-new writes today, and trained
    # for a few updates by the build's ppokit-run (PPOKitScaffoldTrains_*).
    foreach(_scaffold "pong_template|pong" "team|team" "memory|memory")
        string(REPLACE "|" ";" _scaffold "${_scaffold}")
        list(GET _scaffold 0 _name)
        list(GET _scaffold 1 _template)
        add_subdirectory(tests/scaffold/${_name})
        add_test(NAME PPOKitScaffold_${_template}
            COMMAND "${CMAKE_COMMAND}" -DGENERATOR=$<TARGET_FILE:ppokit-new>
                -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/scaffold_${_template}
                -DEXPECTED=${CMAKE_CURRENT_SOURCE_DIR}/tests/scaffold/${_name}
                -DNAME=${_name} -DTEMPLATE=${_template} -DCURRICULUM=OFF
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompareScaffold.cmake")
        add_test(NAME PPOKitScaffoldTrains_${_template}
            COMMAND "${CMAKE_COMMAND}" -DRUNNER=$<TARGET_FILE:ppokit-run>
                -DPROJECT=${CMAKE_CURRENT_SOURCE_DIR}/tests/scaffold/${_name}
                -DWORK=${CMAKE_CURRENT_BINARY_DIR}/scaffold_trains_${_template} -DNAME=${_name}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SmokeTrainScaffold.cmake")
    endforeach()
    # The templates through the library: the list, the refusals, files that load.
    add_executable(PPOKitScaffoldTests tests/scaffold_tests.cpp)
    target_link_libraries(PPOKitScaffoldTests PRIVATE PPOKit::Schema PPOKit::Scaffold)
    add_test(NAME PPOKitScaffoldTests COMMAND PPOKitScaffoldTests)
    # The headers that this output and the MIT headers include are all MIT (LICENSE-SDK).
    add_test(NAME PPOKitSdkLicense
        COMMAND "${CMAKE_COMMAND}" -DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckSdkLicense.cmake")
    # The reach project's network DLL against the in-process learner.
    ppokit_add_network_library(TARGET reach_network TASK "${_ppokit_reach}/task.json")
    add_executable(PPOKitNetworkLibraryTests tests/network_library_tests.cpp)
    target_link_libraries(PPOKitNetworkLibraryTests PRIVATE PPOKit::Network PPOKit::Core PPOKit::Schema
        PPOKit::Training PPOKit::Live)
    target_include_directories(PPOKitNetworkLibraryTests PRIVATE "${_ppokit_reach}")
    ppokit_generate_task_layout(TARGET PPOKitNetworkLibraryTests TASK "${_ppokit_reach}/task.json"
        HEADER reach_layout.hpp)
    # A team's network DLL (three agents) for the team API and ppokit-run's team loop.
    add_library(team_line_network SHARED tests/networks/team_line_network.cpp)
    target_link_libraries(team_line_network PRIVATE PPOKit::Core)
    ppokit_bind_task_contract(TARGET team_line_network TASK tests/fixtures/team_line_task.json)
    set_target_properties(team_line_network PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    add_dependencies(PPOKitNetworkLibraryTests reach_network ppokit_graph_network ppokit_not_a_component team_line_network)
    target_compile_definitions(PPOKitNetworkLibraryTests PRIVATE PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_REACH_DIR="${_ppokit_reach}"
        PPOKIT_TEAM_LINE_NETWORK="$<TARGET_FILE:team_line_network>"
        PPOKIT_REACH_NETWORK="$<TARGET_FILE:reach_network>"
        PPOKIT_NOT_A_NETWORK="$<TARGET_FILE:ppokit_not_a_component>"
        PPOKIT_SAMPLE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/sample_task.json")
    add_test(NAME PPOKitNetworkLibraryTests COMMAND PPOKitNetworkLibraryTests)

    # The team learner of the shared graph backend on a declarative team project.
    add_executable(PPOKitTeamGraphLearnerTests tests/team_graph_learner_tests.cpp)
    target_link_libraries(PPOKitTeamGraphLearnerTests PRIVATE PPOKit::Network PPOKit::Core PPOKit::Schema
        PPOKit::Training nlohmann_json::nlohmann_json)
    add_dependencies(PPOKitTeamGraphLearnerTests ppokit_graph_network)
    target_compile_definitions(PPOKitTeamGraphLearnerTests PRIVATE
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_TEAM_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_graph")
    add_test(NAME PPOKitTeamGraphLearnerTests COMMAND PPOKitTeamGraphLearnerTests)

    # Reach networks that write down the learner calls of ppokit-run: a library without the
    # optional batch functions (as written before them), and one with them.
    add_library(recording_network SHARED tests/networks/recording_network.cpp)
    add_library(recording_batch_network SHARED tests/networks/recording_network.cpp)
    target_compile_definitions(recording_batch_network PRIVATE PPOKIT_TEST_BATCH_FUNCTIONS=1)
    foreach(_recording recording_network recording_batch_network)
        target_link_libraries(${_recording} PRIVATE PPOKit::Core)
        ppokit_bind_task_contract(TARGET ${_recording} TASK "${_ppokit_reach}/task.json")
        set_target_properties(${_recording} PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    endforeach()

    # ppokit-run on the reach environment DLL and network DLL, with an observer.
    add_library(reach_test_environment SHARED tests/environments/reach_environment.cpp)
    target_include_directories(reach_test_environment PRIVATE "${_ppokit_reach}")
    target_link_libraries(reach_test_environment PRIVATE PPOKit::Core)
    ppokit_bind_task_contract(TARGET reach_test_environment TASK "${_ppokit_reach}/task.json" HEADER reach_layout.hpp)
    set_target_properties(reach_test_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    # The same environment without the declaration of parallel instances: its environments take turns.
    add_library(reach_serial_environment SHARED tests/environments/reach_environment.cpp)
    target_include_directories(reach_serial_environment PRIVATE "${_ppokit_reach}")
    target_link_libraries(reach_serial_environment PRIVATE PPOKit::Core)
    target_compile_definitions(reach_serial_environment PRIVATE PPOKIT_TEST_SERIAL_INSTANCES=1)
    ppokit_bind_task_contract(TARGET reach_serial_environment TASK "${_ppokit_reach}/task.json" HEADER reach_layout.hpp)
    set_target_properties(reach_serial_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    # A team environment (three agent rows, two agents present) for ppokit-run's team loop.
    add_library(team_line_environment SHARED tests/environments/team_line_environment.cpp)
    target_link_libraries(team_line_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    ppokit_bind_task_contract(TARGET team_line_environment TASK tests/fixtures/team_line_task.json)
    set_target_properties(team_line_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    # The same team with a centralized critic input: the task of the PPOKit graph networks (MAPPO).
    add_library(team_line_graph_environment SHARED tests/environments/team_line_environment.cpp)
    target_link_libraries(team_line_graph_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    ppokit_bind_task_contract(TARGET team_line_graph_environment TASK tests/fixtures/team_line_graph/task.json)
    set_target_properties(team_line_graph_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    # The same team with a world (each agent's position): a team's evaluation that can be replayed.
    add_library(team_line_world_environment SHARED tests/environments/team_line_environment.cpp)
    target_link_libraries(team_line_world_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    target_compile_definitions(team_line_world_environment PRIVATE PPOKIT_TEST_TEAM_WORLD=1)
    ppokit_bind_task_contract(TARGET team_line_world_environment TASK tests/fixtures/team_line_graph/task.json)
    set_target_properties(team_line_world_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    # And the team of the native test network with that world: a replay whose networks have no X-ray.
    add_library(team_line_native_world_environment SHARED tests/environments/team_line_environment.cpp)
    target_link_libraries(team_line_native_world_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    target_compile_definitions(team_line_native_world_environment PRIVATE PPOKIT_TEST_TEAM_WORLD=1)
    ppokit_bind_task_contract(TARGET team_line_native_world_environment TASK tests/fixtures/team_line_task.json)
    set_target_properties(team_line_native_world_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    # The pong game (a categorical action) with a world, for the same reason. The tests give the
    # project the world of PONG_TEST_WORLD (the observation), so they start from the game's
    # files without its own observers, which read the game's own world (ball, paddle, score).
    set(_ppokit_pong_plain "${CMAKE_CURRENT_BINARY_DIR}/pong_without_observers")
    file(READ games/pong/network.json _ppokit_pong_network)
    string(JSON _ppokit_pong_network REMOVE "${_ppokit_pong_network}" observers)
    string(JSON _ppokit_pong_network REMOVE "${_ppokit_pong_network}" components)
    file(WRITE "${_ppokit_pong_plain}/network.json" "${_ppokit_pong_network}\n")
    configure_file(games/pong/task.json "${_ppokit_pong_plain}/task.json" COPYONLY)
    configure_file(games/pong/training.json "${_ppokit_pong_plain}/training.json" COPYONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS games/pong/network.json)
    if (NOT PPOSTUDIO_BUILD_GAMES)
        # The tests read games/pong/network.json, which names the game's Visualiseur.
        add_library(pong_visualiser MODULE games/pong/visualiser.cpp)
        target_link_libraries(pong_visualiser PRIVATE PPOKit::ComponentSdk PPOKit::Live)
        set_target_properties(pong_visualiser PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    endif()
    add_library(pong_world_test_environment SHARED games/pong/environment.cpp)
    target_link_libraries(pong_world_test_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    target_compile_definitions(pong_world_test_environment PRIVATE PONG_TEST_WORLD=1)
    ppokit_bind_task_contract(TARGET pong_world_test_environment TASK games/pong/task.json HEADER pong_layout.hpp)
    set_target_properties(pong_world_test_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
    add_executable(PPOKitSessionControlTests tests/session_control_tests.cpp)
    target_link_libraries(PPOKitSessionControlTests PRIVATE PPOKit::Live)
    add_test(NAME PPOKitSessionControlTests COMMAND PPOKitSessionControlTests)
    add_executable(PPOKitStopRequestTests tests/stop_request_tests.cpp tools/stop_request.cpp)
    target_include_directories(PPOKitStopRequestTests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_features(PPOKitStopRequestTests PRIVATE cxx_std_17)
    add_test(NAME PPOKitStopRequestTests COMMAND PPOKitStopRequestTests)
    add_executable(PPOKitRunTests tests/ppokit_run_tests.cpp)
    target_link_libraries(PPOKitRunTests PRIVATE PPOKit::Live nlohmann_json::nlohmann_json)
    add_dependencies(PPOKitRunTests ppokit-run reach_test_environment reach_serial_environment ppokit_graph_network
        ppokit_test_components team_line_environment team_line_graph_environment team_line_network
        team_line_world_environment team_line_native_world_environment pong_world_test_environment
        recording_network recording_batch_network)
    target_compile_definitions(PPOKitRunTests PRIVATE
        PPOKIT_RUN="$<TARGET_FILE:ppokit-run>"
        PPOKIT_TEAM_LINE_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_line_task.json"
        PPOKIT_REACH_DIR="${_ppokit_reach}"
        PPOKIT_REACH_ENVIRONMENT="$<TARGET_FILE:reach_test_environment>"
        PPOKIT_REACH_SERIAL_ENVIRONMENT="$<TARGET_FILE:reach_serial_environment>"
        PPOKIT_REACH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_RECORDING_NETWORK="$<TARGET_FILE:recording_network>"
        PPOKIT_RECORDING_BATCH_NETWORK="$<TARGET_FILE:recording_batch_network>"
        PPOKIT_TEAM_LINE_ENVIRONMENT="$<TARGET_FILE:team_line_environment>"
        PPOKIT_TEAM_LINE_NETWORK="$<TARGET_FILE:team_line_network>"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_line_graph"
        PPOKIT_TEAM_LINE_GRAPH_ENVIRONMENT="$<TARGET_FILE:team_line_graph_environment>"
        PPOKIT_TEAM_LINE_WORLD_ENVIRONMENT="$<TARGET_FILE:team_line_world_environment>"
        PPOKIT_TEAM_LINE_NATIVE_WORLD_ENVIRONMENT="$<TARGET_FILE:team_line_native_world_environment>"
        PPOKIT_PONG_DIR="${_ppokit_pong_plain}"
        PPOKIT_PONG_WORLD_ENVIRONMENT="$<TARGET_FILE:pong_world_test_environment>"
        PPOKIT_TEST_COMPONENTS="$<TARGET_FILE:ppokit_test_components>")
    add_test(NAME PPOKitRunTests COMMAND PPOKitRunTests)
endif()

# Decision X-ray: ppokit.xray/1 files (include/ppokit/view/xray.hpp, header-only + nlohmann_json), the host-side
# shadow of a played policy (tools/xray_probe.*) and the viewer's panel model (viewer/xray_panel.cpp).
# ppokit-run links PPOKit::XrayProbe for `eval --replay --xray` and `timeline --xray`.
add_library(ppokit_xray_probe STATIC tools/xray_probe.cpp)
add_library(PPOKit::XrayProbe ALIAS ppokit_xray_probe)
target_include_directories(ppokit_xray_probe PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/tools")
target_compile_features(ppokit_xray_probe PUBLIC cxx_std_17)
target_link_libraries(ppokit_xray_probe PUBLIC PPOKit::Schema PPOKit::Core PPOKit::Training PPOKit::Artifacts
    nlohmann_json::nlohmann_json)
if (PPOSTUDIO_BUILD_TESTS)
    add_executable(PPOKitXrayTests tests/xray_tests.cpp)
    target_link_libraries(PPOKitXrayTests PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    add_test(NAME PPOKitXrayTests COMMAND PPOKitXrayTests)

    # The shadow against the network DLL (PPO: reach; MAPPO: team_graph and team_line_graph).
    add_executable(PPOKitXrayProbeTests tests/xray_probe_tests.cpp)
    target_link_libraries(PPOKitXrayProbeTests PRIVATE PPOKit::XrayProbe PPOKit::Network)
    add_dependencies(PPOKitXrayProbeTests ppokit_graph_network pong_visualiser)
    target_compile_definitions(PPOKitXrayProbeTests PRIVATE
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_REACH_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/scaffold/reach"
        PPOKIT_PONG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/games/pong"
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
        PPOKIT_SWITCH_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/switch/task.json"
        PPOKIT_TEAM_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_graph"
        PPOKIT_TEAM_LINE_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_line_graph")
    add_test(NAME PPOKitXrayProbeTests COMMAND PPOKitXrayProbeTests)

    add_executable(PPOKitXrayPanelTests tests/xray_panel_tests.cpp viewer/xray_panel.cpp)
    target_include_directories(PPOKitXrayPanelTests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/viewer")
    target_link_libraries(PPOKitXrayPanelTests PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
    add_test(NAME PPOKitXrayPanelTests COMMAND PPOKitXrayPanelTests)
endif()

# Policy export ("Ship your agent"): the generated C99 header against the network DLL, compiled by the C compiler of the build.
if (PPOSTUDIO_BUILD_TESTS)
    # Only compilers that take the GCC command line compile the header in the test; others skip.
    set(_ppokit_export_compiler "")
    if (CMAKE_C_COMPILER AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        set(_ppokit_export_compiler "${CMAKE_C_COMPILER}")
    endif()
    add_executable(PPOKitPolicyExportTests tests/policy_export_tests.cpp)
    target_link_libraries(PPOKitPolicyExportTests PRIVATE PPOKit::PolicyExport PPOKit::Network nlohmann_json::nlohmann_json)
    add_dependencies(PPOKitPolicyExportTests ppokit_graph_network pong_visualiser)
    target_compile_definitions(PPOKitPolicyExportTests PRIVATE
        PPOKIT_PONG_VISUALISER="$<TARGET_FILE:pong_visualiser>"
        PPOKIT_C_COMPILER="${_ppokit_export_compiler}"
        PPOKIT_SHARED_GRAPH_NETWORK="$<TARGET_FILE:ppokit_graph_network>"
        PPOKIT_REACH_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/scaffold/reach"
        PPOKIT_PONG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/games/pong"
        PPOKIT_TEAM_GRAPH_PROJECT="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/team_graph"
        PPOKIT_ATTENTION_TASK="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_patrol/task.json"
        PPOKIT_ATTENTION_GRAPH="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/blue_attention/graph.json")
    add_test(NAME PPOKitPolicyExportTests COMMAND PPOKitPolicyExportTests)
endif()

# --- Mini-games: projects trained by ppokit-run, played in the CI and shipped as examples ---
if (PPOSTUDIO_BUILD_GAMES)
    add_subdirectory(games/pong)
endif()

# --- Projects that can be watched: world, environment, observer and view agree -----------
# ppokit_add_watchable_test(<name> <project folder> <environment target> <Visualiseur target>)
function(ppokit_add_watchable_test name project environment visualiser)
    add_dependencies(PPOKitWatchableTests ${environment} ${visualiser})
    add_test(NAME PPOKitWatchable_${name}
        COMMAND PPOKitWatchableTests "${project}" "$<TARGET_FILE:${environment}>" "$<TARGET_FILE:${visualiser}>")
endfunction()
if (PPOSTUDIO_BUILD_TESTS)
    add_executable(PPOKitWatchableTests tests/watchable_project_tests.cpp)
    target_link_libraries(PPOKitWatchableTests PRIVATE PPOKit::Network PPOKit::Schema PPOKit::View PPOKit::Core)
    if (PPOSTUDIO_BUILD_GAMES)
        ppokit_add_watchable_test(pong "${CMAKE_CURRENT_SOURCE_DIR}/games/pong" pong_environment pong_visualiser)
    endif()
    foreach(_name pong_template team memory)
        ppokit_add_watchable_test(scaffold_${_name} "${CMAKE_CURRENT_SOURCE_DIR}/tests/scaffold/${_name}"
            ${_name}_environment ${_name}_visualiser)
    endforeach()
endif()

# --- Desktop programs ---------------------------------------------------------
if (PPOSTUDIO_BUILD_DESKTOP)
    add_subdirectory(studio)
    add_subdirectory(viewer)
endif()

# --- Documentation (Doxygen): guide pages and the reference of the installed headers ---
if (PPOSTUDIO_BUILD_DOCS)
    find_package(Doxygen REQUIRED)
    set(PPOSTUDIO_DOCS_OUTPUT "${CMAKE_BINARY_DIR}/docs")
    configure_file(docs/Doxyfile.in "${CMAKE_BINARY_DIR}/Doxyfile" @ONLY)
    add_custom_target(docs ALL
        COMMAND Doxygen::doxygen "${CMAKE_BINARY_DIR}/Doxyfile"
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        COMMENT "Generating the HTML documentation"
        VERBATIM)
endif()

include(cmake/Install.cmake)

# Where ppokit-studio and ppokit-run find the programs of this build.
ppokit_write_program_registry()
