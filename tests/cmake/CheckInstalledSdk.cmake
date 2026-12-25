# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# cmake -DSOURCE_DIR=<PPOStudio sources> -DPREFIX=<installed PPOStudio> -DWORK=<dir> -DCONFIG=<configuration>
#       [-DCOMPILER=<C++ compiler>] [-DFLAGS=<its flags>] -P CheckInstalledSdk.cmake
# What another project gets: the headers of cmake/PublicHeaders.cmake and those of nlohmann_json, no other.
# Each compiles alone against the installed package, and one program links every library of it. The package
# answers a request for 2.x and refuses one for 1.x, whose projects may include headers it no longer has.
# Its ppokit-codegen writes the rl_tools types of a ppokit.graph/1 file, from CMake too, and says why it
# refuses the ppokit.graph/2 networks of the examples.
cmake_minimum_required(VERSION 3.21)
get_filename_component(SOURCE_DIR "${SOURCE_DIR}" ABSOLUTE)
include("${SOURCE_DIR}/cmake/PublicHeaders.cmake")
file(GLOB_RECURSE installed RELATIVE "${PREFIX}/include" "${PREFIX}/include/*")
list(FILTER installed EXCLUDE REGEX "^nlohmann/")
set(expected ${PPOSTUDIO_PUBLIC_HEADERS})
list(SORT installed)
list(SORT expected)
if (NOT installed STREQUAL expected)
    set(extra ${installed})
    list(REMOVE_ITEM extra ${expected})
    set(missing ${expected})
    list(REMOVE_ITEM missing ${installed} "")
    message(FATAL_ERROR "The installed headers are not the public ones. Not public: ${extra}. Missing: ${missing}.")
endif()

file(REMOVE_RECURSE "${WORK}")
set(sources)
foreach(header IN LISTS PPOSTUDIO_PUBLIC_HEADERS)
    string(MAKE_C_IDENTIFIER "${header}" name)
    file(WRITE "${WORK}/headers/${name}.cpp" "#include \"${header}\"\n")
    string(APPEND sources " headers/${name}.cpp")
endforeach()
# One function of each static library, so that the linker needs them all.
file(WRITE "${WORK}/main.cpp" [[
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/component/library.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/best_store.hpp"
#include "ppokit/host/agent.hpp"
#include "ppokit/live/datagram.hpp"
#include "ppokit/network/network_library.hpp"
#include "ppokit/runtime/curriculum.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/view/view_library.hpp"

#include <exception>
#include <iostream>

/** @brief Counts the libraries that refuse a file which does not exist, each in its own words. */
int main()
{
    char const* const missing = "no_such_file";
    int refusals = 0;
    auto const refuses = [&](auto open) {
        try { open(); } catch (std::exception const&) { ++refusals; }
    };
    refuses([&] { ppokit::artifacts::Sha256OfFile(missing); });
    refuses([&] { ppokit::component::Library::Open(missing, "."); });
    refuses([&] { ppokit::environment::EnvironmentLibrary::Open(missing, {}); });
    refuses([&] { ppokit::network::NetworkLibrary::Open(missing, {}, nullptr); });
    refuses([&] { ppokit::schema::LoadProject(missing); });
    refuses([&] { ppokit::runtime::LoadOrchestrationPlan(missing); });
    refuses([&] {
        ppokit::host::AgentOptions options;
        options.project = missing;
        ppokit::host::Agent agent(options);
    });
    refuses([&] { ppokit::view::ViewLibrary::Open(missing); });
    std::cout << refusals << " refusals\n";
    return refusals == 8 ? 0 : 1;
}
]])
file(WRITE "${WORK}/CMakeLists.txt" "cmake_minimum_required(VERSION 3.21)
project(InstalledSdk LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio 1.0 CONFIG QUIET)
if (PPOStudio_FOUND)
    message(FATAL_ERROR \"a request for PPOStudio 1.x must be refused\")
endif()
find_package(PPOStudio 2.0 CONFIG REQUIRED)
add_library(headers OBJECT${sources})
target_link_libraries(headers PRIVATE PPOKit::ComponentSdk)
add_executable(all_libraries main.cpp)
target_link_libraries(all_libraries PRIVATE PPOKit::Core PPOKit::ComponentSdk PPOKit::Component PPOKit::Artifacts
    PPOKit::Schema PPOKit::Evaluation PPOKit::Training PPOKit::Network PPOKit::Live PPOKit::Host PPOKit::View)
if (WIN32)
    # As the examples do: ppokit_graph_network.dll beside the program.
    add_custom_command(TARGET all_libraries POST_BUILD COMMAND \"\${CMAKE_COMMAND}\" -E copy_if_different
        \$<TARGET_RUNTIME_DLLS:all_libraries> \$<TARGET_FILE_DIR:all_libraries> COMMAND_EXPAND_LISTS)
endif()
# Only generated: compiling this header needs rl_tools (PPOKitBackendLearnerTests does it).
add_library(older_networks INTERFACE)
ppokit_generate_networks(TARGET older_networks TASK \"${SOURCE_DIR}/tests/fixtures/corridor/task.json\"
    GRAPH \"${SOURCE_DIR}/tests/fixtures/corridor/graph.json\" HEADER older_networks.hpp)
add_dependencies(all_libraries older_networks)
enable_testing()
add_test(NAME all_libraries COMMAND all_libraries)
")
set(ENV{CXXFLAGS} "${FLAGS}")
set(compiler)
if (COMPILER)
    set(compiler "-DCMAKE_CXX_COMPILER=${COMPILER}")
endif()
foreach(step configure build test)
    if (step STREQUAL "configure")
        set(command -S "${WORK}" -B "${WORK}/build" "-DCMAKE_PREFIX_PATH=${PREFIX}" -DCMAKE_BUILD_TYPE=${CONFIG} ${compiler})
    elseif (step STREQUAL "build")
        set(command --build "${WORK}/build" --config ${CONFIG} --parallel)
    else()
        set(command -E chdir "${WORK}/build" "${CMAKE_CTEST_COMMAND}" -C ${CONFIG} --output-on-failure)
    endif()
    execute_process(COMMAND "${CMAKE_COMMAND}" ${command} RESULT_VARIABLE result OUTPUT_VARIABLE printed ERROR_VARIABLE printed)
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "A project of the installed SDK fails to ${step} (${result}):\n${printed}")
    endif()
endforeach()
file(GLOB_RECURSE generated "${WORK}/build/older_networks.hpp")
if (NOT generated)
    message(FATAL_ERROR "ppokit_generate_networks wrote no header from a ppokit.graph/1 file")
endif()

file(GLOB networks "${PREFIX}/share/PPOStudio/examples/*/network.json")
if (NOT networks)
    message(FATAL_ERROR "No network.json in the installed examples")
endif()
find_program(CODEGEN ppokit-codegen PATHS "${PREFIX}/bin" NO_DEFAULT_PATH REQUIRED)
foreach(network IN LISTS networks)
    get_filename_component(example "${network}" DIRECTORY)
    set(header "${WORK}/refused.hpp")
    execute_process(COMMAND "${CODEGEN}" networks "${example}/task.json" "${network}" "${header}"
        RESULT_VARIABLE result ERROR_VARIABLE printed)
    if (NOT result EQUAL 1 OR NOT printed MATCHES "ppokit.graph/2.*needs no generated header" OR EXISTS "${header}")
        message(FATAL_ERROR "ppokit-codegen networks must refuse ${network} and say why (${result}): ${printed}")
    endif()
endforeach()

list(LENGTH PPOSTUDIO_PUBLIC_HEADERS count)
message(STATUS "${count} public headers installed, no other; each compiles alone and every library links")
