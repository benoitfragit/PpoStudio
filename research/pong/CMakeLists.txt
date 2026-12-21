# Optional standalone evaluation of the experimental two-action imitation model.
option(PPOSTUDIO_BUILD_PONG_IMITATION_EXAMPLE "Build the experimental Pong imitation runner" OFF)
if (PPOSTUDIO_BUILD_PONG_IMITATION_EXAMPLE)
    add_executable(ppokit-pong-imitation src/imitation_example.cpp)
    target_compile_features(ppokit-pong-imitation PRIVATE cxx_std_17)
    if (MSVC)
        target_compile_options(ppokit-pong-imitation PRIVATE /fp:precise)
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(ppokit-pong-imitation PRIVATE -ffp-contract=off -fno-fast-math)
    endif()
    target_link_libraries(ppokit-pong-imitation PRIVATE PPOKit::Core PPOKit::Network PPOKit::Schema
        nlohmann_json::nlohmann_json Threads::Threads)
    target_compile_definitions(ppokit-pong-imitation PRIVATE PPOSTUDIO_PONG_ENV_FILE="$<TARGET_FILE_NAME:pong_environment>")
endif()
