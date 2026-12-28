# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The public headers of the SDK: what a game, a component, a Visualiseur or a program of its own
# may include. They are the files of PPOKit/include, and the only headers installed.
# The others are the engine (PPOKit/engine), which no other project sees.
#
# The test PPOKitPublicHeaders (tests/cmake/CheckPublicHeaders.cmake) refuses an example, a template
# or a page of the documentation that includes another header, and a public header that brings one in.
set(PPOSTUDIO_PUBLIC_HEADERS
    # Write a game.
    ppokit/environment/sdk.hpp
    ppokit/environment/signals.hpp
    ppokit/environment/media.hpp
    ppokit/environment/run_profile.h
    ppokit/runtime/step_end.hpp
    ppokit/runtime/step_outcome.hpp
    # Keep your own loop.
    ppokit/host/agent.hpp
    # Show it.
    ppokit/view/sdk.hpp
    ppokit/view/frames.hpp
    ppokit/view/replay.hpp
    ppokit/view/view_library.hpp
    ppokit/live/datagram.hpp
    # Add a block, or a network library of your own.
    ppokit/component/sdk.hpp
    ppokit/component/library.hpp
    ppokit/component/native_module.hpp
    ppokit/network/team_sdk.hpp
    # Play or train a model through the compiled engine (ppokit_graph_network).
    ppokit/network/network_library.hpp
    ppokit/environment/environment_library.hpp
    ppokit/environment/python_game.hpp
    # Read the files of a project, its models and its results.
    ppokit/schema/project.hpp
    ppokit/schema/task_schema.hpp
    ppokit/schema/policy_reference.hpp
    ppokit/core/observation_normalization_spec.hpp
    ppokit/runtime/curriculum.hpp
    ppokit/runtime/promotion_window.hpp
    ppokit/eval/evaluation.hpp
    ppokit/eval/best_store.hpp
    ppokit/artifacts/artifact.hpp
    ppokit/artifacts/atomic_file.hpp
    ppokit/artifacts/random_state.hpp
    ppokit/artifacts/sha256.hpp
    # The C interfaces of the libraries that ppokit-run loads.
    ppokit/abi/step_end.h
    ppokit/abi/task_contract.h
    ppokit/component/abi.h
    ppokit/environment/environment_abi.h
    ppokit/network/network_abi.h
    ppokit/view/view_abi.h)
