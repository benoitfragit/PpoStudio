# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
if (NOT PPOSTUDIO_BUILD_GAMES)
    # The tests load the Visualiseur of Pong, which its network.json names, and play the game.
    add_subdirectory(pong/src)
    return()
endif()
add_subdirectory(pong)
add_subdirectory(duel)

# The reader builds these (tutorials/write-your-own-game.md, from-scratch.md, from-scratch-team.md, storm-lstm.md,
# sort-parts.md, your-own-loop.md, walking-robot.md, catch-a-booster.md), or runs them as they are (python-games.md,
# car-racing.md): sources only, never built with PPOStudio.
install(DIRECTORY lander cart catch walker starbot starteam storm conveyor flappy flappyteam apex tanks booster
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples" COMPONENT examples
    PATTERN "build" EXCLUDE PATTERN "checkpoints" EXCLUDE
    REGEX "/(catch/catch|walker/walker)(\\.exe)?$" EXCLUDE
    PATTERN ".venv" EXCLUDE PATTERN "__pycache__" EXCLUDE PATTERN "agent*" EXCLUDE
    PATTERN "*.so" EXCLUDE PATTERN "*.dll" EXCLUDE)

# Plates has an optional local dataset. Ship only the files for the offline example and its importer.
install(DIRECTORY plates DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples" COMPONENT examples
    FILES_MATCHING PATTERN "CMakeLists.txt" PATTERN "README.md" PATTERN "*.cpp" PATTERN "*.hpp"
    PATTERN "prepare.py" PATTERN "*.json"
    PATTERN "models.json" EXCLUDE PATTERN "data" EXCLUDE PATTERN "checkpoints" EXCLUDE PATTERN "build*" EXCLUDE
    PATTERN ".venv" EXCLUDE PATTERN "__pycache__" EXCLUDE)
