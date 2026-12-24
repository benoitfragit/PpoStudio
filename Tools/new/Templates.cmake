# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The templates of ppokit-new besides "reach" (--template pong|team|memory): their files, with
# @NAME@ and @TYPE@ for the project's name, are embedded in the scaffold library.
foreach(_template pong team memory)
    set(_files "${CMAKE_CURRENT_LIST_DIR}/templates/${_template}")
    ppokit_embed_files(TARGET ppokit_scaffold HEADER scaffold_${_template}.hpp
        NAMESPACE ppokit::tools::${_template}_template FILES
            ProjectJson ${_files}/project/project.json
            TaskJson ${_files}/project/task.json
            NetworkJson ${_files}/project/network.json
            NetworkLayoutJson ${_files}/project/network.layout.json
            TrainingJson ${_files}/project/training.json
            CurriculumJson ${_files}/project/curriculum.json
            ValidationJson ${_files}/project/eval/validation.json
            ConfirmationJson ${_files}/project/eval/confirmation.json
            TaskHpp ${_files}/src/task.hpp
            WorldHpp ${_files}/src/world.hpp
            EnvironmentCpp ${_files}/src/environment.cpp
            VisualiserCpp ${_files}/src/visualiser.cpp
            CMakeListsTxt ${_files}/CMakeLists.txt.in
            ReadmeMd ${_files}/README.md
            GitIgnore ${_files}/gitignore.in)
endforeach()
