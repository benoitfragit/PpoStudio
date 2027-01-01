# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Only the inputs to Plates. A local build may contain demonstrations, reports and policies.
set(plates_dir "${CMAKE_INSTALL_DATAROOTDIR}/PPOStudio/examples/plates")
install(FILES plates/CMakeLists.txt plates/README.md plates/reading.svg
    plates/environment.cpp plates/plates.hpp
    plates/synthetic.hpp plates/visualiser.cpp plates/prepare.py plates/train.cmake
    plates/augment.py plates/train_photos.cmake
    plates/project.json plates/network.json plates/task.json plates/training.json
    DESTINATION "${plates_dir}" COMPONENT examples)
install(FILES plates/eval/plates_validation.json plates/eval/plates_confirmation.json
    DESTINATION "${plates_dir}/eval" COMPONENT examples)
install(FILES plates/learning/imitation.json plates/learning/ppo.json plates/learning/plates_generated.json
    DESTINATION "${plates_dir}/learning" COMPONENT examples)
