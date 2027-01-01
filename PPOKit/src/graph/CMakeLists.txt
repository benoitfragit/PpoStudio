# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# The graphs, and the PPO learners of one agent and of a team that train them.
target_sources(ppokit_engine PRIVATE graph.cpp nodes.cpp dynamic_range_node.cpp
    graph_learner.cpp graph_learner_decisions.cpp graph_learner_update.cpp graph_learner_checkpoint.cpp
    team_graph_models.cpp team_graph_learner.cpp team_graph_learner_checkpoint.cpp)
