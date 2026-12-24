# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import flappy_bird_gymnasium
import gymnasium


def make(render_mode=None, pipe_gap=100):
    return gymnasium.make("FlappyBird-v0", render_mode=render_mode, pipe_gap=pipe_gap,
                          use_lidar=False, score_limit=20)
