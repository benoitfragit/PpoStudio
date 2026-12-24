# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import pygame

import game

bird = game.make(render_mode="human")
bird.reset()
playing = True
while playing:
    flap = 0
    for event in pygame.event.get():
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            flap = 1
        if event.type == pygame.QUIT:
            playing = False
    _, _, fell, finished, info = bird.step(flap)
    if fell or finished:
        print("Pipes passed:", info["score"])
        playing = False
bird.close()
