# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
import flappy_bird_gymnasium
import gymnasium
import numpy
import pygame

BIRD_HEIGHT = 24


class TwoBirds:
    """Two games of Flappy Bird with the same pipes, played at the same time: one bird in each."""

    possible_agents = ["yellow", "blue"]

    def __init__(self, render_mode, pipe_gap):
        self.shown = render_mode is not None
        self.window = None
        self.games = {}
        for name in self.possible_agents:
            game = gymnasium.make("FlappyBird-v0", render_mode="rgb_array" if self.shown else None,
                                  pipe_gap=pipe_gap, bird_color=name, use_lidar=False, score_limit=20)
            self.games[name] = game.unwrapped

    def observation_space(self, name):
        return gymnasium.spaces.Box(-numpy.inf, numpy.inf, (14,))

    def action_space(self, name):
        return gymnasium.spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        yellow, blue = self.games["yellow"], self.games["blue"]
        if seed is None:
            seed = int(yellow.np_random.integers(1_000_000))
        yellow.reset(seed=seed)
        blue.reset(seed=seed)
        yellow._player_y -= 40
        blue._player_y += 40
        self.agents = list(self.possible_agents)
        self.draw()
        views = {name: game._get_observation()[0] for name, game in self.games.items()}
        return self.add_the_mate(views), {name: {"score": 0} for name in self.agents}

    def step(self, actions):
        views, points, fell, won, infos = {}, {}, {}, {}, {}
        for name, game in self.games.items():
            views[name], points[name], fell[name], won[name], infos[name] = game.step(actions[name])

        yellow, blue = self.games["yellow"], self.games["blue"]
        touched = abs(yellow._player_y - blue._player_y) < BIRD_HEIGHT
        team_lost = touched or fell["yellow"] or fell["blue"]
        team_won = won["yellow"] and not team_lost
        team_points = -1.0 if team_lost else min(points.values())

        if team_lost or team_won:
            self.agents = []
        self.draw()
        everyone = self.possible_agents
        return (self.add_the_mate(views), {name: team_points for name in everyone},
                {name: team_lost for name in everyone}, {name: team_won for name in everyone}, infos)

    def add_the_mate(self, views):
        yellow, blue = views["yellow"], views["blue"]
        return {
            "yellow": numpy.append(yellow, [blue[9] - yellow[9], blue[10]]),
            "blue": numpy.append(blue, [yellow[9] - blue[9], yellow[10]]),
        }

    def draw(self):
        if not self.shown:
            return
        if self.window is None:
            self.window = pygame.display.set_mode((288, 512))
            self.clock = pygame.time.Clock()
        yellow, blue = self.games["yellow"], self.games["blue"]
        yellow.render()
        self.window.blit(yellow._surface, (0, 0))
        bird = pygame.transform.rotate(blue._images["player"][blue._player_idx], min(blue._player_rot, 20))
        self.window.blit(bird, (blue._player_x, blue._player_y))
        pygame.event.get()
        pygame.display.flip()
        self.clock.tick(30)

    def close(self):
        for game in self.games.values():
            game.close()


def make(render_mode=None, pipe_gap=200):
    return TwoBirds(render_mode, pipe_gap)
