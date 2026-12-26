# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The car racing game of Gymnasium, seen as numbers: the AI steers, a simple rule holds the pedals."""
import math

import gymnasium
import numpy
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH, CarRacing

LOOK_AHEAD = (3, 7, 12)  # tiles of road in front of the car
STEERING = (-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0)
FRAMES = 5  # the game draws 50 frames a second, the AI decides 10 times a second
TIME_LIMIT = 600  # decisions: one minute


def turn(angle):
    """The same angle, between -pi and pi."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Circuit(CarRacing):
    """The game itself. It paints a picture at each frame for AIs that see images: ours does not need it."""

    def _render(self, mode):
        return None if mode == "state_pixels" else super()._render(mode)


class Apex(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None):
        self.render_mode = render_mode
        self.circuit = Circuit(render_mode=render_mode)
        self.observation_space = gymnasium.spaces.Box(-1.0, 1.0, (8,), numpy.float32)
        self.action_space = gymnasium.spaces.Discrete(len(STEERING))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.circuit.reset(seed=seed)
        self.road = numpy.array([tile[2:4] for tile in self.circuit.track])
        self.place, self.last, self.time = 0, 0.0, 0
        return self.look(), self.score(False)

    def look(self):
        """Eight numbers between -1 and 1."""
        car = self.circuit.car.hull
        here = numpy.array(car.position)
        # The nearest tile, searched around the last one: the road can come back close to itself.
        near = numpy.arange(self.place - 5, self.place + 15) % len(self.road)
        self.place = int(near[numpy.argmin(((self.road[near] - here) ** 2).sum(axis=1))])
        ahead = self.road[(self.place + 1) % len(self.road)] - self.road[self.place]
        side = here - self.road[self.place]
        self.offset = float(ahead[0] * side[1] - ahead[1] * side[0]) / float(numpy.hypot(*ahead)) / TRACK_WIDTH
        nose = car.angle + math.pi / 2  # the car points up when its angle is zero
        self.bends = []
        for tiles in LOOK_AHEAD:
            x, y = self.road[(self.place + tiles) % len(self.road)] - here
            self.bends.append(turn(math.atan2(y, x) - nose))
        self.speed = float(numpy.hypot(*car.linearVelocity))
        seen = [
            self.offset / 1.5,
            turn(math.atan2(ahead[1], ahead[0]) - nose) / math.pi,
            *(bend / math.pi for bend in self.bends),
            self.speed / 100,
            car.angularVelocity / 5,
            self.last,
        ]
        return numpy.clip(numpy.array(seen, numpy.float32), -1.0, 1.0)

    def pedals(self):
        """Slow down before a bend, speed up on a straight."""
        wanted = 65 - 45 * min(1.0, abs(self.bends[-1]))
        if self.speed < wanted:
            return 0.5, 0.0
        return 0.0, min(0.6, (self.speed - wanted) / 30)

    def step(self, action):
        self.last = STEERING[int(action)]
        before = self.circuit.tile_visited_count
        lap = False
        for _ in range(FRAMES):
            gas, brake = self.pedals()
            # In this game, a positive wheel turns right.
            _, _, over, _, info = self.circuit.step(numpy.array([self.last, gas, brake], numpy.float32))
            if over:
                lap = bool(info.get("lap_finished"))
                break
        seen = self.look()
        self.time += 1
        lost = abs(self.offset) > 1.5 and not lap
        new = self.circuit.tile_visited_count - before
        points = 100 * new / len(self.road) - 0.05 * self.offset**2 + 10 * lap - 10 * lost
        return seen, points, lap or lost, self.time >= TIME_LIMIT, self.score(lap)

    def score(self, lap):
        return {
            "road": self.circuit.tile_visited_count / len(self.road),
            "lap": float(lap),
            "seconds": self.time * FRAMES / 50,
        }

    def render(self):
        return self.circuit.render()

    def close(self):
        self.circuit.close()


def make(render_mode=None):
    return Apex(render_mode)
