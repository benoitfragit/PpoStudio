# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Opens the memory of the trained pilot: erase it, give it to another ship, read it."""
import ctypes
import pathlib
import sys

import numpy

WALLS, WALLS_PER_FLASH, STEPS_PER_WALL, HALF_GAP = 12, 3, 6, 0.25
MEMORY_SIZE = 64

library = ctypes.CDLL(str(pathlib.Path("pilot.dll" if sys.platform == "win32" else "pilot.so").resolve()))
numbers = numpy.ctypeslib.ndpointer(numpy.float32, flags="C_CONTIGUOUS")
library.steer.argtypes = [numbers, numbers]


class Flight:
    """The rules of environment.cpp, in Python. The pilot is the exported C code."""

    def __init__(self, seed):
        self.gaps = numpy.random.default_rng(seed).uniform(-0.7, 0.7, WALLS)
        self.memory = numpy.zeros(MEMORY_SIZE, numpy.float32)
        self.place = self.speed = 0.0
        self.steps = self.passed = 0
        self.over = False

    def look(self):
        wall, step = divmod(self.steps, STEPS_PER_WALL)
        seen = [self.place, self.speed * 4, 1 - step / STEPS_PER_WALL, 0, 0, 0, 0]
        if self.steps % (WALLS_PER_FLASH * STEPS_PER_WALL) == 0:
            seen[3:] = [1, *self.gaps[wall : wall + WALLS_PER_FLASH]]
        return numpy.array(seen, numpy.float32)

    def step(self):
        direction = library.steer(self.memory, self.look()) - 1
        self.speed = 0.6 * self.speed + 0.11 * direction
        self.place = min(1.0, max(-1.0, self.place + self.speed))
        wall = self.steps // STEPS_PER_WALL
        self.steps += 1
        if self.steps % STEPS_PER_WALL == 0:
            self.over = abs(self.place - self.gaps[wall]) > HALF_GAP
            self.passed += not self.over
            self.over = self.over or self.passed == WALLS


def fly(seeds, change=None):
    """Average number of walls passed, and share of complete flights."""
    flights = [Flight(seed) for seed in seeds]
    for flight in flights:
        while not flight.over:
            flight.step()
            if change is not None:
                change(flight)
    passed = numpy.array([flight.passed for flight in flights])
    return f"{passed.mean():5.1f} walls of {WALLS}, {100 * (passed == WALLS).mean():5.1f} % of complete flights"


def erase(flight):
    """One step after the second flash, the pilot forgets everything."""
    if flight.steps == WALLS_PER_FLASH * STEPS_PER_WALL + 1:
        flight.memory[:] = 0


def transplant(pairs):
    """Just after the first flash, ship B receives the memory of ship A. Whose gaps does it fly through?"""
    own = other = 0
    for seed in range(pairs):
        a, b = Flight(10_000 + 2 * seed), Flight(10_001 + 2 * seed)
        a.step()
        b.step()
        b.memory[:] = a.memory
        places = []
        for wall in range(WALLS_PER_FLASH):
            b.over = False
            while b.steps < (wall + 1) * STEPS_PER_WALL:
                b.step()
            places.append(b.place)
        own += sum(abs(places - b.gaps[:WALLS_PER_FLASH]) <= HALF_GAP)
        other += sum(abs(places - a.gaps[:WALLS_PER_FLASH]) <= HALF_GAP)
    total = pairs * WALLS_PER_FLASH
    return f"its own gaps {100 * own / total:.0f} %, the gaps of the other ship {100 * other / total:.0f} %"


def recordings(seeds):
    """In the dark: the memory, and the places of the walls that are still ahead."""
    memories, answers = [[], [], []], [[], [], []]
    for seed in seeds:
        flight = Flight(seed)
        while not flight.over:
            flight.step()
            step = (flight.steps - 1) % (WALLS_PER_FLASH * STEPS_PER_WALL) + 1
            wall = (flight.steps - 1) // STEPS_PER_WALL
            for ahead in range(WALLS_PER_FLASH - (step - 1) // STEPS_PER_WALL):
                memories[ahead].append(numpy.append(flight.memory, 1))
                answers[ahead].append(flight.gaps[wall + ahead])
    return [(numpy.array(m, float), numpy.array(a)) for m, a in zip(memories, answers)]


if __name__ == "__main__":
    print("Normal flight       ", fly(range(1000)))
    print("Memory erased       ", fly(range(1000), erase))
    print("Memory transplanted ", transplant(1000))
    print("Reading the memory, on flights that the reading never saw:")
    learn, check = recordings(range(1000, 1400)), recordings(range(2000, 2200))
    for ahead, name in enumerate(("next wall", "the one after", "the third")):
        weights = numpy.linalg.lstsq(learn[ahead][0], learn[ahead][1], rcond=None)[0]
        error = numpy.abs(check[ahead][0] @ weights - check[ahead][1]).mean()
        blind = numpy.abs(check[ahead][1] - learn[ahead][1].mean()).mean()
        print(f"  {name:<14} average error {error:.3f} (a guess without the memory: {blind:.3f})")
