# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One race driven by the exported C code: PPOStudio is no longer there."""
import ctypes
import pathlib
import sys

import game

pilot = ctypes.CDLL(str(pathlib.Path("pilot.dll" if sys.platform == "win32" else "pilot.so").resolve()))
circuit = int(sys.argv[1]) if len(sys.argv) > 1 else 1
race = game.make(render_mode="human")
seen, info = race.reset(seed=circuit)
pilot.start()
over = False
while not over:
    seen, _, ended, late, info = race.step(pilot.steer(seen.ctypes.data_as(ctypes.POINTER(ctypes.c_float))))
    over = ended or late
race.close()
print("Lap finished" if info["lap"] else "Lost", "in", info["seconds"], "seconds")
