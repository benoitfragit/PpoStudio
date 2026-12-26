#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Follows the guide tutorials/car-racing.md of the website as a reader does, and stops at the first thing that is not as written.

Neither the build nor the CI runs it: PPOStudio must not need this game, that pip installs in the .venv of the project.
Run it after a change of the guide or of examples/apex, which must hold the same files. It needs the network, Python 3.10 to
3.13 and, on Linux, gcc. The window of the game is opened without a screen.

  python3 tests/car_racing_guide.py --prefix INSTALLED [--work FOLDER]
"""

import os
import re
import sys

from from_scratch_guide import REPOSITORY, Guide, follow, guide_text, without_licence
from python_games_guide import WINDOWS, PythonReader

GUIDE = "tutorials/car-racing.md"


class RacingReader(PythonReader):
    def step_1_the_game(self):
        packages = set(re.findall(r'-m pip install "(\S+==\S+)"', self.guide.text))
        if len(packages) != 1:
            raise SystemExit(f"the guide installs {sorted(packages)}, not one version of the game")
        self.run(sys.executable, "-m", "venv", ".venv")
        self.run(self.python(), "-m", "pip", "install", "--quiet", *packages)

    def steps_2_to_6_the_files(self):
        start, *pieces = [text for step in ("2. ", "3. ", "4. ") for text in self.guide.under(step, "python")]
        # One empty line before a method, two before a class.
        self.write("game.py", start + "".join(("\n" if text.startswith(" ") else "\n\n") + text for text in pieces))
        task, network = self.guide.under("5. ", "json")
        project, training, validation, confirmation = self.guide.under("6. ", "json")
        for name, text in (("task.json", task), ("network.json", network), ("project.json", project), ("training.json", training),
                           ("eval/apex_validation.json", validation), ("eval/apex_confirmation.json", confirmation)):
            self.write(name, text)
        self.write("pilot.c", *self.guide.under("9. ", "c"))
        self.write("drive_with_c.py", without_licence(*self.guide.under("9. ", "python")))
        self.compare(REPOSITORY / "examples/apex")

    def step_7_train(self):
        for line in self.commands("7. "):
            self.command(line)

    def step_8_the_exam(self):
        trained, untrained, play = self.commands("8. ")
        self.command(trained)
        self.command(untrained, code=3)
        self.command(play + " --episodes 1")

    def step_9_the_c_code(self):
        export, compiler, drive = self.commands("9. ")
        self.command(export)
        if WINDOWS:
            return
        self.command(compiler)
        if "Lap finished" not in self.command(drive):
            raise SystemExit("the C code does not finish its lap")


def main():
    # No screen and no sound, and only the Python that the guide installs.
    os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    os.environ.pop("PPOSTUDIO_PYTHON", None)
    return follow(__doc__, "apex", lambda *place: RacingReader(Guide(guide_text(GUIDE)), *place),
                  ("step_1_the_game", "steps_2_to_6_the_files", "step_7_train", "step_8_the_exam", "step_9_the_c_code"))


if __name__ == "__main__":
    sys.exit(main())
