#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Follows docs/tutorials/python-games.md as a reader does, and stops at the first thing that is not as written.

The game is installed with pip in the .venv of the project, so this needs the network. The files are typed from the code
blocks of the guide, and must be those of examples/flappy and examples/flappyteam. The first training is run as written; that
of the team too, except on Windows, where it has 2 updates. The windows of the game are opened without a screen.

  python3 tests/python_games_guide.py --prefix INSTALLED [--work FOLDER]
"""

import os
import re
import shutil
import sys

from from_scratch_guide import REPOSITORY, Guide, Reader, follow, replace_once

GUIDE = REPOSITORY / "docs/tutorials/python-games.md"
WINDOWS = os.name == "nt"


class PythonReader(Reader):
    def python(self):
        return self.work / (".venv/Scripts/python.exe" if WINDOWS else ".venv/bin/python")

    def install(self):
        """The virtual environment, with the package that every install line of the guide names."""
        packages = set(re.findall(r"-m pip install (\S+==\S+)", self.guide.text))
        if len(packages) != 1:
            raise SystemExit(f"the guide installs {sorted(packages)}, not one version of the game")
        self.run(sys.executable, "-m", "venv", ".venv")
        self.run(self.python(), "-m", "pip", "install", "--quiet", *packages)

    def command(self, line, code=0):
        words = line.split()
        if words[0].startswith(".venv/"):
            words[0] = self.python()
        return self.run(*words, code=code)

    def commands(self, title):
        return [line for block in self.guide.under(title, "sh") for line in block.splitlines()]

    def step_1_the_game(self):
        self.install()

    def step_2_to_5_the_files(self):
        self.write("game.py", self.guide.under("2. ", "python")[0])
        self.write("play_yourself.py", *self.guide.under("Play it yourself", "python"))
        self.write("task.json", *self.guide.under("3. ", "json"))
        self.write("network.json", *self.guide.under("4. ", "json"))
        project, training, validation, confirmation = self.guide.under("5. ", "json")
        self.write("project.json", project)
        self.write("training.json", training)
        self.write("eval/flappy_validation.json", validation)
        self.write("eval/flappy_confirmation.json", confirmation)
        for line in self.commands("Play it yourself"):
            if "Pipes passed" not in self.command(line):
                raise SystemExit("play_yourself.py does not say how many pipes were passed")
        self.compare(REPOSITORY / "examples/flappy")

    def step_6_train(self):
        for line in self.commands("6. "):
            self.command(line)

    def step_7_watch(self):
        for line in self.commands("7. "):
            self.command(line + " --episodes 1")

    def step_8_without_the_scales(self):
        files = {name: (self.work / name).read_text(encoding="utf-8") for name in ("task.json", "training.json")}
        task = re.sub(r',\n +"normalize": "running"', "", files["task.json"])
        training = re.sub(r' +"value_normalization": "running",\n', "", files["training.json"])
        if "running" in task + training:
            raise SystemExit("the lines that step 8 removes are not those of the files")
        self.write("task.json", task)
        self.write("training.json", training)
        without, again = [re.sub(r"--updates \d+ (.*)--until-passed \S+", r"--updates 2 \1", line)
                          for line in self.commands("8. ")]
        self.command(without)
        for name, text in files.items():
            self.write(name, text)
        self.command(again)

    def step_10_what_a_game_shows(self):
        code = re.search(r'python -c "(.+)"', self.guide.under("10. ", "sh")[0]).group(1)
        shown = self.run(self.python(), "-c", code)
        if "(12,)" not in shown or "Discrete(2)" not in shown:
            raise SystemExit(f"the game shows something else:\n{shown}")

    def what_the_mistakes_say(self):
        """The messages of the last table, one mistake for each."""
        for name, old, new in (("game.py", "use_lidar=False, ", ""),
                               ("task.json", '"categories": 2', '"categories": 3'),
                               ("game.py", "import flappy_bird_gymnasium", "import flappy_bird_gymnasiun")):
            whole = (self.work / name).read_text(encoding="utf-8")
            replace_once(self.work / name, old, new)
            text = self.run("ppokit-run", "train", "--project", ".", "--updates", "10", "--fresh", code=None)
            self.write(name, whole)
            messages = re.findall(r"^\| `([^`]+)` \|", self.guide.text, re.M)
            if not any(message in text.replace("gymnasiun", "gymnasium") for message in messages):
                raise SystemExit(f"{name} with {new!r} says something else than the guide:\n{text}")

    def step_9_the_team(self):
        first, self.work = self.work, self.work.parent / "flappyteam"
        self.work.mkdir()
        self.install()
        self.write("game.py", *self.guide.under("The game for two", "python"))
        task, network, project, validation, confirmation = self.guide.under("What changes in the other files", "json")
        self.write("task.json", task)
        self.write("network.json", network)
        self.write("project.json", project)
        self.write("eval/flappyteam_validation.json", validation)
        self.write("eval/flappyteam_confirmation.json", confirmation)
        shutil.copy(first / "training.json", self.work)
        self.compare(REPOSITORY / "examples/flappyteam")
        for line in self.commands("Train the team"):
            if WINDOWS:
                line = re.sub(r"--updates \d+ (.*) --until-passed \S+", r"--updates 2 \1", line)
            self.command(line + (" --episodes 1" if " play " in line else ""), code=3 if WINDOWS and " eval " in line else 0)


def main():
    # No screen and no sound, and only the Python that the guide installs.
    os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    os.environ.pop("PPOSTUDIO_PYTHON", None)
    return follow(__doc__, "flappy", lambda *place: PythonReader(Guide(GUIDE.read_text(encoding="utf-8")), *place),
                  ("step_1_the_game", "step_2_to_5_the_files", "step_6_train", "step_7_watch", "step_8_without_the_scales",
                   "step_10_what_a_game_shows", "what_the_mistakes_say", "step_9_the_team"))


if __name__ == "__main__":
    sys.exit(main())
