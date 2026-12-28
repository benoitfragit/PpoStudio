#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Follows the guide tutorials/from-scratch.md of the website as a reader does, and stops at the first thing that is not as written.

The files are typed from the code blocks of the guide, step after step, in an empty folder. Every step that
the guide builds is built, the short training of step 9 is run, and the folder must end as examples/starbot.
The commands of steps 11 and 12 are run as written, with 2 updates: their long trainings, and the numbers and
the Studio gestures that the text gives, are not checked here. Only an installed PPOStudio is used.
The guide is downloaded from the website. To try a guide before it is published, set PPOSTUDIO_GUIDES to the folder
site/manual of a clone of ppostudio-production.

  python3 tests/from_scratch_guide.py --prefix INSTALLED [--work FOLDER] [--configuration Release]
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

REPOSITORY = pathlib.Path(__file__).resolve().parent.parent
GUIDES = "https://raw.githubusercontent.com/benoitfragit/ppostudio-production/main/site/manual"
GUIDE = "tutorials/from-scratch.md"
EXAMPLE = REPOSITORY / "examples/starbot"


def guide_text(name):
    """A guide of the website, its only source: the published one, or the one of the folder PPOSTUDIO_GUIDES."""
    folder = os.environ.get("PPOSTUDIO_GUIDES")
    if folder:
        return (pathlib.Path(folder) / name).read_text(encoding="utf-8")
    for wait in (2, 10, None):
        try:
            with urllib.request.urlopen(f"{GUIDES}/{name}", timeout=30) as answer:
                return answer.read().decode("utf-8")
        except OSError as error:
            if wait is None:
                raise SystemExit(f"cannot read {GUIDES}/{name}: {error}")
            time.sleep(wait)


class Guide:
    """The code blocks of the guide, each under its nearest title."""

    def __init__(self, text):
        self.text = text
        self.blocks = []
        title, language, lines = "", None, []
        for line in text.splitlines():
            if language is None and re.match(r"#+ ", line):
                title = line.lstrip("#").strip()
            elif line.startswith("```"):
                if language is None:
                    language, lines = line[3:], []
                else:
                    self.blocks.append((title, language, "\n".join(lines) + "\n"))
                    language = None
            elif language is not None:
                lines.append(line)

    def under(self, title, language):
        """The blocks in this language under the one title that starts so."""
        titles = {name for name, _, _ in self.blocks if name.startswith(title)}
        if len(titles) != 1:
            raise SystemExit(f"the guide has {len(titles)} titles with code that start with '{title}'")
        return [text for name, kind, text in self.blocks if name in titles and kind == language]


def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"{path.name}: expected one time, found {text.count(old)}:\n{old}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def add_before_last_brace(path, addition):
    """What the guide asks of a JSON file: a comma after the last entry, then these lines."""
    text = path.read_text(encoding="utf-8").rstrip()
    if not text.endswith("\n}"):
        raise SystemExit(f"{path.name} does not end with a brace alone on its line")
    path.write_text(text[:-2] + ",\n" + addition.rstrip("\n") + "\n}\n", encoding="utf-8", newline="\n")
    json.loads(path.read_text(encoding="utf-8"))


def without_licence(text):
    """The guides do not show the two licence lines that start the files of the examples."""
    return re.sub(r"\A(?:(?://|#) SPDX-[^\n]*\n)+", "", text)


class Reader:
    def __init__(self, guide, prefix, work, configuration):
        self.guide, self.prefix, self.work, self.configuration = guide, prefix, work, configuration

    def write(self, name, text):
        path = self.work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    def run(self, *arguments, code=0):
        """Runs an installed program and returns what it says; any other exit code is a failure (None: any will do)."""
        program = shutil.which(str(self.prefix / "bin" / arguments[0])) or arguments[0]
        print("+", " ".join(map(str, arguments)), flush=True)
        done = subprocess.run([program, *map(str, arguments[1:])], cwd=self.work, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace")
        if code is not None and done.returncode != code:
            print(done.stdout)
            raise SystemExit(f"exit code {done.returncode}, expected {code}")
        return done.stdout

    def build(self, first=False):
        if first:
            self.run("cmake", "-S", ".", "-B", "build", f"-DCMAKE_BUILD_TYPE={self.configuration}",
                     f"-DCMAKE_PREFIX_PATH={self.prefix.as_posix()}")
        self.run("cmake", "--build", "build", "--config", self.configuration)

    def score(self, suite, *options, code=0):
        """caught.rate of a suite, as the guide reads it."""
        text = self.run("ppokit-run", "eval", "--project", ".", "--suite", suite, *options, code=code)
        found = re.search(r"\[caught\.rate ([0-9.e-]+) ", text)
        if not found:
            raise SystemExit(f"no caught.rate in:\n{text}")
        return float(found.group(1))

    # The steps of the guide, under their number.

    def steps_2_to_4_the_game(self):
        self.write("task.json", *self.guide.under("2. ", "json"))
        self.write("environment.cpp", "".join(text for piece in range(1, 10)
                                              for text in self.guide.under(self.piece(piece), "cpp")))
        self.write("CMakeLists.txt", *self.guide.under("4. ", "cmake"))
        self.build(first=True)

    def piece(self, number):
        """Steps 3 and 10 both have pieces: those of step 10 have other names."""
        return {1: "Piece 1: the tools", 2: "Piece 2: the class", 3: "Piece 3: start"}.get(number, f"Piece {number}: ")

    def steps_5_to_8_the_project(self):
        self.write("project.json", *self.guide.under("5. ", "json"))
        compute, named = self.guide.under("Draw what the agent sees", "json")
        self.write("compute.json", compute)
        add_before_last_brace(self.work / "project.json", named)
        self.write("network.json", *self.guide.under("What Studio wrote", "json"))
        self.write("training.json", *self.guide.under("7. ", "json"))
        validation, confirmation = self.guide.under("8. ", "json")
        self.write("eval/starbot_validation.json", validation)
        self.write("eval/starbot_confirmation.json", confirmation)

    def step_9_train(self):
        for line in "".join(self.guide.under("9. ", "sh")).splitlines():
            self.run(*line.split())
        if self.score("starbot_confirmation") < 0.9:
            raise SystemExit("the first training did not learn")
        kept = len(list((self.work / "checkpoints/history").glob("*/policy.ppokit")))
        if kept != 21:
            raise SystemExit(f"the first training kept {kept} snapshots, not 21 (updates 0 to 200)")

    def step_10_the_picture(self):
        self.write("visualiser.cpp", "".join(self.guide.under(title, "cpp")[0] for title in (
            "Piece 1: send", "Piece 2: prepare", "Piece 3: draw")))
        library, copy = self.guide.under("Build it", "cmake")
        cmake = self.work / "CMakeLists.txt"
        replace_once(cmake, "# Copy the libraries", library + "# Copy the libraries")
        text = cmake.read_text(encoding="utf-8")
        self.write("CMakeLists.txt", text[:text.index("add_custom_target")] + copy)
        self.build()
        add_before_last_brace(self.work / "network.json", self.guide.under("Plug it in", "json")[0])
        self.run("ppokit-run", "play", "--project", ".", "--episodes", "1")

    def step_11_the_narrow_door(self):
        environment = self.work / "environment.cpp"
        new = self.guide.under("Close the door", "cpp")[0]
        replace_once(environment, new.replace("0.3", "2.0"), new)
        self.build()
        if self.score("starbot_confirmation", code=3) >= 0.9:
            raise SystemExit("the narrow door is not harder")

    def step_11_the_curriculum(self):
        environment = self.work / "environment.cpp"
        title = "Let a stage change the door"
        add_before_last_brace(self.work / "task.json", self.guide.under(title, "json")[0])
        include, stdexcept, function = self.guide.under(title, "cpp")
        sdk = '#include "ppokit/environment/sdk.hpp"\n'
        replace_once(environment, sdk, sdk + include)
        replace_once(environment, "#include <random>\n", "#include <random>\n" + stdexcept)
        replace_once(environment, "private:\n", function + "private:\n")
        cmake = self.work / "CMakeLists.txt"
        replace_once(cmake, "target_link_libraries(starbot_environment PRIVATE PPOKit::Core)\n",
                     self.guide.under(title, "cmake")[0])
        self.build()
        self.write("curriculum.json", *self.guide.under("Write the stages", "json"))
        project = self.work / "project.json"
        replace_once(project, '"200"', '"1500"')
        add_before_last_brace(project, self.guide.under("Plug it in", "json")[1])

    def step_11_what_a_wrong_door_says(self):
        """A width typed wrong in curriculum.json stops the training at its stage, which is named."""
        curriculum = self.work / "curriculum.json"
        right = curriculum.read_text(encoding="utf-8")
        for wrong in ("[0.1, 0.1]", "[1.6, 1.8, 1.9]", "1.6", "[2.0, 1.6]", '["wide", 2.0]', "[1.6, 2.1]"):
            curriculum.write_text(right.replace("[1.6, 2.0]", wrong, 1), encoding="utf-8", newline="\n")
            text = self.run("ppokit-run", "train", "--project", ".", "--updates", "1", "--fresh", code=1)
            if "stage open" not in text or "door_width" not in text or "[0.3, 0.3]" not in text:
                raise SystemExit(f"door_width {wrong} is not explained:\n{text}")
        for accepted in ("[0.2, 0.2]", "[2.0, 2.0]", "[0.2, 2.0]"):
            curriculum.write_text(right.replace("[1.6, 2.0]", accepted, 1), encoding="utf-8", newline="\n")
            self.run("ppokit-run", "train", "--project", ".", "--updates", "1", "--fresh")
        curriculum.write_text(right, encoding="utf-8", newline="\n")

    def step_11_the_stage_that_an_evaluation_plays(self):
        """`eval` alone plays the narrow door; the agent of step 9 is good only at the wide one."""
        plain = self.score("starbot_validation", code=3)
        if plain != self.score("starbot_validation", "--curriculum-stage", "narrow", code=3):
            raise SystemExit("eval without a stage does not play the narrow door")
        if plain >= self.score("starbot_validation", "--curriculum-stage", "open", code=None):
            raise SystemExit("the door of the stage changes nothing")

    def steps_11_and_12_the_commands(self):
        """Every ppokit-run line, in a code block or in a sentence; 3 is an evaluation that does not pass."""
        start = self.guide.text.index("## 11. ")
        text = self.guide.text[start:self.guide.text.index("## 13. ")]
        lines = [line for title, kind, block in self.guide.blocks if kind == "sh" and block in text
                 for line in block.splitlines()]
        lines += [" ".join(line.split()) for line in re.findall(r"`(ppokit-run (?:train|eval) [^`]+)`", text)]
        commands = sorted({re.sub(r"--updates \d+", "--updates 2", line) for line in lines
                           if line.startswith("ppokit-run ")}, key=lambda line: "train" not in line)
        if len(commands) < 3:
            raise SystemExit("the commands of steps 11 and 12 were not found")
        for command in commands:
            self.run(*command.split(), code=3 if " eval " in command else 0)

    def step_12_the_settings(self):
        training = self.work / "training.json"
        rate, steps = self.guide.under("12. ", "json")
        replace_once(training, '    "actor_learning_rate": 0.0003,\n', rate)
        replace_once(training, '    "rollout_steps": 1024,\n', steps)

    def the_folder_is_the_example(self):
        self.compare(EXAMPLE)

    def compare(self, folder):
        for expected in sorted(path for path in folder.rglob("*") if path.is_file() and path.name != "README.md"):
            name = expected.relative_to(folder)
            written, example = (self.work / name).read_text(encoding="utf-8"), without_licence(expected.read_text(encoding="utf-8"))
            same = json.loads(written) == json.loads(example) if name.suffix == ".json" else written == example
            if not same:
                raise SystemExit(f"{name} written from the guide is not the one of examples/{folder.name}")


def follow(description, name, reader_of, steps):
    """Runs these steps of a reader in an empty folder called `name`, with the options of the command line."""
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", type=pathlib.Path, required=True, help="where PPOStudio is installed")
    parser.add_argument("--work", type=pathlib.Path, help="an empty folder to keep; by default one that is removed")
    parser.add_argument("--configuration", default="Release")
    options = parser.parse_args()
    if options.work and options.work.exists() and any(options.work.iterdir()):
        raise SystemExit(f"{options.work} is not empty")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        work = (options.work or pathlib.Path(temporary) / name).resolve()
        work.mkdir(parents=True, exist_ok=True)
        reader = reader_of(options.prefix.resolve(), work, options.configuration)
        for step in steps:
            print(f"== {step.replace('_', ' ')}", flush=True)
            getattr(reader, step)()
    print("The guide gives what it says.")


def main():
    return follow(__doc__, "starbot", lambda *place: Reader(Guide(guide_text(GUIDE)), *place),
                  ("steps_2_to_4_the_game", "steps_5_to_8_the_project", "step_9_train",
                   "step_10_the_picture", "step_11_the_narrow_door", "step_11_the_curriculum",
                   "step_11_the_stage_that_an_evaluation_plays", "step_11_what_a_wrong_door_says",
                   "steps_11_and_12_the_commands", "step_12_the_settings", "the_folder_is_the_example"))


if __name__ == "__main__":
    sys.exit(main())
