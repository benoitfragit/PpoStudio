#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Follows docs/tutorials/from-scratch-team.md as a reader does, and stops at the first thing that is not as written.

The files are typed from the code blocks of the guide in an empty folder, which must be the one of
examples/starteam. The trainings are run as written, with 2 updates: the lessons, and the changes of step 9.
The numbers and the Studio gestures that the text gives are not checked here.

  python3 tests/from_scratch_team_guide.py --prefix INSTALLED [--work FOLDER] [--configuration Release]
"""

import json
import re
import sys

from from_scratch_guide import REPOSITORY, Guide, Reader, follow, replace_once

GUIDE = REPOSITORY / "docs/tutorials/from-scratch-team.md"
EXAMPLE = REPOSITORY / "examples/starteam"


class TeamReader(Reader):
    def step_2_to_5_the_game(self):
        self.write("task.json", *self.guide.under("2. ", "json"))
        self.write("environment.cpp", "".join(text for piece in range(1, 9)
                                              for text in self.guide.under(f"Piece {piece}: ", "cpp")))
        self.write("visualiser.cpp", *self.guide.under("4. ", "cpp"))
        self.write("CMakeLists.txt", *self.guide.under("5. ", "cmake"))
        self.write("project.json", *self.guide.under("5. ", "json"))
        self.build(first=True)

    def step_6_the_brains(self):
        """The drawing that Studio saves, and the lines typed after it, are the file that the guide shows."""
        tail, whole = self.guide.under("Tell the critic", "json")
        drawn = {key: value for key, value in json.loads(whole).items() if key in ("schema", "actor", "critic")}
        if json.loads(json.dumps(drawn)[:-1] + "," + tail + "}") != json.loads(whole):
            raise SystemExit("the lines typed after the drawing do not give the whole network.json")
        self.write("network.json", whole)

    def step_7_the_training_and_the_lessons(self):
        self.write("training.json", *self.guide.under("training.json", "json"))
        validation, confirmation = self.guide.under("eval/", "json")
        self.write("eval/starteam_validation.json", validation)
        self.write("eval/starteam_confirmation.json", confirmation)
        self.write("curriculum.json", *self.guide.under("curriculum.json", "json"))

    def step_8_the_commands(self):
        self.commands("8. ")
        self.run("ppokit-run", "play", "--project", ".", "--episodes", "1")

    def step_9_what_is_removed(self):
        """Each change of step 9 builds and trains; then everything is put back."""
        environment = self.work / "environment.cpp"
        whole = environment.read_text(encoding="utf-8")
        replace_once(environment, "            mine[0] = weights_[0] * (caught_ ? 1.0 : 0.0);\n",
                     self.guide.under("Each one for itself", "cpp")[0])
        self.commands("Each one for itself")
        self.write("environment.cpp", whole)
        self.commands("No lessons")

        network = json.loads((self.work / "network.json").read_text(encoding="utf-8"))
        del network["critic"]["nodes"]["mean"]
        network["critic"]["edges"] = [edge for edge in network["critic"]["edges"] if edge[0] != "mean"]
        whole = (self.work / "network.json").read_text(encoding="utf-8")
        self.write("network.json", json.dumps(network))
        self.run("ppokit-run", "train", "--project", ".", "--updates", "2", "--fresh")
        self.write("network.json", whole)

    def what_a_wrong_lesson_says(self):
        curriculum = self.work / "curriculum.json"
        right = curriculum.read_text(encoding="utf-8")
        for old, wrong in (("[1.2, 2.0]", "[2.0, 1.2]"), ("[1.2, 2.0]", "1.2"), ('"button_size": 3.0', '"button_size": 0.05'),
                           ('"button_size": 3.0', '"button_size": "large"')):
            self.write("curriculum.json", right.replace(old, wrong, 1))
            text = self.run("ppokit-run", "train", "--project", ".", "--updates", "1", "--fresh", code=1)
            if "stage open" not in text or "button_size" not in text:
                raise SystemExit(f"{wrong} is not explained:\n{text}")
        self.write("curriculum.json", right)

    def commands(self, title):
        """The commands under this title, with 2 updates; 3 is an evaluation that does not pass."""
        for line in "".join(self.guide.under(title, "sh")).splitlines():
            line = line.replace("--config Release", f"--config {self.configuration}")
            self.run(*re.sub(r"--updates \d+", "--updates 2", line).split(), code=3 if " eval " in line else 0)

    def the_folder_is_the_example(self):
        self.compare(EXAMPLE)


def main():
    return follow(__doc__, "starteam", lambda *place: TeamReader(Guide(GUIDE.read_text(encoding="utf-8")), *place),
                  ("step_2_to_5_the_game", "step_6_the_brains", "step_7_the_training_and_the_lessons",
                   "step_8_the_commands", "step_9_what_is_removed", "what_a_wrong_lesson_says",
                   "the_folder_is_the_example"))


if __name__ == "__main__":
    sys.exit(main())
