#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Follows the guide tutorials/storm-lstm.md of the website as a reader does, and stops at the first thing that is not as written.

The files are typed from the code blocks of the guide in an empty folder, which must be the one of examples/storm.
Every command is run as written: the training with an LSTM, the one without, the one that learns less far back, and
the reading of the memory, which installs numpy with pip in the .venv of the project. It needs Linux and gcc.
The CI does not run it, only the training of examples/storm: run it after a change of the guide or of the example,
which must hold the same files.

  python3 tests/storm_guide.py --prefix INSTALLED [--work FOLDER] [--configuration Release]
"""

import re
import sys

from from_scratch_guide import REPOSITORY, Guide, Reader, follow, guide_text, replace_once

GUIDE = "tutorials/storm-lstm.md"


class StormReader(Reader):
    def steps_2_to_7_the_files(self):
        self.write("task.json", *self.guide.under("2. ", "json"))
        self.write("environment.cpp", "\n".join(text for piece in range(1, 6)
                                                for text in self.guide.under(f"Piece {piece}: ", "cpp")))
        self.write("compute.json", *self.guide.under("What the pilot sees: ", "json"))
        self.write("visualiser.cpp", *self.guide.under("4. ", "cpp"))
        self.write("CMakeLists.txt", *self.guide.under("5. ", "cmake"))
        self.write("project.json", *self.guide.under("5. ", "json"))
        self.write("network.json", *self.guide.under("6. ", "json"))
        training, validation, confirmation = self.guide.under("7. ", "json")
        self.write("training.json", training)
        self.write("eval/storm_validation.json", validation)
        self.write("eval/storm_confirmation.json", confirmation)
        self.write("without_lstm/network.json", *self.guide.under("9. ", "json"))
        self.write("pilot.c", *self.guide.under("10. ", "c"))
        self.write("read_memory.py", *self.guide.under("10. ", "python"))
        self.compare(REPOSITORY / "examples/storm")

    def step_5_the_build(self):
        self.build(first=True)

    def step_8_train(self):
        train, exam, replay, _ = self.commands("8. ")
        self.command(train)
        if self.arrived(self.command(exam)) < 0.95:
            raise SystemExit("the pilot with an LSTM did not learn")
        self.command(replay)

    def step_9_without_the_lstm(self):
        copy, network, train, exam = self.commands("9. ")
        self.command(copy)
        self.command(network)
        self.command(train)
        if self.arrived(self.command(exam, code=3)) > 0.01:
            raise SystemExit("the pilot without an LSTM passes the walls: the game does not need a memory")

    def step_10_the_memory(self):
        for line in self.commands("10. "):
            said = self.command(line)
        found = re.search(r"Normal flight +([\d.]+) .*\nMemory erased +([\d.]+) .*\n"
                          r"Memory transplanted +its own gaps (\d+) %, the gaps of the other ship (\d+) %", said)
        if not found:
            raise SystemExit(f"read_memory.py does not say what the guide shows:\n{said}")
        normal, erased, own, other = map(float, found.groups())
        errors = [float(error) for error in re.findall(r"average error ([\d.]+)", said)]
        if normal < 11.5 or erased > 5 or own > 45 or other < 95 or len(errors) != 3 or max(errors) > 0.1:
            raise SystemExit(f"the memory does not do what the guide says:\n{said}")

    def step_11_less_far_back(self):
        copy, train, exam = self.commands("11. ")
        self.command(copy)
        replace_once(self.work.parent / "storm_short/training.json", '    "sequence_length": 32,\n', *self.guide.under("11. ", "json"))
        self.command(train)
        if self.arrived(self.command(exam, code=3)) > 0.5:
            raise SystemExit("8 steps are enough to learn")

    def commands(self, title):
        return "".join(self.guide.under(title, "sh")).splitlines()

    def command(self, line, code=0):
        program, *arguments = line.split()
        return self.run(str(self.work / program) if program.startswith(".venv") else program, *arguments, code=code)

    @staticmethod
    def arrived(text):
        """arrived.rate of an exam, as the guide reads it."""
        found = re.search(r"\[arrived\.rate ([0-9.e-]+) ", text)
        if not found:
            raise SystemExit(f"no arrived.rate in:\n{text}")
        return float(found.group(1))


def main():
    return follow(__doc__, "storm", lambda *place: StormReader(Guide(guide_text(GUIDE)), *place),
                  ("steps_2_to_7_the_files", "step_5_the_build", "step_8_train", "step_9_without_the_lstm",
                   "step_10_the_memory", "step_11_less_far_back"))


if __name__ == "__main__":
    sys.exit(main())
