#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Games written in Python, played by ppokit-run: what they receive, what they give, and what a mistake says.

The games are small and need only numpy: their spaces are stand-ins for those of Gymnasium, of the same names.

  python3 tests/python_games.py --run PPOKIT_RUN --network PPOKIT_GRAPH_NETWORK
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

RUN = NETWORK = None

SPACES = '''
import numpy


class Discrete:
    def __init__(self, n, start=0):
        self.n, self.start = n, start


class Box:
    def __init__(self, low, high, count, dtype=numpy.float32):
        self.shape, self.dtype = (count,), dtype
        self.low, self.high = numpy.full(count, low, dtype), numpy.full(count, high, dtype)

'''

# The agent walks on a line, from a place drawn at random, and must reach 1 rather than -1.
LINE = SPACES + '''
import random


class Line:
    observation_space = Box(-1.0, 1.0, 2)
    action_space = Discrete(2)

    def __init__(self, pace):
        self.pace = pace

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.dice = random.Random(seed)
        self.place, self.steps = self.dice.uniform(-0.5, 0.5), 0
        print("a game that talks must not disturb the training")
        return numpy.array([self.place, self.pace]), {}

    def step(self, action):
        assert action in (0, 1) and type(action) is int
        self.place += self.pace if action == 1 else -self.pace
        self.steps += 1
        won, lost = self.place >= 1.0, self.place <= -1.0
        return (numpy.array([self.place, self.pace]), 1.0 if won else -1.0 if lost else 0.0, won or lost,
                self.steps == 50, {"won": won, "pace": self.pace})

    def close(self):
        pass


def make(pace=0.25):
    return Line(pace)
'''

TASK = {
    "schema": "ppokit.task/1", "name": "line", "namespace": "line",
    "observation": {"walker": {"fields": ["place", "pace"]}},
    "actions": {"move": {"head": "categorical", "names": ["move"], "categories": 2}},
    "rewards": {"Goal": {"weight": 1.0}},
    "metrics": {"won": {"kind": "flag"}, "pace": {"kind": "number"}, "steps": {"kind": "number"}},
}
MLP = {"type": "mlp", "layers": 1, "width": 8, "activation": "tanh"}
PROJECT = {
    "schema": "ppokit.project/1", "name": "line",
    "program": {"executable": "ppokit-run", "train": ["train", "--project", "{project}"],
                "evaluate": ["eval", "--project", "{project}"], "inference": ["play", "--project", "{project}"]},
}
TRAINING = {"schema": "ppokit.train/1", "ppo": {"rollout_steps": 128, "environments": 2, "minibatch": 32, "seed": 3}}
SUITE = {"schema": "ppokit.eval/1", "suite": "line_check", "seeds": {"first": 100, "count": 3}, "episodes": 2,
         "policy": "deterministic"}


def network(head):
    def branch(end, kind):
        return {"nodes": {"in": {"type": "input", "from": "observation.walker"}, "trunk": MLP, end: {"type": kind}},
                "edges": [["in", "trunk"], ["trunk", end]]}
    return {"schema": "ppokit.graph/2", "actor": branch("move", head), "critic": branch("value", "value")}


class PythonGames(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        # A name with a space and an accent, as many Windows user folders have.
        self.project = pathlib.Path(self.folder.name) / "mon é jeu"
        (self.project / "eval").mkdir(parents=True)
        self.write("project.json", dict(PROJECT, libraries={"environment": "game.py", "network": str(NETWORK)}))
        self.write("task.json", TASK)
        self.write("network.json", network("categorical_head"))
        self.write("training.json", TRAINING)
        self.write("eval/line_check.json", SUITE)
        self.game(LINE)

    def write(self, name, content):
        (self.project / name).write_text(json.dumps(content), encoding="utf-8")

    def game(self, text, *replacements):
        for old, new in replacements:
            self.assertIn(old, text)
            text = text.replace(old, new)
        (self.project / "game.py").write_text(text, encoding="utf-8")

    def run_it(self, command, *arguments, code=0, cwd=None, **variables):
        environment = dict(os.environ, PPOSTUDIO_PYTHON=sys.executable, **variables)
        done = subprocess.run([RUN, command, "--project", str(self.project), *arguments], env=environment, timeout=120, cwd=cwd,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        return done.stdout + done.stderr

    def refuses(self, *words, command="train", arguments=("--updates", "1", "--fresh")):
        text = self.run_it(command, *arguments, code=1)
        for word in words:
            self.assertIn(word, text)

    def digest(self, name="checkpoints/policy.ppokit"):
        """What a checkpoint holds, without the date it was written at."""
        content = re.sub(rb'"created":"[^"]*"', b"", (self.project / name).read_bytes())
        return hashlib.sha256(content).hexdigest()

    def journal(self):
        lines = (self.project / "checkpoints/metrics.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def test_same_seed_same_training_whatever_the_threads(self):
        self.run_it("train", "--updates", "3", "--threads", "1")
        first = self.digest()
        self.run_it("train", "--updates", "3", "--threads", "2", "--fresh")
        self.assertEqual(first, self.digest())

    def test_a_mistake_of_the_game_is_told_once(self):
        """Every environment meets it at the same step: one traceback, whatever their number."""
        self.write("training.json", {"schema": "ppokit.train/1", "ppo": dict(TRAINING["ppo"], environments=4)})
        self.game(LINE, ("def step(self, action):\n", "def step(self, action):\n        raise ValueError('oops')\n"))
        text = self.run_it("train", "--updates", "1", "--fresh", code=1)
        self.assertEqual(text.count("Traceback"), 1, text)

    def test_the_environments_play_at_the_same_time_on_one_thread(self):
        """Each game waits, in its first reset and its first step, for the other one to be there too."""
        meet = LINE + """

import os
import time


def meet(place):
    open(f'{place}.{os.getpid()}', 'w').close()
    limit = time.monotonic() + 10
    while sum(name.startswith(place + '.') for name in os.listdir('.')) < 2:
        if time.monotonic() > limit:
            raise RuntimeError('alone at the ' + place)
        time.sleep(0.001)
"""
        self.game(meet, ("        if seed is not None:\n", "        if seed is not None:\n            meet('reset')\n"),
                  ("        self.steps += 1\n", "        self.steps += 1\n        if self.steps == 1:\n            meet('step')\n"))
        for threads in ("1", "auto"):
            for name in [*self.project.glob("reset.*"), *self.project.glob("step.*")]:
                name.unlink()
            self.run_it("train", "--updates", "1", "--threads", threads, "--fresh")

    def test_a_mistake_is_told_while_another_environment_has_not_answered(self):
        """The first environment fails at step 3; the second one never ends that step."""
        self.game(LINE, ("            self.dice = random.Random(seed)\n",
                         "            self.dice = random.Random(seed)\n            self.first = seed == 4\n"),
                  ("        self.steps += 1\n", "        self.steps += 1\n        if self.steps == 3:\n"
                   "            assert not self.first, 'the first one failed'\n            while True: pass\n"))
        self.refuses("game.py, line", "the first one failed", arguments=("--updates", "1", "--threads", "1", "--fresh"))

    def closing(self, leave, environments, codes=(0, 1), step=0):
        """
        Plays games whose close() calls leave(): to the end of a training (code 0), then until one of them fails while the
        others play a step of that many seconds, whose answer is not read (code 1).
        """
        self.write("training.json", {"schema": "ppokit.train/1",
                                     "ppo": dict(TRAINING["ppo"], rollout_steps=42 * environments, environments=environments)})
        close = ("    def close(self):\n        pass", "    def close(self):\n        leave()")
        fails = ("            self.dice = random.Random(seed)\n",
                 "            self.dice = random.Random(seed)\n            self.first = seed == 4\n")
        plays = ("        self.steps += 1\n", "        self.steps += 1\n        if self.steps == 3:\n"
                 f"            assert not self.first, 'the first one failed'\n            time.sleep({step})\n")
        for code in codes:
            self.game(LINE + "\n\nimport json\nimport os\nimport time\n" + leave,
                      *((close, fails, plays) if code else (close,)))
            for file in [*self.project.glob("closing.*"), *self.project.glob("closed.*")]:
                file.unlink()
            self.run_it("train", "--updates", "1", "--threads", "1", "--fresh", code=code)
            yield code

    def test_the_games_of_a_training_may_write_one_file_when_they_close(self):
        """Each game adds its line to those of the others: if they closed at the same time, some would be lost."""
        for code in self.closing("""
def leave():
    lines = json.load(open('closed.json')) if os.path.exists('closed.json') else []
    time.sleep(0.01)
    with open('closed.json', 'w') as file:
        json.dump(lines + [os.getpid()], file)
""", environments=4):
            with self.subTest(code=code):
                self.assertEqual(len(set(json.loads((self.project / "closed.json").read_text()))), 4)

    def test_a_game_that_takes_time_to_close_does_not_hold_the_others(self):
        """Each game waits, in its close, for the others to close too: one after the other, they would never meet."""
        for code in self.closing("""
def leave():
    open(f'closing.{os.getpid()}', 'w').close()
    while sum(name.startswith('closing.') for name in os.listdir('.')) < 3:
        time.sleep(0.01)
    open(f'closed.{os.getpid()}', 'w').close()
""", environments=3, step=0.5):
            with self.subTest(code=code):
                self.assertEqual(len(list(self.project.glob("closed.*"))), 3)

    def test_a_game_keeps_its_time_to_close_while_the_others_end(self):
        """Each one closes after the one before it, as if they shared a processor: the last ends long after its two seconds."""
        for _ in self.closing("""
def leave():
    number = 0
    while True:
        try:
            open(f'closing.{number}', 'x').close()
            break
        except FileExistsError:
            number += 1
    while number > 0 and not os.path.exists(f'closed.{number - 1}'):
        time.sleep(0.01)
    time.sleep(0.9)
    open(f'closed.{number}', 'w').close()
""", environments=4, codes=(0,)):
            self.assertEqual(len(list(self.project.glob("closed.*"))), 4)

    def test_the_games_that_never_close_are_ended_together(self):
        """One after the other, with two seconds each, they would hold the training for 16 seconds."""
        for _ in self.closing("""
def leave():
    open(f'closing.{os.getpid()}', 'w').close()
    while True:
        time.sleep(1)
""", environments=8, codes=(0,)):
            closing = [file.stat().st_mtime for file in self.project.glob("closing.*")]
            self.assertEqual(len(closing), 8)
            self.assertLess(time.time() - min(closing), 10)

    def test_an_evaluation_is_repeatable_and_its_episodes_differ(self):
        self.run_it("train", "--updates", "1")
        reports = []
        for _ in range(2):
            self.run_it("eval")
            report = json.loads((self.project / "checkpoints/evaluation_line_check.json").read_text(encoding="utf-8"))
            reports.append(report["episodes"])
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(len(reports[0]), 6)

    def test_the_weights_are_those_of_task_json(self):
        self.write("task.json", dict(TASK, rewards={"Goal": {"weight": 0.0}}))
        self.run_it("train", "--updates", "1")
        updates = [event for event in self.journal() if event.get("event") == "update"]
        self.assertEqual(updates[-1]["episode_return_mean"], 0.0)

    def test_a_stage_gives_its_values_to_make(self):
        project = dict(PROJECT, libraries={"environment": "game.py", "network": str(NETWORK)},
                       externalCurriculum="curriculum.json")
        self.write("project.json", project)
        stage = {"name": "fast", "payload": {"pace": 0.5},
                 "promotion": {"source": "episode", "metric": "won", "window": 100, "threshold": 1.0}}
        self.write("curriculum.json", {"schema": "ppokit.curriculum/1", "id": "line", "stages": [stage]})
        self.run_it("train", "--updates", "1")
        self.run_it("eval", "--curriculum-stage", "fast")
        text = (self.project / "checkpoints/evaluation_line_check.json").read_text(encoding="utf-8")
        self.assertIn("0.5", json.dumps(json.loads(text)["episodes"]))
        stage["payload"] = {"speed": 0.5}
        self.write("curriculum.json", {"schema": "ppokit.curriculum/1", "id": "line", "stages": [stage]})
        self.refuses('"speed"', "make()")

    def test_a_training_that_changes_stage_is_repeatable(self):
        self.write("project.json", dict(PROJECT, libraries={"environment": "game.py", "network": str(NETWORK)},
                                        externalCurriculum="curriculum.json"))
        promotion = {"source": "episode", "metric": "won", "window": 20, "threshold": 0.1}
        self.write("curriculum.json", {"schema": "ppokit.curriculum/1", "id": "line", "stages": [
            {"name": name, "payload": {"pace": pace}, "promotion": promotion}
            for name, pace in (("fast", 0.5), ("slow", 0.25))]})
        # Each game writes the seed it is given: none may come without one. One file per process:
        # the games play at the same time, and Windows loses lines that two of them append to one file.
        self.game(LINE, ("        if seed is not None:\n", "        if seed is not None:\n"
                         "            open(f'seeds-{__import__(\"os\").getpid()}.txt', 'a').write(f'{self.pace} {seed}\\n')\n"))
        digests = []
        rounds = []
        for _ in range(2):
            self.run_it("train", "--updates", "20", "--threads", "1", "--fresh")
            digests.append(self.digest())
            files = list(self.project.glob("seeds-*.txt"))
            rounds.append(sorted(line for file in files for line in file.read_text().splitlines()))
            for file in files:
                file.unlink()
        self.assertEqual(*digests)
        self.assertEqual({line.split()[0] for line in rounds[0]}, {"0.5", "0.25"})
        self.assertEqual(*rounds)

    def test_the_common_generators_are_repeatable_too(self):
        """A game that draws from numpy.random, and that goes through a set of names."""
        self.game(LINE, ("self.dice.uniform(-0.5, 0.5)",
                         "numpy.random.uniform(-0.5, 0.5) * (1 if list({'left', 'right', 'up'})[0] == 'up' else 0.9)"))
        digests = []
        for _ in range(3):
            self.run_it("train", "--updates", "2", "--fresh")
            digests.append(self.digest())
        self.assertEqual(len(set(digests)), 1)

    def test_the_game_may_be_in_a_folder_of_the_project(self):
        (self.project / "src").mkdir()
        (self.project / "game.py").rename(self.project / "src/game.py")
        self.write("project.json", dict(PROJECT, libraries={"environment": "src/game.py", "network": str(NETWORK)}))
        self.run_it("train", "--updates", "1")

    def test_the_network_is_the_one_installed_beside_the_program(self):
        """Nothing is built in the project, so nothing copies the library there."""
        programs = self.project.parent / "bin"
        programs.mkdir()
        program = shutil.copy2(RUN, programs)
        shutil.copy2(NETWORK, programs / ("installed_network" + NETWORK.suffix))
        self.write("project.json", dict(PROJECT, libraries={"environment": "game.py", "network": "installed_network"}))
        self.refuses("installed_network")
        for command in ("train", "bench"):
            done = subprocess.run([program, command, "--project", str(self.project), "--updates", "1"], capture_output=True,
                                  text=True, env=dict(os.environ, PPOSTUDIO_PYTHON=sys.executable), timeout=120)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_the_game_of_another_project_is_refused(self):
        other = self.project.parent / "other"
        other.mkdir()
        (self.project / "game.py").rename(other / "game.py")
        self.write("project.json", dict(PROJECT, libraries={"environment": "../other/game.py", "network": str(NETWORK)}))
        self.refuses("must be in the folder of its project")
        (other / "project.json").write_text((self.project / "project.json").read_text())
        self.refuses("must be in the folder of its project")

    def test_the_last_words_of_a_game_are_shown(self):
        self.game("import os\nprint('why I died \\u2192')\nos._exit(3)\n")
        self.assertIn("why I died", self.run_it("train", "--updates", "1", code=1, PYTHONUNBUFFERED="",
                                                PYTHONIOENCODING="cp1252"))

    def test_a_game_that_asks_something_does_not_wait_for_ever(self):
        self.game(LINE, ("        self.steps += 1\n", "        self.steps += 1\n        input('Ready?')\n"))
        self.refuses("game.py, line", "EOFError")

    def test_a_game_that_never_answers_ends_with_the_training(self):
        if os.name == "nt":
            self.skipTest("looks for the process with POSIX signals")
        self.game(LINE, ("        self.steps += 1\n",
                         "        import os\n        open('process.txt', 'w').write(str(os.getpid()))\n        while True: pass\n"))
        self.write("training.json", {"schema": "ppokit.train/1", "ppo": dict(TRAINING["ppo"], environments=1)})
        training = subprocess.Popen([RUN, "train", "--project", str(self.project), "--updates", "1"],
                                    env=dict(os.environ, PPOSTUDIO_PYTHON=sys.executable),
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        written = self.project / "process.txt"
        limit = time.monotonic() + 30
        while not (written.exists() and written.read_text()) and time.monotonic() < limit:
            time.sleep(0.05)
        training.kill()
        training.wait()
        game = int(written.read_text())
        while time.monotonic() < limit:
            try:
                os.kill(game, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        os.kill(game, 9)
        self.fail("the game still runs")

    def test_a_game_that_dies_is_told_while_its_helper_still_runs(self):
        """A program that the game started by a fork has what the game had open: it must not keep the training waiting."""
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("no program is started by a fork here")
        self.game(LINE + """

def assist():
    open(f'helper.{os.getpid()}', 'w').close()
    for output in (1, 2):  # those of the training, which this test reads until their end
        os.close(output)
    time.sleep(600)
""", ("import random\n", "import multiprocessing\nimport os\nimport random\nimport signal\nimport time\n"),
                  ("        self.pace = pace\n", "        self.pace = pace\n"
                   "        multiprocessing.get_context('fork').Process(target=assist, daemon=True).start()\n"),
                  ("        self.steps += 1\n", "        self.steps += 1\n        if self.steps == 5:\n"
                   "            os.kill(os.getpid(), signal.SIGKILL)\n"))
        try:
            self.refuses("the Python program of game.py ended unexpectedly")
        finally:
            for helper in self.project.glob("helper.*"):
                os.kill(int(helper.suffix[1:]), signal.SIGKILL)

    def test_a_continuous_action_covers_the_range_of_the_game(self):
        self.write("task.json", dict(TASK, actions={"move": {"head": "gaussian", "names": ["push"], "bounds": [-1, 1],
                                                             "map": "clip"}}))
        self.write("network.json", network("gaussian_head"))
        self.write("training.json", {"schema": "ppokit.train/1",
                                     "ppo": {"rollout_steps": 512, "minibatch": 64, "seed": 3, "initial_log_std": 2}})
        self.game(LINE, ("action_space = Discrete(2)", "action_space = Box(10.0, 20.0, 1)\n    seen = set()"),
                  ("        assert action in (0, 1) and type(action) is int\n        self.place += self.pace if action == 1 "
                   "else -self.pace\n",
                   "        assert action.shape == (1,) and 10.0 <= action[0] <= 20.0, action\n"
                   "        self.seen.add(float(action[0]))\n        self.place += 0.01\n"),
                  ("    def close(self):\n        pass",
                   "    def close(self):\n        open('seen.json', 'w').write(str([min(self.seen), max(self.seen)]))"))
        self.run_it("train", "--updates", "1")
        self.assertEqual(json.loads((self.project / "seen.json").read_text()), [10.0, 20.0])

    def test_sac_plays_the_range_of_the_game(self):
        """The game receives commands, as with PPO: the tanh is applied before it."""
        self.write("task.json", dict(TASK, actions={"move": {"head": "gaussian", "names": ["push"], "bounds": [-1, 1],
                                                             "map": "tanh"}}))
        graphs = network("gaussian_head")
        graphs["actor"]["nodes"]["move"].update(log_std="state", log_std_min=-20, log_std_max=2)
        graphs["critic"] = {"nodes": {"in": {"type": "input", "from": "observation.walker"}, "push": {"type": "input", "from": "action"},
                                      "all": {"type": "concat"}, "trunk": MLP, "value": {"type": "value"}},
                            "edges": [["in", "all.in1"], ["push", "all.in2"], ["all", "trunk"], ["trunk", "value"]]}
        self.write("network.json", graphs)
        self.write("training.json", {"schema": "ppokit.train/1", "algorithm": "sac", "sac": {
            "rollout_steps": 256, "environments": 2, "random_steps": 200, "minibatch": 32, "gradient_steps": 8, "seed": 3}})
        self.game(LINE, ("action_space = Discrete(2)", "action_space = Box(10.0, 20.0, 1)\n    seen = set()"),
                  ("        assert action in (0, 1) and type(action) is int\n        self.place += self.pace if action == 1 "
                   "else -self.pace\n",
                   "        assert action.shape == (1,) and 10.0 <= action[0] <= 20.0, action\n"
                   "        self.seen.add(float(action[0]))\n        self.place += 0.01\n"),
                  ("    def close(self):\n        pass",
                   "    def close(self):\n        open('seen.json', 'w').write(str([min(self.seen), max(self.seen)]))"))
        self.run_it("train", "--updates", "2", "--threads", "1")
        lowest, highest = json.loads((self.project / "seen.json").read_text())
        self.assertTrue(10.0 <= lowest < 11.0 and 19.0 < highest <= 20.0, (lowest, highest))
        update = [event for event in self.journal() if event.get("event") == "update"][-1]
        self.assertIn("temperature", json.dumps(update))
        first = self.digest("checkpoints/latest.ppokit")
        self.run_it("train", "--updates", "2", "--threads", "2", "--fresh")
        self.assertEqual(first, self.digest("checkpoints/latest.ppokit"))
        self.run_it("eval", "--suite", "line_check")

    def test_several_rewards_have_their_names(self):
        self.write("task.json", dict(TASK, rewards={"Goal": {}, "Effort": {"weight": 0.5}}))
        self.refuses("2 rewards", 'info["rewards"]')
        points = '{"won": won, "rewards": {"Goal": float(won), "Effort": -1.0}, '
        self.game(LINE, ('{"won": won, ', points))
        self.run_it("train", "--updates", "1", "--fresh")
        rewards = [event for event in self.journal() if event.get("event") == "update"][-1]["rewards"]
        self.assertEqual(rewards["Effort"]["weighted_step_mean"], -0.5)
        self.game(LINE, ('{"won": won, ', points.replace("Effort", "Work")))
        self.refuses('"Work"')

    def test_check_gives_a_slow_import_its_own_time(self):
        # Both games load the module before play begins.
        self.game("import time\ntime.sleep(4)\n" + LINE)
        text = self.run_it("check")
        self.assertNotIn("Problem:", text)
        self.assertNotIn("Not enough play to tell", text)
        self.assertRegex(text, r"Check:.*\bpace\b")

    def test_check_stops_a_game_stuck_in_step(self):
        # Longer than the six-second play timeout but shorter than the loading timeout.
        self.game("import time\n" + LINE, ("        self.steps += 1\n", "        time.sleep(12)\n        self.steps += 1\n"))
        self.assertRegex(self.run_it("check", code=1), r"Problem:.*stopped responding.*\bstep\b")

    def test_check_names_the_fixed_pace_and_non_finite_signals(self):
        # The walker advances by 0.25 throughout every game. This deserves a note, not a failure.
        text = self.run_it("check")
        self.assertRegex(text, r"Check:.*\bpace\b")
        self.assertNotIn("Problem:", text)
        self.game(LINE, ("[self.place, self.pace]", "[float('nan'), self.pace]"))
        self.assertRegex(self.run_it("check", code=1), r"Problem:.*\bplace\b")
        self.write("task.json", dict(TASK, rewards={"Goal": {}, "Effort": {}}))
        points = '{"won": won, "rewards": {"Goal": float(won), "Effort": float("inf")}, '
        self.game(LINE, ('{"won": won, ', points))
        self.assertRegex(self.run_it("check", code=1), r"Problem:.*\bEffort\b")

    def test_a_mistake_says_what_and_where(self):
        self.game("import a_game_nobody_installed\n")
        self.refuses("game.py, line 1", "a_game_nobody_installed", "pip install")
        self.game("def make(:\n")
        self.assertNotIn("frozen", self.run_it("train", "--updates", "1", code=1).splitlines()[-1])
        self.game("GAME = 1\n")
        self.refuses("make()")
        self.game("def make():\n    return 3\n")
        self.refuses("int")
        self.game(LINE, ("Box(-1.0, 1.0, 2)", "Box(-1.0, 1.0, 3)"))
        self.refuses("3 numbers", "describes 2")
        self.game(LINE, ("Discrete(2)", "Discrete(4)"))
        self.refuses("among 4", '"categories": 4')
        self.game(LINE, ("        self.steps += 1\n", "        self.steps += 1\n        1 / (self.steps - 3)\n"))
        self.refuses("game.py, line", "division by zero")
        self.game(LINE, ("        self.steps += 1\n", "        self.steps += 1\n        self.place = float('nan')\n"))
        self.refuses("not a number")
        self.game(LINE, ('"pace": self.pace}', '"speed": self.pace}'))
        self.run_it("train", "--updates", "1", "--fresh")
        self.refuses('metric "pace"', "speed, won", command="eval", arguments=())

    def test_a_game_of_the_former_gym_is_told_what_to_return(self):
        """Its reset gives the observation alone, and its step one flag for the two ends."""
        self.game(LINE, ("return numpy.array([self.place, self.pace]), {}", "return numpy.array([self.place, self.pace])"))
        self.refuses("reset() must return 2 values (observation, info): it returned 1")
        self.game(LINE, ("won or lost,\n                self.steps == 50, {", "won or lost or self.steps == 50, {"))
        self.refuses("step() must return 5 values (observation, reward, terminated, truncated, info): it returned 4")
        self.assertIn("it returned 4", self.run_it("check", code=1))

    def test_a_game_that_ends_the_program_ends_the_training_cleanly(self):
        for ending in ("raise SystemExit(0)", "import os; os._exit(0)"):
            self.game(LINE, ("        self.steps += 1\n", f"        self.steps += 1\n        {ending}\n"))
            self.refuses("SystemExit" if "System" in ending else "ended unexpectedly")

    def test_whatever_the_game_gives_the_program_ends_by_itself(self):
        """Each thing a game gives is replaced by values nobody expects: learned from or refused, never a crash or an endless wait."""
        values = ("None", "'text'", "float('nan')", "-1e300", "2 ** 70", "[]", "{'won': [1], 'pace': 'fast'}", "object()",
                  "numpy.zeros((3, 4))", "numpy.array(['a', 'b'])", "numpy.zeros(0)", "numpy.full(2, 1e39)")
        shown, first = "numpy.array([self.place, self.pace])", "        return numpy.array([self.place, self.pace]), {}"
        places = {first: ("        return VALUE", "        return VALUE, {}", f"        return {shown}, VALUE"),
                  f"return ({shown}, 1.0": (f"return VALUE if self.steps == 3 else ({shown}, 1.0",
                                            f"return (VALUE if self.steps == 3 else {shown}, 1.0"),
                  "1.0 if won else -1.0": ("VALUE if self.steps == 3 else 1.0 if won else -1.0",),
                  "won or lost,\n": ("VALUE if self.steps == 3 else won or lost,\n",),
                  '{"won": won, "pace": self.pace}': ("VALUE",), "action_space = Discrete(2)": ("action_space = VALUE",),
                  "observation_space = Box(-1.0, 1.0, 2)": ("observation_space = VALUE",), "    return Line(pace)": ("    return VALUE",)}
        games = [(new, LINE.replace(old, new)) for old, news in places.items() for new in
                 (new.replace("VALUE", value) for new in news for value in values)]

        def play(number):
            project = self.project.parent / f"strange {number}"
            shutil.copytree(self.project, project)
            (project / "game.py").write_text(games[number][1], encoding="utf-8")
            done = subprocess.run([RUN, "train", "--project", str(project), "--updates", "1"], stdin=subprocess.DEVNULL,
                                  env=dict(os.environ, PPOSTUDIO_PYTHON=sys.executable), timeout=120, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
            shutil.rmtree(project)
            return done.returncode, done.stdout

        with ThreadPoolExecutor(os.cpu_count() or 2) as pool:
            for (line, game), (code, text) in zip(games, pool.map(play, range(len(games)))):
                with self.subTest(line=line):
                    self.assertNotEqual(game, LINE)
                    self.assertIn(code, (0, 1), text)
                    # A refusal says what the program was doing; a reward too large for the network, that the update is undone.
                    if code:
                        self.assertRegex(text, "ppokit-run: |Update 1 failed: ")

    def test_the_current_folder_does_not_replace_the_standard_modules(self):
        """A json.py where the program is started is not the worker's; the modules beside the game still are the game's."""
        elsewhere = self.project.parent / "elsewhere"
        elsewhere.mkdir()
        for name in ("json", "struct", "random", "inspect", "secrets"):
            (elsewhere / f"{name}.py").write_text("raise RuntimeError('not the standard module')\n")
        (self.project / "neighbour.py").write_text("PACE = 0.25\n")
        (self.project / "moved").mkdir()
        (self.project / "moved/later.py").write_text("")
        # A game that moves to another folder finds the modules of that one too.
        self.game(LINE + "\n\nimport os\nimport neighbour\nassert neighbour.PACE == 0.25\nos.chdir('moved')\nimport later\n")
        self.run_it("train", "--updates", "1", cwd=elsewhere)
        (self.project / "json.py").write_text("raise RuntimeError('not the standard module')\n")
        self.run_it("train", "--updates", "1", "--fresh", cwd=self.project)

    def test_play_shows_the_game_until_its_window_is_closed(self):
        self.run_it("train", "--updates", "1")
        self.refuses("render_mode", command="play", arguments=())
        self.game(LINE, ("def make(pace=0.25):\n", "def make(render_mode=None, pace=0.25):\n"
                         "    if render_mode is not None:\n        open('shown.txt', 'w').write(render_mode)\n"))
        self.run_it("eval")
        self.assertFalse((self.project / "shown.txt").exists())
        self.run_it("play", "--episodes", "1")
        self.assertEqual((self.project / "shown.txt").read_text(), "human")
        # A stand-in for pygame whose window is closed at the first look.
        (self.project / "pygame.py").write_text("import types\nQUIT = 1\n"
                                                "event = types.SimpleNamespace(get=lambda: "
                                                "[types.SimpleNamespace(type=QUIT)])\n")
        self.game(LINE, ("def make(pace=0.25):", "def make(render_mode=None, pace=0.25):"),
                  ("import random\n", "import random\nimport pygame\n"),
                  ("        self.steps += 1\n", "        self.steps += 1\n        pygame.event.get()\n"))
        self.assertIn("window of the game was closed", self.run_it("play"))

    def test_dqn_learns_and_its_settings_are_compared(self):
        if type(self) is not PythonGames:
            self.skipTest("DQN teaches one agent")
        self.write("training.json", {"schema": "ppokit.train/1", "algorithm": "dqn", "dqn": {
            "rollout_steps": 128, "environments": 2, "gradient_steps": 8, "seed": 3}})
        self.run_it("train", "--updates", "2", "--fresh")
        self.assertIn("exploration", self.journal()[-1]["ppo"])
        # Rewards of 5: errors above 1, where the two losses differ.
        self.write("task.json", dict(TASK, rewards={"Goal": {"weight": 5.0}}))
        self.assertNotIn("loss", self.journal()[0]["settings"], "the Huber loss keeps the journals of 2.2")
        with tempfile.TemporaryDirectory() as folder:
            spec = pathlib.Path(folder) / "rates.json"
            spec.write_text(json.dumps({
                "schema": "ppokit.sweep/1", "updates": 1, "seeds": [1, 2], "suite": "line_check",
                "settings": [{"name": "base"}, {"name": "fast", "dqn": {"learning_rate": 0.01}},
                             {"name": "squared", "dqn": {"loss": "squared"}}]}), encoding="utf-8")
            self.run_it("sweep", "--spec", str(spec))
            trained = {re.sub(rb'"(created|seed)":("[^"]*"|\d+)', b"", policy.read_bytes())
                       for policy in (pathlib.Path(folder) / "rates.sweep").glob("*/project/checkpoints/policy.ppokit")}
            self.assertEqual(len(trained), 6, "a seed or a setting changed nothing")
        self.assertIn("trains with DQN", self.run_it("tune", "--budget-updates", "16", code=1))

    def test_a_copy_of_the_project_keeps_its_python(self):
        """bench, sweep and tune work on a copy, which leaves the .venv out."""
        if os.name == "nt":
            self.skipTest("the stand-in for a virtual environment is a shell script")
        python = self.project / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(f'#!/bin/sh\nexport OF_THE_PROJECT=yes\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        self.game(LINE + "\n\nimport os\nassert os.environ['OF_THE_PROJECT'] == 'yes'\n")
        environment = {name: value for name, value in os.environ.items() if name != "PPOSTUDIO_PYTHON"}
        done = subprocess.run([RUN, "bench", "--project", str(self.project), "--updates", "1"], env=environment,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


TEAM = SPACES + '''
class Pair:
    """The first agent leaves at step 3; the game goes on for the second one until step 5."""
    possible_agents = ["one", "two"]

    def observation_space(self, name):
        return Box(-1.0, 1.0, 2)

    def action_space(self, name):
        return Discrete(2)

    def views(self):
        return {name: numpy.array([self.steps / 5, len(self.agents)]) for name in self.agents}

    def reset(self, seed=None, options=None):
        self.agents, self.steps = list(self.possible_agents), 0
        return self.views(), {name: {} for name in self.agents}

    def step(self, actions):
        assert list(actions) == self.agents, (actions, self.agents)
        self.steps += 1
        playing = list(self.agents)
        gone = {name: name == "one" and self.steps == 3 for name in playing}
        over = {name: self.steps == 5 for name in playing}
        self.agents = [name for name in playing if not gone[name] and not over[name]]
        return (self.views(), {name: 1.0 for name in playing}, gone, over,
                {name: {"alone": len(self.agents) < 2} for name in playing})

    def close(self):
        pass


def make():
    return Pair()
'''


class PythonTeams(PythonGames):
    def setUp(self):
        super().setUp()
        self.write("task.json", dict(TASK, agents={"min": 2, "max": 2}, metrics={"alone": {"kind": "flag"},
                                                                                 "steps": {"kind": "number"}},
                                     critic={"own": {"size": 2}, "team_mean": {"size": 2}, "team_max": {"size": 2},
                                             "living": {"size": 1}, "team": {"size": 1}}))
        graph = network("categorical_head")
        graph["critic"]["nodes"]["in"]["from"] = "critic.team_mean"
        graph["team_critic"] = {"features": "in", "own": "critic.own", "mean": "critic.team_mean",
                                "max": "critic.team_max", "living_fraction": "critic.living",
                                "team_fraction": "critic.team"}
        self.write("network.json", graph)
        self.game(TEAM)

    def test_check_ignores_the_observation_of_an_absent_agent(self):
        self.game(TEAM, ("        return (self.views(), ", "        views = self.views()\n        if self.steps == 3:\n"
                         "            views['one'] = numpy.array([float('nan'), 0.0])\n        return (views, "))
        self.assertNotIn("Problem:", self.run_it("check"))

    def test_an_agent_may_leave_before_its_team(self):
        self.run_it("train", "--updates", "2")
        self.run_it("eval")
        report = json.loads((self.project / "checkpoints/evaluation_line_check.json").read_text(encoding="utf-8"))
        self.assertEqual({episode["length"] for episode in report["episodes"]}, {5})
        self.assertFalse(any(episode["terminated"] for episode in report["episodes"]))

    def test_an_agent_that_left_needs_no_allowed_action(self):
        """Its row is empty, so its mask allows nothing: nobody reads it, and it gets no action."""
        task = json.loads((self.project / "task.json").read_text(encoding="utf-8"))
        task["observation"]["allowed"] = {"fields": ["left", "right"]}
        task["actions"]["move"]["mask"] = "allowed"
        self.write("task.json", task)
        self.game(TEAM, ("return Box(-1.0, 1.0, 2)", "return Box(-1.0, 1.0, 4)"),
                  ("numpy.array([self.steps / 5, len(self.agents)])",
                   "numpy.array([self.steps / 5, len(self.agents), 1.0, self.steps % 2])"))
        self.run_it("train", "--updates", "2")
        self.run_it("eval")

    def test_a_game_cut_short_leaves_its_team_to_the_critic(self):
        """What the team sees at the last step of a game that a limit cuts is worth something to the critic."""
        digests = []
        for last in (0.1, 0.9):
            self.game(TEAM, ("        return (self.views(), ", "        views = self.views()\n        if self.steps == 5:\n"
                             f"            views = {{'two': numpy.array([{last}, 1.0])}}\n        return (views, "))
            self.run_it("train", "--updates", "1", "--fresh")
            digests.append(self.digest())
        self.assertNotEqual(*digests)

    def test_an_agent_that_joins_during_an_episode_is_refused(self):
        """It would play without the policy: the game is told so, whether the agent is late or comes back."""
        refusal = ('agent "one"', "joined the game during an episode")
        team = TEAM.replace("        assert list(actions) == self.agents, (actions, self.agents)\n", "")
        self.game(team, ("self.agents, self.steps = list(self.possible_agents), 0", "self.agents, self.steps = ['two'], 0"),
                  ("if not gone[name] and not over[name]]\n",
                   "if not gone[name] and not over[name]]\n        if self.steps == 2:\n            self.agents.insert(0, 'one')\n"))
        self.refuses(*refusal)
        self.game(team, ("if not gone[name] and not over[name]]\n",
                         "if not gone[name] and not over[name]]\n        if self.steps == 4:\n            self.agents.insert(0, 'one')\n"))
        self.refuses(*refusal)

    def test_an_agent_that_the_game_forgets_is_told(self):
        """Without a reward or an observation, or with those of another name, it would learn from zeros."""
        rewards, views = "{name: 1.0 for name in playing}", "        return self.views(), "
        for given in ("{'one': 1.0}", "{'agent_1': 1.0, 'agent_2': 1.0}", "{name: 1.0 for name in self.agents}"):
            self.game(TEAM, (rewards, given))
            forgotten = "two" if given == "{'one': 1.0}" else "one"
            self.refuses(f'step() gave no reward to the agent "{forgotten}"')
        self.assertIn('no reward to the agent "one"', self.run_it("check", code=1))
        self.game(TEAM, (views, "        views = self.views()\n        del views['two']\n        return views, "))
        self.refuses('reset() showed nothing to the agent "two"')
        self.game(TEAM, ("        return (self.views(), ", "        views = self.views()\n        if self.steps == 4:\n"
                         "            del views['two']\n        return (views, "))
        self.refuses('step() showed nothing to the agent "two"')
        # A dictionary with a default value answers for every agent.
        self.game(TEAM, (rewards, "__import__('collections').defaultdict(float)"))
        self.run_it("train", "--updates", "1", "--fresh")

    def test_an_agent_may_have_no_reward_of_its_own_when_there_are_several(self):
        """The points are then those of info["rewards"], and the reward of the game is not read."""
        task = json.loads((self.project / "task.json").read_text(encoding="utf-8"))
        self.write("task.json", dict(task, rewards={"Goal": {}, "Effort": {}}))
        self.game(TEAM, ("{name: 1.0 for name in playing}", "{}"),
                  ('{"alone": len(self.agents) < 2}', '{"alone": len(self.agents) < 2, "rewards": {"Goal": 1.0}}'))
        self.run_it("train", "--updates", "1")

    def test_a_team_of_the_former_api_is_told_what_to_return(self):
        self.game(TEAM, ("return self.views(), {name: {} for name in self.agents}", "return self.views()"))
        self.refuses("reset() must return 2 values (observations, infos): it returned 1")
        self.game(TEAM, ("1.0 for name in playing}, gone, over,", "1.0 for name in playing}, over,"))
        self.refuses("step() must return 5 values (observations, rewards, terminations, truncations, infos): it returned 4")

    def test_an_agent_still_listed_after_it_ended_has_not_joined(self):
        """Some games leave the names of those that ended in their list: nothing changes for them."""
        self.run_it("train", "--updates", "2")
        first = self.digest()
        self.game(TEAM, ("        self.agents = [name for name in playing if not gone[name] and not over[name]]\n",
                         "        self.alive = [name for name in self.alive if not gone[name] and not over[name]]\n"),
                  ("self.agents, self.steps = list(self.possible_agents), 0",
                   "self.agents, self.steps = list(self.possible_agents), 0\n        self.alive = list(self.agents)"),
                  ("        assert list(actions) == self.agents, (actions, self.agents)\n",
                   "        assert list(actions) == self.alive, (actions, self.alive)\n"),
                  ("len(self.agents)]) for name in self.agents}", "len(self.alive)]) for name in self.alive}"),
                  ("playing = list(self.agents)", "playing = list(self.alive)"),
                  ("len(self.agents) < 2", "len(self.alive) < 2"))
        self.run_it("train", "--updates", "2", "--fresh")
        self.assertEqual(first, self.digest())

    def test_a_team_of_another_size_is_refused(self):
        self.game(TEAM, ('["one", "two"]', '["one", "two", "three"]'))
        self.refuses("3 agents", "says 2")
        self.game(LINE)
        self.refuses("has one agent")


# The games of one agent are not played again as a team.
for name in [name for name in dir(PythonGames) if name.startswith("test_")]:
    setattr(PythonTeams, name, None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=pathlib.Path)
    parser.add_argument("--network", required=True, type=pathlib.Path)
    options, others = parser.parse_known_args()
    RUN, NETWORK = options.run.resolve(), options.network.resolve()
    unittest.main(argv=[sys.argv[0], *others], verbosity=2)
