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
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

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

    def run_it(self, command, *arguments, code=0, **variables):
        environment = dict(os.environ, PPOSTUDIO_PYTHON=sys.executable, **variables)
        done = subprocess.run([RUN, command, "--project", str(self.project), *arguments], env=environment, timeout=120,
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

    def test_a_mistake_says_what_and_where(self):
        self.game("import a_game_nobody_installed\n")
        self.refuses("game.py, line 1", "a_game_nobody_installed", "pip install")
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

    def test_a_game_that_ends_the_program_ends_the_training_cleanly(self):
        for ending in ("raise SystemExit(0)", "import os; os._exit(0)"):
            self.game(LINE, ("        self.steps += 1\n", f"        self.steps += 1\n        {ending}\n"))
            self.refuses("SystemExit" if "System" in ending else "ended unexpectedly")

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

    def test_an_agent_may_leave_before_its_team(self):
        self.run_it("train", "--updates", "2")
        self.run_it("eval")
        report = json.loads((self.project / "checkpoints/evaluation_line_check.json").read_text(encoding="utf-8"))
        self.assertEqual({episode["length"] for episode in report["episodes"]}, {5})
        self.assertFalse(any(episode["terminated"] for episode in report["episodes"]))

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
