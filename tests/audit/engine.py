# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The learners of an installed PPOStudio, called from Python through the C functions of its network library."""

import ctypes as c
import json
import pathlib
import re
import subprocess

import numpy as np

FLOATS = c.POINTER(c.c_float)
DOUBLES = c.POINTER(c.c_double)
BYTES = c.POINTER(c.c_uint8)
TERMINATED, TRUNCATED = 1, 2


class Transition(c.Structure):
    """PPOKitTransition of ppokit/network/network_abi.h."""

    _fields_ = [("observation", FLOATS), ("action", FLOATS), ("log_probability", c.c_double), ("value", c.c_double),
                ("reward", c.c_double), ("next_value", c.c_double), ("end", c.c_uint32)]


def floats(array):
    return array.ctypes.data_as(FLOATS)


class Install:
    """The folder of an unpacked package, or of `cmake --install`."""

    def __init__(self, folder):
        self.root = pathlib.Path(folder).resolve()
        self.run = self.program("ppokit-run")
        self.artifact = self.program("ppokit-artifact")
        self.codegen = self.program("ppokit-codegen")
        self.pong = self.root / "share" / "PPOStudio" / "examples" / "pong"
        self.library = c.CDLL(str(self.root / "bin" / "ppokit_graph_network.so"))
        for name in ("ppokit_graph_learner_create", "ppokit_graph_team_learner_create"):
            create = getattr(self.library, name)
            create.restype = c.c_void_p
            create.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64, c.c_char_p, c.c_size_t]
        self.library.ppokit_learner_error.restype = c.c_char_p
        self.library.ppokit_team_learner_error.restype = c.c_char_p

    def program(self, name):
        file = self.root / "bin" / name
        if not file.is_file():
            raise SystemExit(f"{file} is missing: give the folder of an unpacked SDK package")
        return str(file)

    def task_hash(self, project):
        header = project / "layout.hpp"
        subprocess.run([self.codegen, "layout", project / "task.json", header], check=True, capture_output=True)
        return int(re.search(r"SemanticHash = 0x([0-9A-Fa-f]+)", header.read_text())[1], 16)


class Checkpoint:
    """The numbers of a training file: the parameters of each network, and the state of the generator. Sections come in any order."""

    NETWORKS = ("actor", "critic", "dqn_target", "sac_critic1", "sac_critic2", "sac_target1", "sac_target2", "sac_log_temperature")

    def __init__(self, file):
        lines = pathlib.Path(file).read_text().split("\n")
        self.header = json.loads(lines[0])
        self.networks = {}
        self.generator = None
        line = 1
        while line < len(lines) and lines[line]:
            word, *rest = lines[line].split()
            if word in self.NETWORKS:
                count = int(rest[0])
                rows = lines[line + 1:line + 1 + count]
                self.networks[word] = [np.array(row.split()[1:], np.float64) for row in rows]
                line += count
            elif word == "rng":
                line += 1
                self.generator = np.array(lines[line].split(), np.uint64)
            line += 1


class Learner:
    """One agent: PPO, DQN, SAC or imitation."""

    create = "ppokit_graph_learner_create"
    prefix = "ppokit_learner_"

    def __init__(self, install, project):
        self.library = install.library
        self.project = project
        message = c.create_string_buffer(2000)
        self.handle = getattr(self.library, self.create)(str(project).encode(), 0, install.task_hash(project), message, 2000)
        if not self.handle:
            raise RuntimeError(message.value.decode())

    def call(self, name, *arguments):
        if getattr(self.library, self.prefix + name)(c.c_void_p(self.handle), *arguments):
            raise RuntimeError(getattr(self.library, self.prefix + "error")(c.c_void_p(self.handle)).decode())

    def decide(self, observation, action_size):
        action = np.zeros(action_size, np.float32)
        log_probability, value = c.c_double(), c.c_double()
        self.call("decide", 0, floats(observation), floats(action), c.byref(log_probability), c.byref(value))
        return action, log_probability.value, value.value

    def value(self, observation):
        value = c.c_double()
        self.call("value", 0, floats(observation), c.byref(value))
        return value.value

    def append(self, observation, action, log_probability, value, reward, next_value, end):
        step = Transition(floats(observation), floats(action), log_probability, value, reward, next_value, end)
        self.call("append", 0, c.byref(step))

    def update(self):
        self.call("update", c.create_string_buffer(4096))

    def save(self, policy=None):
        file = self.project / "training.ppokit"
        self.call("save", str(file).encode(), str(policy).encode() if policy else None)
        return Checkpoint(file)


class TeamLearner(Learner):
    """A team, MAPPO."""

    create = "ppokit_graph_team_learner_create"
    prefix = "ppokit_team_learner_"

    def act(self, observations, alive):
        actions = np.zeros((len(observations), 1), np.float32)
        available = alive.astype(np.uint8)
        self.call("act", c.byref(floats(observations)), c.byref(available.ctypes.data_as(BYTES)), c.byref(floats(actions)), 0)
        return actions[:, 0]

    def observe(self, observations, alive, rewards, end):
        available = alive.astype(np.uint8)
        updated = c.c_int(0)
        self.call("observe", c.byref(floats(observations)), c.byref(available.ctypes.data_as(BYTES)),
                  c.byref(rewards.ctypes.data_as(DOUBLES)), c.byref(c.c_uint32(end)), c.byref(updated))
        return bool(updated.value)
