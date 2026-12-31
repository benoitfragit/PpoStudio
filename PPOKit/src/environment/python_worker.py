# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The Python side of a game written in Python (python_environment.cpp is the other side).

ppokit-run starts one of these per environment, with the interpreter of the project, and talks to it through
its standard input and output. This file is compiled into ppokit-run, which sends it to the interpreter: it needs
only the standard library and numpy, which every Gymnasium game brings.

The game is what `make` of the project's Python file returns: a Gymnasium environment (one agent) or a
PettingZoo parallel environment (a team). `requests` (a file descriptor), `stream` (the same, to read from) and
`watching` are given by the line that starts this program.

A request is one letter and its data; the answer is one byte and its data. The byte
is 0, or 1 and an error text, or 2 when the player closed the window of the game:
  N  a new game: a JSON text (seed, project, task)          -> nothing
  C  a curriculum stage: a JSON text, the arguments of make -> nothing
  R  reset: a flag, a seed to use when the flag is set      -> available, observations
  S  step: the actions                                      -> end, available, observations, points
  M  the metrics of the episode that ended                  -> the values
  T  what the teacher of the project would do               -> the action, as task.json describes it
"""

import sys

# "python -c" looks for modules in the current folder first: a json.py there must not stand in for the standard one.
# That folder comes back, after the game's own, when the game is loaded (load).
CURRENT = [folder for folder in sys.path if folder == ""]
sys.path[:] = [folder for folder in sys.path if folder != ""]

import importlib.util
import inspect
import json
import os
import random
import select
import struct
import threading
import time
import traceback

# The answers keep the standard output for themselves: what the game prints goes to the error output.
ANSWERS = os.dup(1)
nowhere = os.open(os.devnull, os.O_RDWR)
try:
    os.dup2(2, 1)
except OSError:  # A program without a terminal has no error output on Windows.
    os.dup2(nowhere, 1)
# The requests too: a game that asks something on the keyboard is told that nobody answers.
os.dup2(nowhere, 0)
os.close(nowhere)
for output in (sys.stdout, sys.stderr):
    if output is not None:
        # Shown at once, even if the game dies just after, and in any alphabet, even on Windows.
        output.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "hide")
# One worker per environment: their mathematics must not fight for the processors.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True

RUNNING, TERMINATED, TRUNCATED = 0, 1, 2


class GameError(Exception):
    """A mistake in the project, already explained in plain words."""


class WindowClosed(BaseException):
    """The player closed the window of the game: no game may catch it by mistake."""


def numbers(count):
    return f"{count} number" + ("" if count == 1 else "s")


def counted(answer, call, *names):
    """What a call of the game returned, unless values are missing: the former API of Gym had fewer."""
    given = len(answer) if isinstance(answer, (tuple, list)) else int(answer is not None)
    if given != len(names):
        raise GameError(f"{call}() must return {len(names)} values ({', '.join(names)}): it returned {given}")
    return answer


def load(script):
    """The Python file of the project, as a module: its folder is where it finds its own files."""
    folder = os.path.dirname(script)
    os.chdir(folder)
    sys.path[:0] = [folder, *CURRENT]
    specification = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(script))[0], script)
    module = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = module
    specification.loader.exec_module(module)
    if not callable(getattr(module, "make", None)):
        raise GameError(f"{os.path.basename(script)} needs a function make() that returns the game")
    return module


def accepts(function, name):
    parameters = inspect.signature(function).parameters.values()
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


class Actions:
    """Turns the numbers of the network into the action that the game expects, once checked against task.json."""

    def __init__(self, space, groups):
        import numpy
        self.numpy = numpy
        kind = type(space).__name__
        names = ", ".join(f'"{group["name"]}"' for group in groups)
        heads = {group["head"] for group in groups}
        size = sum(group["size"] for group in groups)
        choices = [group["categories"] for group in groups for _ in range(group["size"])]
        if kind == "Discrete":
            wanted = int(space.n)
            if heads != {"categorical"} or choices != [wanted]:
                raise GameError(f"the game waits for one choice among {wanted}: in task.json, \"actions\" needs one "
                                f"\"categorical\" action with \"categories\": {wanted} (it has {names})")
            first = int(getattr(space, "start", 0))
            self.convert = lambda values: int(values[0]) + first
            self.invert = lambda action: int(action) - first
        elif kind == "MultiDiscrete":
            wanted = [int(n) for n in numpy.ravel(space.nvec)]
            if heads != {"categorical"} or choices != wanted:
                raise GameError(f"the game waits for {len(wanted)} choices, among {wanted}: \"actions\" of task.json "
                                f"does not describe them (it has {names})")
            start = numpy.asarray(getattr(space, "start", 0))
            self.convert = lambda values: (numpy.array(values).astype(space.dtype).reshape(space.shape) + start)
            self.invert = lambda action: numpy.asarray(action) - start
        elif kind == "MultiBinary":
            wanted = int(numpy.prod(space.shape))
            if heads != {"bernoulli"} or size != wanted:
                raise GameError(f"the game waits for {wanted} yes or no: \"actions\" of task.json needs \"bernoulli\" "
                                f"actions with {wanted} names (it has {names})")
            self.convert = lambda values: numpy.array(values).astype(space.dtype).reshape(space.shape)
            self.invert = numpy.asarray
        elif kind == "Box":
            wanted = int(numpy.prod(space.shape))
            if heads != {"gaussian"} or size != wanted:
                raise GameError(f"the game waits for {numbers(wanted)}: \"actions\" of task.json needs \"gaussian\" "
                                f"actions with {wanted} names (it has {names})")
            self.box(space, groups)
        else:
            raise GameError(f"the actions of this game ({space}) are not supported: PPOStudio plays Discrete, "
                            "MultiDiscrete, MultiBinary and Box actions")

    def box(self, space, groups):
        """The bounds of task.json become those of the game: -1 is its lowest value, 1 its highest."""
        numpy = self.numpy
        lower = numpy.array([group["bounds"][0] for group in groups for _ in range(group["size"])])
        upper = numpy.array([group["bounds"][1] for group in groups for _ in range(group["size"])])
        clipped = numpy.array([group["clip"] for group in groups for _ in range(group["size"])])
        low, high = numpy.ravel(space.low).astype(float), numpy.ravel(space.high).astype(float)
        scaled = clipped & numpy.isfinite(low) & numpy.isfinite(high)
        with numpy.errstate(invalid="ignore"):
            slope = numpy.where(scaled, (high - low) / (upper - lower), 1.0)
            offset = numpy.where(scaled, low - lower * slope, 0.0)

        def convert(values):
            values = numpy.array(values, dtype=float)
            values = numpy.where(clipped, numpy.clip(values, lower, upper), values)
            values = numpy.clip(values * slope + offset, low, high)
            return values.astype(space.dtype).reshape(space.shape)

        self.convert = convert
        self.invert = lambda action: ((numpy.ravel(numpy.asarray(action, dtype=float)) - offset)
                                      / numpy.where(slope == 0.0, 1.0, slope))

    def given(self, action, size):
        """The numbers of task.json for an action of the game: what the network would have to give to play it."""
        values = self.numpy.ravel(self.numpy.asarray(self.invert(action), dtype=float))
        if values.size != size:
            raise GameError(f"teacher() gave {numbers(values.size)}: the game waits for {size}")
        return struct.pack(f"={size}f", *values)


class Observations:
    """Turns what the game shows into the row of numbers that task.json describes."""

    def __init__(self, space, size, fields):
        import numpy
        self.asarray, self.float32, self.size, self.space = numpy.asarray, numpy.float32, size, space
        self.flat = type(space).__name__ == "Box"
        if self.flat:
            given = int(numpy.prod(space.shape))
        else:
            from gymnasium import spaces
            self.flatten = spaces.flatten
            try:
                given = int(spaces.flatdim(space))
            except (NotImplementedError, ValueError) as error:
                raise GameError(f"what this game shows ({space}) cannot be written as a fixed row of numbers") from error
        if given != size:
            raise GameError(f"the game shows {numbers(given)} at each step, but \"observation\" of task.json "
                            f"describes {size} ({fields})")

    def row(self, observation):
        if not self.flat:
            observation = self.flatten(self.space, observation)
        row = self.asarray(observation, self.float32)
        if row.size != self.size:
            raise GameError(f"the game showed {numbers(row.size)} instead of {self.size}")
        return row.tobytes()


class Rewards:
    """The points of each reward of task.json: the reward of the game, or info["rewards"] when there are several."""

    def __init__(self, names):
        self.names = names

    def points(self, reward, info, agent=None):
        given = info.get("rewards") if info else None
        if given is None:
            if len(self.names) == 1:
                if reward is None:
                    raise GameError("step() gave no reward" + (f" to the agent \"{agent}\"" if agent else "")
                                    + ": it must give a number, even 0")
                return (float(reward),)
            raise GameError(f"task.json has {len(self.names)} rewards ({', '.join(self.names)}): the game must give the "
                            "points of each one in info[\"rewards\"], or task.json must keep only one reward")
        unknown = [name for name in given if name not in self.names]
        if unknown:
            raise GameError(f"info[\"rewards\"] gives \"{unknown[0]}\", which is not a reward of task.json "
                            f"({', '.join(self.names)})")
        return tuple(float(given.get(name, 0.0)) for name in self.names)


class Solo:
    """A Gymnasium environment: one agent."""

    def __init__(self, game, task):
        self.game = game
        self.observations = Observations(game.observation_space, task["observation"], task["fields"])
        self.actions = Actions(game.action_space, task["actions"])
        self.rewards = Rewards(task["rewards"])
        self.pack = struct.Struct(f"={len(task['rewards'])}d").pack

    def reset(self, seed):
        observation, info = counted(self.game.reset(seed=seed), "reset", "observation", "info")
        self.infos = (info,)
        self.shown = observation
        return b"\x01" + self.observations.row(observation)

    def step(self, values):
        observation, reward, terminated, truncated, info = counted(
            self.game.step(self.actions.convert(values)), "step", "observation", "reward", "terminated", "truncated", "info")
        self.infos = (info,)
        self.shown = observation
        end = TERMINATED if terminated else TRUNCATED if truncated else RUNNING
        return end, (b"\x01" + self.observations.row(observation)
                     + self.pack(*self.rewards.points(reward, info)))


class Team:
    """A PettingZoo parallel environment: every agent plays at the same time."""

    def __init__(self, game, task):
        self.game, self.capacity = game, task["agents"]
        self.names = list(game.possible_agents)
        if len(self.names) != self.capacity:
            raise GameError(f"the game has {len(self.names)} agents, but \"agents\" of task.json says {self.capacity}")
        self.observations = [Observations(game.observation_space(name), task["observation"], task["fields"])
                             for name in self.names]
        self.actions = [Actions(game.action_space(name), task["actions"]) for name in self.names]
        self.rewards = Rewards(task["rewards"])
        self.width = sum(group["size"] for group in task["actions"])
        self.nothing = bytes(4 * task["observation"])
        self.no_points = (0.0,) * len(task["rewards"])
        self.pack = struct.Struct(f"={self.capacity * len(task['rewards'])}d").pack

    def rows(self, observations, present, call):
        """Which agents count, and what each one sees."""
        for name in present:
            if name not in observations:
                raise GameError(f"{call}() showed nothing to the agent \"{name}\": it must give an observation to every agent "
                                "still in the game")
        return bytes(name in present for name in self.names) + b"".join(
            converter.row(observations[name]) if name in observations else self.nothing
            for name, converter in zip(self.names, self.observations))

    def reset(self, seed):
        observations, infos = counted(self.game.reset(seed=seed), "reset", "observations", "infos")
        self.listed = list(self.game.agents)
        self.playing = [name for name in self.names if name in self.listed]
        self.infos = tuple((infos or {}).values())
        return self.rows(observations, self.playing, "reset")

    def step(self, values):
        actions = {name: self.actions[row].convert(values[row * self.width:(row + 1) * self.width])
                   for row, name in enumerate(self.names) if name in self.playing}
        observations, rewards, terminations, truncations, infos = counted(
            self.game.step(actions), "step", "observations", "rewards", "terminations", "truncations", "infos")
        points = []
        for name in self.names:
            if name not in self.playing:
                points += self.no_points
                continue
            try:
                reward = rewards[name]
            except KeyError:  # Forgotten, or given to another name: it must not count as zero.
                reward = None
            points += self.rewards.points(reward, infos.get(name) if infos else None, name)
        self.infos = tuple((infos or {}).values())
        left = [name for name in self.playing
                if name in self.game.agents and not terminations.get(name) and not truncations.get(name)]
        listed, end = list(self.game.agents), RUNNING
        if left:
            for name in listed:
                if name not in self.listed:
                    raise GameError(f"the agent \"{name}\" joined the game during an episode, which is not supported: "
                                    "every agent must be there from the reset, and one that left cannot come back")
        else:
            end = TERMINATED if any(terminations.get(name) for name in self.playing) else TRUNCATED
        # A game cut short was not over: the critic must judge the team as it still stands.
        present = [name for name in self.playing if name in observations] if end == TRUNCATED else left
        self.playing, self.listed = left, listed
        return end, self.rows(observations, present, "step") + self.pack(*points)


class Worker:
    """Answers the requests, one game at a time."""

    def __init__(self):
        self.module = self.game = self.table = self.project = None
        self.stage = {}

    def new_game(self, text):
        request = json.loads(text)
        self.close()
        self.task, self.seed, self.show = request["task"], request["seed"], request["show"]
        # The seed that the next ones come from, when a stage of the curriculum makes another game.
        self.source, self.changes = self.seed, 0
        self.stage, self.steps, self.points = {}, 0, 0.0
        self.unpack = struct.Struct(f"={self.task['agents'] * sum(g['size'] for g in self.task['actions'])}f").unpack
        self.shuffle(self.seed)
        if self.module is None:
            self.project = os.path.dirname(request["script"])
            self.module = load(request["script"])
            # The first game is made at once, so that a mistake is told before anything starts.
            self.build()

    def shuffle(self, seed):
        """A game that draws from the common generators is repeatable too."""
        random.seed(seed)
        try:
            import numpy
        except ImportError:
            return  # The game names the packages that are missing.
        numpy.random.seed(seed)

    def new_stage(self, text):
        self.close()
        self.stage = json.loads(text)
        if self.seed is None:  # The former game had taken it: a new game needs a seed of its own.
            self.changes += 1
            self.seed = random.Random(f"{self.source} {self.changes}").getrandbits(31)

    def build(self):
        arguments = dict(self.stage)
        if self.show:
            if not accepts(self.module.make, "render_mode"):
                raise GameError("to see the game, its function must be make(render_mode=None) and give render_mode to "
                                "the game")
            arguments["render_mode"] = "human"
        for name in arguments:
            if not accepts(self.module.make, name):
                raise GameError(f"the curriculum stage gives \"{name}\", but make() has no argument of this name")
        game = self.module.make(**arguments)
        if self.show:
            self.watch_window()
        if hasattr(game, "possible_agents"):
            if not hasattr(game, "action_space") or hasattr(game, "agent_iter"):
                raise GameError("this PettingZoo game plays one agent after the other: make() must return its "
                                "parallel_env()")
            self.table = Team(game, self.task)
        elif hasattr(game, "observation_space") and hasattr(game, "action_space"):
            if self.task["agents"] != 1:
                raise GameError(f"\"agents\" of task.json says {self.task['agents']}, but this game has one agent: a team "
                                "needs a PettingZoo parallel environment")
            self.table = Solo(game, self.task)
        else:
            raise GameError(f"make() returned {type(game).__name__}, which is not a Gymnasium environment nor a "
                            "PettingZoo parallel environment")
        self.game = game

    def watch_window(self):
        """Closing the window of a pygame game ends the play: most games throw this event away."""
        pygame = sys.modules.get("pygame")
        if pygame is None or getattr(pygame.event.get, "watched", False):
            return
        take = pygame.event.get

        def get(*arguments, **options):
            events = take(*arguments, **options)
            if any(event.type == pygame.QUIT for event in events):
                raise WindowClosed
            return events

        get.watched = True
        pygame.event.get = get

    def reset(self, data):
        chosen, seed = struct.unpack("=BI", data)
        if self.game is None:
            self.build()
        if chosen:
            self.shuffle(seed)
            self.source = seed
        else:
            seed = self.seed
        self.seed = None
        self.steps, self.points = 0, 0.0
        return self.table.reset(seed)

    def step(self, data):
        end, answer = self.table.step(self.unpack(data))
        self.steps += 1
        return bytes((end,)) + answer

    def metrics(self):
        values = []
        for name in self.task["metrics"]:
            for info in self.table.infos:
                if info and name in info:
                    value = info[name]
                    break
            else:
                if name != "steps":
                    given = sorted({str(key) for info in self.table.infos for key in (info or {})})
                    raise GameError(f"task.json has the metric \"{name}\", but the game does not give it: its last info "
                                    f"holds {', '.join(given) or 'nothing'}")
                value = self.steps
            values.append(float("nan") if value is None else float(value))
        return struct.pack(f"={len(values)}d", *values)

    def teacher(self):
        """What the function teacher(game, observation) of the project's file would do now."""
        if not isinstance(self.table, Solo):
            raise GameError("a teacher plays a game of one agent, once it has started")
        size = sum(group["size"] for group in self.task["actions"])
        return self.table.actions.given(self.module.teacher(self.game, self.table.shown), size)

    def close(self):
        game, self.game, self.table = self.game, None, None
        if game is not None:
            game.close()

    def explain(self, error):
        """One sentence that says where: the line of the project's own files when there is one."""
        if isinstance(error, GameError):
            return str(error)
        frames = traceback.extract_tb(error.__traceback__)
        # This program is not a file: the frames of the project, else those of the packages it uses.
        project = os.path.join(self.project, "") if self.project else ""
        own = [frame for frame in frames if project and os.path.isabs(frame.filename)
               and frame.filename.startswith(project) and "site-packages" not in frame.filename]
        place = f"{os.path.basename(own[-1].filename)}, line {own[-1].lineno}: " if own else ""
        text = f"{place}{type(error).__name__}: {error}"
        if isinstance(error, ModuleNotFoundError):
            text += (f"\nThis game runs with {sys.executable}. To add a package to it:\n"
                     f"  \"{sys.executable}\" -m pip install <package>")
        else:
            # Printed by ppokit-run when it reads this answer, not by each environment that meets the mistake.
            text += "\0" + "".join(traceback.format_exception(type(error), error, error.__traceback__))
        return text


def send(data):
    view = memoryview(data)
    while view:
        view = view[os.write(ANSWERS, view):]


def watcher():
    """Waits a moment for the next request without sleeping: waking up costs more than a step of a small game."""
    ready = select.poll()
    ready.register(requests, select.POLLIN)  # noqa: F821
    poll, rest, clock = ready.poll, getattr(os, "sched_yield", lambda: time.sleep(0)), time.perf_counter

    def watch():
        end = clock() + 0.0002
        while not poll(0) and clock() < end:
            rest()

    return watch


def leave_with(parent):
    """Ends this program when ppokit-run is gone, even in the middle of a step that never ends."""
    while os.getppid() == parent:
        time.sleep(1)
    os._exit(1)


# ppokit-run sees that the game is gone when nobody holds these any more.
channel = [requests, ANSWERS]  # noqa: F821


def leave_channel():
    """In a program that the game started by a fork, which may outlive it."""
    while channel:  # Once: the programs started by this one may have other files under the same numbers.
        os.close(channel.pop())


def read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


def serve(worker, stream, watching):
    sizes = {b"R": 5}
    # Each one that watches keeps a processor busy: only as many as there are processors, which ppokit-run counts.
    watch = watcher() if watching and hasattr(select, "poll") else None
    while True:
        if watch is not None:
            watch()
        letter = read(stream, 1)
        if letter in b"NC":
            size = struct.unpack("=I", read(stream, 4))[0]
        elif letter == b"S":
            size = 4 * worker.task["agents"] * sum(group["size"] for group in worker.task["actions"])
        else:
            size = sizes.get(letter, 0)
        data = read(stream, size)
        try:
            if letter == b"S":
                answer = worker.step(data)
            elif letter == b"R":
                answer = worker.reset(data)
            elif letter == b"M":
                answer = worker.metrics()
            elif letter == b"T":
                answer = worker.teacher()
            elif letter == b"N":
                answer = worker.new_game(data) or b""
            else:
                answer = worker.new_stage(data) or b""
        except BaseException as error:  # A game that calls sys.exit() must be told too.
            closed = isinstance(error, WindowClosed)
            text = ("the window of the game was closed" if closed else worker.explain(error)).encode("utf-8", "replace")
            answer = None
            send((b"\x02" if closed else b"\x01") + struct.pack("=I", len(text)) + text)
        if answer is not None:
            send(b"\x00" + answer)


if os.name != "nt":  # Windows ends this program itself: see python_process.cpp.
    threading.Thread(target=leave_with, args=(os.getppid(),), daemon=True).start()
    os.register_at_fork(after_in_child=leave_channel)
worker = Worker()
try:
    serve(worker, stream, watching)  # noqa: F821
except (EOFError, OSError):
    pass  # The channel is closed: ppokit-run has finished, or is gone.
try:
    worker.close()
except Exception:
    pass
