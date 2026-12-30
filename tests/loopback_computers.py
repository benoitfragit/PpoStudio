# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Several computers on this one, for the tests: real ppokit-worker processes, added on ports of 127.0.0.1 of their own."""
from pathlib import Path
import json
import os
import random
import subprocess
import time


def await_that(condition, what, seconds=30):
    """What `condition` gives once it is true."""
    end = time.monotonic() + seconds
    while not (found := condition()):
        if time.monotonic() > end:
            raise RuntimeError("waited too long: " + what)
        time.sleep(0.02)
    return found


class LoopbackComputers:
    """Workers named PC-1, PC-2..., or as `names` says, that `ppokit-run --computers` finds with `environment`; close them at the end.
    With `added` false, their codes are for the caller to type."""

    def __init__(self, runner, worker, folder, count=0, threads=1, names=(), added=True, **variables):
        self.runner, self.worker, self.folder, self.threads = Path(runner), Path(worker), Path(folder), threads
        # Ports of its own, so that several of these tests may run at the same time.
        port = 20000 + 4 * random.SystemRandom().randrange(2500)
        self.environment = dict(os.environ, PPOKIT_COMPUTERS_LOOPBACK=str(port), PPOKIT_COMPUTERS_DIR=str(self.folder / "computers"),
                                **variables)
        self.processes = {}
        self.names = list(names) or [f"PC-{number}" for number in range(1, count + 1)]
        for name in self.names:
            self.start(name)
            if not added:
                continue
            subprocess.run([self.runner, "computers", "add", self.code(name)], env=self.environment, check=True, capture_output=True, timeout=60)

    def start(self, name):
        home = self.folder / name
        home.mkdir(parents=True, exist_ok=True)
        with open(home / "worker.log", "ab") as log:
            self.processes[name] = subprocess.Popen([self.worker, "--no-window", "--allow-project", "always", "--threads", str(self.threads),
                                                     "--name", name, "--config", home], env=self.environment, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        self.code(name)

    def code(self, name):
        def drawn():
            try:
                return json.loads((self.folder / name / "worker.json").read_text())["code"]
            except (OSError, ValueError, KeyError):
                # Not written yet, or, on Windows, being replaced.
                return None
        return await_that(drawn, name + " draws a code")

    def kill(self, name):
        self.processes[name].kill()
        self.processes[name].wait()

    def close(self):
        for process in self.processes.values():
            process.kill()
            process.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
