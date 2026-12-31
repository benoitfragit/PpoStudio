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


# Where each test draws the four ports of its computers. CTest runs several tests at the same time, and none may take the ports of
# another: in Distributed/tests, network_tests.cpp has those from 20000 to 23999, and transport_tests.cpp those from 32000. From 32768 on,
# Linux gives ports to any program.
PORTS = {"collection": range(24000, 26000, 4), "computers_check": range(26000, 28000, 4), "shared_work eval": range(28000, 30000, 4),
         "shared_work trials": range(30000, 32000, 4)}


class LoopbackComputers:
    """Workers named PC-1, PC-2..., or as `names` says, that `ppokit-run --computers` finds with `environment`; close them at the end.
    `test` is the one of PORTS that runs. With `added` false, their codes are for the caller to type."""

    def __init__(self, test, runner, worker, folder, count=0, threads=1, names=(), added=True, **variables):
        self.runner, self.worker, self.folder, self.threads = Path(runner), Path(worker), Path(folder), threads
        port = random.SystemRandom().choice(PORTS[test])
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
