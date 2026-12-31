# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""`ppokit-run computers check` as its user meets it: a code typed, a computer that goes away and comes back, one report.

computers_check.py PPOKIT_RUN PPOKIT_WORKER [PONG]

With PONG, a project made from it, whose suite no other computer can play. Without it, the example of the
installation that holds these programs: its suite is shared.
"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

from loopback_computers import LoopbackComputers

RUN, WORKER = (Path(argument) for argument in sys.argv[1:3])
PONG = Path(sys.argv[3]) if len(sys.argv) > 3 else None


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        root = Path(folder)
        report = root / "report.txt"
        project = []
        if PONG:
            game = root / "my game"
            shutil.copytree(PONG, game, ignore=shutil.ignore_patterns("checkpoints", "build"))
            training = json.loads((game / "training.json").read_text())
            training["ppo"].update(environments=4, rollout_steps=8192, epochs=1)
            (game / "training.json").write_text(json.dumps(training))
            for suite in (game / "eval").glob("*.json"):
                suite.write_text(json.dumps(dict(json.loads(suite.read_text()), environment_scope="campaign")))
            project = ["--project", game]
        with LoopbackComputers("computers_check", RUN, WORKER, root / "computers", names=("PC-Salon",), added=False, PPOKIT_COMPUTERS_EVEN_SHARES="1") as others:
            code = others.code("PC-Salon")
            command = [RUN, "computers", "check", *project, "--report", report, "--seconds", "1"]
            process = subprocess.Popen(command, env=others.environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       encoding="utf-8", errors="replace")
            process.stdin.write(code + "\n")
            process.stdin.close()
            output = ""
            for line in process.stdout:
                output += line
                if line.startswith(">>> Unplug"):
                    others.kill("PC-Salon")
                if line.startswith(">>> Plug it again"):
                    others.start("PC-Salon")
            check(process.wait() == 0, output)
        text = report.read_text(encoding="utf-8")
        print(text)
        check(not PONG or not (root / "my game" / "checkpoints").exists(), "the project is not written")
        verdicts = [line for line in text.splitlines() if line.startswith("OK ")]
        for part in ("Found: PC-Salon", "Connection: PC-Salon", "Foreseen: ", "Training, ", "Evaluation, ", "Bench: ", "A computer that goes away: ",
                     "A computer that comes back: "):
            check(any(part in line for line in verdicts), f"{part} is no success:\n{output}")
        check("PROBLEM" not in text and "NOT TRIED" not in text, text)
        check(("This computer alone plays the suite" in text) == bool(PONG), "who plays the suite:\n" + text)
        for secret in (code, code.replace("-", ""), "127.0.0.1", str(root)):
            check(secret not in text, f"the report holds {secret}")


main()
