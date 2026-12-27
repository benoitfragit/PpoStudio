#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Audits an installed PPOStudio, as people download it: python3 tests/audit/audit.py FOLDER [--short] [--out quality.json]

FOLDER is an unpacked SDK package for Linux, or the prefix of `cmake --install`. The packages are not published when a check
fails (packages.yml). --short does fewer of the long ones, for a pull request. --out writes the results that the website shows.
It needs a C compiler and the Python modules of requirements.txt. See docs/reference/audit.md.
"""

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

import program
import reference
from engine import Install

FIXTURE = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "team_graph"
# Rounding in single precision leaves about 2e-6. The smallest mistake put on purpose moves the result by about 1e-2.
SAME, SEEN = 1e-4, 5e-3
# What the memory of a training may gain, in kilobytes: the system gives it by pages, and not in one go.
GROWTH = 1024


def audit(install, work, short):
    """Yields the name of each check, whether it passes, and its figures."""
    distances = reference.comparisons(install, work / "same", FIXTURE)
    for name, found in distances.items():
        worst = max(found.values())
        yield f"reference:{name}", worst < SAME, {"comparisons": len(found), "largest_distance": worst, "limit": SAME, "distances": found}
    mistakes = reference.wrong_variants(install, work / "wrong", FIXTURE)
    yield "mistakes", min(mistakes.values()) > SEEN, {"mistakes": len(mistakes), "seen": sum(v > SEEN for v in mistakes.values()),
                                                      "distances": mistakes}
    exported = reference.exports(install, work / "export", 2000)
    yield "export", exported["different"] == 0, exported
    repeated = program.reproducibility(install, work / "repeated")
    yield "reproducibility", repeated["different"] == 0, repeated
    altered = program.altered_model(install, work / "altered")
    yield "altered_model", not altered["accepted"], altered
    killed = program.kills(install, work / "kills", 30 if short else 120)
    yield "kills", not killed["damaged"] and killed["kills"] > 0, killed
    damaged = program.damaged_files(install, work / "files", 500 if short else 3000)
    yield "damaged_files", not damaged["crashes"], damaged
    grown = program.memory(install, work / "memory", 12 if short else 40)
    yield "memory", grown["late_kilobytes"] - grown["early_kilobytes"] < GROWTH, grown


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--version", default="", help="the version audited, written in the results")
    parser.add_argument("--out", type=pathlib.Path)
    arguments = parser.parse_args()
    install, checks, start = Install(arguments.folder), {}, time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ppostudio-audit-") as work:
        for name, passed, figures in audit(install, pathlib.Path(work), arguments.short):
            checks[name] = {"passed": passed, **figures}
            print(f"{'passed' if passed else 'FAILED'}  {name}  {json.dumps(figures)}", flush=True)
    failed = [name for name, check in checks.items() if not check["passed"]]
    print(f"{len(checks) - len(failed)} of {len(checks)} checks passed in {time.monotonic() - start:.0f} s")
    if arguments.out:
        run = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}" \
            if "GITHUB_RUN_ID" in os.environ else ""
        result = {"schema": 1, "version": arguments.version, "date": time.strftime("%Y-%m-%d", time.gmtime()), "run": run,
                  "passed": not failed, "checks": checks}
        arguments.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
