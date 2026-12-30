#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Uses the download packages as someone who just got them, without the sources of PPOStudio.

  python3 try_package.py ARCHIVE... [--window]

Each archive is unpacked in a folder whose name holds a space. The runtime trains Pong to a passing evaluation, plays it
and exports it, then helps itself as another computer would (tests/computers_check.py, on 127.0.0.1). The SDK also makes a new game with ppokit-new, builds it with the very lines it prints, trains it, then
builds the Lander example. With --window, the Studio must stay open for ten seconds (a display is needed).
"""

import argparse
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

WINDOWS = platform.system() == "Windows"


def run(command, folder, shell=False):
    print(f"+ {command if shell else ' '.join(map(str, command))}", flush=True)
    if shell and WINDOWS:
        command, shell = ["powershell", "-NoProfile", "-Command", f"{command}; exit $LASTEXITCODE"], False
    done = subprocess.run(command, cwd=folder, shell=shell, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=900)
    text = done.stdout + done.stderr
    if done.returncode:
        raise SystemExit(f"{text}\nfailed ({done.returncode})")
    print("\n".join(text.splitlines()[-4:]), flush=True)
    return text


def unpack(archive, where):
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as package:
            package.extractall(where)
    else:
        with tarfile.open(archive) as package:
            package.extractall(where)
    folders = list(where.iterdir())
    if len(folders) != 1 or not archive.name.startswith(folders[0].name):
        raise SystemExit(f"{archive.name} must hold one folder of its name, not {folders}")
    return folders[0]


def check_inventory(folder, version):
    """sbom.spdx.json: SPDX 2.3, about this package, each component with what the NTIA asks for."""
    document = json.loads((folder / "share" / "doc" / "PPOStudio" / "sbom.spdx.json").read_text(encoding="utf-8"))
    packages = {package["SPDXID"]: package for package in document["packages"]}
    about = [link["relatedSpdxElement"] for link in document["relationships"] if link["relationshipType"] == "DESCRIBES"]
    if document["spdxVersion"] != "SPDX-2.3" or len(about) != 1 or packages[about[0]]["versionInfo"] != version:
        raise SystemExit("sbom.spdx.json does not describe this package")
    linked = {end for link in document["relationships"] for end in (link["spdxElementId"], link["relatedSpdxElement"])}
    for identity, package in packages.items():
        if identity not in linked or not all(package.get(key) for key in ("name", "versionInfo", "supplier", "licenseDeclared")):
            raise SystemExit(f"sbom.spdx.json: {package.get('name', identity)} is incomplete")
    print(f"sbom.spdx.json: {len(packages)} components", flush=True)


def try_runtime(folder, work, window):
    end = ".exe" if WINDOWS else ""
    programs = {name: folder / "bin" / f"ppokit-{name}{end}" for name in ("run", "studio", "viewer", "worker")}
    for name in ("run", "viewer", "worker"):
        run([programs[name], "--help"], work)
    examples = folder / "share" / "PPOStudio" / "examples"
    pong = work / "my pong"
    shutil.copytree(examples / "pong", pong)
    run([programs["studio"], "--check", pong / "task.json", pong / "network.json"], work)
    run([programs["run"], "train", "--project", pong, "--updates", "1000", "--until-passed", "pong_validation"], work)
    run([programs["run"], "eval", "--project", pong, "--suite", "pong_confirmation", "--replay"], work)
    run([programs["run"], "play", "--project", pong, "--episodes", "2"], work)
    run([programs["run"], "export", "--project", pong, "--output", work / "agent" / "pong_policy.h"], work)
    model = work / "agent" / "pong.onnx"
    restored = work / "agent" / "restored.ppokit"
    run([programs["run"], "export-onnx", "--project", pong, "--model", "LATEST", "--output", model], work)
    run([programs["run"], "import-onnx", "--project", pong, "--input", model, "--output", restored], work)
    if restored.read_bytes() != (pong / "checkpoints" / "policy.ppokit").read_bytes():
        raise SystemExit("ONNX round trip changed the policy")
    run([programs["run"], "play", "--project", pong, "--policy", restored, "--episodes", "1"], work)
    # The worker and what tries it, with a folder of settings of their own.
    run([sys.executable, pathlib.Path(__file__).resolve().parent.parent / "tests" / "computers_check.py", programs["run"], programs["worker"]], work)
    if window:
        try:
            done = subprocess.run([programs["studio"], pong], cwd=work, timeout=10, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            print("the Studio stays open")
        else:
            raise SystemExit(f"the Studio closed at once ({done.returncode}):\n{done.stdout}{done.stderr}")


def try_sdk(folder, work):
    programs = folder / "bin"
    end = ".exe" if WINDOWS else ""
    for template in ("reach", "pong"):
        printed = run([programs / f"ppokit-new{end}", f"my_{template}", "--template", template], work)
        lines = [line.strip() for line in printed.splitlines() if re.match(r" +(cd|cmake) ", line)]
        if len(lines) != 3:
            raise SystemExit(f"three lines to copy expected:\n{printed}")
        for line in lines[1:]:
            run(line, work / f"my_{template}", shell=True)
        run([programs / f"ppokit-run{end}", "train", "--project", work / f"my_{template}", "--updates", "20"], work)
    lander = work / "lander"
    shutil.copytree(folder / "share" / "PPOStudio" / "examples" / "lander", lander)
    # The lines of its README.md, with the folder of this SDK.
    lines = re.findall(r"^(cmake .*)$", (lander / "README.md").read_text(encoding="utf-8"), re.M)
    if len(lines) != 2:
        raise SystemExit(f"two lines to build the Lander expected, not {lines}")
    for line in lines:
        run(re.sub(r'(-DCMAKE_PREFIX_PATH=)("[^"]*"|<[^>]*>|\S+)', lambda found: f'{found.group(1)}"{folder.as_posix()}"', line), lander, shell=True)
    run([programs / f"ppokit-run{end}", "train", "--project", lander, "--updates", "5"], work)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archives", nargs="+", type=pathlib.Path)
    parser.add_argument("--window", action="store_true")
    arguments = parser.parse_args()
    for archive in arguments.archives:
        entry = json.loads(pathlib.Path(f"{archive}.json").read_text(encoding="utf-8"))
        if hashlib.sha256(archive.read_bytes()).hexdigest() != entry["sha256"] or archive.stat().st_size != entry["size"]:
            raise SystemExit(f"{archive.name} is not the file of its catalog entry")
        print(f"== {archive.name}", flush=True)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) if sys.version_info >= (3, 10) else tempfile.TemporaryDirectory() as temporary:
            work = pathlib.Path(temporary).resolve() / "a folder"
            (work / "installed").mkdir(parents=True)
            folder = unpack(archive.resolve(), work / "installed")
            check_inventory(folder, entry["version"])
            if entry["product"] == "runtime":
                try_runtime(folder, work, arguments.window)
            else:
                try_sdk(folder, work)
        print(f"OK {archive.name}", flush=True)


if __name__ == "__main__":
    os.environ.pop("CMAKE_PREFIX_PATH", None)
    main()
