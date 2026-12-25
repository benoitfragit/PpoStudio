# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Linux release check. Run from a clone with the baseline tag and a local PPOTrial clone.

python3 tests/ppotrial_compat.py ../PPOTrial /tmp/new-check --baseline v1.3.0
Requires Git, tar, CMake >= 3.24, Ninja and the normal PPOTrial build dependencies.
Builds committed trees only: HEAD of the PPOTrial clone, or --trial-revision. It must build with both
versions, so with the public headers alone when the baseline is a 1.x. Keep the new work directory for logs and reproductions.
Use --prepare-only to verify fixture extraction without building or running models.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

# Project, suite, completed episodes, historical training update (if resumed).
CASES = {
    "BluePatrol": ("BlueDefense", "validation", 8, 5250),
    "T6": ("FlightControl3D", "validation", 20, 870),
    "PC7": ("FlightControl3D", "validation", 20, None),
    "RLMission": ("Airspace", "campaign", 100, None),
    "RLSNA": ("Airspace", "campaign", 100, None),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, check=True)


def extract(repo, revision, dest):
    sha = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--verify", revision + "^{commit}"], text=True
    ).strip()
    dest.mkdir()
    archive = dest.with_suffix(".tar")
    run("git", "-C", repo, "archive", "-o", archive, sha)
    run("tar", "-xf", archive, "-C", dest)
    archive.unlink()
    return sha


def consumer(root, trial, *options):
    build = root / "build"
    run("cmake", "-S", trial, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DPPO_BUILD_DESKTOP=OFF", "-DPPO_BUILD_CLOUDBREAK=OFF", "-DPPO_BUILD_WORLD=ON",
        "-DPPO_BUILD_FLIGHT_CONTROL=ON", "-DPPO_BUILD_CORE_TESTS=ON",
        "-DPPO_BUILD_CHECKPOINT_TESTS=ON", *options)
    run("cmake", "--build", build, "--target", "PPOKitPublishedModelsTests")
    tests = ["ctest", "--test-dir", build, "-C", "Release", "-R",
             "^PPOKitPublishedModels_(" + "|".join(CASES) + ")$"]
    run(*tests, "-N")
    result = root / "tests.xml"
    run(*tests, "--output-on-failure", "--no-tests=error", "--output-junit", result)
    expected = {"PPOKitPublishedModels_" + name for name in CASES} | {"PPOTrial_install_projects"}
    cases = ET.parse(result).findall(".//testcase")
    require({c.get("name") for c in cases} == expected and
            all(c.get("status") == "run" and not c.findall("skipped") for c in cases),
            f"Incomplete published model tests in {result}")
    return build


def checkpoint(path, update):
    with path.open("rb") as stream:
        header = json.loads(stream.readline())
        payload = stream.read()
    require(header["updates"] == update and payload, f"Invalid resumed checkpoint {path}")
    header.pop("created", None)
    return header, hashlib.sha256(payload).hexdigest()


def exercise(trial, programs):
    results = {}
    cli = programs / "ppokit-run"
    graph = programs / "ppokit_graph_network.so"
    for name, (example, suite, count, update) in CASES.items():
        project = trial / "Examples" / example / "projects" / name
        require(digest(project / graph.name) == digest(graph), f"Wrong graph in {project}")
        config = json.loads((project / "project.json").read_text())
        folder = project / config["checkpoints"].get("root", "checkpoints")
        policy = folder / "best/policy.ppokit"
        report = folder / f"evaluation_{suite}.json"
        replay = report.with_suffix(".ppkr")
        for path in (report, replay):
            path.unlink(missing_ok=True)
        run(cli, "eval", "--project", project, "--best", "--suite", suite, "--replay")
        data = json.loads(report.read_text())
        require(Path(data.pop("policy_file")).resolve() == policy.resolve() and
                data["policy_sha256"] == digest(policy), f"Wrong BEST for {name}")
        require(len(data["episodes"]) == count and replay.stat().st_size > 0,
                f"Incomplete evaluation for {name}")
        results[name] = (data, digest(replay))
        if update is not None:
            latest = folder / "latest"
            checkpoint(latest / "training.ppokit", update)
            if name == "T6":
                # Keep the environment seed deterministic on both disposable copies.
                scenario = project / "scenario.json"
                settings = json.loads(scenario.read_text())
                require(settings["training"]["randomizeEnvironmentSeed"] is True, "Unexpected T6 profile")
                settings["training"]["randomizeEnvironmentSeed"] = False
                scenario.write_text(json.dumps(settings, indent=2))
            run(cli, "train", "--project", project, "--resume", "--updates", "1", "--threads", "1")
            for kind in ("policy", "training"):
                results[name + "/" + kind] = checkpoint(latest / (kind + ".ppokit"), update + 1)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--baseline", default="v1.3.0")
    parser.add_argument("--trial-revision", default="HEAD")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    repo = Path(__file__).resolve().parents[1]
    fixtures = work / "fixtures"
    print("PPOTrial", extract(args.trial.resolve(), args.trial_revision, fixtures), flush=True)
    hashes = {str(p.relative_to(fixtures)): digest(p) for p in fixtures.rglob("*.ppokit")}
    require(len(hashes) == 23, "Unexpected PPOTrial fixture set")
    for name, (example, suite, _, update) in CASES.items():
        project = fixtures / "Examples" / example / "projects" / name
        config = json.loads((project / "project.json").read_text())
        folder = project / config["checkpoints"].get("root", "checkpoints")
        manifest = json.loads((folder / "best" / (suite + ".json")).read_text())
        require(digest(folder / "best/policy.ppokit") == manifest["sha256"], f"Invalid BEST for {name}")
        if update is not None:
            checkpoint(folder / "latest/training.ppokit", update)
    (work / "fixtures.json").write_text(json.dumps(hashes, indent=2))
    revisions = {}
    for label, ref in [("baseline", args.baseline), ("candidate", "HEAD")]:
        root = work / label
        root.mkdir()
        revisions[label] = extract(repo, ref, root / "studio")
    require(revisions["baseline"] != revisions["candidate"], "Identical revisions")
    print(revisions, flush=True)
    if args.prepare_only:
        print("Prepared only, compatibility untested")
        return

    runs = []
    for label, sha in revisions.items():
        root = work / label
        trial = shutil.copytree(fixtures, root / "trial")
        build = consumer(root, trial, f"-DPPO_PPOSTUDIO_SOURCE_REF={sha}",
                         f"-DFETCHCONTENT_SOURCE_DIR_PPOSTUDIO={root / 'studio'}")
        sdk = build / "_deps/ppostudio_source-build"
        run("cmake", "--build", build, "--target", "ppokit-run")
        runs.append(exercise(trial, sdk))
        if label == "candidate":
            prefix = work / "prefix"
            run("cmake", "--build", build, "--target", "_deps/ppostudio_source-build/all")
            run("cmake", "--install", sdk, "--prefix", prefix)
            installed = work / "installed"
            installed.mkdir()
            consumer(installed, shutil.copytree(fixtures, installed / "trial"),
                     "-DPPO_PPOSTUDIO_SOURCE_REF=", f"-DPPO_PPOSTUDIO_DIR={prefix}")
    for key in runs[0]:
        require(runs[0][key] == runs[1][key], f"Compatibility mismatch: {key}")
    print("Matched five BEST reports and replays and two resumed checkpoint pairs")


if __name__ == "__main__":
    main()
