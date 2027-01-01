# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Linux release check. Run from a clone with the baseline tag and a local PPOTrial clone.

python3 tests/ppotrial_compat.py ../PPOTrial /tmp/new-check --baseline v2.0.1
Requires Git, tar, CMake >= 3.24, Ninja and the normal PPOTrial build dependencies.
Builds committed trees only: HEAD of the PPOTrial clone, or --trial-revision. Each version of PPOStudio is
built and installed, then PPOTrial builds with that installation, as it does with the published SDK.
Keep the new work directory for logs and reproductions.
Use --prepare-only to verify fixture extraction without building or running models.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

# Example, suite, completed episodes, update of the training state it publishes (None without one).
CASES = {
    "BluePatrol": ("BlueDefense", "validation", 8, 5250),
    "T6": ("FlightControl3D", "validation", 20, 870),
    "PC7": ("FlightControl3D", "validation", 20, None),
    "RLMission": ("Airspace", "campaign", 100, 120),
    "RLSNA": ("Airspace", "campaign", 100, 888),
    "Cloudbreak": ("Cloudbreak", "validation", 26, 1259),
    "CloudbreakPilot": ("Cloudbreak", "validation", 26, 1080),
}
# Its task declares no world to record.
WITHOUT_REPLAY = {"CloudbreakPilot"}
# Its curriculum is completed: a resumed training has nothing left to do with it.
WITHOUT_CURRICULUM = {"CloudbreakPilot"}
# Eval's exit code when a gate of the suite is not met. The report is compared all the same.
GATE_NOT_MET = 3


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args, accepted=(0,)):
    print("+", *args, flush=True)
    code = subprocess.run(args).returncode
    require(code in accepted, f"Exit code {code}: {' '.join(map(str, args))}")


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


def install(root):
    """Builds and installs the PPOStudio sources of root/studio."""
    build, prefix = root / "studio-build", root / "prefix"
    run("cmake", "-S", root / "studio", "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DPPOSTUDIO_BUILD_DESKTOP=OFF", "-DPPOSTUDIO_BUILD_TESTS=OFF")
    run("cmake", "--build", build)
    run("cmake", "--install", build, "--prefix", prefix)
    return prefix


def consumer(root, trial, studio):
    build = root / "build"
    run("cmake", "-S", trial, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        "-DPPO_BUILD_DESKTOP=OFF", "-DPPO_BUILD_CLOUDBREAK=ON", "-DPPO_BUILD_WORLD=ON",
        "-DPPO_BUILD_FLIGHT_CONTROL=ON", "-DPPO_BUILD_CORE_TESTS=ON",
        "-DPPO_BUILD_CHECKPOINT_TESTS=ON", f"-DPPO_PPOSTUDIO_DIR={studio}")
    # The network of Cloudbreak has layers of its visualiser.
    run("cmake", "--build", build, "--target", "PPOKitPublishedModelsTests", "cloudbreak_visualiser")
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


def checkpoint(path, update):
    with path.open("rb") as stream:
        header = json.loads(stream.readline())
        payload = stream.read()
    require(header["updates"] == update and payload, f"Invalid resumed checkpoint {path}")
    header.pop("created", None)
    return header, hashlib.sha256(payload).hexdigest()


def fixed_seed(project, config):
    """Keeps the environment seed of a FlightControl3D training the same on both disposable copies."""
    scenario = project / config["settings"]
    settings = json.loads(scenario.read_text())
    require(settings["training"]["randomizeEnvironmentSeed"] is True, f"Unexpected scenario in {project}")
    settings["training"]["randomizeEnvironmentSeed"] = False
    scenario.write_text(json.dumps(settings, indent=2))


def exercise(trial, programs):
    results = {}
    cli = programs / "ppokit-run"
    graph = programs / "ppokit_graph_network.so"
    for name, (example, suite, count, update) in CASES.items():
        project = trial / "Examples" / example / "projects" / name
        config = json.loads((project / "project.json").read_text())
        network = project / (config["libraries"]["network"] + graph.suffix)
        require(digest(network) == digest(graph), f"Wrong graph in {project}")
        folder = project / config["checkpoints"].get("root", "checkpoints")
        policy = folder / "best/policy.ppokit"
        report = folder / f"evaluation_{suite}.json"
        replay = report.with_suffix(".ppkr")
        for path in (report, replay):
            path.unlink(missing_ok=True)
        recorded = name not in WITHOUT_REPLAY
        run(cli, "eval", "--project", project, "--best", "--suite", suite, *(["--replay"] if recorded else []),
            accepted=(0, GATE_NOT_MET))
        data = json.loads(report.read_text())
        require(Path(data.pop("policy_file")).resolve() == policy.resolve() and
                data["policy_sha256"] == digest(policy), f"Wrong BEST for {name}")
        require(len(data["episodes"]) == count and (not recorded or replay.stat().st_size > 0),
                f"Incomplete evaluation for {name}")
        results[name] = (data, digest(replay) if recorded else None)
        if update is not None:
            latest = folder / "latest"
            checkpoint(latest / "training.ppokit", update)
            if example == "FlightControl3D":
                fixed_seed(project, config)
            run(cli, "train", "--project", project, "--resume", "--updates", "1", "--threads", "1",
                *(["--no-curriculum"] if name in WITHOUT_CURRICULUM else []))
            for kind in ("policy", "training"):
                results[name + "/" + kind] = checkpoint(latest / (kind + ".ppokit"), update + 1)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--baseline", default="v2.0.1")
    parser.add_argument("--trial-revision", default="HEAD")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir()
    repo = Path(__file__).resolve().parents[1]
    fixtures = work / "fixtures"
    print("PPOTrial", extract(args.trial.resolve(), args.trial_revision, fixtures), flush=True)
    hashes = {str(p.relative_to(fixtures)): digest(p) for p in fixtures.rglob("*.ppokit")}
    require(len(hashes) == 24, "Unexpected PPOTrial fixture set")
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
    for label in revisions:
        root = work / label
        trial = shutil.copytree(fixtures, root / "trial")
        studio = install(root)
        consumer(root, trial, studio)
        # PPOTrial_install_projects, among the tests just run, puts the projects and their libraries there.
        runs.append(exercise(root / "build/tests", studio / "bin"))
    for key in runs[0]:
        require(runs[0][key] == runs[1][key], f"Compatibility mismatch: {key}")
    resumed = sum(update is not None for *_, update in CASES.values())
    print(f"Matched {len(CASES)} BEST reports and {resumed} resumed checkpoint pairs")


if __name__ == "__main__":
    main()
