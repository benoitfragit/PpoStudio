# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""The programs of an installed PPOStudio under bad conditions: killed, given damaged files or an altered model, run for long."""

import hashlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

SUITE = "pong_validation"
WORKERS = os.cpu_count() or 2


def call(command, seconds=60, **environment):
    done = subprocess.run([str(part) for part in command], stdin=subprocess.DEVNULL, capture_output=True, timeout=seconds,
                          env={**os.environ, **environment})
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


def new_project(install, folder):
    shutil.copytree(install.pong, folder)
    return folder


def train(install, project, *options, **environment):
    code, text = call([install.run, "train", "--project", project, *options], 300, **environment)
    if code:
        raise RuntimeError(f"train {' '.join(map(str, options))} failed ({code}): {text[-600:]}")


def updates(project):
    checkpoint = project / "checkpoints" / "latest.ppokit"
    if not checkpoint.is_file():
        return 0
    with checkpoint.open(encoding="utf-8") as file:
        return json.loads(file.readline())["updates"]


def reproducibility(install, work):
    """The same seed gives the same model to the last bit, with any number of threads and any instruction set."""
    runs = {"threads chosen by the program": ([], {}), "1 thread": (["--threads", "1"], {}), "4 threads": (["--threads", "4"], {}),
            "SSE2 only": ([], {"PPOKIT_SIMD": "baseline"})}

    def digest(name):
        options, environment = runs[name]
        project = new_project(install, work / name.replace(" ", "-"))
        train(install, project, "--updates", "40", *options, **environment)
        # The first line holds the date of the training.
        model = (project / "checkpoints" / "latest.ppokit").read_bytes().split(b"\n", 1)[1]
        return hashlib.sha256(model).hexdigest()

    digests = {name: digest(name) for name in runs}
    return {"runs": len(digests), "different": len(set(digests.values())) - 1}


def kills(install, work, starts):
    """Trainings killed at random moments while they save: the project always goes on from its last save."""
    project, draw = new_project(install, work / "killed"), random.Random(1)
    killed, damaged, last = 0, [], 0
    for _ in range(starts):
        process = subprocess.Popen([install.run, "train", "--project", str(project), "--updates", "100000", "--save-every", "1"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(draw.uniform(0.01, 0.35))
        if process.poll() is None:
            process.kill()
            killed += 1
        if process.wait() not in (0, -9):
            damaged.append(f"the program stopped by itself with code {process.returncode}")
        now = updates(project)
        if now < last:
            damaged.append(f"from update {last} back to {now}")
        last = now
        if now and call([install.artifact, "inspect", project / "checkpoints" / "latest.ppokit"])[0]:
            damaged.append(f"the model of update {now} cannot be read")
    train(install, project, "--updates", "1")
    if updates(project) <= last:
        damaged.append("the training did not go on")
    return {"kills": killed, "updates": last, "damaged": damaged}


NUMBER_OR_TEXT = re.compile(rb'-?\d[\d.eE+-]*|"[^"\n]*"|true|false')
EXTREMES = [b"-1", b"0", b"1e999", b"NaN", b"4294967296", b"18446744073709551615", b"-9223372036854775808", b"1e-400", b"null", b'""',
            b"[]", b"{}", b"true", b"2147483648", b"0.5"]


def damage(content, draw):
    """One to four accidents: a bit, a byte, a piece lost or repeated, a truncated file, an extreme or misplaced value."""
    content = bytearray(content)
    for _ in range(draw.choice([1, 1, 1, 2, 4])):
        size = len(content) or 1
        place, kind = draw.randrange(size), draw.randrange(8)
        if kind == 0 and content:
            content[place] ^= 1 << draw.randrange(8)
        elif kind == 1 and content:
            content[place] = draw.randrange(256)
        elif kind == 2:
            del content[place:place + draw.choice([1, 2, 8, 64, size])]
        elif kind == 3:
            start = draw.randrange(size)
            content[place:place] = content[start:start + draw.choice([1, 8, 64, 512])]
        elif kind == 4:
            del content[place:]
        else:
            values = list(NUMBER_OR_TEXT.finditer(bytes(content[:200000])))
            if values:
                value = draw.choice(values)
                other = draw.choice(EXTREMES) if draw.random() < 0.6 else draw.choice(values).group()
                content[value.start():value.end()] = other
    return bytes(content)


def sound_projects(install, work):
    """A trained project with its evaluation, and one that copies that agent from its demonstrations."""
    trained = new_project(install, work / "trained")
    train(install, trained, "--updates", "5")
    code, text = call([install.run, "eval", "--project", trained, "--suite", SUITE, "--replay", "--xray"])
    if code not in (0, 3):
        raise RuntimeError(f"eval failed ({code}): {text[-600:]}")
    code, text = call([install.run, "demonstrate", "--project", trained, "--model", "LATEST", "--episodes", "4", "--name", "shown"])
    if code:
        raise RuntimeError(f"demonstrate failed ({code}): {text[-600:]}")
    copy = new_project(install, work / "copy")
    shutil.move(trained / "demonstrations", copy / "demonstrations")
    settings = {"schema": "ppokit.train/1", "algorithm": "imitation", "imitation": {"minibatch": 64, "gradient_steps": 20}}
    (copy / "training.json").write_text(json.dumps(settings), encoding="utf-8")
    train(install, copy, "--updates", "2")
    return {"trained": trained, "copy": copy}


def readers_of_a_copy(install, project):
    """The same as `readers`, for a project that learns from demonstrations."""
    run = install.run
    look = [run, "demonstrations", "--project", project]
    learn = [run, "train", "--project", project, "--updates", "1"]
    improve = [run, "improve", "--project", project, "--algorithm", "ppo"]
    return [
        ("demonstrations/shown.csv", look), ("demonstrations/shown.csv", [*learn, "--fresh"]), ("demonstrations/shown.json", look),
        ("demonstrations/shown.json", [*learn, "--fresh"]), ("training.json", learn), ("checkpoints/latest.ppokit", learn),
        ("training.json", improve), ("network.json", improve), ("checkpoints/policy.ppokit", improve)]


def readers(install, project):
    """Each file that a user can receive or edit, and a command that reads it."""
    run, artifact, saved = install.run, install.artifact, project / "checkpoints"
    evaluate = [run, "eval", "--project", project, "--suite", SUITE]
    learn = [run, "train", "--project", project, "--updates", "1"]
    policy, replay = saved / "policy.ppokit", saved / f"evaluation_{SUITE}.xray"
    return [
        ("task.json", evaluate), ("network.json", evaluate), ("eval/validation.json", evaluate), ("training.json", learn),
        ("curriculum.json", [*learn, "--fresh", "--curriculum", project / "curriculum.json"]),
        ("project.json", [run, "play", "--project", project, "--episodes", "1"]),
        ("network.json", [run, "export", "--project", project, "--output", project / "agent.h", "--policy", policy]),
        ("checkpoints/policy.ppokit", [*evaluate, "--policy", policy]), ("checkpoints/latest.ppokit", learn),
        ("checkpoints/latest.ppokit", [artifact, "check", saved / "latest.ppokit", project / "task.json", project / "network.json"]),
        ("checkpoints/generation.json", learn),
        ("checkpoints/metrics.jsonl", [run, "report", "--project", project, "--output", project / "report.html"]),
        ("checkpoints/metrics.jsonl", [run, "rewards", "--project", project]),
        (f"checkpoints/evaluation_{SUITE}.xray", [run, "xray-audit", "--project", project, "--policy", policy, "--xray-file", replay])]


def damaged_files(install, work, files):
    """Damaged files given to the commands that read them: a refusal is right, a crash or an endless run is not."""
    sound = sound_projects(install, work)

    def share(worker):
        draw, folder, bad = random.Random(1000 + worker), work / f"damaged-{worker}", []
        for kind in sound:
            shutil.copytree(sound[kind], folder / kind)

        def restore(kind, name, command):
            if command[1] in ("train", "improve"):
                shutil.rmtree(folder / kind)
                shutil.copytree(sound[kind], folder / kind)
            else:
                shutil.copyfile(sound[kind] / name, folder / kind / name)

        targets = [("trained", *target) for target in readers(install, folder / "trained")]
        targets += [("copy", *target) for target in readers_of_a_copy(install, folder / "copy")]
        # A command that refuses the sound files would refuse the damaged ones for the same reason, and prove nothing.
        for kind, name, command in targets if worker == 0 else []:
            code, text = call(command)
            if code not in (0, 3):
                raise RuntimeError(f"{command[1]} refuses a sound {name} ({code}): {text[-600:]}")
            restore(kind, name, command)
        for number in range(files // WORKERS + (worker < files % WORKERS)):
            kind, name, command = draw.choice(targets)
            project = folder / kind
            content = damage((sound[kind] / name).read_bytes(), draw)
            (project / name).write_bytes(content)
            try:
                code, text = call(command, 30)
            except subprocess.TimeoutExpired:
                code, text = None, "still running after 30 seconds"
            # Killed by a signal, or an exit code that no command documents.
            if code not in (0, 1, 2, 3, 4):
                kept = work / f"bad-{worker}-{number}-{pathlib.Path(name).name}"
                kept.write_bytes(content)
                bad.append(f"{command[1]} with {kept}: {code} {text[-200:]}")
            restore(kind, name, command)
        return bad

    with ThreadPoolExecutor(WORKERS) as pool:
        bad = [line for lines in pool.map(share, range(WORKERS)) for line in lines]
    return {"files": files, "crashes": bad}


def memory(install, work, seconds):
    """The memory of a training, once it is under way and at its end."""
    project = new_project(install, work / "long")
    process = subprocess.Popen([install.run, "train", "--project", str(project), "--updates", "10000000", "--threads", "1"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sizes = []
    try:
        for _ in range(seconds):
            time.sleep(1)
            status = pathlib.Path(f"/proc/{process.pid}/status").read_text()
            sizes.append(int(re.search(r"VmRSS:\s+(\d+)", status)[1]))
    finally:
        process.kill()
        process.wait()
    early, late = max(sizes[seconds // 4:seconds // 2]), max(sizes[-(seconds // 4):])
    return {"updates": updates(project), "early_kilobytes": early, "late_kilobytes": late}


def altered_model(install, work):
    """One digit of the saved model is changed: every command that uses it must refuse it."""
    project = new_project(install, work / "altered")
    train(install, project, "--updates", "2")
    saved = project / "checkpoints"
    sound = {name: (saved / name).read_bytes() for name in ("policy.ppokit", "latest.ppokit")}
    commands = {
        "train": ("latest.ppokit", ["train", "--updates", "1"]), "eval": ("policy.ppokit", ["eval", "--suite", SUITE, "--model", "LATEST"]),
        "play": ("policy.ppokit", ["play", "--episodes", "1", "--model", "LATEST"]),
        "export": ("policy.ppokit", ["export", "--output", project / "agent.h"])}
    accepted = []
    for command, (name, arguments) in commands.items():
        content = bytearray(sound[name])
        digit = max(content.rfind(b"%d" % value) for value in range(10))
        content[digit] = ord("1") if content[digit] != ord("1") else ord("2")
        (saved / name).write_bytes(content)
        code, text = call([install.run, arguments[0], "--project", project, *arguments[1:]])
        if code != 1 or "digest mismatch" not in text:
            accepted.append(command)
        (saved / name).write_bytes(sound[name])
    return {"commands": len(commands), "accepted": accepted}
