# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional independent check of the native PPOKitPolicyExportTests fixtures."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort


def check(directory):
    path = directory / "actor.onnx"
    onnx.checker.check_model(str(path), full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inputs = {x.name: x.shape for x in model.get_inputs()}
    outputs = {x.name: x.shape for x in model.get_outputs()}
    meta = model.get_modelmeta().custom_metadata_map
    observations = json.loads(meta["ppokit.observation.v1"])
    actions_info = json.loads(meta["ppokit.action.v1"])
    assert len(observations) == inputs["observation"][1]
    assert len(actions_info) == outputs["action"][1]
    if directory.name == "pong":
        assert observations == ["ball.ball_x", "ball.ball_y", "ball.ball_vx", "ball.ball_vy", "paddle.paddle_x"]
        assert actions_info == [{"name": "move.move", "head": "categorical", "range": [0, 2]}]
    if directory.name == "sets":
        assert observations[4:9] == [f"tracks[0].feature {i}" for i in range(4)] + ["tracks[1].feature 0"]
        assert [x["name"] for x in actions_info] == ["move.turn", "move.speed", "fire.fire"]
        assert actions_info[-1]["range"] == [0, 1]
    graph = onnx.load(path).graph.SerializeToString()
    assert graph in path.read_bytes()
    assert meta["ppokit.graph.sha256"] == hashlib.sha256(graph).hexdigest()
    assert int(meta["ppokit.graph.generator"]) > 0
    rows = np.fromfile(directory / "onnx_input.bin", np.float32).reshape(-1, inputs["observation"][1])
    expected = np.fromfile(directory / "onnx_action.bin", np.float32).reshape(len(rows), outputs["action"][1])
    episode = int((directory / "reset.txt").read_text())
    feeds, actions = {}, []
    for i, row in enumerate(rows):
        if "memory" in inputs and i % episode == 0:
            feeds["memory"] = np.zeros(inputs["memory"], np.float32)
        feeds["observation"] = row[None, :]
        result = dict(zip(outputs, model.run(None, feeds)))
        np.testing.assert_array_equal(result["status"], [[0]])
        actions.append(result["action"][0])
        if "memory" in feeds:
            feeds["memory"] = result["next_memory"]

    # Compare commands, including clipping. A one-category change always fails.
    error = np.max(np.abs(np.asarray(actions) - expected))
    print(f"{directory.name}: {len(rows)} decisions, max absolute error {error:.8g}", flush=True)
    np.testing.assert_allclose(actions, expected, rtol=1e-5, atol=1e-5, equal_nan=False)

    def rejected(row):
        feeds["observation"] = row[None, :]
        refused = dict(zip(outputs, model.run(None, feeds)))
        np.testing.assert_array_equal(refused["status"], [[1]])
        neutral = np.zeros(outputs["action"], np.float32)
        if directory.name == "range":
            neutral[0, 0] = 0.25
        if directory.name in ("squash", "blocks"):
            neutral[0, :2] = 0.25  # The two positive-only axes clamp to their lower bound.
        np.testing.assert_array_equal(refused["action"], neutral)
        if "memory" in feeds:
            np.testing.assert_array_equal(refused["next_memory"], feeds["memory"])

    invalid = rows[0].copy()
    invalid[0] = np.nan
    rejected(invalid)
    if directory.name == "blocks":
        invalid = rows[0].copy()
        invalid[6] = 4  # embedding index outside 0..3
        rejected(invalid)
        invalid = rows[0].copy()
        invalid[8:] = 0  # no allowed gear
        rejected(invalid)
    if directory.name == "range":
        for limits in ((250, 250), (350, 150), (0, 1e-3)):  # empty, reversed, too narrow for a float result
            invalid = rows[0].copy()
            invalid[1:] = (3e38 if limits[0] == 0 else 250), *limits
            rejected(invalid)
    if directory.name == "ranges":
        # Hostile rows: the library's refusals exactly, and its bits wherever it answers.
        rows = np.fromfile(directory / "onnx_rows.bin", np.float32).reshape(-1, 3)
        answers = np.fromfile(directory / "onnx_answers.bin", np.float32).reshape(len(rows), -1)
        played = [model.run(["status", "action"], {"observation": row[None, :]}) for row in rows]
        np.testing.assert_array_equal([status[0, 0] for status, _ in played], answers[:, 0])
        np.testing.assert_array_equal([action[0] for _, action in played], answers[:, 1:])
    return len(rows)


def check_guide(root):
    guide = (Path(__file__).resolve().parents[3] / "docs/reference/onnx.md").read_text(encoding="utf-8")
    examples = re.findall(r"```python\n(.*?)\n```", guide.split("## What import accepts")[0], re.S)
    assert len(examples) == 2, "expected the Pong and recurrent examples"
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work) / "export"
        folder.mkdir()
        for name, script in zip(("pong", "gru"), examples):
            (folder / "agent.onnx").write_bytes((root / name / "actor.onnx").read_bytes())
            subprocess.run([sys.executable, "-c", script], cwd=work, check=True)


if __name__ == "__main__":
    root = Path(tempfile.gettempdir()) / "ppokit_policy_export_tests"
    cases = ("reach", "pong", "gru", "squash", "blocks", "grids", "sets", "set_columns", "team",
             "blue_attention", "far", "range", "ranges", "team_range", "team_memory")
    print(f"{sum(check(root / name) for name in cases)} decisions checked with ONNX Runtime {ort.__version__}")

    check_guide(root)

    # Empty set with an extreme fill value overflows this actor's hidden layer.
    overflow = root / "overflow" / "actor.onnx"
    onnx.checker.check_model(str(overflow), full_check=True)
    model = ort.InferenceSession(str(overflow), providers=["CPUExecutionProvider"])
    action, status = model.run(["action", "status"], {"observation": np.zeros((1, 6), np.float32)})
    np.testing.assert_array_equal(status, [[2]])
    np.testing.assert_array_equal(action, [[0]])
