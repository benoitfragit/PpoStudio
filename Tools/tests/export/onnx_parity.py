# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Optional independent check of the native PPOKitPolicyExportTests fixtures."""
from pathlib import Path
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
    return len(rows)


if __name__ == "__main__":
    root = Path(tempfile.gettempdir()) / "ppokit_policy_export_tests"
    cases = ("reach", "pong", "gru", "squash", "blocks", "grids", "sets", "set_columns", "team",
             "blue_attention", "far")
    print(f"{sum(check(root / name) for name in cases)} decisions checked with ONNX Runtime {ort.__version__}")

    # Empty set with an extreme fill value overflows this actor's hidden layer.
    overflow = root / "overflow" / "actor.onnx"
    onnx.checker.check_model(str(overflow), full_check=True)
    model = ort.InferenceSession(str(overflow), providers=["CPUExecutionProvider"])
    action, status = model.run(["action", "status"], {"observation": np.zeros((1, 6), np.float32)})
    np.testing.assert_array_equal(status, [[2]])
    np.testing.assert_array_equal(action, [[0]])
