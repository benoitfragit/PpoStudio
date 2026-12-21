#!/usr/bin/env python3
"""Write a synthetic, untrained tie-score model for the opt-in Pong example."""

import json


def zeros(rows, columns):
    return [[0.0] * columns for _ in range(rows)]


if __name__ == "__main__":
    print(json.dumps({
        "schema": "ps15j.binary-mlp/1",
        "protocol_sha256": "0" * 64,  # Synthetic metadata; not a provenance claim.
        "fit_elapsed_s": 0.0,
        "epochs": 1,
        "feature_order": ["ball_x", "ball_y", "ball_vx", "ball_vy", "paddle_x"],
        "action_labels": [0, 2],
        "mean": [0.0] * 5,
        "std": [1.0] * 5,
        "weights": [zeros(5, 32), zeros(32, 32), zeros(32, 1)],
        "bias": [[0.0] * 32, [0.0] * 32, [0.0]],
        "majority_action": 0,
        "train_counts": [1, 0, 1],  # Synthetic metadata; no training was performed.
    }))
