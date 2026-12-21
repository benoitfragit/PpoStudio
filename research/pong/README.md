# Evaluate a two-action imitation model

This standalone, headless example is disabled by default. It runs only the bundled Pong
simulation and PPOKit's float32 graph. It does not change `ppokit-run`, the regular Pong
policy, or Studio. No weights are included. Supply an experimental `ps15j.binary-mlp/1`
model with five Pong inputs, two 32-unit tanh layers and a scalar output. It chooses Left
(0) below zero, Right (2) at or above zero, and never chooses Stay. This is not a PPOKit
checkpoint or an importer for other policy formats.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPPOSTUDIO_BUILD_DESKTOP=OFF \
  -DPPOSTUDIO_BUILD_GAMES=ON -DPPOSTUDIO_BUILD_PONG_IMITATION_EXAMPLE=ON
cmake --build build --target ppokit-pong-imitation
./build/research/pong/ppokit-pong-imitation \
  --project /path/to/installed/share/PPOStudio/examples/pong \
  --model /path/to/experimental-pong-model.json --first-seed 92001 --episodes 8
```

The executable prints an evaluation report to stdout without writing to the project.
It expects the trusted bundled environment library beside `task.json`; if using an
uninstalled build, build `pong_environment` and pass its file with `--environment`.
Use only a trusted built or shipped library, since loading it executes native code.
The task layout check is not a signature, and the model's `protocol_sha256` is only
metadata, not a certificate. Only the original frozen model was tested for policy parity.
Use `--speed` to evaluate a fixed speed in `[0.015, 0.035]` (otherwise the environment
uses its normal default). A valid evaluation exits successfully even if there are no
wins. Results are not a guarantee of matching double-precision decisions near zero.

For a no-weights smoke check, run `python3 research/pong/tests/make_imitation_smoke_model.py
> /tmp/pong-imitation-smoke.json` from the repository root and use that file as `--model`.
Every score is exactly zero, so every decision should be Right. This checks the runner,
not learning quality. Python is only needed to generate that optional test input.

## Record one imitation episode

Add `--replay-dir NEW_DIR` to the optional runner for a single episode (`--episodes 1`,
the default). Use a new directory outside the Pong project under an existing, canonical
parent directory, on a filesystem that supports hard links. An existing destination
(including a link) is refused, not reused. The final filename is published without
replacement only after the temporary recording is closed and reread successfully.
The runner writes only `NEW_DIR/pong.ppkr`: the three standard Pong world ports, an
initial frame, and one frame per step including the last. The evaluation JSON on stdout
is unchanged. Without this option it does not collect world frames or create a file.

```sh
./build/research/pong/ppokit-pong-imitation \
  --project /path/to/installed/share/PPOStudio/examples/pong \
  --model /path/to/experimental-pong-model.json --first-seed 92006 \
  --replay-dir /path/to/new-pong-replay
```

From the installed Pong project directory, open the recording with the installed viewer:

```sh
ppokit-viewer --view pong_visualiser --replay /path/to/new-pong-replay/pong.ppkr
```

This records the simulated world, not a Decision X-ray or action log. As with other
Pong replays, different policies can start from the same seed and take different
trajectories even when the final score agrees.
