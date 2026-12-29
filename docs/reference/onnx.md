# Exchange a policy with ONNX

[Documentation](../README.md) › Reference

## From Studio

1. Save your project. Open **Evaluation → Export ONNX** and choose **LATEST**, **BEST** or **Policy file**.
   BEST uses the first suite with a best agent in file name order. Select a policy snapshot to pick a specific update.
2. Select **Check compatibility**. Studio runs the same command as the terminal on the saved files.
   **Cancel** or Escape discards the temporary result. **Save file** publishes the checked model.
   **Copy file path** and **Open folder** help you find it. The default is `export/agent.onnx`.
3. To bring it back, choose **Evaluation → Import ONNX** and **Use last export** in the same window.
   For another file, enter the path relative to the project or paste an
   absolute path. Windows also has a file picker. Choose **Check compatibility**, review the message, then
   **Save file**. The default is `import/agent.ppokit`.
4. **Use for Play** selects the new file in this window for a standard `ppokit-run play` project.
   Press **Play** when ready. To switch back, choose **Launch settings → Show advanced settings → Play with → Project default**.
   Choose **Evaluate with → Custom file** to test a policy against a suite.

Both directions require a new name outside the project's checkpoint storage, on a volume supporting hard
links such as NTFS or ext4. If a name is taken, choose **Edit** and change it. If training is saving a new
generation, retry with a stable snapshot. Existing files are never replaced. Conversion needs no GPU,
Python installation or ONNX runtime.

## From the command line

Run in the project folder for this example.

```sh
ppokit-run export-onnx --project . --model LATEST --output export/agent.onnx
ppokit-run import-onnx --project . --input export/agent.onnx --output import/agent.ppokit
ppokit-run play --project . --policy import/agent.ppokit --episodes 1
```

- `--input` and `--output` are relative to the current directory unless absolute. The output extension
  is added when omitted. Each input and output file is limited to 128 MiB.
- Export accepts `--model BEST`, `--model LATEST` or `--policy FILE`, relative to the project. Without any
  of these the CLI tries BEST first, then LATEST. The Studio selector starts on LATEST.
- Use `policy.ppokit` for inference. Keep the training checkpoint for resuming. The critic, optimizer and
  training random state stay in the project. The existing [C99 export](export-c99.md) remains available.

## Run the exported model

Each ONNX file contains a standard graph (IR 8, opset 17) with built-in actor blocks. Custom component blocks
in the actor cannot be translated. The original project may still need its component libraries to read
`network.json`. A team uses the shared actor once per active agent.

| Tensor | Direction | float32 shape | Meaning |
|---|---|---|---|
| `observation` | in | [1, N] | Raw features in task order, including presence flags and action masks. The graph applies normalization. |
| `memory` | in, recurrent only | [1, H] | Zero at episode start, separate per agent. Concatenate GRU hidden states and LSTM hidden then cell states in graph order. |
| `action` | out | [1, M] | Commands in task order, after activity, mask, clipping and tanh mapping. Categories are zero-based. |
| `next_memory` | out, recurrent only | [1, H] | Feed back as memory for this agent's next decision. Reset on a new episode or agent. |
| `status` | out | [1, 1] | 0 for success, 1 for invalid inputs such as an empty active mask, 2 for a non-finite head. |

Use the action only when status is zero. On refusal the actor returns neutral commands and keeps the previous
memory. Check that the selected runtime supports the graph's operators and types, including double precision
for observation normalization and some masks. Compare representative decisions on your target. The order of
reductions and implementations of math functions can change a last bit or flip a choice near a tie.

## What import accepts

**Unmodified PPOStudio exports.** The file also holds the exact UTF-8 policy in `ppokit.policy.v1` metadata and
its SHA-256 in `ppokit.policy.sha256`. The policy includes the original header, weights, distribution parameters
and observation statistics. This increases the file size. Share an export only if you intend to share the policy.
PPOStudio checks the digest and native task and network identity, loads the policy, rebuilds its graph and compares
the serialized graph bytes. A changed graph, missing metadata or mismatched project is refused. Keep an
untouched copy before optimizing the model for deployment.

**External ONNX models.** Start with a saved, matching single-agent project. A trained checkpoint is optional.
The importer checks the following profile and creates a fresh inference policy at update zero.

- Use a single standard ONNX opset from 11 through 29, IR 4 through 14. Export one float32 input and output
  shaped `[batch, features]`, with batch 1 or a symbolic batch. Store the finite float32 weights in the file.
- Feed every vector observation once in task order, concatenated when there are several groups.
  Use raw observations without project normalization, action masks or conditional actions.
- Match the project's dense or MLP chain. Use `Gemm` with unit alpha and beta, transA 0 and transB 0 or 1,
  or `MatMul`. A bias can be a constant vector or row, supplied to Gemm or added with `Add`.
  Supported activations are Identity, Tanh, Relu, Elu, LeakyRelu and Sigmoid with their default slopes.
- End on the raw outputs of one head. Gaussian means precede any project clipping. The project supplies
  `initial_log_std`. State-dependent deviations and tanh action mapping are unsupported for external imports.
  For categorical or Bernoulli actions supply logits, without a final softmax or sigmoid. Match their order
  and the meaning of every feature to your task. A shape check cannot infer names or physical units.

Other graph structures, custom domains, external tensor files and quantized weights are refused. Conversion
never runs foreign operators. For an incompatible model, export only the dense actor with the preprocessing
and action selection removed, or choose the matching project.

## Verification

With tests enabled, run `ctest --test-dir build -R 'PPOKit(PolicyExport|Onnx|StudioDemo|StudioEvaluation)' --output-on-failure`.
The native tests use a third-party wire fixture and compare round trips for PPO and MAPPO. When the test
interpreter already has numpy, onnx and onnxruntime, CMake also registers `PPOKitOnnxParity`. It checks each
export with the ONNX checker and compares CPU decisions to the native library on fixed inputs with absolute and
relative tolerances of 1e-5. The same test exercises resets and invalid inputs. These packages are test tools only.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
