# PPOStudio contributor contract

Applies to the entire repository. Read the [compatibility promise](https://benoitfragit.github.io/ppostudio-production/manual.html?page=reference/compatibility),
the affected guide, implementation, callers and tests before editing.

## Work in small, reviewable steps

- Record task ID, branch, base SHA, scope, exclusions, acceptance criteria and rollback.
  Work on a dedicated branch. Preserve unrelated edits. Keep audits read-only.
  Separate fixes, refactoring, measurement, optimisation, UX and new features.
- Assign one owner per change. Give specialists only the relevant paths, invariants
  and evidence. Share build results. The author reviews the diff after each task.
  An independent reviewer must challenge the assumptions and check the final diff.
  For numerical, compatibility or persistence changes, include a second independent
  review of the affected contract. Report any missing review as pending.
- Reproduce findings before editing. Fix the smallest confirmed cause, rerun affected
  checks and review the delta. After two failed iterations, revisit the hypothesis
  and reduce the reproducer. Never weaken a test to end the loop.

## Evidence before conclusions

- A confirmed defect needs the exact revision, file and symbol, reachable input,
  violated contract, expected and actual result, impact and a reproducer or a
  complete static proof. Check callers, masks, guards and alternative explanations.
  Give an independent reviewer enough information to try to disprove it.
- Label unverified risks, coverage gaps and inconclusive results separately.
  A suspicious metric or a single training run cannot establish causation.
  Prioritise confirmed findings by impact and state which paths remain unexamined.
- For algorithm changes, cite the primary paper and relevant current reference
  implementation with version, equation and conventions. Explain deviations.
  Compare against an independent small numerical oracle. Check gradients away
  from clipping boundaries and test boundary behaviour separately.
- For learning claims, define the metric, comparison budget, evaluation protocol
  and acceptance criterion in advance. Use paired independent training seeds,
  held-out evaluation seeds, effect sizes and uncertainty. Separate training
  variability from episode variability. Isolate changes by ablation.

## Compatibility is a release gate

- Preserve downstream PPOTrial models without changing consumer code or retraining.
  Preserve FetchContent and installed SDK use via exported CMake targets.
  Default to internal changes.
  Require a specific acceptance criterion for changes to public headers, ABI,
  CMake exports, CLI or formats. Prefer additive changes with legacy defaults.
  Document the need, migration and rollback. An ABI bump may require rebuilding
  unchanged consumer sources. It must preserve access to existing models.
  Version ABI and schema changes. Reject incompatible input before mutating state.
- For affected paths, test an unchanged downstream consumer and representative
  existing PPO and MAPPO checkpoints on copies. Record fixture provenance and
  hashes. Compare load, deterministic inference, replay and resumed updates
  against the pinned baseline as applicable. Never regenerate expected values
  to hide drift. Missing required downstream fixtures block compatibility sign-off.
- Compare legacy CPU checkpoint bytes, journals and replays bit for bit between
  baseline and candidate using the same machine, toolchain, flags, seed and workload.
  Within each build also verify invariance across supported thread counts and
  internal batch sizes. Hold algorithmic minibatches fixed. Test old configurations
  with new keys absent.
- Keep acceleration optional. CPU-only build and execution must work without
  GPU SDKs or drivers. Test unavailable devices, unsupported operators and
  explicit user choice. Document tolerances per backend before comparisons.
  Preserve CPU checkpoint readability. Never silently change backend mid-update.

## C++17 and runtime safety

- Use explicit ownership, RAII, const correctness, descriptive names and narrow
  interfaces. Prefer composition and existing abstractions. Keep implementation
  details in source files where possible. Avoid unrelated formatting and new
  dependencies. No exception may cross a C ABI boundary.
- Separate simulation, learning, storage and presentation. Reuse shared logic
  across GUI and CLI. Keep algorithm-specific behaviour behind its contract.
  Validate sizes, overflow, shapes, masks and finite values at boundaries.
- Preserve allocation-free paths. Reuse buffers and avoid redundant copies,
  synchronisation and logging in hot loops. Check lifetimes and cancellation
  across threads. Publish consistent snapshots. Test failure and rollback,
  including optimiser state, counters, RNG and normalisation where affected.
- Preserve the existing visual identity. Capture the running baseline before
  UI changes and compare the same flows, window sizes and DPI afterwards.
  Reuse controls, keep advanced options discoverable and avoid clutter.
  Check keyboard access, errors, cancellation, recovery and responsiveness
  under load. Keep destructive changes explicit and experiments isolated.

## CMake: one CMakeLists.txt per folder

The test PPOKitCMakeRules (tests/cmake_rules.py) checks the first list. Change a rule here and there together.

- A folder that holds sources holds a CMakeLists.txt, which builds these sources and no others, each named, without a GLOB.
  The folder above only calls add_subdirectory: it never builds the sources of its subfolders.
- Set options on a target, never on a folder: no include_directories, link_libraries, add_definitions, add_compile_options
  nor CMAKE_CXX_FLAGS. What is for the whole build is in cmake/ (CompilerOptions, Coverage, Package, Warnings), nowhere else.
- Link a library by its namespaced name (PPOKit::, PPOStudio::) when it has one: a wrong one stops the configuration.
  Its headers come with it: no include path starts from PROJECT_SOURCE_DIR or climbs with "..".
- Declare tests with ppokit_add_test or ppokit_add_command_test (tests/cmake/TestSupport.cmake), which give them a label and
  a time limit, in the tests folder of their product.
- PPOStudio can be inside another project: use PROJECT_SOURCE_DIR, not CMAKE_SOURCE_DIR, and never FORCE a cache variable.

The review checks the others:

- A folder declares one library, or a program with the library that it wraps. Several DLLs or test doubles of one kind may
  share a folder. When several folders include each other, they are one library: one CMakeLists.txt declares it, and each folder
  adds its own files with target_sources.
- Say who needs whom with target_link_libraries, which also orders the build. PUBLIC when a header shows it, PRIVATE
  otherwise. Keep add_dependencies for what no link names: a DLL loaded while running, a program started, a generated file.
  A test names them in DEPENDS. Our code shared by two programs is a library, never compiled twice.
- Pin a dependency by the SHA-256 of an archive or by a full commit, never by a tag. CMake 3.21 must be enough: read the version
  that brought a command before using it.
- After a change of structure, compare the names of the tests, the files installed and the results of the same trainings before
  and after. Also configure without the desktop, without the games, without Distributed and as a package.

## Proportionate verification

- For documentation, check links, commands and diff. Skip compilation.
  For code, reuse the configured build with PPOSTUDIO_BUILD_TESTS=ON.
  Discover tests with ctest -N, build affected targets incrementally and run
  matching tests with --output-on-failure. Verify a nonzero test count.
  Expand at integration milestones or when shared contracts change.
  The format, clang-tidy and the coverage inform and never block: docs/reference/code-checks.md.
- Add a failing regression case before a fix and verify it passes afterwards.
  Exercise normal, invalid and boundary inputs. For relevant RL paths check
  termination versus truncation, bootstrap, padding, inactive agents, recurrent
  resets, shared gradients, KL rejection and non-finite updates.
- For performance-sensitive work use Release, identical workloads and hardware,
  warm-up and repeated paired measurements. Record CPU/GPU, compiler, flags,
  threads, seeds, sample count, median and spread. Use ppokit-run bench where
  applicable. Separate collection, updates, inference, memory and transfers.
  Report end-to-end effects. Investigate regressions and repeat noisy results
  before claiming a gain. Keep long training out of routine build loops.
- Before handoff inspect the complete diff, run git diff --check, synchronise
  affected documentation and record actual commands, results, skipped checks,
  residual risks, reviewed SHA and next action in the project tracker.
  Keep private records and model artefacts out of public commits. Do not mark
  a task complete with a failed or missing required check.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
