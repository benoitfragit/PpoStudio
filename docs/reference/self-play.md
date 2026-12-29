# Frozen opponents

[Documentation](../README.md) › Reference

Duel is a native example of a simultaneous three-move game with eight rounds per episode.
It also runs without an opponent policy, against the built-in rotating script.

```sh
ppokit-run train --project duel --competition competition.json --updates 12
ppokit-run train --project duel --competition competition.json --resume --updates 4
ppokit-run eval --project duel --opponent checkpoints/policy.ppokit
```

Start in the parent directory of a writable copy of the installed Duel example. The last line tests symmetry.
For a stable reference copy one frozen policy outside the rotating pool and use its path on every evaluation.
Read the opponent SHA-256 and wins, draws and losses in `checkpoints/match_qualification.json`.
Qualification without this option still runs against the usual game, on the suite's seeds.

## Contract

The extra environment symbol `ppokit_environment_match_v1` is optional. Include
`ppokit/environment/sdk.hpp`, then `ppokit/environment/opponent.h`, and export
`PPOKIT_OPPONENT(MyGame)` after `PPOKIT_ENVIRONMENT`. The two sides use the same observation
and action layout. The [example](../../examples/duel/environment.cpp) implements four synchronous calls.
A game receives the match seed and script before reset. For a learned opponent it writes the other
side's observations and per-slot availability before each simultaneous step, then copies the actions.
After termination or truncation it returns an explicit result from the learner's perspective
(1 for a win, 0 for a draw, −1 for a loss). No reward is interpreted as a result. The game must
honour these seeds and reset its own state. Inactive slots do not learn or retain recurrent history.
All buffers are borrowed for one call. Policy objects and their scratch space are unique to an environment.

## Scheduling and storage

In Launch settings open Self-play and opponents. Enable it for the next launch, edit the script
identifier, script probability, period in updates and capacity, then save. The choice to use
the file lasts for the session unless the project's training command includes `--competition competition.json`.
Open the same section to refresh the published scores or set the evaluation opponent.
A `ppokit.competition/1` plan defaults to a snapshot every 10 updates, at most eight retained
(1–64), a 0.2 scripted fraction and the script `default`. The native loader checks the game
and network before playback. No extension is needed for ordinary training.

As in [Bansal et al.](https://arxiv.org/abs/1710.03748), past policies supply opponents.
The baseline here samples uniformly among retained actors after the script draw.
Each snapshot admits the latest actor and evicts the one scoring highest for the learner
(wins plus half of draws divided by matches, 0.5 before any match, oldest first on ties).
An ongoing episode keeps the loaded actor even after retirement. The total includes retired opponents.
A run stores at most one loaded opponent per parallel environment. Frequent changes can be I/O bound.

The generation records the draw counter, settings and model contract, snapshot updates, SHA-256
digests and outcomes under `ppokit.matchmaking/1`. Reopening validates them. The runner publishes
at snapshot boundaries before retiring files. A fresh start archives the pool with the run.
Rollback uses the previous archived run with its original executable. A plan change requires a
fresh run. As in other runs, resuming starts new episodes. Unfinished games score nothing.
The same saved generation resumes deterministically for deterministic games. Equivalence with an
uninterrupted run is tested for Duel, whose episodes align with rollout boundaries. It is not
promised for games interrupted in the middle of an episode. Artifact creation timestamps vary.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
