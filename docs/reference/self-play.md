# Frozen opponents

[Documentation](../README.md) › Reference

Duel is a native example of a simultaneous three-move game with eight rounds per episode.
It also runs without an opponent policy, against the built-in rotating script.

## First match in Studio

1. Copy the installed folder `share/PPOStudio/examples/duel` to a writable location.
   Open its `project.json` in Studio and select **Train**. Duel already has self-play enabled.
2. After 200 updates, select **Evaluate** with **Evaluation opponent** empty.
   Open **Evaluation > qualification**. The script cycles through three moves.
   The three seeds start it on different moves. To pass, the agent must win all
   three games. A draw, a loss or one lucky opening cannot qualify the agent.
3. Open **Launch settings**. The line **Training matches** shows wins,
   draws and losses from the learner's side over the whole run, including exploratory
   moves. Use **Refresh** beside **Training matches** to see a newer save while the panel is open.
   Use **Evaluate** to check the saved agent.
4. To play a previous agent, choose its policy under **Evaluation opponent**,
   select **Done**, then **Evaluate**. The **Fixed opponent** line shows the
   match separately. Clear the field to return to the rotating script.

With two deterministic policies the opening never varies. All three seeds replay
**one matchup**. Try several saved opponents, including early ones. A later policy
can beat one version and lose to an older one. To check symmetry, choose
`checkpoints/policy.ppokit` for both sides on a fresh Duel run. Expect three draws
and a missed qualification target because there were no wins.

## What the example trains against

Duel uses the `practice` script in about 75% of games. In two thirds of those it
rotates moves, and in one third it repeats a single move. Both patterns use the same
observation fields and scoring rules. In the other 25% of games the learner
plays frozen versions of itself. Duel saves one every eight updates and keeps up to
32, leaving room for the initial agent and all 25 snapshots of the first 200 updates.
The original `default` script always rotates. Qualification still uses that rotation.

The entropy coefficient of 0.05 encourages the agent to keep trying different moves
during training. An agent that always plays the same move can win one of the three
openings. Qualification uses deterministic moves and still requires all three wins.

**Already trained an older copy?** Keep it with its original settings to resume.
For the new training plan, open a fresh copy of the updated example including its
environment library. You can also retest an existing agent in a copy of the old
project. Under **Evaluation**, choose **qualification**, set three seeds from 27001
with one game each and require a win rate of at least 1. Save and evaluate again.

## Command line

Start in the parent directory of a fresh writable copy. Save a reference before
continuing training. The following commands use a POSIX shell.

```sh
ppokit-run train --project duel --competition competition.json --updates 4
cp duel/checkpoints/policy.ppokit duel/early.ppokit
ppokit-run train --project duel --competition competition.json --resume --updates 196
ppokit-run eval --project duel
ppokit-run eval --project duel --opponent early.ppokit
```

The first evaluation writes `checkpoints/evaluation_qualification.json`. The last
one writes the opponent SHA-256 and wins, draws and losses in
`checkpoints/match_qualification.json`. Exit code 3 means the evaluation completed
and the agent missed the target. Each new match replaces the previous match report.

## Contract

The extra environment symbol `ppokit_environment_match_v1` is optional. Include
`ppokit/environment/sdk.hpp`, then `ppokit/environment/opponent.h`, and export
`PPOKIT_OPPONENT(MyGame)` after `PPOKIT_ENVIRONMENT`. The two sides use the same observation
and action layout. The [example](../../examples/duel/environment.cpp) implements four synchronous calls.
A game receives the match seed and script before reset. When a new run may use a script,
the runner first calls `PPOKIT_MATCH_BEGIN` on a disposable instance. Reject an unknown
script there, before the previous run is archived. For a learned opponent the game writes the other
side's observations and per-slot availability before each simultaneous step, then copies the actions.
After termination or truncation it returns an explicit result from the learner's perspective
(1 for a win, 0 for a draw, −1 for a loss). No reward is interpreted as a result. The game must
honour these seeds and reset its own state. Inactive slots do not learn or retain recurrent history.
All buffers are borrowed for one call. Policy objects and their scratch space are unique to an environment.

## Scheduling and storage

**Launch settings** has a line **Self-play** when the game library exposes
the match interface or the training command in `project.json` includes `--competition`.
The checkbox **Train against frozen opponents**, the optional evaluation opponent
and the scores are visible immediately. Changing the checkbox affects this session
only. Reopening the project restores the choice from its training command.

Unfold **Self-play settings** to adjust how often to save an opponent, how many versions
to keep, the share of matches against a script and the script name. Use **?** beside a
control for help. After an edit, select **Save self-play settings** before training or
**Reload settings** to discard it. The folded line says when settings are not saved.
After changing a saved plan, select **From scratch** for the next run.

A `ppokit.competition/1` plan defaults to a snapshot every 10 updates, at most eight retained
(1–64), a 0.2 scripted fraction and the script `default`. The native loader checks the game
and network before playback. No extension is needed for ordinary training.

As in [Bansal et al.](https://arxiv.org/abs/1710.03748), past policies supply opponents.
The baseline here samples uniformly among retained actors after the script draw.
Each snapshot admits the latest actor and evicts the one scoring highest for the learner
(wins plus half of draws divided by matches, 0.5 before any match, oldest first on ties).
An ongoing episode keeps the loaded actor even after retirement. The total includes retired opponents.
A run keeps one opponent open per parallel environment and, on each computer that plays, those it met
last, as many as the pool holds and about 256 MiB at most: meeting one of them again reads no file.

The generation records the draw counter, settings and model contract, snapshot updates, SHA-256
digests and outcomes under `ppokit.matchmaking/1`. Reopening validates them. The runner publishes
at snapshot boundaries before retiring files. A fresh start archives the pool with the run.
Rollback uses the previous archived run with its original executable. A plan change requires a
fresh run. As in other runs, resuming starts new episodes. Unfinished games score nothing.
The same saved generation resumes deterministically for deterministic games. For Duel, whose
episodes align with rollout boundaries, the test compares eight updates to two sessions of four
using the model payloads and match totals. Games interrupted mid-episode can give different
results. Artifact creation timestamps vary.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
