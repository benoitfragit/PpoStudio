# Performance

[Documentation](../README.md) › Guides

Training time splits into **collection** (the actor decides, the environment steps, the
learner records) and the **update** (the PPO epochs). `ppokit-run bench` measures both,
plus the time of one decision, on a temporary copy of the project.

```sh
ppokit-run bench --project . --updates 3 --json bench.json
```

```
Benchmark of 'mypong' (.): 3 updates, 1 environment, nothing is written into the project.
  collection   427031 environment steps/s  (0.0012 s for 512 steps)
    decide       0.0006 s  51.2 %
    environment  0.0000 s  2.4 %
    record       0.0005 s  44.0 %
  update       0.0068 s/update  75818 rows/s  (512 rows)
  inference    1 agent: median 0.90 us, p99 1.39 us  (20000 calls)
Medians over 3 updates; collection on 1 thread, updates on up to 4, 4 processors.
Measures written to /home/me/mypong/bench.json.
```

The `team` template (3 agents, attention over sets):

```
Benchmark of 'squad' (.): 3 updates, 1 environment, nothing is written into the project.
  collection   62398 environment steps/s  (0.0164 s for 1024 steps)
    decide       0.0078 s  47.2 %
    environment  0.0008 s  4.8 %
    record       0.0079 s  47.9 %
  update       0.1919 s/update  16004 rows/s  (3072 rows)
  inference    1 agent: median 2.35 us, p99 3.39 us; 3 agents: median 7.58 us, p99 19.27 us  (20000 calls)
```

| Line | Meaning | If it dominates |
|---|---|---|
| decide | actor and critic passes while collecting | a smaller network, or more `environments` (one batched pass for all of them) |
| environment | your `Step` | profile your task; with an environment library that allows parallel instances, `--threads` |
| record | storing transitions (a team learner updates inside its record step) | |
| update | PPO epochs over the rollout | `--threads`, fewer `epochs`, a larger `minibatch` |
| inference | one decision of the deterministic policy, what a game would pay | |

The Studio shows the same split live in **Training → Progress → Speed**.

## `--threads`

`train --threads auto|N` (and `bench`) sets the threads used for two things:

- **Environments.** With `"environments": N` in `training.json`, a rollout is collected
  from N environments stepped together. Threads step them when the environment library
  allows parallel instances. `auto` (the default) times the first steps on one thread and
  takes more only when the steps cost enough to pay.
- **Updates.** The PPOKit graph network shares the large dense passes of an update between
  threads. Only passes of at least 2^18 multiplications use threads: the template
  networks (32 or 64 wide) never do and create no thread.

**Threads never change results.** Every checkpoint, journal value and action is the same,
bit for bit, with 1 thread or 4. Each sum keeps its order and stays on one thread.

With `environments` > 1, the actor and the critic run once over all environments at each
step instead of once per environment: same results, faster on wide networks.

## Measured gains

From `ppokit-run bench` on a Release build (GCC 13, no `-march`), 2026-12-15. **Machine:
4 cores shared with another agent that was compiling during most runs.** Each figure is
the median of 5 bench runs; differences below about 10 % on the small projects are noise.
Your numbers will differ: measure on your machine.

| Project | Measure | `--threads 1` | `--threads auto` (4) |
|---|---|---|---|
| pong (2×32, 1 env) | collection steps/s | 460 735 | 464 741 |
| | update ms | 6.5 | 6.5 |
| | inference µs (median) | 0.95 | 0.90 |
| reach-wide (2×256, 8 env, 4096 rows) | collection steps/s | 21 435 | 21 617 |
| | update ms | 1064 | 433 |
| | inference µs (median) | 22.0 | 22.0 |
| team-wide (MAPPO, critic 2×256) | collection steps/s | 40 190 | 39 420 |
| | update ms | 479 | 235 |
| reach-16x128 (2×128, 16 env, 8192 rows) | collection steps/s | 84 184 | 82 020 |
| | update ms | 692 | 341 |

What this says:

- Small networks (the templates) do not need threads: an update takes a few milliseconds.
- On wide networks, `--threads auto` makes the update 2.1 to 2.65 times faster on 4 cores.
  The per-row PPO arithmetic, the heads, Adam and the norms stay serial, so 4 cores do not
  give 4 times.
- Collection does not change with `--threads` here: these environments are cheap and do
  not run in parallel instances.
- Only dense layers and entity encoders (forward) use threads. Convolutions, GRU, LSTM and
  attention run on one thread.

## Checklist

1. Run `bench` and look at the largest share.
2. Check that the network is not wider than the task needs: a 2×32 MLP solves Pong.
3. Wide network: keep `--threads auto` (the default) for training.
4. Expensive decisions with many environments: raise `environments` in `training.json`.
   It changes the data each update sees (the rollout is shared), so retrain and compare on
   your evaluation suite.
5. A run that is slow for no visible reason may share its cores with something else: the
   figures above varied by up to ±60 % under load.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
