# Several computers: architecture

[Documentation](README.md) › Several computers: architecture

How PPOStudio shares its work between the cores of one computer, then between several computers.

**In four sentences.** The main computer owns the project, the learning, the curriculum, BEST and LATEST. The others run
`ppokit-worker`, a small program that receives a project, asks its user, then starts `ppokit-run` on it. The two `ppokit-run`
exchange messages through it: episodes played, steps collected, results of a trial. Without another computer, nothing of this runs.

## Modules

| Module | Folder | Its only job | Does not know |
|---|---|---|---|
| Episodes in parallel | `Tools/run/campaign*` | play the episodes of a suite on several threads, results in order | command line, Studio, network |
| Copy of a project | `Tools/run/project_copy*` | copy a project and the folders beside it that it reads into one folder | command line, Studio, network |
| Computers of a command | `Tools/run/computers_session*` | gather them, send the project, say who helps | what is shared |
| Shared episodes | `Tools/run/campaign_messages*`, `campaign_server*`, `shared_campaigns*` | give the seeds of a suite to several computers | the training, the command line |
| Trials | `Tools/run/trials*` | carry out one trial of `sweep` or `tune` in its folder | the other trials, the ranking, the other computers |
| Shared trials | `Tools/run/trial_*` | decide who carries out which trial, here or elsewhere | what a trial tries, the ranking |
| Scheduling | `Distributed/scheduling` | split the work, put the results back in order, give lost work again | network, cipher, PPO |
| Protection | `Distributed/protection` | make a channel secret and authentic | PPO, the messages |
| Protocol | `Distributed/protocol` | the bytes of each message and of the list of files, and what is refused in them | network, cipher |
| Transport | `Distributed/transport` | find computers, carry whole messages | PPO, the actual cipher |
| Host | `Distributed/host` | what this computer is: name, variant, memory | the other modules |
| Coordinator | `Distributed/coordinator` | paired computers, projects sent, programs started there | PPO, Studio |
| Worker | `Distributed/worker` | run what it is given, ask its user | PPO, Studio |
| Local | `Distributed/local` | play workers in this program, for the tests | network |
| Program | `Distributed/program` | the messages of a program that a worker starts | the other modules |
| Collection | `Tools/run/collection*` | collect the steps of some environments | network, cipher |

`ppokit-run` includes only the headers of `Distributed/include/ppokit/distributed`: `computers.hpp`, `work_queue.hpp`,
`environment_shares.hpp` and `folder_transfer.hpp` for its jobs, `computer_watch.hpp` for its [`computers` command](reference/computers.md),
`program_messages.hpp` for the commands a worker starts. Studio includes none of them: it
starts `ppokit-run computers ...` and reads JSON lines. Which computers are added and used, it reads in the list
`ppokit-run` keeps (`computers/computers.json`, never the codes): a launch then needs no program that listens. `PPOSTUDIO_BUILD_DISTRIBUTED=OFF` removes the folder, libsodium and the
options from the build. libsodium is included in one file, `Distributed/protection/sodium_protection.cpp`.
`tests/distributed_includes.py` checks these rules.

## Who calls whom

1. The worker announces itself by UDP broadcast, every second, on ports 47810 to 47813: its identity, name, variant, version, threads,
   whether it is busy, and a number that changes with its code.
2. A main program (a `ppokit-run` that uses computers) listens on the first free one of these ports, and on a TCP port. It
   answers the announcement of a computer it wants with an offer: its TCP port. Anyone can answer: the worker calls only the four ports
   above, at most 32 times a second, and says nothing more before the other end proves that it has the code.
3. The worker connects. Only `ppokit-run` listens on the main computer: one firewall question, on one computer.
4. Both prove they know the code and derive two fresh keys, one per direction. Everything after that is encrypted.

When announcements do not pass (another subnet, some routers), the worker is given the address of the main computer and tries the four ports.

A connection is lost after 15 seconds without a word: each end sends a small record every 3 seconds. An address that fails six times to prove
that it has the code waits, twice as long each time, up to five minutes. At most 16 connections may be proving it at once, 4 from one address, 5 seconds each.

## The code

The worker draws 16 characters (80 random bits, alphabet without 0, 1, I, O... ) once and shows them. The user types them once in
Studio. The code is the shared key: `keys = BLAKE2b(key = code, label | protocol | identities | both nonces)`, then one
`crypto_secretstream` per direction. No certificate, no key exchange. What follows from this choice: someone who records the
traffic and later learns the code can read it. "New code" on the worker forgets every paired computer.

Every main computer has the same code of a worker. A ticket, drawn by the worker for each of them, tells them apart: one that takes the
identity of another finds none of its permissions.

## The project

The main computer sends the project and the folders beside it that it reads, as files named by their SHA-256. The worker checks
each one and writes them in its own folder. Its user is asked first: nothing is written before a project is allowed. The answer holds for this
project and this computer until a program in it changes (a library, a Python file, any file that is not known to be data), or for good if
the user says so. Its data may change without a question, so it names no library but those that came along: `ppokit-worker` sets
`PPOKIT_LIBRARIES_INSIDE` for that, and the new programs of a project take their place there once its user allows them. What an allowed
project does there, it does with the rights of that user: nothing confines it.

The folders beside the project are those `project.json` declares, such as `"companions": ["../CloudbreakPilot"]`. Without that key, they
are those its JSON files name with `../`, and the command says which ones it took. `sweep`, `tune`, `bench` and `check` copy a project the
same way. A path that leads further, such as `../../Shared`, is refused with the name of the file that holds it.

## Evaluations, sweeps and searches

**Evaluations.** The unit is a seed of the suite, with all its episodes: it gives the same results wherever it is played. The main program sends the
suite, the policy (its bytes and their SHA-256), the opponent, the training state, the stage and the weights, then seeds. A thread
of this computer takes the next one when it is free. Another computer always holds a little more than its threads play: as many seeds as it finishes
between two of its answers, which come every 50 ms at most, so that neither a slow network nor long episodes leave a thread waiting. Once no seed is left,
a free thread plays one that a slower computer has not finished: the first result counts, and only one. Its doubles travel as their bits. The report is therefore that of one computer, byte for byte, between processors of the same kind. A suite that one thread must play alone is
played here, and the command says why.

**Trials.** A trial of `sweep` or `tune` stays on one computer, which holds the base snapshot. It receives what the trial tries and, for the next
rungs of a search, the folder of the trial so far. It sends the whole folder back, without the files of the snapshot. The folder takes its place
at once, when every SHA-256 is right. The files are those of a local trial, but for the times and the paths written in the logs. A
computer carries out as many trials at once as the threads it lends hold; the ranking is made here and does not know who did what.

**When something fails.** The work of a computer that goes away is given to the others. So are the seeds of one that says it cannot play them, and it
gets no more of this evaluation. `serve-trial` says every second that it runs: after 60 seconds without a word, though its computer answers, its trials
are given to the others too. A trial that a computer could not carry out is done by this one, and the other gets no more trials after two such
failures in a row. If the game or the settings are to blame, this computer thus ends up with the work and gives its usual message.

## Training one model

Collection is synchronous and learning is central. `"random": "per_environment"` in `training.json` gives each environment its own
generator: the result no longer depends on which computer, or thread, plays it. Without the key, nothing changes.

With the key, an update is:

1. The learner writes a **snapshot**: actor, observation statistics, and for each environment its generator and its memory.
   The critic is added only for a single agent, whose values are computed while collecting.
2. Each collector plays its environments for the whole rollout from this snapshot. It returns a **segment** (rows of the rollout,
   generators and memories after it) and a **log** (rewards by channel, episode ends, metrics, matches, state of the games).
3. The main program checks every log and gives the segments to the learner, in any order. The learner checks them (version and
   digest of the policy, networks, environments, sizes, finite numbers, possible actions, teams) and changes nothing before all are valid.
4. The log is read back step by step, environment by environment: reward ledger, curriculum, matches. This is the only order.
5. The learner updates as always.

The two messages are those of [message.hpp](../PPOKit/engine/ppokit/collection/message.hpp): little-endian, versioned, closed by a
digest. An absent agent takes one byte. The input of a team's critic is not sent: the learner builds it from the actor block of each
living agent, sent once per step, and again after a step only where it is not that of the next step. For 16 environments of 1024
steps, 3 agents present of 6 and 480 observed values, a segment of everything takes about 100 MB, nearly all of it observations.

The key is for PPO and MAPPO; the other algorithms refuse it. The generators come from the seed, the environment and the update they
are made at, and are saved with the training. It can be given to a project already trained: its generators are then new.

"The same bits" holds between processes that run the same build on processors of the same kind. Another build (32 against 64 bits, another
compiler or standard library) rounds differently, and so does the C library where the processor has no FMA nor AVX2: the learner accepts such
segments and learns from them, but the weights are not those of one computer.

What the key changes, on one computer as on several, so that both give the same bits:

- a promotion decided on training episodes applies at the end of the update, to every environment; the episodes that ended
  after it count for no stage;
- in self-play, each environment draws its opponents itself, from the pool as it was when the rollout started.

A computer that goes away ends the collection in progress: it is thrown away, the environments are shared again, and the training
goes on from the last completed update with new episodes, as a resumed training does. The journal says so. A computer that comes back is
taken again after a save, so that a sharing changes only where a resumed training could have started.

| Part | File | Knows nothing of |
|---|---|---|
| Plays some environments, on one thread at a time | `RangeCollector`, [collection.hpp](../Tools/run/collection.hpp) | network, other threads |
| Shares a rollout, merges it, reads the log | `MergedRollouts`, [collection_training.hpp](../Tools/run/collection_training.hpp) | who the players are |
| Plays through another computer | `RemotePlayer`, [collection_computers.hpp](../Tools/run/collection_computers.hpp) | the learner |
| Answers there | `serve-collection`, [collection_server.hpp](../Tools/run/collection_server.hpp) | the training |

One computer uses the same code. Several threads share twice as many `RangeCollector`s: a free thread plays the one that is furthest
behind for a thirty-second of the rollout, so that all threads end together. Between computers the shares are fixed: the game holds
the episodes in progress, which cannot move. Another sharing starts new episodes, hence another training; so the shares are never corrected
during a run, only made again where the episodes start again anyway: when a computer goes away or comes back. The messages are numbered: a rollout that comes after its collection was
given up is dropped. The evaluations of a shared training are shared too, through the same program.

## What does not change

Formats of the models, replays and reports. The ABI versions: the new functions of the network library are optional. The
bits of a training without the key. The number of environments and the size of the rollout, whatever the computers.

## How to undo it

`PPOSTUDIO_BUILD_DISTRIBUTED=OFF` for the network. Removing `"random"` from `training.json` gives the former generator back; a
checkpoint written with the key is resumed with the key only.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
