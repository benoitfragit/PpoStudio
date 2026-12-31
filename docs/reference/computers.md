# Several computers

[Documentation](../README.md) › Reference

`ppokit-worker` lends a computer to the trainings of another one. `ppokit-run computers` lists, adds and measures these computers.
Why it is made this way: [Several computers: architecture](../distributed-architecture.md).

## In two minutes, with Studio

You trained a project on this computer, and another one is free on the same network.

1. **On the other computer**, install the same package of PPOStudio as here: same version, same system. Nothing of your project is copied by hand.
   Start `ppokit-worker`, beside Studio in the folder of the package. It shows a code, such as `K7QM-4TXB-9RWD-2HPC`. Leave it open.
2. **Here**, in Studio, open your project: **Launch settings...**, then **Add computer...** The other computer appears. Type its code, once for all.
3. If Studio says that this project cannot share its trainings yet, press **Make it shareable**. It then sends the project to the other computer.
4. **On the other computer**, answer the question: tick **Do not ask again for this project** if it is yours, then **Allow**. In a terminal, type `a`
   and Enter.
5. **Here**, Studio says what the other computer brings, for example "With PC-Salon: about 1.6x faster." Press **Train**, as usual. **Evaluate** and
   **Find good settings** use it too.

To allow a project is to let its programs do on that computer all that its user can do there. Allow only the projects you know. Without the
tick, the question comes back when a library or a Python file of the project changes; with it, never for a project of this name from this computer.

### It does not appear

- Both computers must be on the same network. A guest Wi-Fi or a VPN often separates them.
- The firewall that matters is the one of the computer where Studio runs. If Windows asks about `ppokit-run`, allow it on private networks. On Linux,
  let ports 47810 to 47813 through, in TCP and UDP.
- Still nothing: **It does not appear**, in the window of Studio, gives the address of this computer. On the other one, press **Connect by
  address...** and type it, or start `ppokit-worker --connect ADDRESS`.

### Later

Start `ppokit-worker` on the other computer when you want its help: the code is not typed again. Closed in the middle of a training, it is left
out and the training goes on; started again, it helps again. **Stop** ends the work on both. To leave a computer alone, uncheck **Use** in
**Launch settings...**.

## Add a computer without Studio

Start `ppokit-worker` on the other computer, then here:

```sh
ppokit-run computers add K7QM-4TXB-9RWD-2HPC
ppokit-run computers list
ppokit-run computers test PC-Salon
```

Capitals, spaces and dashes do not matter. Nothing else is typed, whatever the number of computers.

| Command | Effect |
|---|---|
| `list` | the computers added, and those that announce themselves |
| `add CODE [--name NAME]` | adds the computer that shows this code; again after "New code" |
| `remove NAME`, `rename NAME NEW_NAME` | |
| `enable NAME`, `disable NAME` | whether the trainings use it |
| `threads NAME N`, `threads NAME all` | threads used there at most |
| `test NAME` | latency and throughput |
| `watch` | the list, printed again at each change, until Ctrl+C |
| `watch --json` | the same for a program: see below |
| `check [--project DIR] [--report FILE] [--seconds N]` | tries the computers together and writes a report: see below |

The exit code is 0 when it is done, and the error output says what to do otherwise.

What usually holds secrets in the folders sent (`.env`, `.git`, `.ssh`, private keys such as `id_rsa` or `*.pem`...) stays here, and the command says so.

## Try two computers

`ppokit-run computers check` asks for the code when no computer is there, then, on throw-away copies of the project (without `--project`, the
Pong example): measures the connection; trains then evaluates alone and shared, and compares the checkpoints and the reports byte for byte; runs
the bench; asks for the other computer to be unplugged during a training, then plugged again. Each training and evaluation is made long enough
to last `--seconds` (10) on this computer alone. The report, `two-computers-report.txt`, holds the verdicts, the times, the systems and the versions, and no
code, address or folder. The exit code is 0 when nothing went wrong. In the Windows package, a double click on `test-two-computers.cmd` starts it; the
folder of a project dropped on that file is tried instead of Pong. Pong plays too fast to gain much: only a heavy project shows a gain.

## The worker

| Option | Effect |
|---|---|
| `--name NAME`, `--threads N` | its name and the threads it lends (0: all), kept for the next times |
| `--connect ADDRESS` | calls the main computer at this address, when announcements do not pass between the two |
| `--new-code` | draws another code: every main computer is forgotten |
| `--allow-project ask` | the default. Its user is asked before a project runs, and again when a library or a Python file changes. Without a window nor a terminal, nobody can answer: only what was allowed before runs |
| `--allow-project always` | runs what any computer with the code sends. For a computer without a screen |
| `--no-window` | on Windows, the terminal instead of the window |
| `--config DIR` | another folder for the code, the permissions and the projects |

"Do not ask again for this project" goes by the main computer and the name of the project, which that computer chooses.

Only `ppokit-run` listens for connections, on the main computer: let it through the firewall, on private networks, in TCP and UDP, ports
47810 to 47813. Four main programs can use the others at the same time; Studio takes one of these ports while it watches them.

## Using them

| Command | With `--computers` |
|---|---|
| `train` | the environments are shared between this computer and the others; learning stays here |
| `eval`, and the evaluations of a training | the episodes are shared; same report |
| `sweep`, `tune` | whole trials are shared: `--parallel` at once here, and on each other computer as many as its threads hold; same results, same ranking |
| `bench` | trains with this computer alone, then with one more each time: collection, learning, network and waiting apart |

"Same" means byte for byte between processors of the same kind. An old one, without FMA nor AVX2, may round `sin` or `exp` differently: the last
digits of a report then change, and a training takes another course.

Without the option, nothing is sent and nothing listens. With it and no computer there, the command says so and works alone.
Training needs `"random": "per_environment"` in `training.json`, so that the result does not depend on who plays what. PPO and MAPPO only.

At its start a training measures the computers for about a second, all playing together as they will, then shares the environments so that the last one ends early; one that
would only slow the others down gets none. A game that does not declare `parallelInstances` plays on one thread of each computer, and the command
says so: if its environments share something, the result depends on who plays them. Its evaluations stay on this computer: nobody is asked. A network with a
component that is not declared thread safe plays the same way.

A computer that goes away, or that says nothing for 60 seconds, is left out: the collection in progress is thrown away and the training goes on
from its last completed update, as a resumed one. When it connects again, it helps again from the next save (`--save-every`) on. Both share the
environments again, which start new episodes; both are said, and written in the journal (key `computers` of the `update` event).
`sweep` and `tune` start its trials again on another computer.

`ppokit-run computers estimate --project DIR [--json]` plays a little on each computer, then one update together, and says, before a training, what they bring.
With `--json`, one line:

```json
{"schema": "ppokit.computers-estimate/1", "speedup": 1.6, "sentence": "With PC-Salon: about 1.6x faster.",
 "needs_random_key": false, "refused": "", "computers": [{"id": "", "name": "This computer", "this": true, "environments": 8}]}
```

`refused` says why this project cannot be shared (its algorithm, no computer), and is empty otherwise. `needs_random_key`: the training needs the
key above, which only a copy of the project received for the measure. `sentence` says when others would bring nothing: no more environments than
threads here, or a learning that takes most of the time. It plays one update: `bench --computers` measures several, with and without the others.

## `checkpoints/computers.json`: `ppokit.computers-status/1`

Written again after each update of a shared training, and when a computer comes or goes; removed when a training starts without other computers.

```json
{"schema": "ppokit.computers-status/1", "update": 12, "speedup": 1.6, "message": "",
 "computers": [{"id": "", "name": "This computer", "this": true, "state": "working", "threads": 4, "environments": 8,
                "collect_seconds": 11.2, "network_seconds": 0.0, "wait_seconds": 0.4,
                "sent_bytes": 0, "received_bytes": 0, "latency_ms": 0.0}]}
```

`state`: `working`, `lost`, or `idle` when it brings nothing here. `message`: the last thing that happened, what was done and what
the user can do; empty when all is well. `wait_seconds`: how long this computer waited for the slowest one.

## Where things are kept

| File | Contents |
|---|---|
| `computers/computers.json` (`ppokit.paired_computers/1`) | on the main computer: its identity; the code, name and settings of each computer |
| `worker/worker.json` (`ppokit.worker/1`) | on a worker: its identity, its code, what its user allowed |
| `worker/projects/` | the projects received: two versions of each, 10 GiB in all, the ones not used for the longest time go first |
| `worker/last-program.log` | the error output of the last program |

They are in `%APPDATA%\PPOKit` or `~/.config/ppokit`, closed to the other users. The codes are secrets: keep these files out of what you share.
`PPOKIT_COMPUTERS_DIR` gives another folder to `ppokit-run`. `PPOKIT_COMPUTERS_LOOPBACK=PORT` keeps both programs on 127.0.0.1, on this port and
the three next ones: for tests. So are `PPOKIT_COMPUTERS_EVEN_SHARES=1`, which shares the environments of a training equally without measuring, and
`PPOKIT_COMPUTERS_SILENCE=SECONDS`, instead of the 60.

## `watch --json`: `ppokit.computers/1`

One object per line, whole each time, when something changes. The first one comes after about two seconds. The program stops when nobody reads
its output, and reads nothing on its input: to change something, start another `ppokit-run computers`; the next line shows it.

```json
{"schema": "ppokit.computers/1", "event": "state",
 "computers": [{"id": "21fce84841bd2e966679d822d387ee3f", "name": "PC-Salon", "state": "busy", "advice": "", "added": true, "enabled": true,
                "threads": 0, "offered_threads": 16, "address": "192.168.1.21", "variant": "linux-x64", "version": "2.9.0"}],
 "addresses": ["192.168.1.20"], "problem": ""}
```

| Key | Meaning |
|---|---|
| `state` | `ready`; `busy`: it helps a main program; `offline`; `not_added`: its code was not typed here; `code_changed`: add it again; `other_version`, `other_variant`: not the same PPOStudio, or not the same system or size of programs |
| `advice` | what the user can do, in a sentence; empty when there is nothing to do |
| `added`, `enabled` | whether it is in the list, and whether trainings use it |
| `threads`, `offered_threads` | the most used there (0: all), and what it lends (0: not known) |
| `addresses` | those of this computer, to type on a worker that does not find it |
| `problem` | why nothing can be seen, for example no free port; empty when all is well |

A reader ignores the keys and the events it does not know. What a computer that was not added says of itself is not proved.

## For a command that a worker starts

A worker starts only `ppokit-run serve-episodes`, `serve-collection` and `serve-trial`, with `--project` and `--threads` that it writes itself. Such a
command talks through `distributed::ProgramMessages`: on its standard input and output, messages of at most 256 MiB, each behind its size on four
bytes, least significant first. Its error output is a log. Its working folder is its own, beside the project, which it does not change.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
