# Several computers

[Documentation](../README.md) › Reference

`ppokit-worker` lends a computer to the trainings of another one. `ppokit-run computers` lists, adds and measures these computers.
Why it is made this way: [Several computers: architecture](../distributed-architecture.md).

## Add a computer

On the computer that helps, install the same package of PPOStudio and start `ppokit-worker`. It shows a code. On the main computer:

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

The exit code is 0 when it is done, and the error output says what to do otherwise.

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

"Always allow this project from this computer" goes by the name of the project: the main computer chooses it.

Only `ppokit-run` listens for connections, on the main computer: let it through the firewall, on private networks, in TCP and UDP, ports
47810 to 47813. Four main programs can use the others at the same time; Studio takes one of these ports while it watches them.

## Where things are kept

| File | Contents |
|---|---|
| `computers/computers.json` (`ppokit.paired_computers/1`) | on the main computer: its identity; the code, name and settings of each computer |
| `worker/worker.json` (`ppokit.worker/1`) | on a worker: its identity, its code, what its user allowed |
| `worker/projects/` | the projects received: two versions of each, 10 GiB in all, the ones not used for the longest time go first |
| `worker/last-program.log` | the error output of the last program |

They are in `%APPDATA%\PPOKit` or `~/.config/ppokit`, closed to the other users. The codes are secrets: keep these files out of what you share.
`PPOKIT_COMPUTERS_DIR` gives another folder to `ppokit-run`. `PPOKIT_COMPUTERS_LOOPBACK=PORT` keeps both programs on 127.0.0.1, on this port and
the three next ones: for tests.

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
