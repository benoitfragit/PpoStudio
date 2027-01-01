# Architecture

[Documentation](README.md) › Architecture

How PPOStudio is built, where each program starts, and what happens between a click on **Train** and a trained agent. It describes
the sources as they are.

**In four sentences.** One program, `ppokit-run`, trains every project; Studio only starts it and reads what it writes.
A game and the networks are two libraries, which `ppokit-run` loads through C interfaces. The networks, their gradients, Adam, PPO,
MAPPO, DQN, SAC and imitation are **our own C++ engine**, PPOKit, on the CPU. RLtools is not in what we ship: [only one test uses it](#where-is-rltools).

| Colour in the diagrams | Meaning |
|---|---|
| 🟦 blue | what the user writes |
| 🟨 yellow | our programs |
| 🟪 violet | the learning engine |
| 🟩 green | what a training produces |

- [The whole picture](#the-whole-picture)
- [Entry points](#entry-points)
- [Libraries and dependencies](#libraries-and-dependencies)
- [From the Train button to the model](#from-the-train-button-to-the-model)
- [Inside the engine](#inside-the-engine)
- [What a training writes](#what-a-training-writes)
- [Where is RLtools?](#where-is-rltools)
- [Where to plug something new](#where-to-plug-something-new)

## The whole picture

```mermaid
flowchart TB
  studio["ppokit-studio<br/>design, start, follow"]
  project["The project<br/>task, network, training: JSON"]
  game["The game<br/>C++ library or Python file"]
  run["ppokit-run<br/>owns the training loop"]
  engine["ppokit_graph_network<br/>networks, PPO, MAPPO, DQN, SAC, imitation"]
  viewer["ppokit-viewer<br/>watch the game"]
  files["checkpoints/<br/>LATEST, BEST, journal"]
  header["One C99 header<br/>the agent alone"]
  studio -- "edits" --> project --> run
  studio -- "starts, pauses, stops" --> run
  game <-- "actions / observations, rewards" --> run
  run <-- "observations / actions, updates" --> engine
  run -. "frames, replays" .-> viewer
  run --> files
  run -- "export" --> header
  files -. "curves" .-> studio
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class game,project user
  class studio,run,viewer prog
  class engine engine
  class files,header out
```

Three choices explain the rest:

1. **The folder of the project is the contract.** Studio and the command line read and write the same files, so either can be used without the other.
2. **The loop, the game and the networks do not know each other.** The game never sees a network, the engine never sees a game:
   `ppokit-run` passes arrays of numbers between them.
3. **The networks are built when the run starts**, from `network.json`. Changing them in Studio needs no compiler.

## Entry points

### The programs

| Program | `main` | What it is for |
|---|---|---|
| `ppokit-run` | [Tools/run/main.cpp](../Tools/run/main.cpp), then one `<command>_command.cpp` each | everything about a project: `train`, `eval`, `play`, `timeline`, `transfer`, `bench`, `demonstrate`, `improve` |
| same program | [Tools/run/ppokit_run_tools.cpp](../Tools/run/ppokit_run_tools.cpp), and [trials.cpp](../Tools/run/trials.cpp) for one trial | `report`, `compare`, `rewards`, `sweep`, `tune`, `export`, `xray-audit`, `xray-shift` |
| same program | [Tools/run/computers_command.cpp](../Tools/run/computers_command.cpp) | `computers`: [the other computers that help](reference/computers.md); `computers estimate` is in [estimate_command.cpp](../Tools/run/estimate_command.cpp) |
| `ppokit-worker` | [Distributed/worker/main.cpp](../Distributed/worker/main.cpp) | lends a computer to the trainings of another one |
| `ppokit-studio` | [Studio/main.cpp](../Studio/main.cpp) | the desktop application; one project is one [ProjectWindow](../Studio/app/project_window.cpp) |
| `ppokit-viewer` | [Viewer/main.cpp](../Viewer/main.cpp) | shows a game live or plays a replay |
| `ppokit-new` | [Tools/new/main.cpp](../Tools/new/main.cpp) | writes a new project: from a template that already trains, or around your own `task.json` |
| `ppokit-codegen` | [Tools/codegen/main.cpp](../Tools/codegen/main.cpp) | writes C++ constants from `task.json`, called by CMake |
| `ppokit-artifact` | [Tools/artifact/main.cpp](../Tools/artifact/main.cpp) | says what a checkpoint holds, and whether it fits a project |

### The ways to bring a game

```mermaid
flowchart LR
  cpp["C++ game<br/>environment/sdk.hpp"]
  py["Python game<br/>Gymnasium, PettingZoo"]
  own["Program with its own loop<br/>host/agent.hpp"]
  envabi["environment_abi.h<br/>C interface"]
  worker["python_worker.py<br/>one process per game"]
  run["ppokit-run"]
  engine["ppokit_graph_network"]
  cpp -- "compiled library" --> envabi --> run
  py --> worker -- "standard input and output" --> run
  run -- "network_abi.h" --> engine
  own -- "Act, Learn" --> engine
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class cpp,py,own user
  class envabi,worker,run prog
  class engine engine
```

| The user has | They write | Who owns the loop | Example |
|---|---|---|---|
| a C++ game | a class, exported by `PPOKIT_ENVIRONMENT` ([sdk.hpp](../PPOKit/include/ppokit/environment/sdk.hpp)) | `ppokit-run` | [pong](../examples/pong), [lander](../examples/lander) |
| a Python game | `game.py`, with a function `make` | `ppokit-run` | [flappy](../examples/flappy), [apex](../examples/apex) |
| a program that keeps its loop | calls to `ppokit::host::Agent` ([agent.hpp](../PPOKit/include/ppokit/host/agent.hpp)) | their program | [catch](../examples/catch), [walker](../examples/walker) |

The third way skips `ppokit-run`: it learns for one agent in one world, without curriculum nor evaluation. It writes the same
journal and checkpoints, so Studio follows it too.

### The C interfaces

What is loaded while a program runs goes through a C table with a version number. No C++ exception crosses it.

| Interface | Version | Between |
|---|---|---|
| [environment_abi.h](../PPOKit/include/ppokit/environment/environment_abi.h) | 8 | `ppokit-run` and a game |
| [network_abi.h](../PPOKit/include/ppokit/network/network_abi.h) | 6 | `ppokit-run` and a network library |
| [component/abi.h](../PPOKit/include/ppokit/component/abi.h) | 1 | a graph and a block, or an observer, written by the user |
| [view_abi.h](../PPOKit/include/ppokit/view/view_abi.h) | 2 | `ppokit-viewer` and the drawing of a game |

`ppokit::host::Agent` calls `ppokit_graph_network` through a fifth set of C functions, [agent_abi.h](../PPOKit/src/host/agent_abi.h).
It is internal: neither installed nor numbered.

## Libraries and dependencies

An arrow means "is built on". Violet is never installed as a library: a customer receives it compiled inside our programs and
`ppokit_graph_network`.

```mermaid
flowchart TB
  studio["ppokit-studio"]
  run["ppokit-run"]
  viewer["ppokit-viewer"]
  editor["Editor<br/>Studio/editor, no window"]
  xray["XrayProbe"]
  export["PolicyExport"]
  graphnet["ppokit_graph_network<br/>shared library"]
  engine["ppokit_engine<br/>PPOKit/engine"]
  sdk["Public SDK<br/>PPOKit/include"]
  host["PPOKit::Host"]
  studio --> editor
  studio --> xray
  run --> editor
  run --> xray
  run --> export
  run -. "loads" .-> graphnet
  viewer --> xray
  xray --> editor
  editor --> engine
  export --> engine
  graphnet --> engine
  host --> graphnet
  engine --> sdk
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class studio,run,viewer,editor,xray,export prog
  class engine,graphnet engine
  class host,sdk user
```

| Part | Folder | Role |
|---|---|---|
| Public SDK | [PPOKit/include](../PPOKit/include/ppokit) | the only headers installed: `PPOKit::Core`, `ComponentSdk`, `Component`, `Artifacts`, `Schema`, `Training`, `Network`, `Live`, `Host`, `View` |
| Engine | [PPOKit/engine](../PPOKit/engine/ppokit) | networks, PPO, MAPPO, DQN, SAC, imitation, journal, publication of a run |
| Editor | [Studio/editor](../Studio/editor) | what Studio knows without drawing it: documents, diagnosis, curves. `ppokit-run` uses it for `report`, `compare`, `tune` |
| Studio views | [Studio/views](../Studio/views), [Studio/training](../Studio/training) | the pages, in Dear ImGui, made of the parts they share, in [Studio/ui](../Studio/ui) |

**The engine is compiled more than once.** `ppokit_graph_network` trains and plays. The programs above also hold a copy, which reads
models for the X-ray, `export` and `ppokit-artifact`. After a change of the engine, rebuild them together.

Outside libraries: nlohmann_json everywhere; Dear ImGui, ImPlot, imnodes, raylib and rlImGui in the desktop programs only.
All are pinned in [Dependencies.cmake](../cmake/Dependencies.cmake).

**The build follows the folders.** Each folder of sources has its `CMakeLists.txt`, which builds its library and its program, and the
folder above only adds it. A few libraries cover several folders, because these include each other: `PPOKit::Engine`, `Schema`, `Network`,
`ppokit_graph_network`, `PPOKit::Editor` and the views of Studio. Each folder adds its own files to them. The rules are in [AGENTS.md](../AGENTS.md), and the test
`PPOKitCMakeRules` checks them.

## From the Train button to the model

```mermaid
sequenceDiagram
  autonumber
  actor User
  participant S as ppokit-studio
  participant R as ppokit-run
  participant G as The game
  participant N as ppokit_graph_network
  participant F as checkpoints/
  User->>S: Train
  S->>R: starts: train --project ... --control ...
  R->>G: loads it, creates N environments
  R->>N: creates the learner from the project
  loop until the last update, the goal or Stop
    loop until the rollout is full
      R->>N: observations
      N-->>R: actions
      R->>G: one step
      G-->>R: observations, rewards, end
      R->>N: records the step
    end
    R->>N: update
    N-->>R: losses, KL, entropy
    R->>F: one line in the journal
    F-->>S: curves, read as they grow
    opt when a save is due
      R->>F: LATEST, all files or none
    end
    opt when an evaluation is due
      R->>G: plays the suite with the policy just saved
      R->>F: BEST, if the gates pass and it ranks higher
    end
  end
```

| Step | In the code |
|---|---|
| Studio starts the program | `ProjectWindow::Start` in [project_window_launch.cpp](../Studio/app/project_window_launch.cpp) |
| project and libraries are checked against each other | `Prepare` in [project_setup.cpp](../Tools/run/project_setup.cpp) |
| the loop | `Train` in [train_command.cpp](../Tools/run/train_command.cpp) opens it, `MakeUpdate` in [training_run.cpp](../Tools/run/training_run.cpp) is one turn of it; `SingleTrainee` for one agent, `TeamTrainee` for a team |
| the update | `Update` of the algorithm, [below](#inside-the-engine) |
| the save | `PublishGeneration` in [publication.cpp](../PPOKit/src/runtime/publication.cpp) |
| the evaluation and the BEST | `RunDueCampaigns` in the same `training_run.cpp` and [campaign_player.hpp](../Tools/run/campaign_player.hpp), then [best_store.cpp](../PPOKit/src/eval/best_store.cpp) |

- **A team updates inside its last recorded step.** Its library has no separate update call: `ppokit-run` then only reads the statistics.
- **Pause, Stop and reward weights** travel from Studio to the run in UDP, on this computer only ([control.hpp](../PPOKit/engine/ppokit/ipc/control.hpp)).
  A training stops at the end of an update, after a save.
- **Threads change the speed, never the result.** [StepPool](../PPOKit/engine/ppokit/runtime/step_pool.hpp) steps the games that allow it at the same time;
  [UpdateThreads](../PPOKit/engine/ppokit/runtime/update_threads.hpp) shares the large passes of an update. The random draws keep their order.
  An evaluation shares its seeds the same way: each thread plays whole seeds with its own game and its own policy, and the report keeps the
  order of the suite. One thread plays the suites that share one environment, the games that do not declare `parallelInstances`, the Python
  games, and the campaigns that are recorded.

## Inside the engine

PPO, MAPPO, DQN, SAC and imitation are five bricks behind a common interface. Each has its own learner and shares everything under it:
[Algorithms and computation](reference/algorithms.md) describes this interface.

```mermaid
flowchart TB
  json["network.json + task.json"]
  build["BuildGraph<br/>checks shapes, creates the blocks"]
  single["GraphLearnerCore<br/>PPO, one agent"]
  team["TeamGraphLearner<br/>MAPPO, shared actor, central critic"]
  dqn["DqnAlgorithm<br/>DQN, one agent, one choice"]
  sac["SacAlgorithm<br/>SAC, one agent, continuous actions"]
  imitation["ImitationAlgorithm<br/>imitation, one agent copies a teacher"]
  demos["Demonstrations<br/>what the teacher did"]
  replay["ReplayMemory<br/>the past steps"]
  kernels["Kernels<br/>SSE2, AVX2 or AVX-512, same results"]
  hosted["HostedTrainer<br/>team rollout and update"]
  models["TeamGraphModels<br/>the two graphs of the team"]
  update["PpoUpdateEngine<br/>advantages, epochs, minibatches"]
  math["core/ and heads/<br/>GAE, clipping, KL, distributions"]
  graph1["Graph<br/>forward and backward"]
  adam["Adam"]
  blocks["Blocks<br/>dense, attention, conv, GRU, LSTM..."]
  json --> build
  build --> single
  build --> team
  build --> dqn
  build --> sac
  build --> imitation
  dqn --> replay
  sac --> replay
  dqn --> graph1
  dqn --> adam
  sac --> graph1
  sac --> adam
  imitation --> demos
  imitation --> graph1
  imitation --> adam
  team --> hosted
  team --> models
  hosted --> update
  single --> update
  update --> math
  single --> graph1
  single --> adam
  models --> graph1
  models --> adam
  graph1 --> blocks
  blocks --> kernels
  adam --> kernels
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class json user
  class build,single,team,dqn,sac,imitation,demos,replay,kernels,hosted,models,update,math,graph1,adam,blocks engine
```

| Piece | File | What it owns |
|---|---|---|
| Blocks | [blocks.hpp](../PPOKit/engine/ppokit/graph/blocks.hpp), [blocks_extra.hpp](../PPOKit/engine/ppokit/graph/blocks_extra.hpp) | the arithmetic: each block has its `Forward` and its hand-written `Backward` |
| Kernels | [kernels/](../PPOKit/src/kernels) | the loops of the blocks and of Adam, written for the vectors of the processor; the best version is chosen when the library loads |
| Graph | [graph.hpp](../PPOKit/engine/ppokit/graph/graph.hpp) | blocks wired port to port; a pass allocates nothing |
| Adam | [adam.hpp](../PPOKit/engine/ppokit/graph/adam.hpp) | the optimizer and the clipping of gradients |
| PPO learner | [graph_learner.hpp](../PPOKit/engine/ppokit/graph/graph_learner.hpp) | one agent: decisions, update, checkpoint |
| MAPPO learner | [team_graph_learner.hpp](../PPOKit/engine/ppokit/graph/team_graph_learner.hpp), [hosted_trainer.hpp](../PPOKit/engine/ppokit/runtime/hosted_trainer.hpp) | a team: who is present, what the critic sees, update |
| DQN learner | [dqn_algorithm.hpp](../PPOKit/engine/ppokit/algorithms/dqn_algorithm.hpp) | one agent: exploration, target network, update |
| SAC learner | [sac_algorithm.hpp](../PPOKit/engine/ppokit/algorithms/sac_algorithm.hpp) | one agent: two critics and their targets, the learned temperature, update |
| Imitation learner | [imitation_algorithm.hpp](../PPOKit/engine/ppokit/algorithms/imitation_algorithm.hpp) | one agent: corrections towards the teacher, episodes kept aside |
| Demonstrations | [demonstrations.hpp](../PPOKit/engine/ppokit/demonstrations/demonstrations.hpp) | the CSV files of `demonstrations/`: read, checked, written |
| Start from a copy | [starting_point.hpp](../PPOKit/engine/ppokit/algorithms/starting_point.hpp) | what SAC and PPO share to go on from a policy: its weights, its deviation, the demonstrations as first memories |
| Replay memory | [replay_memory.hpp](../PPOKit/engine/ppokit/algorithms/replay_memory.hpp) | the past steps DQN and SAC learn from again |
| Algorithms | [algorithm.hpp](../PPOKit/engine/ppokit/algorithms/algorithm.hpp), [registry.hpp](../PPOKit/engine/ppokit/algorithms/registry.hpp) | what `training.json` calls `algorithm`: the interface and the table of names |
| Shared rollouts | [collection.hpp](../PPOKit/engine/ppokit/collection/collection.hpp), [collectors.hpp](../PPOKit/engine/ppokit/algorithms/collectors.hpp) | PPO and MAPPO: other learners play some of the environments ([how](distributed-architecture.md#training-one-model)) |
| Update | [ppo_update_engine.hpp](../PPOKit/engine/ppokit/runtime/ppo_update_engine.hpp) | the order of the samples and of the epochs, for PPO and MAPPO |
| Formulas | [core/](../PPOKit/engine/ppokit/core), [heads/](../PPOKit/engine/ppokit/heads) | GAE, clipped objective, schedules, normalizations, Gaussian, Bernoulli and categorical actions |

### One update

```mermaid
flowchart TB
  full["Full rollout"] --> copy["Keep a copy<br/>of the learner"]
  copy --> gae["GAE<br/>advantages"]
  gae --> shuffle["Shuffle,<br/>cut in minibatches"]
  shuffle --> loss["Actor and critic<br/>losses, gradients"]
  loss --> step["KL guard,<br/>then Adam"]
  step -- "next minibatch, next epoch" --> shuffle
  step --> done["Update counted,<br/>rollout emptied"]
  loss -. "a number is not finite" .-> undo["Put the copy back,<br/>stop with the cause"]
  step -. "a number is not finite" .-> undo
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class full,copy,gae,shuffle,loss,step engine
  class done out
  class undo test
```

The KL guard skips the step of the actor when a minibatch moved the policy too far. The critic still learns, unless the two share blocks:
they then have one loss, and nothing steps.

**Limits today.** The engine computes on the CPU, in single precision for the networks, with plain C++ loops: no GPU and no linear algebra library.

## What a training writes

```mermaid
flowchart TB
  learner["Learner<br/>at the end of an update"]
  stage[".publication-ready/<br/>complete, with SHA-256"]
  latest["LATEST<br/>training + policy"]
  suite["Evaluation suite<br/>seeds and gates"]
  best["best/<br/>training + policy"]
  export["agent.h<br/>C99, no dependency"]
  learner --> stage --> latest --> suite
  suite -- "passes and ranks higher" --> best
  best -- "ppokit-run export" --> export
  latest -. "if there is no BEST" .-> export
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class learner engine
  class stage,suite prog
  class latest,best,export out
```

| File of `checkpoints/` | Holds | Read by |
|---|---|---|
| `latest.ppokit` | actor, critic, Adam, random generator: enough to continue bit for bit | the next `train` |
| `policy.ppokit` | the actor, with the normalization of its inputs | `eval`, `play`, `export` |
| `generation.json` | the update and the SHA-256 of these two files, the reward weights, the evaluations still to play | every start |
| `metrics.jsonl` | the journal, one line per update | Studio, `report`, `rewards`, `compare` |
| `best/` | the best policy that passed, with its training file | `play`, `export` |
| `history/` | policies kept along the way, with `--history-every` | Time machine, `timeline` |

A project may give the first, second and fourth files other places in `project.json`. A run killed in the middle of a save leaves either
the former files or a complete `.publication-ready/`, which the next command installs.

## Where is RLtools?

**RLtools does not train our agents.** No program, no installed library and no example contains it.

```mermaid
flowchart LR
  subgraph tests["Test build only"]
    direction LR
    t["PPOKitBackendLearnerTests"] --> old["GaussianMlpLearner"] --> rl["RLtools<br/>commit 63a7520"]
  end
  subgraph shipped["What we ship"]
    direction LR
    run["ppokit-run"] --> net["ppokit_graph_network"] --> ours["PPOKit engine<br/>our networks, PPO, MAPPO, DQN, SAC, imitation, Adam"]
  end
  classDef user fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#0f172a
  classDef prog fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#0f172a
  classDef engine fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#0f172a
  classDef out fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#0f172a
  classDef test fill:#f1f5f9,stroke:#64748b,stroke-width:2px,stroke-dasharray:5 4,color:#0f172a
  class run prog
  class net,ours engine
  class t,old,rl test
```

It did at the beginning, and the traces explain the doubt:

| What still carries its name | What it is |
|---|---|
| [backend/rltools/](../PPOKit/engine/ppokit/backend/rltools) | the former learner. Only [backend_learner_tests.cpp](../PPOKit/tests/core/backend_learner_tests.cpp) includes it |
| `"adam": "rltools"` in `training.json` | **our** Adam, which rounds in the same order as the one of RLtools, for the trainings that began with it |
| `ppokit-codegen networks` | writes network types for a program that brings RLtools itself |
| `backend: "rltools"` in comments of headers | an example of the name a network library may give itself |

**Why it was replaced.** RLtools fixes the shapes of a network when it is compiled: each network needed its own generated library. The format of that
time, `ppokit.graph/1`, described dense networks only. Our graphs are built when the run starts, so a block added in Studio trains
at once, without a compiler. This decision is written in [the design of the graphs](https://github.com/benoitfragit/PPOTrial/blob/master/docs/architecture/ppokit-graph-blocks.md) (in French).

**What the test proves, and does not.** The former learner and ours each learn the same small corridor game, with the same settings. This is a
check that both learn, not a comparison of their numbers.

## Where to plug something new

| To add | Start from | Change of the engine |
|---|---|---|
| a game | `ppokit-new`, or a `game.py` | none |
| a block of your own | [component/sdk.hpp](../PPOKit/include/ppokit/component/sdk.hpp), then name its library in `network.json` | none. A block with a memory is refused, and `export` refuses all of them |
| a block for everyone | see the list below | yes |
| a training setting | [ppo_parameter_specs.hpp](../PPOKit/engine/ppokit/core/ppo_parameter_specs.hpp): name, limits and default | yes, then the learner that reads it |
| a learning algorithm | the [five steps](reference/algorithms.md#add-an-algorithm), then its line in the catalog of Studio, [algorithm_catalog.cpp](../Studio/editor/training/algorithm_catalog.cpp) | a new brick; the others do not change |
| another learning engine | a library that answers [network_abi.h](../PPOKit/include/ppokit/network/network_abi.h), with [team_sdk.hpp](../PPOKit/include/ppokit/network/team_sdk.hpp) for a team; named in `project.json` | none, but no X-ray nor `export` |
| a command | [Tools/run](../Tools/run) | none |
| a page of Studio | its logic in [Studio/editor](../Studio/editor), tested without a window; its drawing in [Studio/views](../Studio/views), from [the shared parts](#a-page-of-studio) | none |

A block for everyone touches these places, in this order:

1. its arithmetic, in [blocks_extra.hpp](../PPOKit/engine/ppokit/graph/blocks_extra.hpp), and its node, in [nodes_extra.hpp](../PPOKit/engine/ppokit/graph/nodes_extra.hpp);
2. its name, its settings and its creation, in [block_graph_schema.cpp](../PPOKit/src/schema/block_graph_schema.cpp);
3. the editor, in [graph_document.cpp](../Studio/editor/documents/graph_document.cpp), and its settings in Studio, in [block_settings.cpp](../Studio/views/block_settings.cpp);
4. the C export, in [policy_export.cpp](../Tools/export/policy_export.cpp);
5. its tests, in [PPOKit/tests/graph](../PPOKit/tests/graph) and [Tools/tests/export](../Tools/tests/export).

## A page of Studio

A page knows nothing of the window. It takes a model, draws it, and gives back what was clicked: the window fills the model and acts.
The [Overview](../Studio/views/overview_view.hpp) is the one to copy.

Pages look alike because they are made of the same parts, in [Studio/ui](../Studio/ui). Use them before you write another one.

| To show | Use |
|---|---|
| the tabs, two or three actions, and the rare ones behind **...** | `ViewHeader`, in [page_header.hpp](../Studio/ui/page_header.hpp) |
| one subject, its figures, what is folded, or a page that is still empty | `BeginCard`, `DrawFigure`, `Fold`, `EmptyState`, in [card.hpp](../Studio/ui/card.hpp) |
| settings, one on each line, and what differs from the usual value | `BeginSettings`, in [settings_rows.hpp](../Studio/ui/settings_rows.hpp) |
| a number with **-** and **+** | `StepField`, in [step_field.hpp](../Studio/ui/step_field.hpp) |
| the same thing seen in two or three ways | `Segments`, in [segments.hpp](../Studio/ui/segments.hpp) |
| a question or a form over the page | `BeginDialog`, in [form_panel.hpp](../Studio/ui/form_panel.hpp) |
| a curve, a search, an icon | [plot_curve.hpp](../Studio/ui/plot_curve.hpp), [search_field.hpp](../Studio/ui/search_field.hpp), [studio_icons.hpp](../Studio/ui/studio_icons.hpp) |

Five habits make the rest:

- **Save** and **Revert** are there only when there is something to save.
- Nothing moves when a value arrives, when a message appears or when a program starts: its room is kept from the start.
- What is rarely needed is folded, or behind **...**. What explains is in a tooltip.
- A button that cannot be used is dimmed, and its tooltip says why.
- A text that does not fit ends with **...**, and its tooltip has all of it.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
