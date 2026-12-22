# Project templates

`ppokit-new` writes a project that already trains. Pick a template with `--template`;
`ppokit-new --list-templates` describes them, and the Studio shows them as cards under
**New project**.

```
ppokit-new <name> [--into DIR] [--template NAME] [--curriculum]
ppokit-new --list-templates
```

`<name>` uses lowercase letters, digits and `_`, and starts with a letter. `--curriculum`
switches the generated curriculum on (it is written in any case, switched off).

| Template | Teaches | Network | Validation gate | Measured to pass |
|---|---|---|---|---|
| `reach` (default) | PPO, continuous actions | MLP, Gaussian head | `myreach_smoke`: `success_rate >= 0.9`, `mean_length <= 30` | not timed |
| `pong` | PPO, discrete actions, a game to watch | MLP 2×32, categorical head | `success.rate >= 0.95` | 150, 150, 210 updates; about 2 s |
| `team` | MAPPO: 3 agents, shared actor, team critic, masked sets | entity encoders, attention, pooling | `success.rate >= 0.9` | 80, 120, 50 updates; 11 to 22 s |
| `memory` | a recurrent policy (`gru`): remember a signal | dense + GRU 16 | `success.rate >= 0.95` | 70, 90, 90 updates; 1 to 3 s |

"Measured to pass": seeds 1, 2 and 3 of `training.json`, installed package, Release, Linux,
2 cores shared with another build. Update counts are deterministic for a seed; seconds are
indicative. Pong, team and memory each have a confirmation suite on 32 seeds training never sees; all
nine runs passed it (pong 1.0 / 1.0 / 1.0, team 0.984 / 0.891 / 0.906, memory 1.0 / 1.0 /
1.0). Three seeds show that it learns; they are not a statistic.

## Build a template project

A template project has C++ sources (the task, and a visualiser for the viewer): build it
once. From the folder that contains the project:

```sh
ppokit-new squad --template team
cat > CMakeLists.txt <<'EOF'
cmake_minimum_required(VERSION 3.21)
project(MyAgents LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio 0.7 CONFIG REQUIRED)
add_subdirectory(squad)
EOF
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/ppostudio"
cmake --build build
```

With an installed PPOStudio, the build copies the project's libraries (`<name>_environment`,
`<name>_visualiser` for the templates that have one, and `ppokit_graph_network`) beside
`project.json`. Several projects can share one `CMakeLists.txt` (one `add_subdirectory`
each). Build everything, or just `<name>_environment` and, when present,
`<name>_visualiser`.

For the generated team project, run the following commands. For the default
template, use the [reach commands](#reach) below.

```sh
cd squad
ppokit-run train --project . --updates 600 --until-passed squad_validation --history-every 10
ppokit-run eval --project . --suite squad_confirmation
ppokit-run eval --replay --xray --project . --suite squad_validation
ppokit-viewer --view squad_visualiser --replay checkpoints/evaluation_squad_validation.ppkr
```

Each project has its own `README.md`: the task, what to watch while it learns, and how to
make it yours.

## reach

A point moves to a target in a plane: the smallest project that trains, the one to start
your own task from. Its suite `<name>_smoke` does not run during training, so train with
`--updates N` (100 by default) and evaluate afterwards:

```sh
ppokit-run train --project ./myreach --updates 300
ppokit-run eval --project ./myreach
```

```
evaluation 'myreach_smoke' at update 300: 20 episodes, passed  [success_rate 1 ok]  [mean_length 3.95 ok]
```

The current `reach` template builds only the environment. With an installed SDK,
its post-build step copies `myreach_environment` and `ppokit_graph_network` beside
`project.json`. If a library is missing, check that the environment target linked
successfully and that the generated project uses the installed package.

## pong

A paddle returns a bouncing ball by choosing left, stay or right. Explained step by step
in [PPO step by step](../tutorial-ppo.md). The same game ships ready to train, without a
build, in `share/PPOStudio/examples/pong` of the install.

## team

Three agents must each cover a different target, with shared reward channels. Explained in
[MAPPO step by step](../tutorial-mappo.md). Measured: agents blind to their teammates
(mates set masked, `target_lead` zeroed) never pass in 600 updates; a critic that sees
only the agent's own features still passes, about 1.4 times slower (110 / 180 / 80
updates). The centralized critic helps; it is not required on this small game.

## memory

A lamp lit at the first step only tells which door to take at the end of a corridor. At
the doors the observation is the same for both sides, so the policy must remember. The
actor and the critic each have a `gru` block of 16; training uses sequences of
`sequence_length` 16 steps.

Measured: with the GRU replaced by a dense layer of the same width, it never passes in 500
updates and the confirmation stays at 0.46 / 0.46 / 0.54, a coin toss. With an `lstm`
instead of the `gru` it passes at 40 / 80 / 110 updates. A policy with memory exports to C
(`ppokit-run export`), its state included.

## Curricula

Each new template ships a two-stage `curriculum.json`, off by default. Switch it on (**Environment →
Curriculum** in the Studio, `ppokit-new --curriculum`, or remove `"curriculumEnabled": false` from
`project.json`) and train with `--until-curriculum`:

```sh
ppokit-run train --project . --updates 2000 --until-curriculum
```

```
Curriculum stage 1/2 'slow'.
Training 'mypong' until the curriculum completes.
curriculum: Maintained: 0/7 successes; validation requires 80% over 50 episodes.
...
The curriculum ended the training at update 371, checkpoint saved.
```

Measured on seed 1: pong 371 updates, team 53, memory 16; validation and confirmation pass
in the three cases. Do not use `--until-passed` alone with a curriculum: Pong then stopped
at update 180, still in its first stage, and failed its confirmation (0.61).
