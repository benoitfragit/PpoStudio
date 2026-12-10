\mainpage PPOStudio

PPOStudio regroupe les outils PPO et MAPPO de PPOKit : le studio (`ppokit-studio`), le runner
(`ppokit-run`), le viewer (`ppokit-viewer`), le générateur de projets (`ppokit-new`), le
générateur de code (`ppokit-codegen`), l'outil d'artefacts (`ppokit-artifact`) et le SDK
(en-têtes, bibliothèques statiques, paquet CMake). Les exemples (mini-jeux, BluePatrol,
FlightControl3D, Cloudbreak…) sont dans [PPOTrial](https://github.com/benoitfragit/PPOTrial).

## Installer

PPOStudio se construit depuis ses sources, à un tag de version `v<version>` (chaque tag crée une
release de ce dépôt, sans binaires) ou à `main`, puis s'installe dans un dossier :

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --config Release
cmake --install build/release --config Release --prefix <dossier>
```

Un client peut aussi le construire dans son propre build avec `FetchContent` (c'est ce que fait
PPOTrial, `cmake/PPOStudio.cmake`). Le dossier installé contient :

| Dossier | Contenu |
| --- | --- |
| `bin/` | les programmes et la bibliothèque `ppokit_graph_network` |
| `include/` | les en-têtes du SDK (`ppokit/`), de rl_tools et de nlohmann/json |
| `lib/` | les bibliothèques statiques du SDK (suffixe `d` : Debug sous Windows, quand un build Debug est aussi installé) |
| `lib/cmake/PPOStudio/` | le paquet CMake et `PPOKitTask.cmake` |
| `share/PPOStudio/examples/pong/` | l'exemple Pong, prêt à entraîner : `ppokit-run train --project <copie> --until-passed pong_validation` |
| `share/doc/PPOStudio/` | licences, avis des dépendances et cette documentation (`html/`, avec `-DPPOSTUDIO_BUILD_DOCS=ON`) |

Plateformes vérifiées par la CI : Windows x64 avec MSVC (`/MD` et `/MDd`) et Linux x64 avec GCC.

## Construire un projet contre PPOStudio

```cmake
cmake_minimum_required(VERSION 3.21)
project(MonJeu LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(PPOStudio 0.3 CONFIG REQUIRED)

add_library(mon_jeu_environment SHARED environment.cpp)
target_link_libraries(mon_jeu_environment PRIVATE PPOKit::Core nlohmann_json::nlohmann_json)
set_target_properties(mon_jeu_environment PROPERTIES CXX_VISIBILITY_PRESET hidden PREFIX "")
ppokit_bind_task_contract(TARGET mon_jeu_environment TASK task.json HEADER mon_jeu_layout.hpp)
```

```
cmake -S . -B build -DCMAKE_PREFIX_PATH=<dossier de PPOStudio>
cmake --build build --config Release
```

`ppokit-new <nom> --curriculum` écrit un projet complet de ce type, prêt à entraîner.

Le paquet CMake fournit :

- les bibliothèques `PPOKit::Core`, `PPOKit::ComponentSdk`, `PPOKit::Component`,
  `PPOKit::Artifacts`, `PPOKit::Schema` (alias `PPOKit::Evaluation`), `PPOKit::Training`,
  `PPOKit::Network`, `PPOKit::Live`, `PPOKit::View`, `PPOKit::BackendRltools` ;
- les programmes importés sous leur nom : `ppokit-run`, `ppokit-new`, `ppokit-codegen`,
  `ppokit-artifact`, `ppokit_graph_network`, `ppokit-studio`, `ppokit-viewer` ;
- les fonctions de `PPOKitTask.cmake` : `ppokit_bind_task_contract`,
  `ppokit_generate_task_layout`, `ppokit_generate_networks`, `ppokit_embed_files`,
  `ppokit_register_program`, `ppokit_write_program_registry`.

## Lire la suite

- [Guide de PPOKit](../README.md) : projets, studio, runner, SDK, checkpoints, évaluation, curriculum.
- [Projets, agents et modèles](models-and-projects.md) : LATEST et BEST, qui possède quoi.
- [Graphes de blocs](graph-blocks.md) : encodeurs, attention, pooling du réseau.
- [Stabilisation de l'apprentissage](stabilization.md) : normalisations, pas d'apprentissage, entropie,
  initialisation, récompenses, balayage, profil recommandé.
- **Files / Classes** : la référence des en-têtes installés.

## Licences

Les programmes, les bibliothèques et les en-têtes sont sous la licence freeware de PPOStudio
(`LICENSE`) ; les en-têtes C ABI et SDK et les fichiers CMake sous MIT (`LICENSE-SDK`) ; les
dépendances sous leurs propres licences (`THIRD_PARTY_NOTICES.md`).
