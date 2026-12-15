# Stabilisation de l'apprentissage {#stabilization}

Ce document décrit les options de stabilisation de PPOKit, communes à PPO (`GraphLearnerCore`) et
à MAPPO (`HostedTrainer` / `TeamGraphLearner`), les outils d'analyse (`ppokit-run rewards`,
`ppokit-run sweep`) et ce qui a été volontairement différé.

**Règle commune : tout est optionnel.** Sans clé nouvelle dans `training.json`, `task.json` ou
`network.json`, un projet s'entraîne, se charge et s'évalue exactement comme avant (mêmes octets
de checkpoint, même journal, mêmes replays). Les modèles versionnés existants ne sont ni
modifiés ni réentraînés, et leurs contrôles de compatibilité sont inchangés.

## Récapitulatif des options

| Option | Fichier, clé | Défaut (historique) | Effet |
|---|---|---|---|
| Normalisation des observations | `task.json`, groupe d'observation, `"normalize"` | absent (`none`) | entrées de l'acteur centrées-réduites |
| Normalisation des cibles du critique | `training.json` `ppo.value_normalization` | `none` | le critique régresse des retours normalisés |
| Écrêtage de la valeur | `ppo.value_clip` | `0` (désactivé) | bornage de V autour de V_old |
| LR de l'acteur adaptatif au KL | `ppo.learning_rate_schedule` | `constant` | `kl_adaptive` : ÷1,5 / ×1,5 |
| Bornes du LR adaptatif | `ppo.minimum_actor_learning_rate`, `ppo.maximum_actor_learning_rate` | `1e-6`, `1e-2` | |
| Calendrier d'entropie | `ppo.entropy_schedule`, `ppo.final_entropy_coefficient`, `ppo.entropy_schedule_updates` | `constant`, `0`, `1000` | `linear` ou `exponential` |
| Initialisation orthogonale | `network.json` racine, `"initialization"` | `uniform` | `orthogonal` |
| Canal de récompense à potentiel | `task.json` `rewards.<canal>.potential` | `false` | façonnage γΦ(s′) − Φ(s) |

Les nouvelles métriques (`actor_gradient_norm`, `critic_gradient_norm`,
`effective_actor_learning_rate`, `effective_critic_learning_rate`,
`effective_entropy_coefficient`, `value_clip_fraction`, `value_mean`, `value_deviation`,
`normalization_kl`) ont la même définition en PPO et en MAPPO ; l'aide du studio les décrit.
Les durées (`decide_seconds`, `environment_seconds`, `record_seconds`, `collection_seconds`,
`update_seconds`, `environment_steps_per_second`) sont écrites dans un objet `timing` séparé du
journal : elles dépendent de la machine, comme `elapsed_s`, et ne participent à aucune comparaison
de déterminisme.

## Normalisation des observations

Dans `task.json`, chaque groupe de l'observation de l'acteur peut porter `"normalize"` :

```json
"speed": { "fields": ["airspeed", "climb"],
           "normalize": { "mode": "fixed", "center": [100, 0], "scale": [50, 5], "clip": 3 } },
"red":   { "set": { "capacity": 4, "fields": ["x", "y", "alive"], "mask": "alive" },
           "normalize": "running" }
```

- `"none"` : rien (identique à l'absence de clé).
- `"fixed"` : `center` et `scale` donnés (un nombre ou un par champ) ; aucun état appris.
- `"running"` : moyenne et variance courantes par champ (algorithme de Welford, fusion de Chan),
  partagées par toutes les entités d'un ensemble (`set`) : une entité est normalisée de la même
  façon quel que soit son emplacement.
- Options : `clip` (défaut 10), `epsilon` (défaut 1e-8, ajouté à la variance), `exclude`
  (noms ou indices de champs laissés bruts).

Formule : `x' = clamp((x − centre) / échelle, −clip, +clip)`, calculée en double. Restent bruts :
le champ de présence (`mask`) d'un ensemble (exclu automatiquement), les entités absentes
(présence ≤ 0,5 : leurs zéros de remplissage ne sont pas déplacés), et en mode `running` un champ
tant que moins de deux valeurs ont été vues.

**Frontière de mise à jour.** Les statistiques `running` ne bougent qu'à un seul point déterministe
de chaque update : à la fin, après l'optimisation, toutes les lignes du rollout sont observées puis
publiées. La collecte suivante et l'update suivant lisent donc les mêmes statistiques que celles
avec lesquelles la politique a été entraînée. Le décalage de politique que cette publication
introduit est mesuré (`normalization_kl` : KL approchée `expm1(d) − d` entre la politique avec les
anciennes et les nouvelles statistiques, sur les lignes apprenables ; les acteurs récurrents
repartent de leurs états enregistrés). Le LR adaptatif au KL tient compte de cette valeur en MAPPO
(KL de l'update + KL de normalisation).

**Périmètre.** Seule l'observation de l'acteur est normalisée : la clé est refusée dans les
dispositions `critic` et `world`, et sur un groupe de masque d'actions catégoriel. En MAPPO, le mode
`running` est refusé pour un acteur à mémoire (non implémenté, voir « Différé »).

**Compatibilité.** La normalisation ne fait pas partie du contrat de l'environnement
(`SemanticHash`) : aucune DLL d'environnement n'est à reconstruire. Elle entre dans une identité
optionnelle de l'artefact, `normalization_v1`, écrite seulement quand une normalisation existe.
Un modèle entraîné sur observations brutes est donc refusé si `task.json` se met à normaliser, et
inversement, avec un message explicite ; un modèle existant sans normalisation garde exactement son
identité. Les statistiques `running` sont enregistrées dans le checkpoint (section
`observation_statistics`, juste après `actor`, dans le fichier de politique comme dans le fichier
d'entraînement) et relues à l'identique ; un checkpoint dont les statistiques sont invalides est
déclaré endommagé, jamais réinitialisé.

## Normalisation des cibles du critique

`value_normalization: "running"` : le critique apprend le retour dans une échelle normalisée, sa
sortie `v` représentant `moyenne + écart-type × v`. Tout ce qui est hors du critique garde l'échelle
de l'environnement : la collecte, le GAE et le bootstrap lisent la valeur dénormalisée, les
récompenses ne sont jamais remises à l'échelle, et les avantages comme la variance expliquée sont
ceux du learner historique. La perte du critique compare `v` à `Normalize(cible)`. Les statistiques
(moyenne, variance de toutes les cibles vues) sont publiées une fois par update, après le GAE et
avant la première époque. Avec moins de deux cibles, elles valent l'identité.

`value_clip > 0` ajoute l'écrêtage de la valeur de PPO :
`max((v − c)², (V_old + clamp(v − V_old, ±value_clip) − c)²)`, dans la même échelle normalisée ;
`value_clip_fraction` est la part des échantillons où le terme écrêté l'emporte (son gradient est
alors nul).

**PopArt différé.** PopArt (van Hasselt et al., 2016) réécrit les poids de la dernière couche du
critique à chaque mouvement des statistiques pour préserver ses sorties. Avec Adam, la forme exacte
doit aussi transformer les moments du premier et du second ordre de l'optimiseur, ce que PPOKit ne
fait pas aujourd'hui ; une version approchée modifierait implicitement l'état d'optimisation. Une
fois quelques milliers de cibles vues, le déplacement par update est faible et le critique le
rattrape. PopArt reste donc une évolution possible, pas une option de cette version.

Sections de checkpoint : `value_statistics` et `actor_learning_rate`, écrites après l'état du
générateur aléatoire, seulement quand l'option correspondante est active.

## Pas d'apprentissage

**LR adaptatif au KL** (`learning_rate_schedule: "kl_adaptive"`, nécessite `target_kl > 0`) :
après chaque update, le KL approché moyen sur tous les échantillons de l'acteur est comparé à
`target_kl` :

- KL > 2 × cible : taux ÷ 1,5 ;
- KL < cible / 2 : taux × 1,5 ;
- sinon : inchangé ;

puis borné à `[minimum_actor_learning_rate, maximum_actor_learning_rate]`. Le taux en vigueur fait
partie de l'état d'entraînement (une reprise continue avec lui). Le garde-fou KL existant est
inchangé : un minibatch au-delà de 1,5 × cible saute toujours son pas d'acteur. Le taux du critique
ne suit jamais le KL de l'acteur.

**Calendrier d'entropie** (`entropy_schedule: "linear"` ou `"exponential"`) : le coefficient va de
`entropy_coefficient` à `final_entropy_coefficient` en `entropy_schedule_updates` updates, puis y
reste (valeur exacte à la fin). Le mode exponentiel exige deux coefficients positifs. Le
coefficient ne dépend que du nombre d'updates faits : une reprise prend le même qu'un run continu.

## Initialisation orthogonale

`"initialization": "orthogonal"` à la racine de `network.json` : chaque couche dense (`Dense`, `Mlp`
et têtes) reçoit une matrice orthogonale (factorisation QR de Householder en double, signe
corrigé, transposée pour une matrice large), multipliée par un gain, et des biais nuls. Gains :
√2 après ReLU, 5/3 après tanh, 1 sans activation, **0,01** pour la tête de politique et **1** pour
la tête de valeur (Andrychowicz et al., 2021). Une couche de log-écart-type dépendant de l'état et
les autres nœuds gardent l'initialisation uniforme historique (±1/√fan_in). L'initialisation ne
change que les poids de départ d'un nouvel entraînement : elle n'entre pas dans l'empreinte du
graphe, et un checkpoint existant se recharge à l'identique.

## Profil recommandé pour un nouveau projet

`ppokit-new` écrit désormais ce profil dans `training.json` (les projets existants ne sont pas
touchés) :

| Clé | Valeur |
|---|---|
| `rollout_steps` | 512 |
| `minibatch` | 64 |
| `epochs` | 4 |
| `clip` | 0,2 |
| `lambda` | 0,95 |
| `actor_learning_rate`, `critic_learning_rate` | 3e-4 |
| `target_kl` | 0,01 |
| `max_gradient_norm` | 0,5 |
| `entropy_coefficient` | 0,01 |

Les options nouvelles (normalisations, LR adaptatif, entropie décroissante, init orthogonale) y
restent à leur valeur historique : elles s'activent projet par projet, après un balayage
(`ppokit-run sweep`) qui montre leur intérêt sur ce projet.

## Récompenses

### Canal à potentiel

`"potential": true` sur un canal de `task.json` : l'environnement y rapporte le potentiel Φ(s) de
l'état atteint, et `ppokit-run` (entraînement seulement) le remplace par `γ Φ(s′) − Φ(s)` avec le
`gamma` de l'entraînement. Φ(s₀) vaut 0 au début d'un épisode ; un agent terminé ou parti prend
Φ(s′) = 0 ; une troncature garde `γ Φ(s′)` (le bootstrap continue). Ce façonnage préserve la
politique optimale (Ng, Harada et Russell, 1999) tant que Φ ne dépend que de l'état et que la
terminaison est traitée ainsi. En évaluation et en jeu, le canal est rapporté tel quel.

### Analyseur

`ppokit-run rewards --project DIR | --journal FICHIER [--last N]` lit le journal et donne, par
canal et par étape du curriculum : part du signal, moyenne, variance, min/max, part d'activité,
somme actualisée moyenne par épisode, corrélation avec le retour, valeurs non finies, puis des
verdicts. Seuils (au moins 100 pas et 10 épisodes) :

| Verdict | Condition |
|---|---|
| non fini | au moins une valeur NaN ou infinie (exclue des chiffres) |
| jamais actif | aucune valeur non nulle |
| dominant | plus de 80 % de la valeur absolue totale |
| saturé | actif sur plus de 99 % des pas (n'agit que par la durée de l'épisode) |
| bruité | variance > 90 % de la variance totale avec moins de 50 % du signal |
| contradictoire | corrélation avec le retour < −0,5 |

### PID-Lagrangien (documentation seulement)

Une contrainte (par exemple « coût moyen par épisode ≤ d ») peut être tenue par un multiplicateur
λ ≥ 0 ajusté par un régulateur PID sur l'écart `J_c − d` (Stooke, Achiam et Abbeel, 2020), la
récompense apprise devenant `r − λ c`. Ce n'est **pas** implémenté : cela exige un critique de coût
séparé, une sauvegarde de λ et de l'intégrale dans le checkpoint et un réglage propre à chaque
projet. Aujourd'hui, une contrainte se traite par un canal de pénalité à poids fixe, ajusté par
balayage.

## Balayage : `ppokit-run sweep`

```
ppokit-run sweep --project DIR --spec FICHIER [--parallel N] [--resume]
```

```json
{
  "schema": "ppokit.sweep/1",
  "updates": 200,
  "seeds": [1, 2, 3],
  "settings": [ { "name": "base" },
                { "name": "kl", "ppo": { "learning_rate_schedule": "kl_adaptive", "target_kl": 0.01 } } ],
  "weights":  [ { "name": "base" }, { "name": "progress-x2", "rewards": { "progress": 2.0 } } ],
  "suite": "smoke",
  "rank_by": "success_rate",
  "threads": 1,
  "output": "lr.sweep"
}
```

Chaque run (réglages × poids × graine) entraîne une **copie** du projet (sans ses checkpoints) :
`train --fresh --updates N`, puis une évaluation indépendante `eval --suite S --model LATEST`, et
écrit `result.json`. `summary.json` et `summary.txt` classent les configurations par moyenne du
critère sur les graines (avec médiane, écart-type, min, max, retour moyen, portes passées,
transitions et transitions/s). Le projet source n'est jamais écrit et rien n'est promu en BEST.
Une sortie existante est refusée sans `--resume`, qui ne relance que les runs inachevés. `output`
est relatif au dossier de la spécification (défaut : `<nom>.sweep`) et doit être hors du projet :
une spécification rangée dans le projet doit donc nommer une sortie extérieure. Les seeds vont de 0
à 4294967295.

## Performance

Profil CPU mesuré avant toute optimisation (échantillonnage, CloudbreakPilot de PPOTrial, Release) :

| Poste | Part |
|---|---|
| Update (rétropropagation `MlpNode` 22,7 %, propagation 21,2 %) | 44,5 % |
| Environnement (JSBSim) | ~40 % |
| `expm1f` / `tanhf` | ~9 % |
| Collecte : décision 3,8 %, valeur 3,9 % | 7,7 % |

Conséquences :

- **Inférence groupée à la collecte, différée** : elle ne peut gagner qu'une partie des 7,7 % de
  la collecte, pour un changement de structure de la boucle de collecte.
- **SIMD / BLAS, différés** : l'update est déjà groupé (poids transposés, propagation par lots
  identique bit à bit à la version ligne par ligne) ; une réduction vectorisée changerait l'ordre
  des additions flottantes et donc les octets des checkpoints et des replays versionnés.
- Les pas d'environnement sont déjà parallélisés (`--threads auto`).

Les nouvelles options n'ajoutent rien au chemin historique quand elles sont désactivées : les
mesures de temps du journal (`timing`) permettent de suivre la répartition run par run.

## Compatibilité binaire

- L'ABI réseau passe à **6** : `PpokitUpdateStatistics` et `PpokitTeamSettings` ont de nouveaux
  champs. Une DLL d'équipe compilée contre l'ABI 5 est refusée avec un message ; il suffit de la
  recompiler. L'ABI d'environnement (8) est inchangée.
- Le backend rl_tools (`GaussianMlpLearner`) refuse `learning_rate_schedule`, `entropy_schedule`,
  `value_normalization` et `value_clip` hors de leurs valeurs par défaut : il ne les applique pas.
- Le journal et les checkpoints gardent leur format ; les champs et sections nouveaux sont écrits
  seulement quand ils servent et lus de façon optionnelle.

## Différé

- PopArt (voir plus haut) et le PID-Lagrangien.
- Normalisation des entrées du critique (dispositions `critic` / `world`).
- Normalisation `running` en MAPPO avec un acteur à mémoire.
- Studio : superposition des courbes d'un balayage, réglages de la normalisation, de
  l'initialisation et vue de l'analyseur (les nouveaux réglages PPO sont déjà dans la page
  d'entraînement).
- Inférence groupée à la collecte et SIMD (voir « Performance »).
