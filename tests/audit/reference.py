# SPDX-FileCopyrightText: 2026 benoitfragit
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""One training update of PPOStudio, compared with known implementations.

PPOStudio and a reference start from the same weights and learn from the same steps. The reference is the unmodified code of
Stable-Baselines3 for PPO, DQN and SAC, and of its companion `imitation` for the copy of a teacher. What they do not offer, and MAPPO, use the formulas written here, with the layers,
the derivatives and the Adam of PyTorch in double precision. The figure is the distance between the two sets of weights
after the update, divided by the length of the update: 1e-6 says that both moved the same way to one part in a million.

A comparison that cannot fail proves nothing: `wrong_variants` puts known mistakes into the reference, which must show.

`python3 tests/audit/reference.py` needs no PPOStudio: it compares the two references of SAC with each other.
"""

import ctypes
import csv
import json
import math
import subprocess
import types
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from engine import TERMINATED, TRUNCATED, Learner, TeamLearner, floats

STEPS = 64
EPOCHS = 3
UPDATES = 2
GAMMA, LAMBDA, CLIP = 0.97, 0.9, 0.2
ACTOR_RATE, CRITIC_RATE = 0.003, 0.005


# The networks, in PyTorch ----------------------------------------------------------------------------------------------

class Pool(nn.Module):
    """conv2d, pool2d and dense, as one trunk on a picture of 2 x 8 x 8."""

    def __init__(self):
        super().__init__()
        self.convolution = nn.Conv2d(2, 5, 3)
        self.dense = nn.Linear(45, 12)

    def forward(self, x):
        picture = torch.relu(self.convolution(x.reshape(-1, 2, 8, 8)))
        return torch.relu(self.dense(functional.max_pool2d(picture, 2).flatten(1)))


class Entities(nn.Module):
    """entity_encoder, set_attention and masked_pool on 6 entities of 3 numbers and a mask."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 8)
        self.query, self.key, self.content = (nn.Linear(8, 8, bias=False) for _ in range(3))

    def forward(self, x):
        entities = x.reshape(-1, 6, 4)
        present = entities[:, :, 3] > 0
        kept = present[..., None].to(x.dtype)
        encoded = torch.tanh(self.encoder(entities)) * kept
        # Where nobody is present, everybody is looked at, then erased: a softmax over nothing has no value.
        seen = (present | ~present.any(1, keepdim=True))[:, None, :]
        attended = functional.scaled_dot_product_attention(self.query(encoded), self.key(encoded), self.content(encoded), seen)
        return ((encoded + attended) * kept).sum(1) / kept.sum(1).clamp(min=1)


class Heads(nn.Module):
    """The outputs of an actor: log-probability and entropy of the actions taken."""

    def __init__(self, width, actions):
        super().__init__()
        self.actions = actions
        for name, action in actions.items():
            setattr(self, name, nn.Linear(width, action.get("categories", len(action["names"]))))
            if action["head"] == "gaussian":
                getattr(self, name).register_parameter("log_deviation", nn.Parameter(torch.zeros(len(action["names"]))))

    def forward(self, features, taken):
        log_probability, entropy, column = 0.0, 0.0, 0
        for name, action in self.actions.items():
            layer, width = getattr(self, name), len(action["names"])
            chosen = taken[:, column:column + width]
            if action["head"] == "categorical":
                law = torch.distributions.Categorical(logits=layer(features))
                log_probability, entropy = log_probability + law.log_prob(chosen[:, 0]), entropy + law.entropy()
            else:
                law = torch.distributions.Bernoulli(logits=layer(features)) if action["head"] == "bernoulli" \
                    else torch.distributions.Normal(layer(features), layer.log_deviation.exp())
                log_probability, entropy = log_probability + law.log_prob(chosen).sum(1), entropy + law.entropy().sum(1)
            column += width
        return log_probability, entropy


class Network(nn.Module):
    """A trunk, or a memory, and what follows it."""

    def __init__(self, trunk, head):
        super().__init__()
        self.trunk, self.head = trunk, head
        self.recurrent = isinstance(trunk, (nn.GRU, nn.LSTM))

    def features(self, observations, starts=None, states=None):
        if not self.recurrent:
            return self.trunk(observations)
        # Each sequence starts from the state met while collecting.
        cuts = [*np.flatnonzero(starts), len(observations)]
        return torch.cat([self.trunk(observations[first:last], states[first])[0] for first, last in zip(cuts, cuts[1:])])

    def states(self, observations, fresh, state):
        """The state before each step with the present weights, and the last one."""
        zero = torch.zeros(1, self.trunk.hidden_size)
        zero = (zero, zero) if isinstance(self.trunk, nn.LSTM) else zero
        met = []
        with torch.no_grad():
            for observation, first in zip(observations, fresh):
                state = zero if first or state is None else state
                met.append(state)
                _, state = self.trunk(observation[None], state)
        return met, state


def loaded(network, values):
    """The weights of a checkpoint, put in the network in its order."""
    with torch.no_grad():
        for parameter, value in zip(network.parameters(), values, strict=True):
            parameter.copy_(torch.as_tensor(value).reshape(parameter.shape))
    return network


def weights(network):
    return [parameter.detach().double().numpy().ravel().copy() for parameter in network.parameters()]


def distance(ours, theirs, before):
    """The gap after the update, relative to the length of the update."""
    gap = sum(((a - b) ** 2).sum() for a, b in zip(ours, theirs, strict=True))
    move = sum(((a - b) ** 2).sum() for a, b in zip(before, theirs, strict=True))
    return float(np.sqrt(gap / move))


# The projects ----------------------------------------------------------------------------------------------------------

MOVE = {"move": {"head": "categorical", "names": ["m"], "categories": 3}}
PUSH = {"push": {"head": "gaussian", "names": ["a", "b"], "bounds": [-1, 1], "map": "clip"}}
FIRE = {"fire": {"head": "bernoulli", "names": ["fire"]}}
PERCEPTRON = {"t": {"type": "mlp", "layers": 2, "width": 16, "activation": "tanh"}}


def perceptron():
    return nn.Sequential(nn.Linear(5, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())


def case(observation, actions, nodes, trunk, width, edges=None, **settings):
    names = ["x", *nodes]
    return types.SimpleNamespace(observation=observation, size=observation.get("size", 24), actions=actions, nodes=nodes,
                                 trunk=trunk, width=width, edges=edges or [list(pair) for pair in zip(names, names[1:])],
                                 settings=settings, action_size=sum(len(action["names"]) for action in actions.values()))


PICTURE = {
    "c": {"type": "conv2d", "channels": 2, "height": 8, "width": 8, "filters": 5, "kernel": 3, "stride": 1, "activation": "relu"},
    "q": {"type": "pool2d", "mode": "max", "channels": 5, "height": 6, "width": 6, "kernel": 2},
    "d": {"type": "dense", "width": 12, "activation": "relu"}}
CASES = {
    "mlp, three kinds of actions": case({"size": 5}, {**PUSH, **FIRE, **MOVE}, PERCEPTRON, perceptron, 16,
                                        entropy_coefficient=0.01, max_gradient_norm=0.5, value_clip=0.2),
    "conv2d, pool2d, dense": case({"size": 128}, MOVE, PICTURE, Pool, 12, entropy_coefficient=0.02),
    "dense, layer_norm": case({"size": 6}, MOVE, {"d": {"type": "dense", "width": 10, "activation": "tanh"}, "n": {"type": "layer_norm"}},
                              lambda: nn.Sequential(nn.Linear(6, 10), nn.Tanh(), nn.LayerNorm(10)), 10),
    "gru": case({"size": 4}, MOVE, {"m": {"type": "gru", "width": 8}}, lambda: nn.GRU(4, 8), 8, sequence_length=16),
    "lstm": case({"size": 4}, MOVE, {"m": {"type": "lstm", "width": 8}}, lambda: nn.LSTM(4, 8), 8, sequence_length=16),
    "entity_encoder, set_attention, masked_pool": case(
        {"set": {"capacity": 6, "features": 4, "mask": "last"}}, MOVE,
        {"e": {"type": "entity_encoder", "width": 8, "activation": "tanh"}, "a": {"type": "set_attention", "residual": True},
         "p": {"type": "masked_pool", "mode": "mean"}}, Entities, 8),
}
BASELINE_CASES = {
    "PPO, continuous actions": case({"size": 5}, PUSH, PERCEPTRON, perceptron, 16),
    "PPO, a list of choices": case({"size": 5}, MOVE, PERCEPTRON, perceptron, 16, value_clip=0.2),
}


def write_json(file, value):
    file.write_text(json.dumps(value, indent=1), encoding="utf-8")


def write_project(folder, chosen, algorithm, settings, network=None):
    folder.mkdir(parents=True)
    last = list(chosen.nodes)[-1]

    def graph(outputs):
        return {"nodes": {"x": {"type": "input", "from": "observation.x"}, **chosen.nodes, **outputs},
                "edges": chosen.edges + [[last, name] for name in outputs]}

    write_json(folder / "task.json", {
        "schema": "ppokit.task/1", "name": "audit", "namespace": "audit", "observation": {"x": chosen.observation},
        "actions": chosen.actions, "rewards": {"Reward": {"label": "Reward"}}})
    write_json(folder / "network.json", network or {
        "schema": "ppokit.graph/2", "critic": graph({"value": {"type": "value"}}),
        "actor": graph({f"{name}_head": {"type": f"{action['head']}_head"} for name, action in chosen.actions.items()})})
    write_json(folder / "training.json", {"schema": "ppokit.train/1", "algorithm": algorithm, algorithm: settings})
    return folder


# PPO -------------------------------------------------------------------------------------------------------------------

def random_observation(chosen, random):
    observation = random.standard_normal(chosen.size).astype(np.float32)
    if "set" in chosen.observation:
        observation[3::4] = random.random(6) < 0.6
    return observation


def random_end(random):
    return int(random.choice([0] * 8 + [TERMINATED, TRUNCATED]))


def collect(learner, chosen, random):
    """STEPS steps decided by PPOStudio in a game of random numbers, given back to it."""
    steps = []
    observation = random_observation(chosen, random)
    for _ in range(STEPS):
        action, log_probability, value = learner.decide(observation, chosen.action_size)
        reward, end = float(np.float32(random.standard_normal())), random_end(random)
        following = random_observation(chosen, random)
        next_value = 0.0 if end == TERMINATED else learner.value(following)
        learner.append(observation, action, log_probability, value, reward, next_value, end)
        steps.append((observation, action, log_probability, value, reward, next_value, end))
        observation = random_observation(chosen, random) if end else following
    names = ("observations", "actions", "log_probabilities", "values", "rewards", "next_values", "ends")
    return types.SimpleNamespace(**{name: np.array(column, np.float64) for name, column in zip(names, zip(*steps))})


def advantages(steps, mistake=None):
    """Generalized advantage estimation. A game that ends has no future; one that is cut short has one, not observed."""
    result, trace = np.zeros_like(steps.rewards), 0.0
    for step in reversed(range(len(result))):
        end = steps.ends[step]
        no_future = end != 0 if mistake == "a cut episode counts as lost" else end == TERMINATED
        stops = end == TERMINATED if mistake == "advantages flow across cut episodes" else end != 0
        delta = steps.rewards[step] + (0 if no_future else GAMMA * steps.next_values[step]) - steps.values[step]
        trace = delta + GAMMA * LAMBDA * (0 if stops else trace)
        result[step] = trace
    return result


def adam(network, rate, mistake=None):
    return torch.optim.Adam(network.parameters(), rate, eps=1e-5 if mistake == "another epsilon in Adam" else 1e-8)


def descend(network, optimizer, loss, longest):
    optimizer.zero_grad()
    loss.backward()
    if longest:
        nn.utils.clip_grad_norm_(network.parameters(), longest)
    optimizer.step()


def surrogate(log_probability, collected, advantage):
    ratio = torch.exp(log_probability - collected)
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()


def value_loss(value, collected, target, clip):
    error = (value - target) ** 2
    if clip:
        error = torch.maximum(error, (collected + (value - collected).clamp(-clip, clip) - target) ** 2)
    return error.mean()


def ppo(install, folder, chosen, mistake=None):
    """The largest distance over UPDATES updates, for the actor and the critic."""
    settings = {"rollout_steps": STEPS, "minibatch": STEPS, "epochs": EPOCHS, "actor_learning_rate": ACTOR_RATE,
                "critic_learning_rate": CRITIC_RATE, "gamma": GAMMA, "lambda": LAMBDA, "seed": 5, **chosen.settings}
    learner = Learner(install, write_project(folder, chosen, "ppo", settings))
    random = np.random.default_rng(0)
    actor = Network(chosen.trunk(), Heads(chosen.width, chosen.actions))
    critic = Network(chosen.trunk(), nn.Linear(chosen.width, 1))
    optimizers = adam(actor, ACTOR_RATE, mistake), adam(critic, CRITIC_RATE, mistake)
    saved = learner.save()
    longest, worst = settings.get("max_gradient_norm", 0), 0.0
    actor_state = critic_state = None
    ended = True
    for _ in range(UPDATES):
        loaded(actor, saved.networks["actor"])
        loaded(critic, saved.networks["critic"])
        steps = collect(learner, chosen, random)
        observations, actions, old, values = (torch.as_tensor(column) for column in (
            steps.observations, steps.actions, steps.log_probabilities, steps.values))
        advantage = advantages(steps, mistake)
        target = torch.as_tensor(advantage + steps.values)
        advantage = torch.as_tensor((advantage - advantage.mean()) / np.sqrt(advantage.var() + 1e-8))
        starts = actor_states = critic_states = None
        if actor.recurrent:
            fresh = np.concatenate([[ended], steps.ends[:-1] > 0])
            actor_states, actor_state = actor.states(observations, fresh, actor_state)
            critic_states, critic_state = critic.states(observations, fresh, critic_state)
            starts, ended = fresh | (np.arange(STEPS) % settings["sequence_length"] == 0), steps.ends[-1] > 0
        for _ in range(EPOCHS):
            log_probability, entropy = actor.head(actor.features(observations, starts, actor_states), actions)
            loss = surrogate(log_probability, old, advantage) - settings.get("entropy_coefficient", 0) * entropy.mean()
            descend(actor, optimizers[0], loss, longest)
            value = critic.head(critic.features(observations, starts, critic_states))[:, 0]
            descend(critic, optimizers[1], value_loss(value, values, target, settings.get("value_clip", 0)), longest)
        learner.update()
        before, saved = saved, learner.save()
        for name, network in (("actor", actor), ("critic", critic)):
            worst = max(worst, distance(saved.networks[name], weights(network), before.networks[name]))
    return worst


def baseline_ppo(install, folder, chosen):
    """The same with the PPO of Stable-Baselines3: its buffer, its advantages, its losses and its optimizer."""
    import gymnasium
    import stable_baselines3

    rate = ACTOR_RATE
    settings = {"rollout_steps": STEPS, "minibatch": STEPS, "epochs": EPOCHS, "actor_learning_rate": rate, "critic_learning_rate": rate,
                "gamma": GAMMA, "lambda": LAMBDA, "seed": 5, "max_gradient_norm": 0, **chosen.settings}
    settings.pop("value_clip", None)
    learner = Learner(install, write_project(folder, chosen, "ppo", settings))

    class Game(gymnasium.Env):
        observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (chosen.size,), np.float32)
        action_space = gymnasium.spaces.Discrete(3) if chosen.actions is MOVE else gymnasium.spaces.Box(-1, 1, (2,), np.float32)

    # One optimizer for both networks there: no common gradient limit, and the same rate.
    model = stable_baselines3.PPO(
        "MlpPolicy", Game(), learning_rate=rate, n_steps=STEPS, batch_size=STEPS, n_epochs=EPOCHS, gamma=GAMMA, gae_lambda=LAMBDA,
        clip_range=CLIP, ent_coef=0.0, vf_coef=1.0, max_grad_norm=1e9, device="cpu",
        policy_kwargs={"net_arch": {"pi": [16, 16], "vf": [16, 16]}, "optimizer_kwargs": {"eps": 1e-8}})
    model.set_logger(stable_baselines3.common.logger.Logger(None, []))
    policy, buffer = model.policy, model.rollout_buffer
    deviation = [policy.log_std] if chosen.actions is not MOVE else []
    parts = {"actor": [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters(), *deviation],
             "critic": [*policy.mlp_extractor.value_net.parameters(), *policy.value_net.parameters()]}
    random, saved, worst, ended = np.random.default_rng(0), learner.save(), 0.0, True
    for _ in range(UPDATES):
        for name, parameters in parts.items():
            loaded(types.SimpleNamespace(parameters=lambda parameters=parameters: parameters), saved.networks[name])
        steps = collect(learner, chosen, random)
        buffer.reset()
        for step in range(STEPS):
            # As its collect_rollouts: a cut episode gets the value of its last observation in the reward.
            reward = steps.rewards[step] + (GAMMA * steps.next_values[step] if steps.ends[step] == TRUNCATED else 0)
            buffer.add(steps.observations[step][None], steps.actions[step][None], np.array([reward]), np.array([ended]),
                       torch.tensor([steps.values[step]]), torch.tensor([steps.log_probabilities[step]]))
            ended = steps.ends[step] > 0
        buffer.compute_returns_and_advantage(torch.tensor([steps.next_values[-1]]), np.array([ended]))
        model.train()
        learner.update()
        before, saved = saved, learner.save()
        for name, parameters in parts.items():
            theirs = weights(types.SimpleNamespace(parameters=lambda parameters=parameters: parameters))
            worst = max(worst, distance(saved.networks[name], theirs, before.networks[name]))
    return worst


# DQN -------------------------------------------------------------------------------------------------------------------

REPLAY, BATCH, GRADIENT_STEPS, TARGET_EVERY, DQN_RATE = 100, 32, 5, 3, 0.002


class Draws:
    """The generator of PPOStudio, taken from its training file: the same steps are then drawn from the replay memory."""

    def __init__(self, checkpoint):
        words = checkpoint.generator
        self.random = np.random.RandomState()
        self.random.set_state(("MT19937", words[:624].astype(np.uint32), int(words[624]) if len(words) > 624 else 624))

    def uniform(self):
        return self.random.random_sample()

    def below(self, count):
        return min(count - 1, int(self.uniform() * count))

    def normal(self):
        first, second = self.uniform(), self.uniform()
        return math.sqrt(-2 * math.log(1 - first)) * math.cos(2 * math.pi * second)

    def normals(self, rows, columns):
        return np.array([[self.normal() for _ in range(columns)] for _ in range(rows)])


def dqn(install, folder, loss="huber", double=False, baseline=False):
    """The replay memory, the targets and the loss of DQN; with `baseline`, those of Stable-Baselines3."""
    chosen = BASELINE_CASES["PPO, a list of choices"] if baseline else CASES["conv2d, pool2d, dense"]
    settings = {"rollout_steps": STEPS, "replay_steps": REPLAY, "minibatch": BATCH, "gradient_steps": GRADIENT_STEPS,
                "learning_rate": DQN_RATE, "target_every": TARGET_EVERY, "gamma": GAMMA, "double_targets": "on" if double else "off",
                "loss": loss, "max_gradient_norm": 1.0, "seed": 4, "initial_exploration": 1.0, "final_exploration": 1.0}
    learner = Learner(install, write_project(folder, chosen, "dqn", settings))
    train, network, target = (baseline_dqn if baseline else own_dqn)(chosen, loss, double)
    random, saved, worst = np.random.default_rng(1), learner.save(), 0.0
    memory, steps = [None] * REPLAY, 0
    observation = random_observation(chosen, random)
    for update in range(UPDATES + 1):
        loaded(network, saved.networks["actor"])
        loaded(target, saved.networks["dqn_target"])
        actions = []
        for step in range(STEPS):
            action, log_probability, value = learner.decide(observation, 1)
            reward, end = float(np.float32(2 * random.standard_normal())), random_end(random)
            following = random_observation(chosen, random)
            if end != TERMINATED:
                learner.value(following)
            learner.append(observation, action, log_probability, value, reward, 0.0, end)
            memory[(update * STEPS + step) % REPLAY] = (observation, int(action[0]), reward, following, end == TERMINATED)
            actions.append(int(action[0]))
            observation = random_observation(chosen, random) if end else following
        draws = Draws(saved)
        # The collection drew twice for each step: to explore or not, then the action.
        replayed = [(draws.below(1), draws.below(3))[1] for _ in range(STEPS)]
        if replayed != actions:
            raise RuntimeError("DQN did not draw its actions from the generator that it saved")
        full = min(REPLAY, (update + 1) * STEPS)
        for _ in range(GRADIENT_STEPS):
            batch = [memory[draws.below(full)] for _ in range(BATCH)]
            train([np.array(column) for column in zip(*batch)])
            steps += 1
            if steps % TARGET_EVERY == 0:
                target.load_state_dict(network.state_dict())
        learner.update()
        before, saved = saved, learner.save()
        worst = max(worst, distance(saved.networks["actor"], weights(network), before.networks["actor"]),
                    distance(saved.networks["dqn_target"], weights(target), before.networks["actor"]))
    return worst


def own_dqn(chosen, loss, double):
    network, target = (nn.Sequential(chosen.trunk(), nn.Linear(chosen.width, 3)) for _ in range(2))
    optimizer = adam(network, DQN_RATE)
    error = functional.smooth_l1_loss if loss == "huber" else lambda value, wanted: 0.5 * functional.mse_loss(value, wanted)

    def train(batch):
        observations, actions, rewards, following, over = (torch.as_tensor(column) for column in batch)
        with torch.no_grad():
            future = target(following.double())
            best = (network(following.double()) if double else future).argmax(1, keepdim=True)
            wanted = rewards + GAMMA * future.gather(1, best)[:, 0] * ~over
        value = network(observations.double()).gather(1, actions[:, None])[:, 0]
        descend(network, optimizer, error(value, wanted), 1.0)

    return train, network, target


def baseline_dqn(chosen, _loss, _double):
    import gymnasium
    import stable_baselines3
    from stable_baselines3.common.type_aliases import ReplayBufferSamples

    class Game(gymnasium.Env):
        observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (chosen.size,), np.float32)
        action_space = gymnasium.spaces.Discrete(3)

    model = stable_baselines3.DQN(
        "MlpPolicy", Game(), learning_rate=DQN_RATE, buffer_size=REPLAY, batch_size=BATCH, gamma=GAMMA, max_grad_norm=1.0, device="cpu",
        policy_kwargs={"net_arch": [16, 16], "activation_fn": nn.Tanh, "optimizer_kwargs": {"eps": 1e-8}})
    model.set_logger(stable_baselines3.common.logger.Logger(None, []))

    def train(batch):
        observations, actions, rewards, following, over = (torch.as_tensor(column).float() for column in batch)
        samples = ReplayBufferSamples(observations, actions[:, None].long(), following, over[:, None], rewards[:, None])
        # Only the draw is replaced, so that both learn from the same steps.
        model.replay_buffer.sample = lambda *_arguments, **_options: samples
        model.train(1, BATCH)

    return train, model.q_net, model.q_net_target


# SAC -------------------------------------------------------------------------------------------------------------------

# target_rate is far above its usual 0.005, or the targets would move so little that single precision alone gives them a distance of
# 5e-5. entropy_per_action is not far from the entropy of a new policy: the temperature then depends on each part of its formula.
SAC = {"rollout_steps": STEPS, "random_steps": 40, "replay_steps": REPLAY, "minibatch": BATCH, "gradient_steps": GRADIENT_STEPS,
       "learning_rate": 0.003, "critic_learning_rate": 0.01, "target_rate": 0.1, "gamma": GAMMA, "max_gradient_norm": 0,
       "temperature": "automatic", "initial_temperature": 0.5, "entropy_per_action": 0.3, "seed": 6}


class ActionCritic(nn.Module):
    """The value of an observation and an action, side by side."""

    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, observations, actions):
        return self.trunk(torch.cat([observations, actions], 1))[:, 0]


class GroupsCritic(nn.Module):
    """The same with two groups of actions, read apart, in another order than in the task, after a layer on the observation."""

    def __init__(self):
        super().__init__()
        self.seen = nn.Linear(5, 8)
        self.trunk = nn.Sequential(nn.Linear(11, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, observations, actions):
        return self.trunk(torch.cat([actions[:, 2:], torch.tanh(self.seen(observations)), actions[:, :2]], 1))[:, 0]


# The bounds are not those of tanh, on purpose: SAC must learn from the action in [-1, 1], whatever they are.
SQUASHED = {"push": {"head": "gaussian", "names": ["a", "b"], "bounds": [-2, 3], "map": "tanh"}}
GROUPS = {**SQUASHED, "turn": {"head": "gaussian", "names": ["c"], "bounds": [0, 10], "map": "tanh"}}
SIDE_BY_SIDE = {
    "nodes": {"x": {"type": "input", "from": "observation.x"}, "a": {"type": "input", "from": "action"}, "j": {"type": "concat"},
              **PERCEPTRON, "value": {"type": "value"}},
    "edges": [["x", "j.in1"], ["a", "j.in2"], ["j", "t"], ["t", "value"]]}
APART = {
    "nodes": {"x": {"type": "input", "from": "observation.x"}, "p": {"type": "input", "from": "action.push"},
              "u": {"type": "input", "from": "action.turn"}, "d": {"type": "dense", "width": 8, "activation": "tanh"},
              "j": {"type": "concat"}, "t": {"type": "mlp", "layers": 1, "width": 16, "activation": "tanh"}, "value": {"type": "value"}},
    "edges": [["x", "d"], ["u", "j.in1"], ["d", "j.in2"], ["p", "j.in3"], ["j", "t"], ["t", "value"]]}


def sac_case(actions, critic, critic_graph, log_deviations=(-20, 2), **settings):
    chosen = case({"size": 5}, actions, PERCEPTRON, perceptron, 16, **settings)
    chosen.critic, chosen.critic_graph, chosen.log_deviations = critic, critic_graph, log_deviations
    return chosen


SAC_PARTS = ("actor", "sac_critic1", "sac_critic2", "sac_target1", "sac_target2", "sac_log_temperature")
SAC_BASELINE = sac_case(SQUASHED, ActionCritic, SIDE_BY_SIDE, learning_rate=0.003, critic_learning_rate=0.003)
SAC_CASES = {
    "learned temperature, two learning rates": sac_case(SQUASHED, ActionCritic, SIDE_BY_SIDE),
    "fixed temperature": sac_case(SQUASHED, ActionCritic, SIDE_BY_SIDE, temperature="fixed", initial_temperature=0.2),
    # Some of the gradients are above the limit, not all: Adam hides a factor common to all of them.
    "limited gradients": sac_case(SQUASHED, ActionCritic, SIDE_BY_SIDE, max_gradient_norm=0.45),
    # Narrow bounds of the deviation: some rows are beyond, where no gradient may pass.
    "two groups of actions, narrow deviations": sac_case(GROUPS, GroupsCritic, APART, (-0.3, 0.3)),
}
SAC_MISTAKES = ("no correction for tanh", "one critic instead of two", "the temperature taken after its step",
                "a cut episode counts as lost")


def write_sac_project(folder, chosen, settings):
    low, high = chosen.log_deviations
    head = {"type": "gaussian_head", "log_std": "state", "log_std_min": low, "log_std_max": high}
    actor = {"nodes": {"x": {"type": "input", "from": "observation.x"}, **chosen.nodes, "command": head},
             "edges": [["x", "t"], ["t", "command"]]}
    return write_project(folder, chosen, "sac", settings, {"schema": "ppokit.graph/2", "actor": actor, "critic": chosen.critic_graph})


class SacActor(nn.Module):
    """A Gaussian whose deviation depends on the observation, through tanh. Its numbers are in the order of the checkpoint."""

    def __init__(self, chosen):
        super().__init__()
        self.trunk = chosen.trunk()
        self.mean, self.log_deviation = (nn.Linear(chosen.width, chosen.action_size) for _ in range(2))
        self.limits = chosen.log_deviations

    def latent(self, observations, noise):
        features = self.trunk(observations)
        log_deviation = self.log_deviation(features).clamp(*self.limits)
        return self.mean(features) + log_deviation.exp() * noise, log_deviation

    def forward(self, observations, noise, corrected=True):
        """The action in [-1, 1] and its log-probability: equation 26 of the paper, with the 1e-6 that everybody adds."""
        latent, log_deviation = self.latent(observations, noise)
        action = torch.tanh(latent)
        log_probability = (-noise ** 2 / 2 - log_deviation - math.log(2 * math.pi) / 2).sum(1)
        return action, log_probability - (torch.log(1 - action ** 2 + 1e-6).sum(1) if corrected else 0)


def part(parameters):
    return types.SimpleNamespace(parameters=lambda: parameters)


class OwnSac:
    """The formulas of arXiv:1812.05905: the critics learn equation 5, the actor equation 9, the temperature equation 18.

    As Stable-Baselines3 and unlike the paper, the temperature is learned first, on its logarithm, and the rest of the step
    uses its former value."""

    def __init__(self, chosen, settings, mistake=None):
        self.settings, self.mistake, self.memory, self.steps = settings, mistake, {}, 0
        self.actor = SacActor(chosen)
        self.critics, self.targets = ([chosen.critic() for _ in range(2)] for _ in range(2))
        self.log_temperature = nn.Parameter(torch.tensor([math.log(settings["initial_temperature"])]))
        both = part([parameter for critic in self.critics for parameter in critic.parameters()])
        temperature = part([self.log_temperature])
        rate, critic_rate = settings["learning_rate"], settings["critic_learning_rate"]
        self.learned = {"actor": (self.actor, adam(self.actor, rate)), "critics": (both, adam(both, critic_rate)),
                        "temperature": (temperature, adam(temperature, critic_rate))}
        self.parts = dict(zip(SAC_PARTS, (self.actor, *self.critics, *self.targets, temperature)))

    def remember(self, observation, action, reward, following, end):
        over = end != 0 if self.mistake == SAC_MISTAKES[3] else end == TERMINATED
        self.memory[self.steps % self.settings["replay_steps"]] = (observation, action, reward, following, over)
        self.steps += 1

    def lowest(self, critics, observations, actions):
        first, second = (critic(observations, actions) for critic in critics)
        return first if self.mistake == SAC_MISTAKES[1] else torch.minimum(first, second)

    def train(self, draws):
        for _ in range(self.settings["gradient_steps"]):
            batch = [self.memory[draws.below(len(self.memory))] for _ in range(self.settings["minibatch"])]
            self.step(*(torch.as_tensor(np.array(column)).to(self.log_temperature.dtype) for column in zip(*batch)), draws)

    def step(self, observations, actions, rewards, following, over, draws):
        settings, corrected = self.settings, self.mistake != SAC_MISTAKES[0]
        limit = settings["max_gradient_norm"]

        def noise():
            return torch.as_tensor(draws.normals(*actions.shape)).to(actions.dtype)

        action, log_probability = self.actor(observations, noise(), corrected)
        temperature = self.log_temperature.detach().exp()
        if settings["temperature"] == "automatic":
            missing = log_probability.detach() + settings["entropy_per_action"] * actions.shape[1]
            descend(*self.learned["temperature"], -(self.log_temperature * missing).mean(), 0)
            if self.mistake == SAC_MISTAKES[2]:
                temperature = self.log_temperature.detach().exp()
        with torch.no_grad():
            next_action, next_log_probability = self.actor(following, noise(), corrected)
            future = self.lowest(self.targets, following, next_action) - temperature * next_log_probability
            wanted = rewards + settings["gamma"] * (1 - over) * future
        descend(*self.learned["critics"], sum(((critic(observations, actions) - wanted) ** 2).mean() / 2 for critic in self.critics), limit)
        descend(*self.learned["actor"], (temperature * log_probability - self.lowest(self.critics, observations, action)).mean(), limit)
        with torch.no_grad():
            for critic, target in zip(self.critics, self.targets):
                for learned, followed in zip(critic.parameters(), target.parameters()):
                    followed.copy_((1 - settings["target_rate"]) * followed + settings["target_rate"] * learned)


class BaselineSac:
    """The SAC of Stable-Baselines3: its replay buffer, its losses, its optimizers and its targets."""

    def __init__(self, chosen, settings, mistake=None):
        import gymnasium
        import stable_baselines3
        from stable_baselines3.common.torch_layers import FlattenExtractor

        class Game(gymnasium.Env):
            observation_space = gymnasium.spaces.Box(-np.inf, np.inf, (chosen.size,), np.float32)
            action_space = gymnasium.spaces.Box(-1, 1, (chosen.action_size,), np.float32)

        class Precise(FlattenExtractor):
            """The model casts its observations to single precision: this takes them back to the precision of its weights."""

            def forward(self, observations):
                return super().forward(observations).to(torch.get_default_dtype())

        if mistake or settings["learning_rate"] != settings["critic_learning_rate"] or settings["max_gradient_norm"]:
            raise ValueError("Stable-Baselines3 has one learning rate, no limit on the gradients and no mistake of ours")
        self.settings = settings
        self.model = stable_baselines3.SAC(
            "MlpPolicy", Game(), learning_rate=settings["learning_rate"], buffer_size=settings["replay_steps"], gamma=settings["gamma"],
            tau=settings["target_rate"], ent_coef=f"auto_{settings['initial_temperature']}",
            target_entropy=settings["entropy_per_action"] * chosen.action_size, device="cpu",
            policy_kwargs={"net_arch": [16, 16], "activation_fn": nn.Tanh, "features_extractor_class": Precise})
        self.model.set_logger(stable_baselines3.common.logger.Logger(None, []))
        critics, targets = self.model.critic.q_networks, self.model.critic_target.q_networks
        self.parts = dict(zip(SAC_PARTS, (self.model.actor, *critics, *targets, part([self.model.log_ent_coef]))))

    def remember(self, observation, action, reward, following, end):
        self.model.replay_buffer.add(observation[None], following[None], action[None], np.array([reward]), np.array([end != 0]),
                                     [{"TimeLimit.truncated": end == TRUNCATED}])

    def train(self, draws):
        """Its own train(), whose two sources of randomness give the numbers that PPOStudio draws: the places in the replay
        buffer, which it asks to numpy, and the normal noise of its actions, which it asks to torch.distributions. The order
        in which it asks is its own, and must be that of PPOStudio. Nothing else is replaced."""
        def places(low, high, size):
            # It also draws the environment of each step, among the only one: PPOStudio draws nothing for that.
            return np.array([low + draws.below(high - low) if high > 1 else 0 for _ in range(int(np.prod(size)))])

        def noise(shape, dtype, device):
            return torch.as_tensor(draws.normals(*shape), dtype=dtype, device=device)

        with mock.patch("numpy.random.randint", places), mock.patch("torch.distributions.normal._standard_normal", noise):
            self.model.train(self.settings["gradient_steps"], self.settings["minibatch"])


class StandIn:
    """OwnSac behind the calls of Learner, with the draws of PPOStudio: it takes its place to compare the two references with
    each other, and to try this file without it."""

    def __init__(self, chosen, settings, mistake=None):
        torch.manual_seed(settings["seed"])
        self.sac, self.settings, self.steps = OwnSac(chosen, settings, mistake), settings, 0
        for critic, target in zip(self.sac.critics, self.sac.targets):
            target.load_state_dict(critic.state_dict())
        self.draws = Draws(types.SimpleNamespace(generator=self.generator(np.random.RandomState(settings["seed"]))))

    @staticmethod
    def generator(random):
        _, words, place, *_ = random.get_state()
        return np.append(words.astype(np.uint64), np.uint64(place))

    def decide(self, observation, action_size):
        self.steps += 1
        if self.steps <= self.settings["random_steps"]:
            action = np.array([2 * self.draws.uniform() - 1 for _ in range(action_size)])
            latent = np.arctanh(action.clip(1e-6 - 1, 1 - 1e-6))
        else:
            with torch.no_grad():
                latent = self.sac.actor.latent(*(torch.as_tensor(row).to(self.sac.log_temperature.dtype)
                                                 for row in (observation[None], self.draws.normals(1, action_size))))[0][0].numpy()
        return latent.astype(np.float32), 0.0, 0.0

    def value(self, observation):
        self.following = observation
        return 0.0

    def append(self, observation, latent, _log_probability, _value, reward, _next_value, end):
        # As the engine, it never sees what follows a step that terminates.
        following = np.zeros_like(observation) if end == TERMINATED else self.following
        self.sac.remember(observation, np.tanh(latent.astype(np.float64)).astype(np.float32), np.float32(reward), following, end)

    def update(self):
        self.sac.train(self.draws)

    def save(self):
        return types.SimpleNamespace(networks={name: weights(network) for name, network in self.sac.parts.items()},
                                     generator=self.generator(self.draws.random))


def compare_sac(learner, chosen, settings, reference):
    """The largest distance over the updates, for each part of SAC."""
    random, saved, worst = np.random.default_rng(2), learner.save(), dict.fromkeys(SAC_PARTS, 0.0)
    start = saved.networks
    if abs(start["sac_log_temperature"][0][0] - math.log(settings["initial_temperature"])) > 1e-6:
        raise RuntimeError("SAC did not start from its initial temperature")
    if any((a != b).any() for number in "12" for a, b in zip(start[f"sac_critic{number}"], start[f"sac_target{number}"], strict=True)):
        raise RuntimeError("the targets of SAC did not start as copies of its critics")
    actor, steps = SacActor(chosen).double(), 0
    observation = random_observation(chosen, random)
    for _ in range(UPDATES + 1):
        for name, network in reference.parts.items():
            loaded(network, saved.networks[name])
        loaded(actor, saved.networks["actor"])
        draws = Draws(saved)
        for _ in range(STEPS):
            latent, log_probability, value = learner.decide(observation, chosen.action_size)
            action = np.tanh(latent.astype(np.float64))
            if steps < settings["random_steps"]:
                drawn = np.array([2 * draws.uniform() - 1 for _ in action]).clip(1e-6 - 1, 1 - 1e-6)
            else:
                rows = torch.as_tensor(observation[None]).double(), torch.as_tensor(draws.normals(1, chosen.action_size))
                drawn = np.tanh(actor.latent(*rows)[0][0].detach().numpy())
            if abs(action - drawn).max() > 1e-5:
                raise RuntimeError("SAC did not draw its actions from the generator that it saved")
            reward, end = float(np.float32(random.standard_normal())), random_end(random)
            following = random_observation(chosen, random)
            if end != TERMINATED:
                learner.value(following)
            learner.append(observation, latent, log_probability, value, reward, 0.0, end)
            reference.remember(observation, action.astype(np.float32), np.float32(reward), following, end)
            observation = random_observation(chosen, random) if end else following
            steps += 1
        reference.train(draws)
        learner.update()
        before, saved = saved, learner.save()
        for name, network in reference.parts.items():
            theirs = weights(network)
            if name == "sac_log_temperature" and settings["temperature"] == "fixed":
                # It has no length to divide by: it must not move at all.
                gap = float(saved.networks[name][0][0] != theirs[0][0])
            else:
                gap = distance(saved.networks[name], theirs, before.networks[name])
            worst[name] = max(worst[name], gap)
    return worst


def sac(install, folder, chosen, reference=OwnSac, mistake=None):
    settings = {**SAC, **chosen.settings}
    learner = Learner(install, write_sac_project(folder, chosen, settings))
    return max(compare_sac(learner, chosen, settings, reference(chosen, settings, mistake)).values())


def references_of_sac():
    """Without PPOStudio: Stable-Baselines3 against the formulas written here, right then wrong. The distance of each part."""
    settings, found = {**SAC, **SAC_BASELINE.settings}, {}
    # In single precision the stand-in rounds as an engine does: what a right one should leave.
    for name, precision, mistake in (("the same", torch.float64, None), ("the same, in single precision", torch.float32, None),
                                     *((mistake, torch.float64, mistake) for mistake in SAC_MISTAKES)):
        torch.set_default_dtype(precision)
        learner = StandIn(SAC_BASELINE, settings, mistake)
        torch.set_default_dtype(torch.float64)
        found[name] = compare_sac(learner, SAC_BASELINE, settings, BaselineSac(SAC_BASELINE, settings))
    return found


# Imitation -------------------------------------------------------------------------------------------------------------

LINES, EPISODE = 105, 7
IMITATION = {"learning_rate": 0.003, "minibatch": 32, "gradient_steps": 5, "loss": "squared", "seed": 4}
MAPPED = {"push": {"head": "gaussian", "names": ["a", "b"], "bounds": [-2, 3], "map": "tanh"}}
SLIDE = {"push": {"head": "gaussian", "names": ["a", "b"], "bounds": [0, 10], "map": "clip"}}
IMITATION_BASELINES = {
    "imitation, commands": case({"size": 5}, SLIDE, PERCEPTRON, perceptron, 16, loss="likelihood"),
    "imitation, a list of choices": case({"size": 5}, MOVE, PERCEPTRON, perceptron, 16, loss="likelihood"),
}
IMITATION_CASES = {
    "squared loss, three kinds of actions": case({"size": 5}, {**MAPPED, **FIRE, **MOVE}, PERCEPTRON, perceptron, 16),
    "squared loss, clipped commands": case({"size": 5}, SLIDE, PERCEPTRON, perceptron, 16, max_gradient_norm=0.05),
    "likelihood, three kinds of actions": case({"size": 5}, {**MAPPED, **FIRE, **MOVE}, PERCEPTRON, perceptron, 16, loss="likelihood"),
}
IMITATION_MISTAKES = ("the action of the next line", "the bounds of the commands forgotten", "an episode kept aside is learned from",
                      "a choice that weighs double")


def write_demonstrations(folder, chosen):
    """Lines of random numbers, in the text file that a teacher would leave: given back as PPOStudio must read them."""
    random = np.random.default_rng(6)
    observations = np.array([random_observation(chosen, random) for _ in range(LINES)])
    columns = []
    for action in chosen.actions.values():
        for _ in action["names"]:
            if action["head"] == "gaussian":
                low, high = action["bounds"]
                # Some are on the bounds, where the likelihood of tanh would be infinite.
                columns.append((low + (high - low) * random.random(LINES) * 1.1).clip(low, high))
            else:
                columns.append(random.integers(0, action.get("categories", 2), LINES).astype(float))
    commands = np.array(columns, np.float32).T
    (folder / "demonstrations").mkdir()
    with open(folder / "demonstrations" / "teacher.csv", "w", newline="", encoding="utf-8") as file:
        rows = csv.writer(file)
        rows.writerow(["episode", *(f"observation.x[{index}]" for index in range(chosen.size)),
                       *(f"action.{name}.{component}" for name, action in chosen.actions.items() for component in action["names"])])
        for line in range(LINES):
            rows.writerow([line // EPISODE, *map(repr, map(float, observations[line])), *map(repr, map(float, commands[line]))])
    return observations, commands


class OwnImitation:
    """The two losses of the copy, as imitation_algorithm.hpp states them, with the derivatives and the Adam of PyTorch."""

    def __init__(self, chosen, settings, mistake=None):
        self.actions, self.settings, self.mistake = chosen.actions, settings, mistake
        self.actor = Network(chosen.trunk(), Heads(chosen.width, chosen.actions))
        self.parameters = list(self.actor.parameters())
        self.optimizer = adam(self.actor, settings["learning_rate"])

    def loss(self, observations, commands):
        features, total, column = self.actor.trunk(observations), 0.0, 0
        for name, action in self.actions.items():
            layer, width = getattr(self.actor.head, name), len(action["names"])
            output, chosen = layer(features), commands[:, column:column + width]
            column += width
            if action["head"] != "gaussian":
                law = torch.distributions.Bernoulli(logits=output) if action["head"] == "bernoulli" \
                    else torch.distributions.Categorical(logits=output[:, None])
                total = total - law.log_prob(chosen).sum(1) * (2 if self.mistake == IMITATION_MISTAKES[3] else 1)
                continue
            low, high = (-1, 1) if self.mistake == IMITATION_MISTAKES[1] else action["bounds"]
            wanted, mapped = (chosen - low) / (high - low) * 2 - 1, action["map"] == "tanh"
            if self.settings["loss"] == "squared":
                played = torch.tanh(output) if mapped else (output - low) / (high - low) * 2 - 1
                total = total + ((played - wanted) ** 2).sum(1)
            else:
                latent = torch.atanh(wanted.clamp(1e-6 - 1, 1 - 1e-6)) if mapped else chosen
                total = total - torch.distributions.Normal(output, layer.log_deviation.exp()).log_prob(latent).sum(1)
        return total.mean()

    def train(self, batches):
        for observations, commands in batches:
            descend(self.actor, self.optimizer, self.loss(observations, commands), self.settings.get("max_gradient_norm", 0))


class BaselineImitation:
    """The behavioural cloning of the package `imitation`, on a policy of Stable-Baselines3: its loss, its loop, its optimizer."""

    def __init__(self, chosen, settings, mistake=None):
        import gymnasium
        from imitation.algorithms import bc
        from imitation.util.logger import HierarchicalLogger
        from stable_baselines3.common.logger import Logger
        from stable_baselines3.common.policies import ActorCriticPolicy

        if mistake or settings["loss"] != "likelihood":
            raise ValueError("the package has the loss of the likelihood, and no mistake of ours")
        self.discrete = chosen.actions is MOVE
        seen = gymnasium.spaces.Box(-np.inf, np.inf, (chosen.size,), np.float32)
        done = gymnasium.spaces.Discrete(3) if self.discrete else gymnasium.spaces.Box(0, 10, (2,), np.float32)
        policy = ActorCriticPolicy(seen, done, lambda _: settings["learning_rate"], net_arch={"pi": [16, 16], "vf": [16, 16]})
        self.model = bc.BC(observation_space=seen, action_space=done, rng=np.random.default_rng(0), policy=policy,
                           batch_size=settings["minibatch"], ent_weight=0.0, l2_weight=0.0, device="cpu",
                           optimizer_kwargs={"lr": settings["learning_rate"], "eps": 1e-8},
                           custom_logger=HierarchicalLogger(Logger(None, []), []))
        deviation = [] if self.discrete else [policy.log_std]
        self.parameters = [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters(), *deviation]

    def train(self, batches):
        self.model.set_demonstrations([{"obs": seen, "acts": done[:, 0] if self.discrete else done} for seen, done in batches])
        self.model.train(n_epochs=1, progress_bar=False, log_interval=10 ** 9)


def imitation(install, folder, chosen, reference=OwnImitation, mistake=None):
    """The largest distance over UPDATES updates of the actor, whose lines are drawn by the generator that PPOStudio saves."""
    settings = {**IMITATION, **chosen.settings}
    observations, commands = write_demonstrations(write_project(folder, chosen, "imitation", settings), chosen)
    if mistake == IMITATION_MISTAKES[0]:
        commands = np.roll(commands, -1, 0)
    # One episode in five is kept aside.
    learned = [line for line in range(LINES) if line // EPISODE % 5 != 4 or mistake == IMITATION_MISTAKES[2]]
    learner, copy = Learner(install, folder), reference(chosen, settings, mistake)
    network = types.SimpleNamespace(parameters=lambda: copy.parameters)
    saved, worst = learner.save(), 0.0
    for _ in range(UPDATES):
        loaded(network, saved.networks["actor"])
        draws, batches = Draws(saved), []
        for _ in range(settings["gradient_steps"]):
            lines = [learned[draws.below(len(learned))] for _ in range(settings["minibatch"])]
            batches.append([torch.as_tensor(values[lines]).to(torch.get_default_dtype()) for values in (observations, commands)])
        copy.train(batches)
        learner.update()
        before, saved = saved, learner.save()
        worst = max(worst, distance(saved.networks["actor"], weights(network), before.networks["actor"]))
    return worst


# MAPPO -----------------------------------------------------------------------------------------------------------------

AGENTS, TEAM_STEPS, EMBEDDING = 3, 32, 4


class TeamActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed, self.trunk = nn.Linear(2, EMBEDDING), nn.Linear(EMBEDDING, 8)
        self.head = Heads(8, {"move": {"head": "gaussian", "names": ["velocity"]}})

    def forward(self, observations, actions):
        return self.head(torch.tanh(self.trunk(torch.tanh(self.embed(observations)))), actions)


def critic_inputs(actor, observations, member, alive):
    """What the common critic sees for each agent: itself, the mean and the maximum of the living, and how many they are."""
    with torch.no_grad():
        embedded = torch.tanh(actor.embed(torch.as_tensor(observations, dtype=torch.float64))).numpy()
    living = embedded[alive]
    mean, highest = (living.mean(0), living.max(0)) if len(living) else (np.zeros(EMBEDDING), np.zeros(EMBEDDING))
    rows = [np.concatenate([embedded[agent] * alive[agent], mean, highest, [alive.sum() / AGENTS, member.sum() / AGENTS]])
            if member[agent] else np.zeros(3 * EMBEDDING + 2) for agent in range(AGENTS)]
    return np.array(rows)


def mappo(install, folder, fixture, mistake=None):
    """A team whose size changes, whose agents disappear, and whose episodes end or are cut."""
    folder.mkdir(parents=True)
    for name in ("task.json", "network.json"):
        (folder / name).write_bytes((fixture / name).read_bytes())
    clip, longest, entropy_share = 0.2, 0.5, 0.01
    write_json(folder / "training.json", {"schema": "ppokit.train/1", "ppo": {
        "rollout_steps": TEAM_STEPS, "minibatch": AGENTS * TEAM_STEPS, "epochs": EPOCHS, "actor_learning_rate": ACTOR_RATE,
        "critic_learning_rate": CRITIC_RATE, "gamma": GAMMA, "lambda": LAMBDA, "entropy_coefficient": entropy_share, "seed": 3,
        "max_gradient_norm": longest, "value_clip": clip}})
    learner, random = TeamLearner(install, folder), np.random.default_rng(0)
    actor = TeamActor()
    critic = nn.Sequential(nn.Linear(3 * EMBEDDING + 2, 16), nn.ReLU(), nn.Linear(16, 1))
    optimizers = adam(actor, ACTOR_RATE), adam(critic, CRITIC_RATE)
    saved, worst = learner.save(), 0.0

    def seen(alive):
        observations = random.standard_normal((AGENTS, 2)).astype(np.float32)
        observations[~alive] = 0
        return observations

    def new_team():
        return np.arange(AGENTS) < random.integers(1, AGENTS + 1)

    member = new_team()
    alive = member.copy()
    observations = seen(alive)
    for _ in range(UPDATES):
        loaded(actor, saved.networks["actor"])
        loaded(critic, saved.networks["critic"])
        steps = []
        for step in range(TEAM_STEPS):
            actions = learner.act(observations, alive)
            rewards, end = random.standard_normal(AGENTS), random_end(random)
            still = alive & (random.random(AGENTS) > 0.08)
            following = seen(still)
            steps.append((observations, actions, rewards, np.full(AGENTS, end), critic_inputs(actor, observations, member, alive),
                          critic_inputs(actor, following, member, still), member.copy(), alive.copy()))
            if learner.observe(following, still, rewards.copy(), end) != (step == TEAM_STEPS - 1):
                raise RuntimeError("MAPPO did not learn at the end of its collection")
            if end:
                member = new_team()
                alive = member.copy()
                observations = seen(alive)
            else:
                observations, alive = following, still
        seen_by_actor, actions, rewards, ends, inputs, next_inputs, members, living = (np.array(column) for column in zip(*steps))
        with torch.no_grad():
            values, next_values = (critic(torch.as_tensor(rows))[..., 0].numpy() for rows in (inputs, next_inputs))
        per_agent = [advantages(types.SimpleNamespace(rewards=rewards[:, agent], ends=ends[:, agent], values=values[:, agent],
                                                      next_values=next_values[:, agent])) for agent in range(AGENTS)]
        advantage = np.stack(per_agent, 1)
        target = torch.as_tensor((advantage + values)[members])
        # The actor learns from the agents alive; the critic also from those that the team lost.
        counted = advantage[members if mistake == "lost agents weigh on the advantages" else living]
        advantage = torch.as_tensor((advantage[living] - counted.mean()) / np.sqrt(counted.var() + 1e-8))
        own, chosen = torch.as_tensor(seen_by_actor[living]).double(), torch.as_tensor(actions[living]).double()[:, None]
        with torch.no_grad():
            old = actor(own, chosen)[0]
        for _ in range(EPOCHS):
            log_probability, entropy = actor(own, chosen)
            descend(actor, optimizers[0], surrogate(log_probability, old, advantage) - entropy_share * entropy.mean(), longest)
            value = critic(torch.as_tensor(inputs[members]))[:, 0]
            descend(critic, optimizers[1], value_loss(value, torch.as_tensor(values[members]), target, clip), longest)
        before, saved = saved, learner.save()
        for name, network in (("actor", actor), ("critic", critic)):
            worst = max(worst, distance(saved.networks[name], weights(network), before.networks[name]))
    return worst


# The C export ----------------------------------------------------------------------------------------------------------

def exported_decisions(install, folder, chosen, decisions):
    """How many decisions of the exported C file differ from those of the network computed by PyTorch."""
    settings = {"rollout_steps": STEPS, "minibatch": STEPS, "seed": 9}
    if "sequence_length" in chosen.settings:
        settings["sequence_length"] = chosen.settings["sequence_length"]
    write_project(folder, chosen, "ppo", settings)
    write_json(folder / "project.json", {
        "schema": "ppokit.project/1", "name": "audit", "program": {"executable": "ppokit-run", "train": ["train", "--project", "{project}"]},
        "libraries": {"environment": "none", "network": "ppokit_graph_network"}})
    policy = folder / "policy.ppokit"
    saved = Learner(install, folder).save(policy)
    subprocess.run([install.run, "export", "--project", folder, "--policy", policy, "--output", folder / "agent.h"],
                   check=True, capture_output=True)
    (folder / "agent.c").write_text(
        '#define POLICY_IMPLEMENTATION\n#include "agent.h"\nstatic policy_state memory;\nvoid restart(void);\nvoid restart(void) '
        '{ policy_reset(&memory); }\nint act(const float* seen, float* done);\nint act(const float* seen, float* done) '
        '{ return policy_act(&memory, seen, done); }\n')
    subprocess.run(["cc", "-std=c99", "-pedantic", "-Wall", "-Wextra", "-Wconversion", "-Werror", "-O2", "-shared", "-fPIC",
                    folder / "agent.c", "-o", folder / "agent.so", "-lm"], check=True)
    agent = ctypes.CDLL(str(folder / "agent.so"))
    random = np.random.default_rng(3)
    observations = np.array([random_observation(chosen, random) for _ in range(decisions)])
    done = np.zeros((decisions, chosen.action_size), np.float32)
    agent.restart()
    for observation, action in zip(observations, done):
        if agent.act(floats(observation), floats(action)):
            raise RuntimeError("the exported agent refused an observation")
    actor = loaded(Network(chosen.trunk(), Heads(chosen.width, chosen.actions)), saved.networks["actor"])
    expected = []
    with torch.no_grad():
        rows = torch.as_tensor(observations).double()
        features = actor.trunk(rows)[0] if actor.recurrent else actor.trunk(rows)
        for name, action in chosen.actions.items():
            output = getattr(actor.head, name)(features)
            expected.append({"gaussian": lambda: output.clamp(-1, 1), "bernoulli": lambda: (output > 0).double(),
                             "categorical": lambda: output.argmax(1, keepdim=True).double()}[action["head"]]())
    return int((np.abs(torch.cat(expected, 1).numpy() - done) > 1e-4).any(1).sum())


# All of them -----------------------------------------------------------------------------------------------------------

def comparisons(install, work, fixture):
    """The distance of each comparison, by reference then by name."""
    torch.set_default_dtype(torch.float32)
    baseline = {name: baseline_ppo(install, work / f"baseline-{index}", chosen)
                for index, (name, chosen) in enumerate(BASELINE_CASES.items())}
    baseline["DQN"] = dqn(install, work / "baseline-dqn", baseline=True)
    for index, (name, chosen) in enumerate(IMITATION_BASELINES.items()):
        baseline[name] = imitation(install, work / f"baseline-imitation-{index}", chosen, BaselineImitation)
    torch.set_default_dtype(torch.float64)
    baseline["SAC"] = sac(install, work / "baseline-sac", SAC_BASELINE, BaselineSac)
    formulas = {f"PPO: {name}": ppo(install, work / f"ppo-{index}", chosen) for index, (name, chosen) in enumerate(CASES.items())}
    for loss in ("huber", "squared"):
        for double in (False, True):
            name = f"DQN: {loss} loss, {'double' if double else 'simple'} targets"
            formulas[name] = dqn(install, work / f"dqn-{loss}-{double}", loss, double)
    for index, (name, chosen) in enumerate(SAC_CASES.items()):
        formulas[f"SAC: {name}"] = sac(install, work / f"sac-{index}", chosen)
    for index, (name, chosen) in enumerate(IMITATION_CASES.items()):
        formulas[f"imitation: {name}"] = imitation(install, work / f"imitation-{index}", chosen)
    formulas["MAPPO: a team that loses agents"] = mappo(install, work / "mappo", fixture)
    return {"Stable-Baselines3": baseline, "PyTorch": formulas}


def wrong_variants(install, work, fixture):
    """The distance when the reference holds a mistake on purpose: far from zero, or the comparison sees nothing."""
    torch.set_default_dtype(torch.float64)
    chosen = CASES["mlp, three kinds of actions"]
    mistakes = ("a cut episode counts as lost", "advantages flow across cut episodes", "another epsilon in Adam")
    found = {mistake: ppo(install, work / f"wrong-{index}", chosen, mistake) for index, mistake in enumerate(mistakes)}
    chosen = SAC_CASES["learned temperature, two learning rates"]
    for index, mistake in enumerate(SAC_MISTAKES):
        found[f"SAC: {mistake}"] = sac(install, work / f"wrong-sac-{index}", chosen, mistake=mistake)
    chosen = IMITATION_CASES["squared loss, three kinds of actions"]
    for index, mistake in enumerate(IMITATION_MISTAKES):
        found[f"imitation: {mistake}"] = imitation(install, work / f"wrong-imitation-{index}", chosen, mistake=mistake)
    mistake = "lost agents weigh on the advantages"
    return {**found, mistake: mappo(install, work / "wrong-mappo", fixture, mistake)}


def exports(install, work, decisions):
    """The decisions compared, and those that differ."""
    torch.set_default_dtype(torch.float64)
    different = [exported_decisions(install, work / f"export-{index}", chosen, decisions) for index, chosen in enumerate(CASES.values())]
    return {"networks": len(different), "decisions": len(different) * decisions, "different": sum(different)}


if __name__ == "__main__":
    passed = True
    for what, parts in references_of_sac().items():
        largest = max(parts.values())
        passed = passed and (largest > 1e-3 if what in SAC_MISTAKES else largest < (1e-6 if what == "the same" else 1e-4))
        print(f"{largest:.1e}  {what}  {json.dumps({name: float(f'{gap:.1e}') for name, gap in parts.items()})}")
    raise SystemExit(not passed)
