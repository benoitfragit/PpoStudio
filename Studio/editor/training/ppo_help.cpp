// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Help texts of the PPO hyper-parameters, metrics and reward views.
 */
#include "ppokit/editor/ppo_help.hpp"

namespace ppokit::editor {

std::vector<HelpEntry> const& PpoParameterHelp()
{
    static std::vector<HelpEntry> const entries{
        {"gamma", "Horizon (gamma)",
            "Weight of future rewards: a reward k steps ahead counts gamma^k. The horizon the agent plans for is "
            "about 1 / (1 - gamma) steps.",
            "0.95 to 0.999. 0.99 is about 100 steps.",
            "Too low: the agent ignores delayed outcomes (landing, mission end). Too high: noisier advantages "
            "and slower learning on long episodes."},
        {"lambda", "GAE lambda",
            "Bias/variance trade-off of the advantages: 0 trusts the critic after one step, 1 uses the whole "
            "observed return.",
            "0.9 to 0.98; 0.95 is a common default.",
            "Lower values rely more on the critic. Higher values can increase the variance of advantages."},
        {"clip", "PPO clip range (epsilon)",
            "Largest change of the action probability ratio that still pushes the policy in one update. Keeps "
            "each update close to the policy that collected the data.",
            "0.1 to 0.3; 0.2 is the usual value.",
            "If clip_fraction stays above about 0.3 or approx_kl grows, lower it (or the learning rate). If "
            "learning is very slow and clip_fraction is near 0, it can be raised."},
        {"actor_learning_rate", "Learning rate",
            "Adam step size of the policy network.",
            "1e-4 to 3e-3; 3e-4 is a safe start.",
            "Too high: approx_kl spikes, entropy collapses, the return drops after improving. Too low: flat "
            "curves for many updates."},
        {"critic_learning_rate", "Critic learning rate",
            "Adam step size of the value network.",
            "Same order as the actor, often 1 to 3 times higher.",
            "Compare value loss at a stable target scale before testing a different rate."},
        {"entropy_coefficient", "Exploration",
            "Reward for keeping the action distribution wide: it slows the collapse of exploration.",
            "0 to 0.01 for continuous actions; around 0.01 for on/off actions and choices.",
            "If exploration collapses early (action_std_mean near 0 for continuous actions, entropy near 0 for "
            "choices) and the return plateaus, add a little (0.001 to 0.01). Too much keeps the policy random."},
        {"value_coefficient", "Value loss weight",
            "Weight of the value loss in the one loss of an actor and a critic that share blocks "
            "(network.json \"share\"), optimized together. Unused when they are optimized apart.",
            "0.5 is the usual choice.",
            "Check how strongly each loss affects the shared blocks before changing this weight."},
        {"max_gradient_norm", "Gradient norm limit",
            "Largest global norm of the gradients of one optimizer step; a larger one is scaled down to it "
            "(graph networks only). 0 turns it off.",
            "0 (off), or 0.5 to 1 to tame rare huge gradients, as many torch PPO implementations do.",
            "Try 0.5 if the losses spike and the policy collapses after a few bad updates. Too small slows "
            "learning."},
        {"epochs", "Epochs per update",
            "Passes over each rollout. More passes reuse the data more, but move further from the policy that "
            "collected it.",
            "3 to 10; 4 is a common default.",
            "If approx_kl grows within an update, reduce it. With small rollouts, a few more epochs can help."},
        {"minibatch", "Minibatch size",
            "Samples per optimizer step. Each epoch makes rollout / minibatch steps.",
            "64 to 4096, a divisor of the rollout size if possible.",
            "Small minibatches give noisy but many steps; large ones are smoother. Change it together with the "
            "learning rate."},
        {"initial_log_std", "Initial log standard deviation",
            "Spread of the Gaussian actions at the start of training (log scale): exp(-0.5) is about 0.6 in "
            "the action units before clipping.",
            "-1 to 0.",
            "Too low: little exploration from the start. Too high: actions mostly clipped at the bounds."},
        {"minimum_log_std", "Minimum log standard deviation",
            "Lower bound of the Gaussian log standard deviation, applied after every actor step: the policy "
            "keeps at least exp(minimum) of exploration.",
            "-5 (default) to -2.",
            "Raise it when the policy stops exploring too early."},
        {"maximum_log_std", "Maximum log standard deviation",
            "Upper bound of the Gaussian log standard deviation, applied after every actor step.",
            "2 (default); -1 keeps the actions well inside [-1, 1].",
            "Lower it when the actions saturate at their bounds."},
        {"sequence_length", "Sequence length",
            "Applies to a GRU or LSTM in the actor, the critic or both. Consecutive steps of an episode "
            "the memory learns through: the rollout is cut into sequences of this length, a minibatch is made of "
            "whole sequences, and the gradient goes back in time inside a sequence (truncated backpropagation "
            "through time). The team critic reconstructs its own starting states in time order before training.",
            "8 to 32 (default 16): about the number of steps the policy must remember.",
            "Longer sequences learn longer memories, but there are fewer of them per minibatch (minibatch / "
            "sequence_length, at least one), so each step is noisier; 1 trains the memory one step at a time, "
            "without looking back. For a team it cannot exceed the minibatch."},
        {"seed", "Seed",
            "Fixes weights, sampling and shuffling: two runs with the same seed and settings are identical.",
            "Any integer.",
            "Compare settings over several seeds: one seed proves nothing about convergence."},
        {"rollout_steps", "Data per update",
            "Environment steps collected before each update.",
            "1024 to 8192 for a single agent.",
            "Longer rollouts give smoother advantages but fewer updates; they should cover several episodes."},
        {"environments", "Parallel environments",
            "Copies of the environment stepped together to collect each rollout, each with its own seed and "
            "episodes. They share the rollout steps equally, so an update still trains on the same number of steps. "
            "Their steps run on several threads (launch setting \"Collection threads\") when the environment "
            "library declares that its instances may run in parallel; otherwise they step one after the other.",
            "1 (default), or about the number of processor cores when the simulation is the slow part.",
            "More environments collect the same data faster and from more varied episodes, but each one "
            "contributes a shorter stretch of time per update: keep rollout_steps / environments well above "
            "the horizon the advantages need. The result does not depend on the number of threads."},
        {"target_kl", "Target KL",
            "When a minibatch's sampled KL reaches 1.5 times this target, its actor step is skipped. "
            "A separate critic can still step. An optimizer shared by actor and critic skips the whole step.",
            "0 (off), or 0.01 to 0.05.",
            "Many skips (actor_kl_skips) mean the actor steps are too large: lower the learning rate."},
        {"learning_rate_schedule", "Learning rate schedule",
            "constant keeps actor_learning_rate. kl_adaptive adjusts it after each update from the update's KL: "
            "divided by 1.5 when the KL passes twice target_kl, multiplied by 1.5 when it is below half of it, "
            "within the minimum and maximum below. The critic's rate never changes.",
            "constant; kl_adaptive with target_kl 0.01 to 0.02 for a new project.",
            "Use kl_adaptive when the right learning rate is unknown or changes during training (curriculum). "
            "Follow actor_learning_rate in Training > Progress: pinned at a bound means the bound decides."},
        {"minimum_actor_learning_rate", "Lowest learning rate",
            "The KL-adaptive schedule never lowers the actor learning rate below this value.",
            "1e-6 to 1e-5.",
            "If the rate sits on it and approx_kl stays high, the steps are large for another reason: check "
            "the advantages and the gradient norm."},
        {"maximum_actor_learning_rate", "Highest learning rate",
            "The KL-adaptive schedule never raises the actor learning rate above this value.",
            "1e-3 to 1e-2.",
            "Lower it if the return becomes unstable when the rate climbs."},
        {"entropy_schedule", "Entropy schedule",
            "constant keeps entropy_coefficient. linear or exponential moves it to final_entropy_coefficient over "
            "entropy_schedule_updates updates, then keeps it: wide exploration first, precise actions later.",
            "constant; linear to 0 over the expected length of the run.",
            "Not every problem needs it: keep constant when exploration must last (sparse rewards, curriculum)."},
        {"final_entropy_coefficient", "Final exploration",
            "Entropy coefficient the schedule reaches. exponential needs it above 0.",
            "0 (linear) or a tenth of the initial value (exponential).",
            "Raise it if the policy stops exploring once the schedule ends."},
        {"entropy_schedule_updates", "Entropy schedule length",
            "Updates over which the entropy coefficient moves from entropy_coefficient to its final value.",
            "Half to all of the expected updates of the run.",
            "A resumed run continues the schedule from its update count."},
        {"value_normalization", "Value normalization",
            "none: the critic learns the returns as they are. running: it learns them divided by the running "
            "deviation of the value targets, so that the scale of the rewards no longer sets the size of its "
            "steps. Rewards, advantages and curves stay in their own scale.",
            "none for existing projects; running for a new one whose returns are large or change scale.",
            "Consider it when the scale of the returns changes sharply. It preserves the relative reward weights."},
        {"value_clip", "Value clipping",
            "Bounds how far one update moves the critic's value of a state from its value at collection "
            "(PPO2). 0 turns it off. In the critic's scale: normalized when value_normalization is running.",
            "0 (off); 0.2 with value_normalization running.",
            "value_clip_fraction in Training > Progress says how often it holds the critic back; near 1, it is too small."},
        {"hidden_width", "Hidden width",
            "Neurons per hidden layer of the networks.",
            "64 to 256.",
            "Wider networks fit more but learn slower per sample; change it only with a reason."},
        {"probe_every", "Probe every",
            "Updates between two probed updates: the Probes tab shows what each block outputs and how much "
            "gradient reaches it. Probes only read the networks: training is the same with or without them.",
            "10 (0: off).",
            "Probe more often to follow a problem closely; each probed update costs a little extra time."},
        {"blue_mobiles", "Blue aircraft",
            "Blue agents trained together by this run (one shared policy, one critic for the team).",
            "1 to 9.",
            "A policy trained with few agents may not hold with many: evaluate the counts you will fly."},
        {"red_mobiles", "Red aircraft",
            "Red opponents in the episodes of this run.",
            "0 to 10.",
            "0 trains patrol alone; add Red aircraft once the patrol is learned."},
    };
    return entries;
}

std::vector<HelpEntry> const& DqnParameterHelp()
{
    static std::vector<HelpEntry> const entries{
        {"gamma", "Horizon (gamma)",
            "Weight of future rewards. At 0.99, a reward 100 steps later counts for about a third; at 0.95, for almost "
            "nothing.",
            "0.95 to 0.999; less when an action is paid within a few steps.",
            "Too low: the agent ignores delayed outcomes. Too high: slower and less stable learning."},
        {"rollout_steps", "Data per update",
            "Environment steps collected and stored in the replay memory before each update.",
            "256 to 4096.",
            "Fewer steps with the same optimizer steps reuse each observation more often."},
        {"environments", "Parallel environments",
            "Copies of the environment stepped together, each with its own seed and episodes. They share the steps "
            "of an update equally.",
            "1 to 32.",
            "More environments fill the replay memory with more varied episodes."},
        {"replay_steps", "Replay memory",
            "Number of past steps kept to learn from; the oldest leave first. It is not written in checkpoints: a "
            "resumed training fills it again.",
            "10,000 to 100,000.",
            "Too small: the agent forgets rare situations. Large images take memory: lower it if the PC runs short."},
        {"minibatch", "Minibatch size",
            "Steps drawn at random from the replay memory for each optimizer step.",
            "32 to 256.",
            "Larger is steadier but slower."},
        {"gradient_steps", "Optimizer steps per update",
            "How many times the network learns from a minibatch after each collection.",
            "A quarter of the steps per update, up to as many.",
            "More learns faster from the same data, until the action values run away: watch action_value_mean."},
        {"learning_rate", "Learning rate",
            "Size of each Adam step of the network.",
            "1e-4 to 1e-3.",
            "Too high: the value loss and the action values grow without limit. Too low: flat curves."},
        {"target_every", "Target network interval",
            "Optimizer steps between two copies of the network into the frozen one that gives the targets.",
            "200 to 10,000.",
            "Raise it when the action values run away; lower it when learning is steady but slow."},
        {"double_targets", "Double DQN",
            "The learning network picks the next action and the frozen one gives its value: this avoids values that "
            "are too optimistic.",
            "On, in most problems.",
            "Turn it off only to compare with the original DQN."},
        {"loss", "Error measure (loss)",
            "What an error of the network costs. huber: beyond an error of 1, a larger error does not push harder. squared: "
            "the larger the error, the harder the push.",
            "huber, or squared when the action values run away.",
            "huber: in some games the action values grow without limit. squared: one huge reward can upset the learning."},
        {"max_gradient_norm", "Gradient norm limit",
            "Largest global norm of the gradients of one optimizer step; a larger one is scaled down to it. 0 turns "
            "it off.",
            "1 to 10; 10 is the usual value.",
            "Lower it if the value loss spikes."},
        {"initial_exploration", "Exploration at the start",
            "Share of the actions drawn at random during the first collection.",
            "1: the agent tries everything.",
            "Lower it when training continues from a good model."},
        {"final_exploration", "Exploration at the end",
            "Share of the actions still drawn at random once exploration has decreased. An evaluation never draws any.",
            "0.01 to 0.1.",
            "Lower it when one wrong action ends an episode."},
        {"exploration_updates", "Updates of exploration",
            "Updates over which exploration goes from its first value to its last one.",
            "10 to 50 % of the training.",
            "Longer when the agent settles on a poor habit."},
        {"seed", "Seed",
            "Fixes weights, exploration and the draws of the replay memory: two runs with the same seed and "
            "settings are identical.",
            "Any integer.",
            "Compare settings over several seeds: one seed proves nothing."},
    };
    return entries;
}

std::vector<HelpEntry> const& SacParameterHelp()
{
    static std::vector<HelpEntry> const entries{
        {"gamma", "Horizon (gamma)",
            "Weight of future rewards. At 0.99, a reward 100 steps later counts for about a third; at 0.95, for almost "
            "nothing.",
            "0.99; 0.95 when an action is paid within a few steps.",
            "Too low: the agent ignores delayed outcomes. Too high: slower and less stable learning."},
        {"rollout_steps", "Data per update",
            "Environment steps collected and stored in the replay memory before each update.",
            "1 (learn after every step) to 1024.",
            "Fewer steps with the same optimizer steps reuse each observation more often."},
        {"environments", "Parallel environments",
            "Copies of the environment stepped together, each with its own seed and episodes. They share the steps "
            "of an update equally.",
            "1 to 16.",
            "More environments fill the replay memory with more varied episodes."},
        {"replay_steps", "Replay memory",
            "Number of past steps kept to learn from; the oldest leave first. It is not written in checkpoints: a "
            "resumed training fills it again.",
            "100,000 to 1,000,000.",
            "Too small: the agent forgets rare situations. Lower it if the PC runs short of memory."},
        {"random_steps", "Random steps at the start",
            "Steps played with random actions before the agent chooses its own and learning starts: the curves of Learning "
            "stay flat until then.",
            "1,000 to 10,000.",
            "More gives a wider first memory; an evaluation never plays random actions."},
        {"minibatch", "Minibatch size",
            "How many remembered steps the networks learn from at once. They are drawn at random in the replay memory.",
            "64 to 512.",
            "Larger is steadier but slower."},
        {"gradient_steps", "Optimizer steps per update",
            "How many times the networks are corrected after each collection, each time on a new "
            "small random batch of past steps (a minibatch).",
            "As many as the steps per update.",
            "More learns faster from the same data and costs time; too many can make the scores of the critics "
            "grow far too large."},
        {"learning_rate", "Learning rate",
            "Size of each correction of the actor, the network that acts.",
            "1e-4 to 1e-3.",
            "Too high: the behaviour jumps around. Too low: flat curves."},
        {"critic_learning_rate", "Critic learning rate",
            "Size of each correction of the two critics, the networks that score actions, and of the temperature.",
            "1e-3; often a little above the learning rate of the actor.",
            "Too high: the scores of the critics grow far too large."},
        {"target_rate", "Target network rate",
            "The critics learn to match a goal computed by slow copies of themselves, so that the goal does not move "
            "at every step. This is the share of the way they follow at each optimizer step, for example half a percent.",
            "0.005.",
            "Lower it when the scores of the critics grow far too large; raise it when learning is steady but slow."},
        {"max_gradient_norm", "Gradient norm limit",
            "Cap on the size of one correction of a network; a larger one is scaled down to it. 0 turns it off.",
            "0 (off).",
            "Set 1 to 10 if the critic loss spikes."},
        {"temperature", "Temperature",
            "How much the agent is paid for trying different actions (its entropy: how random its actions are) next "
            "to the reward. Automatic: SAC learns it. Fixed: it keeps the initial value.",
            "automatic.",
            "Fixed only to compare, or when the learned value settles at an extreme."},
        {"initial_temperature", "Initial temperature",
            "Value of the temperature at the start; the value kept when it is fixed.",
            "0.1 (the papers start at 1).",
            "Lower it when rewards are small: a high start inflates the scores of the critics, and the return can "
            "drop for a while as they come down."},
        {"entropy_per_action", "Target entropy per action",
            "How random the learned temperature keeps the actions, for each action. Negative values are "
            "normal: the lower, the more precise.",
            "-1.",
            "Raise it for more exploration, lower it for more precise actions."},
        {"seed", "Seed",
            "Fixes weights, exploration and the draws of the replay memory: two runs with the same seed and "
            "settings are identical.",
            "Any integer.",
            "Compare settings over several seeds: one seed proves nothing."},
    };
    return entries;
}

std::vector<HelpEntry> const& ImitationParameterHelp()
{
    static std::vector<HelpEntry> const entries{
        {"learning_rate", "Learning rate",
            "Size of each correction of the network.",
            "1e-4 to 1e-3.",
            "Too high: the copy jumps around. Too low: it improves slowly."},
        {"minibatch", "Minibatch size",
            "How many decisions of the teacher the network compares itself with at each correction, drawn at random.",
            "64 to 512.",
            "Larger is steadier but slower."},
        {"gradient_steps", "Corrections per update",
            "How many times the network is corrected in one update. An update is one point on the curves of Progress; a test "
            "comes every few of them.",
            "50 to 500.",
            "It only sets how often you look: twice as many with half the updates is the same training."},
        {"max_gradient_norm", "Gradient norm limit",
            "Cap on the size of one correction; a larger one is scaled down to it. 0 turns it off.",
            "0 (off).",
            "Set 1 to 10 if the loss jumps."},
        {"loss", "What a mistake costs",
            "Squared: the square of the distance to the command of the teacher. Likelihood: how unlikely the network finds that "
            "command; it also learns how much the teacher varies. Both treat choices the same way.",
            "squared.",
            "Likelihood suits a teacher that hesitates, or a copy that another algorithm will go on training."},
        {"validation_every", "Episodes kept aside",
            "One episode in this many is not learned from. The copy is checked on it, as on a test it has not seen. "
            "0 keeps none.",
            "5 (one in five).",
            "Without any, a copy that only learned its episodes by heart looks perfect."},
        {"seed", "Seed",
            "Fixes the first weights and the order in which decisions are drawn: two runs with the same seed, settings and "
            "demonstrations are identical.",
            "Any integer.",
            "Compare settings over several seeds: one seed proves nothing."},
    };
    return entries;
}

std::vector<HelpEntry> const& PpoMetricHelp()
{
    static std::vector<HelpEntry> const entries{
        {"policy_loss", "Policy loss",
            "Minus the clipped PPO surrogate: how much the update improved the probability of good actions.",
            "Small, around 0; its sign alone means little.",
            "Use it to spot NaN or explosions. Judge learning by the returns, not by this loss."},
        {"value_loss", "Value loss",
            "Mean squared error of the critic against the value targets.",
            "Decreases, then follows the scale of the returns.",
            "If it grows steadily, the critic cannot follow: check the reward scale or lower the critic learning "
            "rate."},
        {"entropy", "Entropy",
            "Width of the action distribution, summed over action components (SAC: measured on the actions it takes).",
            "Decreases slowly as the policy becomes confident.",
            "Check legal actions and sampled actions before changing the exploration."},
        {"approx_kl", "Approximate KL",
            "How far an update moved the policy from the one that collected the data.",
            "Below about 0.02 per update.",
            "Above 0.05 repeatedly: updates are too large; lower the learning rate, epochs or clip."},
        {"clip_fraction", "Clip fraction",
            "Share of samples whose probability ratio left the clip range.",
            "0.05 to 0.3.",
            "Near 0: updates may be too timid. Above 0.3: too aggressive."},
        {"explained_variance", "Explained variance",
            "Share of target variance explained before the update. A constant error can still score 1.",
            "Higher means less residual variation relative to target variation.",
            "Compare value loss and target spread before and after a reward or curriculum change."},
        {"advantage_abs_mean", "Mean |advantage|",
            "Mean absolute advantage of the learnable samples, before normalization.",
            "Follows the reward scale.",
            "A sudden jump usually follows a change of rewards or weights."},
        {"action_std_mean", "Mean action deviation",
            "Mean standard deviation of the continuous (Gaussian) actions after the update; 0 for a policy "
            "without any.",
            "Decreases slowly.",
            "Near 0 early: exploration has collapsed. Growing: the policy is getting less certain."},
        {"learnable_rows", "Learnable rows",
            "Samples that trained the actor (available agents).",
            "Rollout size minus the steps of destroyed agents.",
            "Much lower than the critic rows: many agents are destroyed early."},
        {"critic_rows", "Critic rows",
            "Samples that trained the critic (every agent, alive or not).",
            "Agents x team steps of the rollout.",
            "Constant for a given rollout size."},
        {"mean_reward", "Mean reward",
            "Mean weighted reward per step of the rollout.",
            "Rises as the policy learns.",
            "Compare it only between runs with the same weights: a weight change moves it on its own."},
        {"exploration", "Exploration (DQN)",
            "Share of the actions drawn at random during the collection of the update.",
            "Goes from initial_exploration to final_exploration.",
            "The training return includes these random actions: judge the agent by its evaluations."},
        {"agreement", "Agreement",
            "On the episodes kept aside, how close the decisions of the copy are to those of its teacher. 1: always the same. 0: no "
            "better than always giving its average command. For a choice, the share of equal choices.",
            "Above 0.9; what matters in the end is the score on the tests.",
            "Low from start to end: the agent may not see everything its teacher uses."},
        {"imitation_loss", "Loss while learning",
            "Mean distance between the copy and its teacher on the decisions it learns from.",
            "Falls, then flattens.",
            "If it stays high, the network is too small, or the agent does not see what its teacher sees."},
        {"validation_loss", "Loss kept aside",
            "The same distance on episodes the copy did not learn from.",
            "Falls with the other, and stays close to it.",
            "Rising while the other falls: the copy learns its episodes by heart. Record more of them, or stop earlier."},
        {"action_value_mean", "Mean action value",
            "Score the networks give on average to the actions they learned from: the rewards they expect from there on.",
            "Rises, then settles near the discounted return really obtained.",
            "Growing without limit: lower the learning rate (DQN: set loss to squared or raise target_every; SAC: "
            "lower target_rate)."},
        {"temperature", "Temperature",
            "How much the agent is paid for trying different actions, next to the reward. Learned: it falls when the "
            "actions are already random enough.",
            "Falls from its initial value, then settles.",
            "Stuck near zero: the agent tries nothing new. Very large: trying things pays more than the rewards."},
        {"actor_loss", "Actor loss",
            "What the actor, the network that acts, tries to lower: the opposite of the critics' score, plus the price "
            "of acting too predictably.",
            "Falls as the expected return rises; its sign alone means little.",
            "Use it to spot divergence. Judge learning by the returns."},
        {"critic_loss", "Critic loss",
            "How far the scores of the two critics are from their goal: the reward received plus the worth of what "
            "follows (half the mean squared error).",
            "Follows the scale of the rewards.",
            "Growing steadily with the mean action value: the critics diverge; lower the critic learning rate."},
        {"max_approx_kl", "Largest approximate KL",
            "Largest approximate KL of the minibatches of the update.",
            "Below the target KL.",
            "Above it often: the update is too large for the data; lower the learning rate or epochs."},
        {"max_sampled_kl", "Largest sampled KL",
            "Largest sampled KL, minus the mean log ratio, of the minibatches; it decides the skipped actor "
            "steps. Small negative values are estimation noise.",
            "Close to the approximate KL, below the target KL.",
            "Far from the approximate KL: the estimate is noisy; prefer a larger minibatch."},
        {"actor_gradient_norm", "Actor gradient norm",
            "Mean global L2 norm of the actor gradients before clipping, over the minibatches of the update.",
            "Stable within a factor of a few; above max_gradient_norm when clipping is active.",
            "Spikes that grow over the updates announce a divergence: lower the learning rate or clip the norm."},
        {"critic_gradient_norm", "Critic gradient norm",
            "Mean global L2 norm of the critic gradients before clipping, over the minibatches of the update (0 "
            "when one loss trains shared blocks).",
            "Follows the scale of the value targets; steadier with value normalization.",
            "Very large values with large returns: enable value normalization rather than lowering the rate."},
        {"effective_actor_learning_rate", "Learning rate used",
            "Learning rate the actor stepped with in this update, after the kl_adaptive schedule.",
            "Constant without a schedule; between its bounds with kl_adaptive.",
            "Pinned at the lower bound: the policy moves too fast even with tiny steps; check rewards and clip."},
        {"effective_critic_learning_rate", "Critic learning rate used",
            "Learning rate the critic stepped with in this update; the actor's KL never changes it.",
            "The critic_learning_rate setting.",
            "Shown to check that only the actor rate adapts."},
        {"effective_entropy_coefficient", "Exploration used",
            "Entropy coefficient of this update, after the entropy schedule.",
            "The entropy_coefficient setting, decaying with a schedule.",
            "Reaching the final value before the policy is good: lengthen entropy_schedule_updates."},
        {"value_clip_fraction", "Value clip fraction",
            "Share of critic samples whose clipped value error was the larger one (value_clip), so their "
            "gradient was dropped.",
            "0 without value clipping; below about 0.3 with it.",
            "Near 1: the clip range is too narrow for the scale of the values; widen value_clip."},
        {"value_mean", "Value target mean",
            "Running mean of the value targets the critic normalizes with (0 without value normalization).",
            "Follows the returns.",
            "Jumps after a change of rewards: expected, the critic re-adapts."},
        {"value_deviation", "Value target deviation",
            "Running standard deviation of the value targets the critic normalizes with (1 without value "
            "normalization).",
            "Follows the spread of the returns.",
            "Tiny with large losses: the targets barely vary; check the rewards."},
        {"normalization_kl", "Normalization KL",
            "Approximate KL between the policy reading the observation statistics it collected with and the "
            "same policy reading the statistics published after the update (0 without running normalization). "
            "Both passes use the same weights and the same recorded memory for each action.",
            "Small next to target_kl after the first updates.",
            "Comparable to target_kl: the statistics still move a lot; the kl_adaptive schedule counts it."},
        {"decide_seconds", "Decision time",
            "Wall-clock seconds the learner spent choosing actions during the collection of this update.",
            "A small part of the collection.",
            "Dominant: the network is large compared with the environment; more environments batch better."},
        {"environment_seconds", "Environment time",
            "Wall-clock seconds the environments spent stepping during the collection of this update.",
            "Usually the largest part of the collection.",
            "Dominant on one thread: raise --threads with several environments."},
        {"record_seconds", "Record time",
            "Wall-clock seconds spent recording the steps into the rollout (a team learner also optimizes "
            "there, at its last step).",
            "Small for a single agent.",
            "Large for a single agent: the observations are very large."},
        {"collection_seconds", "Collection time",
            "Wall-clock seconds from the first step of the rollout to the update.",
            "Decision, environment and record times plus the curriculum and observers.",
            "Compare it with the update time to know what to speed up."},
        {"update_seconds", "Update time",
            "Wall-clock seconds of the optimization of this update (0 for a team learner, which optimizes "
            "inside its record time).",
            "Grows with epochs, minibatches and the network size.",
            "Dominant: fewer epochs or a smaller network; collection threads do not help it."},
        {"environment_steps_per_second", "Environment steps per second",
            "Environment steps of the update divided by its collection plus update time.",
            "Depends on the machine: compare runs on the same one.",
            "Falling during a run: episodes got longer or more expensive, or the machine is busy."},
        {"actor_kl_skips", "Skipped actor steps",
            "Minibatches whose actor step was skipped because the sampled KL passed its limit.",
            "0 most of the time.",
            "Frequent skips waste data: lower the learning rate or raise the target KL slightly."},
    };
    return entries;
}

std::vector<HelpEntry> const& RewardViewHelp()
{
    static std::vector<HelpEntry> const entries{
        {"weighted_step_mean", "Per step (weighted)",
            "Mean contribution of each channel to the reward per step, with its weight: what the agent optimizes.",
            "Compare channels on the same scale.", "A channel that dominates drives the behaviour."},
        {"episode_mean", "Per episode",
            "Mean weighted sum of each channel per completed episode: its share of the return per episode.",
            "Follow the return of one episode.", "Empty while no episode has ended in the window."},
        {"cumulative", "Cumulative",
            "Weighted sum of each channel since the start of the run.",
            "Grows or falls monotonically for signed channels.", "The slope is the per-step contribution."},
        {"step_mean", "Per step (raw)",
            "Mean raw value of each channel per step, before its weight.",
            "In the units of the channel.", "Use it to see a channel whose weight is 0."},
    };
    return entries;
}

std::vector<HelpEntry> const& ProbeHelp()
{
    static std::vector<HelpEntry> const entries{
        {"probe_std", "Output spread",
            "Standard deviation across all observed output values, including different units.",
            "The expected spread depends on the block and its inputs.",
            "For a small spread, compare several updates with varied inputs."},
        {"probe_mean", "Output mean",
            "Mean across all observed output values.",
            "The expected mean depends on the activation and the data.",
            "Compare with output spread and the input distribution."},
        {"probe_dead", "Zero outputs",
            "Share of observed output values that equal zero.",
            "A ReLU can be inactive for some inputs and active for others.",
            "Check individual units across varied inputs before concluding any have stopped learning."},
        {"probe_saturated", "Large outputs",
            "Share of observed output values with |x| >= 0.99.",
            "For tanh and sigmoid, values near one in magnitude have small local derivatives.",
            "Check input scaling over several updates. This threshold misses the low end of a sigmoid."},
        {"probe_gradient_norm", "Gradient size",
            "Mean L2 norm of the recorded parameter gradients for this block.",
            "The norm depends on the block size, the loss scale and which samples contribute.",
            "Compare across updates. Masks, clipping and skipped steps can affect how much the weights change."},
    };
    return entries;
}

HelpEntry const* FindHelp(std::string_view name)
{
    for (auto const* list : {&PpoParameterHelp(), &PpoMetricHelp(), &RewardViewHelp(), &ProbeHelp()})
    {
        for (HelpEntry const& entry : *list)
        {
            if (name == entry.name)
            {
                return &entry;
            }
        }
    }
    return nullptr;
}

} // namespace ppokit::editor
