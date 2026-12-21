# Reinforcement learning experiments

Only this research branch builds the optional [Pong imitation runner](pong/README.md).
The runner evaluates a supplied two-action model. It cannot demonstrate coverage of
the third action or establish generalisation to another environment.

## SAC

No SAC learner is integrated. Before considering a backend, compare its target with
a scalar reference using a non-unit discount, non-zero entropy and separate terminal
and truncated transitions. Verify that a reset cannot replace the final observation.
Keep this experiment independent of PPO and MAPPO.
