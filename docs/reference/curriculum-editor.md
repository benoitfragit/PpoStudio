# Build a curriculum in Studio

1. Open a project trained by `ppokit-run`. Under **Environment → Task** choose **Create curriculum** if there is no plan. This writes and enables a first stage. An existing unregistered `curriculum.json` is never overwritten. For a template with stages, open **Environment → Curriculum** and turn on **Use a curriculum**.
2. Select a stage, then **Rename**. Under **Scenario parameters** choose the values your environment understands. Edit them just above the buttons. Numeric parameters start as a range with equal ends. Uncheck **Send a range** for an environment expecting one number. The simulator still implements and validates each setting.
3. Under **Promotion and evaluation**, choose **episode** and a flag from the task. Set the percentage and window in the sentence above. An **updates** budget also works without a flag. For **evaluation**, first save a suite on the Evaluation page with **During training** enabled. Pick it here and choose the whole suite or a metric and threshold. A metric threshold is a lower bound. Use 0.8 for an evaluation rate of 80%. Reserve separate seeds for final qualification.
4. **Duplicate** keeps notes, environment data and weights. **Add stage** starts from task defaults. Both insert after the selection. **Earlier** and **Later** move it. **Delete** asks before removing the stage and its references. A plan always has at least one stage.
5. Under **Rehearsals**, choose a block size and an interval (0 disables regular rehearsals). Alternatively enable custom weights per stage. For example, 1 for the first stage and 3 for the second dedicates one in four blocks to the first. A stage may only rehearse itself and earlier stages. Remove a conflicting reference before moving a stage earlier.
6. **Save** checks the draft against the runner, the task and the suites on disk. **Revert** reloads it. **Train** keeps the agent after edits and restarts the reached stage by name, or the first stage if that name is gone. During training the page is read-only. The highlighted stage, completed count and current window follow the published progress.

For Pong try `ball_speed` from 0.015 to 0.020, then 0.020 to 0.035. The sample reads pairs. Keep the final stage on a fixed budget or turn off automatic advancement for continuous practice.

Studio and the CLI share the existing `ppokit.curriculum/1` parser. No SDK changes are needed. The structural editor targets the common format. Historical gate and quota files retain their original controls. Arbitrary nested environment-specific fields are preserved when a stage is duplicated. Replacing a promotion source changes its rule fields. Switching a range to a scalar keeps its lower end. A time limit stops training and does not pass the stage.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
