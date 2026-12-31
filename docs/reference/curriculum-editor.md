# Build a curriculum in Studio

[Documentation](../README.md) › Reference

1. Open a project trained by `ppokit-run`. If `task.json` declares scenario parameters and the project has no curriculum, open **Environment** and choose **Add a curriculum** in its **...** menu, at the top right. Studio creates and enables the first stage, then opens the new **Curriculum** tab. An existing unregistered `curriculum.json` is never overwritten. For a project with a plan, open **Environment → Curriculum** and click **Use a curriculum**. The small switch of the same name, at the end of the line that says where the training is, turns it off again.
2. Pick a stage in the list. Its card holds its actions as icons at the end of the title: **Rename**, **Duplicate**, **Move up**, **Move down** and **Remove**. The values it sets are under its rule. If the task declares settings, open **Choose parameters** to say how each one is set. Numeric parameters start as **A range** with equal ends. Choose **One number** for an environment expecting one number, or **As configured** to leave the parameter to the environment. The simulator still implements and validates each setting.
3. Under **Promotion and evaluation**, set **Judged on** to **Episodes** and choose a flag from the task. Set the percentage and window in the sentence above. A budget of **Updates** also works without a flag. For **Evaluation**, first save a suite under **Evaluation → Suite settings** with **During training** enabled. **Suite passes** uses the conditions under **Suite settings → Pass if**. Without conditions the suite passes on its first run. To test a single metric, choose it and enter a minimum value above. Use 0.8 for an evaluation rate of 80%. Reserve separate seeds for final qualification.
4. **Duplicate** keeps notes, environment data and weights. Duplicating `narrow` creates `narrow-2`. Duplicate `narrow` again to get `narrow-3`. Studio skips names already in use. **+ Add**, at the end of the title **Stages**, starts from task defaults. Both insert after the selection. **Remove** asks before removing the stage and its references. A plan always has at least one stage.
5. Under **Rehearsals**, choose a block size and an interval (0 disables regular rehearsals). Alternatively enable custom weights per stage. For example, 1 for the first stage and 3 for the second dedicates one in four blocks to the first. A stage may only rehearse itself and earlier stages. To move the second stage ahead of the first, open **Rehearsals** on the second stage and set the weight of the first to 0.
6. **Save** checks the draft against the runner, the task and the suites on disk. **Revert** reloads it. **Train** keeps the agent after edits and restarts the reached stage by name, or the first stage if that name is gone. During training the page is read-only. The line above the stages, and the marks **done** and **now** of the list, follow the published progress.

## Read the results

Select a suite in **Evaluation**. **Results** shows the recorded verdict. **Suite settings** holds the seeds, pass conditions, training schedule and BEST criteria. **+** beside the suites adds one and opens its settings.

A stage can advance on one metric while the suite checks another. For example, a stage may require a success rate of 80% while the suite limits the average time. In **Results → During training**, select a metric to inspect its history. The target line belongs to that campaign's pass conditions. Choosing a different metric changes only the display.

The curve uses up to 128 consecutive campaigns with the same pass conditions, training goal and episode count. The stage can change between campaigns. **Every evaluation** opens the table, which keeps each campaign's own conditions. An evaluation run with **Evaluate now** is shown apart, as **Last evaluation**.

## Existing projects

If the training command in `project.json` includes `--no-curriculum` or `--curriculum FILE`, Studio leaves the project untouched. Either option overrides **Use a curriculum**, even when the file is `curriculum.json`. To use the editor for a new plan, remove the override and reopen the project.

For Pong try `ball_speed` from 0.015 to 0.020, then 0.020 to 0.035. The sample reads pairs. Keep the final stage on a fixed budget or turn off automatic advancement for continuous practice.

If a hand-written rule combines **Suite passes** with a threshold of zero, even a failed evaluation meets the threshold. Studio warns you on the stage. To require a pass, select **Suite passes** again and save.

Studio and the CLI share the existing `ppokit.curriculum/1` parser. No SDK changes are needed. The structural editor targets the common format. Historical gate and quota files retain their original controls. Arbitrary nested environment-specific fields are preserved when a stage is duplicated. Replacing a promotion source changes its rule fields. Switching a range to a scalar keeps its lower end. A time limit stops training and does not pass the stage.

<!-- SPDX-FileCopyrightText: 2026 benoitfragit
SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 -->
