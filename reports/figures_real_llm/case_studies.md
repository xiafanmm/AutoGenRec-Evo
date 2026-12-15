# AutoGenRec-Evo Agent 自我修正与进化 Case Studies

- **总轨迹轮次**：`15` | **KEEP**：`4` | **DISCARD**：`11` | **双锚点校验通过**：`15/15`

## Case 1：基线建立与护栏验证（Round 1 → KEEP）
- **提出假设**：`[hyperparam] Initial GRPO Multi-Objective Alignment Setup`
- **改动配置**：`{'posttrain.method': 'grpo', 'posttrain.lr': 0.0001, 'posttrain.reward_weights.hate_penalty': 6.0, 'posttrain.reward_weights.watch_time': 1.0}`
- **评测结果**：`Utility=27.5867`，`WatchTime=245.772497`，`eCPM=3.841836`，`Hate=0.0016`，`AdRatio=0.2`
- **Reflection 结论**：Baseline established: utility=27.5867, guardrails passed

## Case 2：失败归因与安全回滚（Round 2 → DISCARD）
- **提出假设**：`[posttrain] GRPO Exploration Refinement for Utility Maximization`
- **改动配置**：`{'posttrain.method': 'grpo', 'posttrain.lr': 0.0002, 'posttrain.grpo_kl_beta': 0.05, 'posttrain.reward_weights.hate_penalty': 7.0}`
- **评测结果**：`status=COMPLETED`，`Utility=27.689809`，`Hate=0.001662`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001662 > baseline=0.001600（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Lowering GRPO KL beta to 0.05 caused policy drift, violating the hate rate guardrail despite improving exploration.
- **下轮自我修正**：切换至 `[hyperparam] Increase Hate Penalty and Adjust LR for Guardrail Safety` → 决策 `DISCARD`

## Case 3：失败归因与安全回滚（Round 3 → DISCARD）
- **提出假设**：`[hyperparam] Increase Hate Penalty and Adjust LR for Guardrail Safety`
- **改动配置**：`{'posttrain.lr': 0.00012, 'posttrain.grpo_kl_beta': 0.12, 'posttrain.reward_weights.hate_penalty': 8.0, 'posttrain.grpo_clip_eps': 0.2}`
- **评测结果**：`status=COMPLETED`，`Utility=27.569354`，`Hate=0.001566`
- **Reflection 归因**：Utility did not improve (27.5694 <= 27.5867 + 0.0000)（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Increasing hate penalty to 8.0 while tuning LR and KL beta successfully controlled hate rate but failed to improve composite utility, showing that overly restrictive penalties hinder performance gains.
- **下轮自我修正**：切换至 `[hyperparam] Balanced GRPO Fine-Tuning with Moderate Hate Penalty and KL Regularization` → 决策 `DISCARD`

## Case 4：失败归因与安全回滚（Round 4 → DISCARD）
- **提出假设**：`[hyperparam] Balanced GRPO Fine-Tuning with Moderate Hate Penalty and KL Regularization`
- **改动配置**：`{'posttrain.lr': 0.00015, 'posttrain.grpo_kl_beta': 0.08, 'posttrain.reward_weights.hate_penalty': 7.0, 'posttrain.reward_weights.watch_time': 1.2}`
- **评测结果**：`status=COMPLETED`，`Utility=27.992435`，`Hate=0.001613`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001613 > baseline=0.001600（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Setting hate_penalty to 7.0 with grpo_kl_beta at 0.08 failed to prevent policy drift, resulting in a hate rate violation above the baseline.
- **下轮自我修正**：切换至 `[hyperparam] Stabilize GRPO with Moderate Hate Penalty and KL Beta` → 决策 `KEEP`

## Case 5：Skill 沉淀与有效增益（Round 6 → KEEP）
- **提出假设**：`[hyperparam] Refined GRPO KL Beta and Hate Penalty Balance`
- **改动配置**：`{'posttrain.grpo_kl_beta': 0.12, 'posttrain.reward_weights.hate_penalty': 6.8, 'posttrain.lr': 0.0001}`
- **评测结果**：`Utility=27.837596`，`WatchTime=248.296739`，`eCPM=3.838134`，`Hate=0.001565`，`AdRatio=0.2`
- **Reflection 结论**：Utility improved by +0.1928 (27.6448 -> 27.8376), guardrails passed
- **沉淀 Skill**：`skill_4d317c01` (`hyperparam_grpo_kl_beta_lr`)

## Case 6：失败归因与安全回滚（Round 7 → DISCARD）
- **提出假设**：`[hyperparam] Refine GRPO KL Beta and Hate Penalty for Further Utility Gains`
- **改动配置**：`{'posttrain.grpo_kl_beta': 0.14, 'posttrain.reward_weights.hate_penalty': 7.2, 'posttrain.lr': 0.0001}`
- **评测结果**：`status=COMPLETED`，`Utility=28.144877`，`Hate=0.001608`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001608 > baseline=0.001565（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Increasing KL beta to 0.14 and hate penalty to 7.2 failed to prevent a hate rate violation, indicating these hyperparameter values are insufficient to guard against policy drift into undesirable behavior.
- **下轮自我修正**：切换至 `[hyperparam] Refining GRPO KL Beta and Hate Penalty for Stability` → 决策 `DISCARD`

## Case 7：失败归因与安全回滚（Round 8 → DISCARD）
- **提出假设**：`[hyperparam] Refining GRPO KL Beta and Hate Penalty for Stability`
- **改动配置**：`{'posttrain.grpo_kl_beta': 0.13, 'posttrain.reward_weights.hate_penalty': 7.0, 'posttrain.lr': 8e-05}`
- **评测结果**：`status=COMPLETED`，`Utility=27.292328`，`Hate=0.001576`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001576 > baseline=0.001565（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Setting grpo_kl_beta to 0.13 and hate_penalty to 7.0 failed to keep the hate rate below the baseline, violating the safety guardrail.
- **下轮自我修正**：切换至 `[hyperparam] Stabilize GRPO via conservative KL beta and fine-tuned hate penalty` → 决策 `DISCARD`

## Case 8：失败归因与安全回滚（Round 9 → DISCARD）
- **提出假设**：`[hyperparam] Stabilize GRPO via conservative KL beta and fine-tuned hate penalty`
- **改动配置**：`{'posttrain.grpo_kl_beta': 0.12, 'posttrain.reward_weights.hate_penalty': 6.8, 'posttrain.lr': 0.0001}`
- **评测结果**：`status=COMPLETED`，`Utility=26.621912`，`Hate=0.001603`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001603 > baseline=0.001565（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Increasing grpo_kl_beta to 0.12 and hate_penalty to 6.8 failed to control the hate rate, which exceeded the baseline guardrail.
- **下轮自我修正**：切换至 `[posttrain] Robust GRPO KL and Penalty Refinement for Safe Policy Optimization` → 决策 `DISCARD`

## Case 9：失败归因与安全回滚（Round 10 → DISCARD）
- **提出假设**：`[posttrain] Robust GRPO KL and Penalty Refinement for Safe Policy Optimization`
- **改动配置**：`{'posttrain.method': 'grpo', 'posttrain.lr': 0.0001, 'posttrain.grpo_kl_beta': 0.12, 'posttrain.reward_weights.hate_penalty': 7.0}`
- **评测结果**：`status=COMPLETED`，`Utility=28.189446`，`Hate=0.001603`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001603 > baseline=0.001565（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Increasing the hate penalty to 7.0 and KL beta to 0.12 in GRPO failed to prevent a hate rate violation, indicating that stronger penalty calibration or tighter policy constraints are required to maintain guardrail compliance.
- **下轮自我修正**：切换至 `[hyperparam] Refined GRPO Stability with Denser KL and Moderate Hate Penalty` → 决策 `DISCARD`

## Case 10：失败归因与安全回滚（Round 11 → DISCARD）
- **提出假设**：`[hyperparam] Refined GRPO Stability with Denser KL and Moderate Hate Penalty`
- **改动配置**：`{'posttrain.grpo_kl_beta': 0.12, 'posttrain.reward_weights.hate_penalty': 6.8, 'posttrain.lr': 0.00012, 'posttrain.reward_weights.watch_time': 1.1}`
- **评测结果**：`status=COMPLETED`，`Utility=28.006049`，`Hate=0.001631`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001631 > baseline=0.001565（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Increasing learning rate to 0.00012 and hate penalty to 6.8 caused policy drift, resulting in a guardrail violation with an elevated hate rate of 0.001631.
- **下轮自我修正**：切换至 `[hyperparam] Refined GRPO Stability with Lower LR and Higher Penalty` → 决策 `KEEP`

## Case 11：Skill 沉淀与有效增益（Round 12 → KEEP）
- **提出假设**：`[hyperparam] Refined GRPO Stability with Lower LR and Higher Penalty`
- **改动配置**：`{'posttrain.lr': 8e-05, 'posttrain.grpo_kl_beta': 0.15, 'posttrain.reward_weights.hate_penalty': 7.5}`
- **评测结果**：`Utility=28.398108`，`WatchTime=253.871062`，`eCPM=3.842051`，`Hate=0.001566`，`AdRatio=0.2`
- **Reflection 结论**：Utility improved by +0.5605 (27.8376 -> 28.3981), guardrails passed
- **沉淀 Skill**：`skill_4d317c01` (`hyperparam_grpo_kl_beta_lr`)

## Case 12：失败归因与安全回滚（Round 13 → DISCARD）
- **提出假设**：`[hyperparam] Refining GRPO KL Beta and Hate Penalty for Guardrail Compliance`
- **改动配置**：`{'posttrain.lr': 8e-05, 'posttrain.grpo_kl_beta': 0.15, 'posttrain.reward_weights.hate_penalty': 7.8}`
- **评测结果**：`status=COMPLETED`，`Utility=28.284201`，`Hate=0.001589`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001589 > baseline=0.001566（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Setting hate_penalty to 7.8 with grpo_kl_beta at 0.15 failed to prevent a hate rate guardrail violation, indicating a higher penalty is required.
- **下轮自我修正**：切换至 `[hyperparam] Refined GRPO Stability with Higher Hate Penalty and KL Beta` → 决策 `DISCARD`

## Case 13：失败归因与安全回滚（Round 14 → DISCARD）
- **提出假设**：`[hyperparam] Refined GRPO Stability with Higher Hate Penalty and KL Beta`
- **改动配置**：`{'posttrain.lr': 8e-05, 'posttrain.grpo_kl_beta': 0.15, 'posttrain.reward_weights.hate_penalty': 8.0}`
- **评测结果**：`status=COMPLETED`，`Utility=27.855997`，`Hate=0.001559`
- **Reflection 归因**：Utility did not improve (27.8560 <= 28.3981 + 0.0000)（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Increasing the hate penalty to 8.0 alongside a KL beta of 0.15 over-constrains policy exploration, leading to a decrease in composite utility while successfully maintaining guardrail compliance.
- **下轮自我修正**：切换至 `[hyperparam] Refine GRPO KL Beta and Hate Penalty for Stable Utility Gains` → 决策 `DISCARD`

## Case 14：失败归因与安全回滚（Round 15 → DISCARD）
- **提出假设**：`[hyperparam] Refine GRPO KL Beta and Hate Penalty for Stable Utility Gains`
- **改动配置**：`{'posttrain.lr': 7.5e-05, 'posttrain.grpo_kl_beta': 0.15, 'posttrain.reward_weights.hate_penalty': 7.2}`
- **评测结果**：`status=COMPLETED`，`Utility=28.208254`，`Hate=0.001548`
- **Reflection 归因**：Utility did not improve (28.2083 <= 28.3981 + 0.0000)（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：Lowering the hate penalty to 7.2 while setting KL beta to 0.15 failed to improve utility, indicating that further parameter relaxation does not yield better performance.

