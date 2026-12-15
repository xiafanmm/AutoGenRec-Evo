# AutoGenRec-Evo Agent 自我修正与进化 Case Studies

- **总轨迹轮次**：`4` | **KEEP**：`1` | **DISCARD**：`3` | **双锚点校验通过**：`4/4`

## Case 1：基线建立与护栏验证（Round 1 → KEEP）
- **提出假设**：`[posttrain] GRPO with KL annealing and stronger hate penalty`
- **改动配置**：`{'posttrain.method': 'grpo', 'posttrain.grpo_kl_beta': 0.03, 'posttrain.reward_weights.hate_penalty': 5.0}`
- **评测结果**：`Utility=27.769077`，`WatchTime=247.585665`，`eCPM=3.841701`，`Hate=0.001571`，`AdRatio=0.2`
- **Reflection 结论**：Baseline established: utility=27.7691, guardrails passed

## Case 2：失败归因与安全回滚（Round 2 → DISCARD）
- **提出假设**：`[posttrain] DPO preference alignment with beta=0.15`
- **改动配置**：`{'posttrain.method': 'dpo', 'posttrain.dpo_beta': 0.15, 'posttrain.lr': 0.0002}`
- **评测结果**：`status=COMPLETED`，`Utility=17.368026`，`Hate=0.001549`
- **Reflection 归因**：Utility did not improve (17.3680 <= 27.7691 + 0.0000)（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：DISCARD (posttrain): DPO preference alignment with beta=0.15 failed (Utility did not improve (17.3680 <= 27.7691 + 0.0000)) — avoid repeating ['posttrain.method', 'posttrain.dpo_beta', 'posttrain.lr'] without adjustment.
- **下轮自我修正**：切换至 `[decoding] Sharper Trie beam decoding temperature` → 决策 `DISCARD`

## Case 3：失败归因与安全回滚（Round 3 → DISCARD）
- **提出假设**：`[decoding] Sharper Trie beam decoding temperature`
- **改动配置**：`{'posttrain.method': 'grpo', 'genrec.temperature': 0.85, 'genrec.beam_size': 20}`
- **评测结果**：`status=COMPLETED`，`Utility=25.892455`，`Hate=0.001574`
- **Reflection 归因**：Guardrail violated: hate_rate=0.001574 > baseline=0.001571（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：DISCARD (decoding): Sharper Trie beam decoding temperature failed (Guardrail violated: hate_rate=0.001574 > baseline=0.001571) — avoid repeating ['posttrain.method', 'genrec.temperature', 'genrec.beam_size'] without adjustment.
- **下轮自我修正**：切换至 `[hyperparam] Lower post-training learning rate with wider clip range` → 决策 `DISCARD`

## Case 4：失败归因与安全回滚（Round 4 → DISCARD）
- **提出假设**：`[hyperparam] Lower post-training learning rate with wider clip range`
- **改动配置**：`{'posttrain.method': 'grpo', 'posttrain.lr': 0.00015, 'posttrain.grpo_clip_eps': 0.25}`
- **评测结果**：`status=COMPLETED`，`Utility=26.464906`，`Hate=0.001547`
- **Reflection 归因**：Utility did not improve (26.4649 <= 27.7691 + 0.0000)（`git_action=DRY_RUN_REVERT`）
- **沉淀教训**：DISCARD (hyperparam): Lower post-training learning rate with wider clip range failed (Utility did not improve (26.4649 <= 27.7691 + 0.0000)) — avoid repeating ['posttrain.method', 'posttrain.lr', 'posttrain.grpo_clip_eps'] without adjustment.

