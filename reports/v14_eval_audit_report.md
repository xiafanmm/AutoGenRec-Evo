# AutoGenRec-Evo v1.4 独立评测审计与复验签核报告（`4bd99a6` → `b1eb4a3`）

- 初审：`4bd99a6`（`FAIL`：4 Blockers `B1–B4` + 3 Warnings `W1–W3`）｜复验：`b1eb4a3`（已合并至 `xiafan/算法测评`）｜审计模型：Gemini 4 Carbon（Medium）
- **最终签核结论：`PASS`（0 个 Blocker；`B1–B4` 与 `W1–W3` 全部经独立反事实探针复验闭合，准许进入 4090 全量实跑）**

## 1. 基础红线与单测核验（`b1eb4a3`）

| 核验项 | 复验结果 |
| --- | --- |
| 分支合并状态 | ✅ `xiafan/算法测评` 已合并 `b1eb4a3`（5 files, +546/−149） |
| `git diff v0.1-p0 -- eval_locked/` | ✅ **0 字节**（物理只读评测红线零改动） |
| `uv run pytest -q` | ✅ **111/111 全绿**（耗时 109.27s，含新增 `B1–B3` 及 `W1/W2` 回归单测） |
| Track A+ / B+ 反事实零泄漏复验 | ✅ 篡改磁盘 `rand_ope`/`test` 标签，Stage 5–7（Pareto、准入门禁、A-GEN 蒸馏）产物完全恒等（diff == `0.0`）；向 `train_df` 注入 300 条伪造冷物品交互，对称冷特征与 `LETTER` SID 编码 diff == `0.0` |
| `trie.py` 重归一化与 `pos_dr` Canary | ✅ `renorm=False` 向后兼容、`renorm=True` 冷子树概率和精确为 `0.99999993`（`1.0`）；`pos_dr` 准确识别首尾槽位置换（`1.2087` vs `0.4965`，均匀 `item_dr` 均为 `0.7397`） |

## 2. 原 Blocker（`B1–B4`）逐项闭合复验

- **B1（Beam 4-token 条件分数 vs Teacher-Forcing 5-token 联合 logprob 失配）→ ✅ 已闭合**：
  - `posttrain/v14_personalized.py` 新增 `score_conditional_item_logprobs`，严格剔除第 0 步 `<ORG>/<AD>` 类型 token（仅累加 `step=1..tokens_per_item-1` 条件 `log_softmax`）并同步透传 `temperature`。
  - **独立探针复验**：在开启 `use_pepnet_gate=True`、`use_dual_feedback_tokens=True` 及多温度 `T ∈ {1.0, 0.65, 1.35}` 下，对同一批候选走 `extract_policy_candidate_beams` 与 `expand_candidate_pool_with_logprobs` 双路打分，最大绝对误差为 **`1.91e-6`（`< 1e-4`）**，消除此前 `-4.1~-4.2 nats` 系统偏差。
- **B2（A-GEN 蒸馏在教师打分前按前缀截断丢弃扩展候选）→ ✅ 已闭合**：
  - `OnSupportListwiseDistiller.distill` 改为先在完整 `C_u`（`beam + EB_top + SVD_top`）上计算教师分布 `q_full`，再按 `q_full` 选取 Top-`M`，同时显式强制保留并索引 `π0` Top-1 锚点 `sft_anchor_pos` 计算 `sft_nll`。
  - **独立探针复验**：赋予追加扩展候选高奖赏后，蒸馏样本中越过原前缀截断线的候选占比达 **`56.25%`（`144` 项；端到端 smoke 达 `57.81%`）**，2 轮更新后扩展高价值候选条件 logprob 净增 **`+0.4149`**。
- **B3（门禁读取 `rand_ope`/`test` 泄漏控制流、`dm_free_ok` 漏判及 OOF `std_u` 折内泄漏）→ ✅ 已闭合**：
  1. **零测试集触碰控制流**：`EARLY_STOPPED_P1` 未通过时立即提前返回（`rand_ope_touch_count == 0`）；Stage 6 `pre_distill_gate` 与 Stage 7 A-GEN 蒸馏严格前置到 Stage 8 `rand_ope`/`test` 读取之前，仅依据 `(rand_cal OOF, val_df)` 判定。探针直接覆写磁盘 `rand_ope`/`test` 为全零劣质标签后重跑，Stage 6/7 选参与蒸馏日志（`loss=1.361607, kl_to_pi0=0.022306`）**100% 恒等**，且 Stage 8 准确触发 `EARLY_STOP_KILL_RULE_TRIGGERED`。
  2. **终局门禁精确拦截**：`pareto_kill_triggered` 完整纳入 `(not pre_distill_passed) or (best_ndcg < target_ndcg) or (best_dr <= kill_dr_threshold) or (not dm_free_ok)`，探针构造无差异奖赏令 `dm_free_ok=False` 时精确拦截。
  3. **纯折外 OOF `std_u` 与折外 `EB_top`**：每折仅在 `tr_idx`（`row_folds != f`）上训练 `n_boot_per_fold=3` 折内 Bootstrap 子集成，并按折构造 `oof_expanded_pool`（`cal_u_folds != f`）。探针篡改 Fold-0 用户在 `rand_cal` 的标签至 `7777.0`，Fold-0 用户的 OOF `mean_u`、`std_u`、`lcb` 及 `oof_expanded_pool` 最大绝对差恒为 **`0.0`**。
- **B4（Track B+ 冷启动对比臂解码重归一化不对称）→ ✅ 已闭合**：
  - `scripts/run_v14_cold_sid_rootcause.py` 在 `cold_30`、`warm_70`、`full_pool` 主评测中对 `v14_letter_sid` 与锚点 `random_id_ablation` **对称启用 `renormalize_masked_log_softmax=True`**，并将双臂各自的 `renorm=True vs False` 消融独立归档于 `trie_renorm_ablation.by_arm`。

## 3. 原 Warning（`W1–W3`）闭合核验与 4090 实跑规范

| 编号 | 复验状态与实测证据 |
| --- | --- |
| **W1** | ✅ **已闭合**：`compute_permgain` 改用随机单循环错排 `perm[order] = np.roll(order, -1)`；探针在 `N ∈ {2, 3, 20, 100}` × 1,000 次抽样中自映射不动点数恒为 **`0`**。 |
| **W2** | ✅ **已闭合**：P0 冷池二分新增 `AdRatio=0.200` 对齐的 `uniform_random_cold_ad_aligned_utility`（`0.8*ORG + 0.2*AD`）；且默认模式（`fast_gate_only=False`）下高碰撞率同样在 SFT 前精确触发 `EARLY_STOPPED_COLLISION_GATE`。 |
| **W3** | ✅ **已闭合**：新增 `filter_post_train_cal_df` 统一贯穿重排器、候选扩展、Pareto 选参、v1.3 基线、静态 floor 与 DM；向 `rand_cal` 注入 25 条 `ts <= train_max_ts` 伪造高奖赏行，全链路输出 diff == **`0.0`**。 |

- **4090 全量实跑执行要求**：主结论严格以 `audit_flags.rand_ope_touched == False`、`test_touched == False`、`strict_dm_free_gain_passed == True` 及 `pos_dr` / 经验倾向分同向为准；若触发任一前置早停信号（`EARLY_STOPPED_P1` / `EARLY_STOPPED_COLLISION_GATE` / `EARLY_STOPPED_COLD_SEED_NEGATIVE`），按预注册止损协议直接封板归档，严禁二次调参重触 `rand_ope`。
