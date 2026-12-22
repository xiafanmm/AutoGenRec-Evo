# v1.3 终局一战 跨模型严苛审计与复验报告（`e2e6797` → `f60330d`）

- 初审：`e2e6797`（Claude Opus 5.5 `high`，`FAIL`：1 Blocker + 9 Warnings）｜复验：`f60330d`（合并提交 `63a8184`，Gemini Carbon High 跨模型独立复验）｜分支：`xiafan/算法测评`
- **最终签核：`PASS`（0 个 Blocker；原 B1 与 W1/W3/W4/W5 已实质闭合，保留 6 条非阻塞实跑注意事项）**。行级跨折隔离、时序因果隔离、DM-free 方向一致性门禁与 30% 冷启动零泄漏均经独立探针 P1–P7 复验通过，准许进入 4090 全量实跑。

## 1. 基础核验（`f60330d`）

| 检查项 | 结果 |
| --- | --- |
| `git merge f60330d`（`63a8184`） | ✅ 8 个文件，+466/−33（不含任何 `eval_locked/` 变更） |
| `git diff v0.1-p0 -- eval_locked/` | ✅ **0 行**（物理只读红线零改动） |
| `uv run pytest -q` | ✅ **103 passed**（91.15 s，新增 B1 与 W1/W3–W5 回归单测全绿） |
| 三个 v1.3 脚本 `--smoke`（Gate0 / 主战 A / 主战 B） | ✅ 全部 EXIT 0（耗时 2.1 s / 11.9 s / 6.4 s） |
| 审计方独立探针 P1–P7（本地 scratch，未入库） | ✅ 全部通过（跨折扰动、时序/用户互斥注入、冷启动注入、分母权重核对） |

## 2. Blocker B1 与 W1 / W3–W5 闭合复验

- **B1（双向交叉拟合第 2 折时间穿越）→ ✅ 已闭合（因果分级 + 用户互斥二折双路径落地）**：
  1. **显式时序核查与因果降级**：`check_temporal_causality` 量化 `cal_strictly_before_eval`、`train_strictly_before_eval` 及时间重叠率，并在 `strict_causal_assert=True` 时对逆序切分抛出 `ValueError`（单测已验证）。严格因果的第 1 折（`rand_cal → rand_ope`）正式升为主结论 `primary_causal_result`；含时间穿越的第 2 折（`rand_ope → rand_cal`）及双向 pooled 结果全部降级至 `non_causal_sensitivity_only` 并附 `lookahead_warning`。
  2. **严格因果用户互斥二折交叉拟合**：新增 `run_user_disjoint_causal_crossfit`，先保留 `timestamp > train_max_ts` 的随机曝光行（彻底消除与 SFT `train_df` 历史上下文的时间重叠），再将用户严格互斥对半切分（`U_A ∩ U_B = ∅`），Fold A 仅拟合重排器与 DM 评测 Fold B，反之亦然。探针 P6 验证：向 `rand_ope` 注入 40 条 `ts <= train_max_ts` 伪造高奖赏行，或将目标折用户的 `play_time` 全部篡改为 `777.0`，对侧产出的推荐列表差异恒为 **0**。
- **W1（策略与评测器共用 `rand_cal` 噪声相关）→ ✅ 已闭合**：`compute_paired_ope_comparison` 新增无 DM 依赖的 `delta_item_ips`、`snips_agrees_with_dr`（要求 `ΔDR`、`ΔSNIPS`、`ΔIPS` 三者严格同号）与 `strict_dm_free_gain_passed`（`ess_valid` 且 `ΔDR` 95% CI 下界 `> 0` 且 `ΔSNIPS > 0`、`ΔIPS > 0`），主战 A 同步导出 `primary_causal_result.dm_free_gate`。单测已构造支撑缺口下有偏 DM 虚增 DR（`ΔDR > 0` 但 `ΔSNIPS < 0, ΔIPS < 0`）的反例，门禁准确判 `False`。
- **W3（provenance 溯源标记硬编码）→ ✅ 已闭合**：Ridge/HistGBDT DM、KL-LCB 重排器与 `CF-Margin-DPO` 的 `rand_ope_touched` 及 `eval_split_touched` 已改为由实际 `source_split` / `eval_split` 动态计算（`dm_ope_to_cal` 与 Fold 2 重排器均如实报告 `rand_ope_touched=True`）；`depollute_features.py` 的 `cold_interactions_leaked` 改为实测 `warm_train["item_id"].isin(cold_ids).sum()`（探针 P5 实测为 `0`）。
- **W4（Gate 0 分母失配、重复槽位与默认 SFT 自动审计）→ ✅ 代码已闭合**：`audit_rand_support_and_propensity` 补齐正支撑池规模 `|P|`（`support_pool_size_ope`）、`support_denominator_mismatch`、`1/|P|` 期望命中 Z 值（`hit_z_score_support_pool`）、基于 `0.5/n_cal` 平滑下限的经验倾向期望命中 Z 值（`hit_z_score_empirical_cal_q`）以及 `mean_slate_len` / `duplicate_item_slots` 检查；`audit_rand_ope_gates.py` 新增 `_discover_default_sft_recs`，未传 `--recs-json` 时自动加载 `genrec_dir/recommendations.json`（smoke 实测自动纳管 `sft_saved`）。
- **W5（主战 B `warm_70` / `full_pool` 正值性违背与分母偏差）→ ✅ 已闭合**：`run_v13_cold_sid_ablation.py` 将 `warm_70` 与 `full_pool` 的受限解码 Trie 和条件倾向分母严格对齐到 `rand_ope` 正支撑池 `P`（分别为 `W ∩ P` → `1/|W∩P|` 与 `P` → `1/|P|`）。探针 P7 核验 smoke 产物：`|P|=225, |C|=68, |W∩P|=157`，三组最大重要性权重精确等于 `0.1 × |S|`（`6.8 / 15.7 / 22.5`，误差 `< 1e-3`），零支撑推荐占比降为 `0`。

## 3. 原有核心无偏隔离结论（复验保持成立）

- **主战 A**：行级跨折隔离（P1/P2 扰动对侧标签本折 slate 零变化）、闭式重排对未归一化 `log π0` 平移 `+17` 完全不变（P4）、ORG/AD 独立重排硬护栏（slate 长度恒 10、广告占比恒 `0.200`、连续广告 0、重复 0，P3）、以及 `CF-Margin-DPO` 严格前缀因果（`ts < min(t_pos, t_neg)`、全程不触碰 `rand_ope`）全部复验成立。
- **主战 B**：`mask_cold_items_from_interactions` 行级物理剔除 + 仅 warm 拟合协同 TruncatedSVD / Ridge 对齐 / 内容 Z-score。探针 P5 向 `train_df` 注入 500 条伪造冷启动点击行后，去毒特征矩阵最大绝对差仍为 **0.0**。

## 4. 非阻塞 Warning（4090 全量实跑与论文汇报须遵守）

| # | 非阻塞事项 | 4090 实跑与论文规范要求 |
| --- | --- | --- |
| R1 | `run_v13_direct_unbiased.py` 默认 `strict_causal_assert=False`，且 `user_disjoint_causal_crossfit` 仅单跑 `kl_lcb_rerank_sft`（`post_df < 20` 行时静默回退）；JSON 顶层仍保留兼容键 `crossfit_pooled_ope` | 实跑后必须核验 `train_strictly_before_eval=True` 与 `post_train_filter_applied=True`；严禁把顶层 `crossfit_pooled_ope` 当主结论，主表仅报 `primary_causal_result` |
| R2 | 原 W2/W4：`HistGBDTCrossFitDirectModel` 实质为 `rand_cal` 5 折 OOF-EB Bagging；真实 KuaiRand Gate 0 产物尚未入库 | 论文准确表述为 5-fold OOF-EB bagged DM；4090 首步先跑 Gate 0 并归档真实 `v13_gate0_audit.json` |
| R3 | 原 W5 有限样本细节：主战 B 以 `rand_ope` 观测集 `P_obs` 限定 Trie；KuaiRand（~130 曝光/item）下 `P_obs = P_true`，极小样本 smoke 有轻微条件化偏差 | 真实 KuaiRand 实跑时确认 `|P_obs|` 与 `rand_cal ∪ rand_ope` 随机池规模一致 |
| R4 | 原 W6：冷启动物品使用 Ridge 投影协同向量、warm 使用真实 SVD，存在分布不对称；默认仅单 seed | 相变结论至少跑 ≥3 个 seed，建议补充“纯内容特征 SID”消融组排除冷热身份捷径 |
| R5 | 原 W7/W8：内层 β 用 `min_ess=1.0` 的 25% 验证集 SNIPS 选参方差较大；3 锚点 × 多策略存在多重比较风险 | 预注册主比较并强制要求 `strict_dm_free_gain_passed=True`；其余次要比较采用 Holm 校正 |
| R6 | 原 W9：主战 B 的 `masked_simulator` 仍读取未掩码 `rand_cal`（仅服务于 SFT 训练后 `metrics.json`，不影响权重） | 论文与汇报严禁引用主战 B 的仿真器指标，仅汇报 `rand_ope` DR/SNIPS 与真实 `test` NDCG@10 |

## 5. 复验结论

**`PASS`**：`f60330d` 完整闭合了 Blocker B1（时序因果分级 + `ts > train_max_ts` 用户互斥二折交叉拟合）及 W1（DM-free SNIPS/IPS 一致性门禁）、W3–W5（动态溯源、Gate 0 支撑池分母/重复核查与默认 SFT 自动加载、主战 B `W∩P`/`P` 正支撑收紧）。103/103 pytest 与 P1–P7 探针全绿，`eval_locked/` 零改动，准许推进 4090 全量实验。
