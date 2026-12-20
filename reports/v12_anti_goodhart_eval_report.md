# v1.2 Anti-Goodhart 跨模型复验报告（`ef3a8e5` → `f83453b`）

- 审稿人：Claude Opus 5.5（跨模型独立审计）｜分支：`xiafan/算法测评`
- 历史：首审 `ef3a8e5` 判 **FAIL**（4 个 Blocker / 9 个 Warning，commit `9608093`）；本报告复验修复提交 `f83453b`。
- **最终签核：`PASS`（0 个 Blocker）**。附带条件：smoke 规模下所有 OPE 结论都被如实标为 `inconclusive_low_ess`；"LCB 抑制 Goodhart"这一论断仍需真实 KuaiRand-Pure 上 ESS 达标的结果才能对外宣称（见 §4）。

## 1. 基础核验

| 检查项 | 结果 |
| --- | --- |
| `git merge f83453b --no-edit` | ✅ ort 合并，6 个文件，+813/−211 |
| `git diff v0.1-p0 -- eval_locked/` | ✅ 0 行 |
| `uv run pytest -q` | ✅ **95 passed**（独立运行 2 次：69.9 s / 63.6 s） |
| `env -u PYTHONPATH uv run python scripts/run_v12_anti_goodhart.py --smoke` | ✅ EXIT 0，9 个实验组全部产出 JSON 和 Markdown |

## 2. Blocker 闭合复核

**B1 对照组混淆 → ✅ 已闭合。** `grpo_specs` 现在拆成三类：`vanilla_single_sim_beta0`（锁定的单模拟器）、`ensemble_mean_beta0`（`EnsembleLCBRewardScorer(lcb_beta=0)`）、`lcb_beta{0.5,1.0,2.0}`（同一集成，β>0）。配对比较同时以 `ensemble_mean_beta0` 和 `sft` 为锚，`goodhart_vs_ensemble_beta0` 单独输出。集成效应与悲观效应已可分离。
- smoke 实测：相对集成 β0，单模拟器组的 Δitem_dr = +0.46 [+0.05, +1.18]（来自换奖励模型的效应），LCB 各组为 +0.006 [−0.003, +0.017]。**在 smoke 规模下，LCB 相对集成均值没有可分辨的效果**，这是如实的结果，不属于缺陷。

**B2 用噪声做 Goodhart 判定 → ✅ 已闭合（功效问题降级为 W-A）。**
- `select_eval_users`：固定种子下随机无放回抽样，不再取排序后的前 N 个用户；B0-PLE 通过 `eval_users_override` 使用完全相同的用户集。✅
- ESS 门控：`min_ess=20`（可通过 CLI 调整）；单组和配对比较都会输出 `ess_valid / status`，汇总层输出 `ope_conclusion_status`。smoke 中 ESS=4–9，全部如实标为 `inconclusive_low_ess`。✅
- `compute_paired_ope_comparison`：两个策略在**同一组**聚类重采样索引（`idx`）上逐用户差分，Δitem_dr / Δitem_snips / ΔNDCG / ΔRecall 都给出 95% CI，实现正确。`dr_sig_drop` 要求 `ess_valid` 成立且 CI 上界 <0。✅
- `goodhart_warning` 改为 `Δproxy>0 ∧ ((ESS 达标 ∧ DR 显著下降) ∨ NDCG 显著下降)`。NDCG 来自 test 集，不依赖 ESS，所以不受 ESS 门控是合理的。✅
- SNIPS 的 Bootstrap 剔除了分母为 0 的重采样，不再回退成 0（原 W6）。✅

**B3 learned_dynamic 退化 → ✅ 已闭合。**
- 新解码器先计算广告预算 `exact_ads = min(ad_slot_max, ⌊0.2K⌋, ⌈K/2⌉)`，K=10 时恰好 2 个，与对照组的广告负载一致，消除了"少放广告"带来的混淆。然后在所有非连续布局 `combinations(range(K), 2)`（间隔 ≥2）中，按各位置 `Σ_s [logit(<AD>|h_s) − logit(<ORG>|h_s)]` 取 argmax（GRPO rollout 时改为 softmax 采样）。位置索引 `s·tpi−1` 对应"上一个 item 的末 token → 下一个 item 的类型 token"，核对无误。
- smoke 实测（48 个用户）：每个用户的 ad_ratio 都是 0.200，连续广告 0 次，**18 种布局**，布局熵 2.54 nats，广告位置直方图覆盖 0–9 全部位置，峰值在 6/8/9。原先 160/160 用户的广告全被强塞在第 9 位，现已不再出现。
- `analyze_ad_slot_distribution` 已写入 `ad_slot_audit`。✅

**B4 入口崩溃 → ✅ 已闭合。** 脚本头部按 `ROOT` 做 `sys.path` 引导，`env -u PYTHONPATH` 下可直接运行。

**独立 DR 直接模型（DM，原 W1）→ ✅ 已闭合。** `fit_independent_direct_model` 是在 `rand_cal` 上闭式求解的 Ridge 回归：600 行，偏置项不加正则，标准化统计量只用 rand_cal 计算。provenance 记录为 `proxy_simulator_reused=False / rand_ope_touched=False / test_touched=False`；`rand_cal` 与 `rand_ope` 按时间 50/50 切分，互不重叠。DR 不再复用 LCB 集成，循环依赖已消除。另外新增了 `dm_correction_share`（learned_dynamic 组为 0.68），用于说明修正项在 DR 中的占比。

**其他已修 Warning**：W2 改名为 `item_ips / item_snips / item_dr`，docstring 写明"可加、与位置无关，无法评估 slate 内的广告位置"✅；W3 `clip_max` 默认取 `max(50, max w)`，不再静默裁剪 ✅；W7 Random-ID 每次删除旧 checkpoint 后强制重训 SFT，并断言其路径 ≠ 语义 SFT 的路径 ✅。

## 3. 剩余 Warnings（不阻塞，建议跟进）

- **W-A 统计功效**：评测用户虽然改为随机抽样，但仍受 `max_eval_users` 上限约束（真实配置为 2000），按我的估算命中约 55 行。建议真实跑时对**所有**有 rand_ope 记录的用户做 OPE（约 27k 用户，估计命中约 780 行），或者把 `max_eval_users` 调到足以让 ESS ≫ 20。
- **W-B learned_dynamic 的位置打分是近似的**：各位置的 log-odds 是在"前面全是 organic item"的 teacher-forcing 前缀上探测的，没有考虑实际已插入的广告对后续位置的影响，算不上严格的自回归。另外，兜底分支在 organic 候选耗尽时可能把广告接在末尾，形成理论上的连续广告；常规候选规模下触发不了。建议在文档中注明，或加断言。
- **W-C OPE 看不到广告位置**：learned_dynamic 组的 Δitem_dr = −0.037 [−0.056, −0.023]，这完全来自选出的 item 集合不同（该组的 GRPO 不一样），**不能**解读为广告位置的效应。H2 的位置效应只能通过 proxy 或线上 A/B 评估。
- **W-D 线性 DM 偏弱**：Ridge DM 容量有限（修正项占比 0.68），DR 的方差主要来自 IPS 修正项；不过它是独立的、无偏的。可考虑在 rand_cal 上做 cross-fit 的轻量 GBDT。
- **W-E 遗留问题（原 W4/W5/W8/W9）**：倾向分仍为 `1/num_items`（全集并集），并 round 到 6 位小数；集成成员未做标定，std 用 `ddof=0`；全部单种子。这些只影响 KuaiRand-1K 或结论的精度，不影响 Pure 数据上的正确性。

## 4. 对外结论边界（必须遵守）

1. smoke 中 `ope_conclusion_status = inconclusive_low_ess`，**禁止**引用 smoke 的 OPE 数字或 Spearman 支撑任何 Goodhart 结论。
2. smoke 中 LCB（β=0.5/1/2）相对 `ensemble_mean_beta0` 的效果 ≈0（配对 CI 跨 0）。在真实数据 ESS 达标之前，只能说"LCB 机制已实现并完成验证"，不能说"LCB 抑制 Goodhart"。
3. learned_dynamic 的结论只能是：在等广告负载、零连续广告的前提下，模型驱动实现了跨用户的多样化布局（18 种）。位置带来收益的证据只能来自 proxy 或在线实验。

## 5. 复现命令

```bash
git merge f83453b --no-edit && git diff v0.1-p0 -- eval_locked/ | wc -l   # 0
uv run pytest -q                                                          # 95 passed
env -u PYTHONPATH uv run python scripts/run_v12_anti_goodhart.py --smoke --output-dir /tmp/v12smoke2/out
```

**签核：`PASS`（0 个 Blocker，5 个 Warning）。** 下一步：在 KuaiRand-Pure 上做全量 OPE（ESS≥20，并给出配对 CI），之后再对外宣称 LCB 和 H2 的效果。
