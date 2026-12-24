# AutoGenRec-Evo v1.4 独立评测审计与签核报告（commit `4bd99a6`）

- 审计对象：`xiafan/算法测评` @ `4bd99a6`（9 files, +3243/−3）｜审计模型：Gemini 4 Carbon（Medium）
- **最终签核结论：`FAIL`（检出 4 项 Blocker `B1–B4` + 3 项非阻塞 Warning `W1–W3`，须修复并复验通过后方可启动 4090 全量实跑）**

## 1. 基线红线与反向验证（通过项）

| 核验项 | 实测结果 |
| --- | --- |
| 分支与提交核验 | ✅ `xiafan/算法测评` HEAD 已对齐 `4bd99a6` |
| `git diff v0.1-p0 -- eval_locked/` | ✅ **0 字节**（物理只读红线零改动） |
| `uv run pytest -q` | ✅ **108/108 全绿**（耗时 110.91s） |
| Track A+ 模块级反事实标签扰动 | ✅ 篡改 `rand_ope`/`test` 的 `click/play_time`，独立运行 `reranker` / `pareto` / `distiller` 输出与权重最大绝对差均为 **`0.0`** |
| Track B+ `trie.py` 掩码重归一化 | ✅ `renorm=False` 严格向后兼容；`renorm=True` 冷子树概率和精确为 **`0.99999993`（`1.0`）**（旧版坍缩至 `4.48e-6`），有效保护热簇冷兄弟 |
| Track B+ 反事实冷启动泄漏探针 | ✅ 向 `train_df` 注入 300 条伪造高奖赏冷物品交互，`v14_cold_features` 特征矩阵、SVD 靶标及 `LETTER` SID 编码 diff 全为 **`0.0`** |
| `pos_dr` 位置钻空子 Canary | ✅ 同一组 Top-10 物品将高奖赏品置于首 2 位 vs 尾 2 位：均匀 `item_dr` 完全盲视（`0.7397 == 0.7397`），`pos_dr` 显著区分（`1.2087` vs `0.4965`） |

## 2. 阻断性缺陷（Blockers，必须修复）

### B1 [Track A+] 候选池扩展 `log π0`（5-token 联合概率）与 Beam 分数（4-token 条件概率）量纲失配
- **定位**：`posttrain/v14_personalized.py:500-509` vs `posttrain/unbiased_direct.py:106-112`（`models/genrec/trie.py:182`）。
- **证据**：`extract_policy_candidate_beams` 从 `<ORG>/<AD>` 首 token 出发（`cur_scores=0`），仅累加后 **4** 步条件对数概率 $\sum_{m=1}^{4}\log\pi_0(t_m\mid \text{ctx}, t_{0..m-1})$；而 `expand_candidate_pool_with_logprobs` 调用 `compute_multi_user_item_logprobs * tokens_per_item` 累加含首 token $\log\pi_0(\text{type}\mid\text{ctx})<0$ 在内的全部 **5** 步对数概率（且忽略 `temperature`）。独立探针对同一批物品双路打分实测：扩展候选被系统性额外扣减 **`-4.227 nats`（ORG）** 与 **`-4.065 nats`（AD）**（先验权重 `w0` 被人为压低约 **68×**），严重扭曲 `C_u` 内基线均值与闭式重排分数。
- **修复要求**：扩展打分须剔除第 0 步 `<ORG>/<AD>` token 的 logprob（仅汇总 `step=1..tokens_per_item-1` 并对齐 `temperature`），确保同分支全部候选共享同一条件 $\log\pi_0(i\mid u,\text{type})$ 定义。

### B2 [Track A+] A-GEN 列表蒸馏在教师打分前按前缀截断，100% 丢弃全部扩展候选
- **定位**：`posttrain/v14_personalized.py:513-521, 874`（`OnSupportListwiseDistiller.distill`）。
- **证据**：`expand_candidate_pool_with_logprobs` 将 `EB_top` 与 `SVD_top` 追加在 `base_beams`（全量 `128`、smoke `24`）末尾；而 `distill()` 在计算教师 `q_prob` **之前**直接切片 `list(b.get(branch, []))[:max_cands_per_branch]`（全量 `24`、smoke `12`）。探针实测扩展候选存活率为 **`0 / 427`（`0.0%`）**（连 Beam 第 `25..128` 名亦被截断），全支撑蒸馏退化为仅在 `π0` Top-24 内重加权。
- **修复要求**：先在完整 `C_u` 分支上计算教师 `logits_q` / `q_prob`，再保留教师 `q_prob` Top-`M`（并显式定位或并入 `π0` Top-1 锚点以计算 `sft_nll`）。

### B3 [Track A+] 早停门禁泄漏 `rand_ope`/`test` 控制蒸馏、`dm_free_ok` 漏判，且 `rand_cal` OOF `std_u` 含折内泄漏
- **定位**：`scripts/run_v14_personalized_kl_lcb.py:309-344`、`posttrain/v14_personalized.py:419-436`。
- **证据**：
  1. **测试集控制训练流且审计标记失真**：行 `310-323` 直接读取 **`rand_ope_df` 的 `item_dr`** 与 **`test_df` 的 `ndcg_at_10`** 决定是否训练 Stage 8 `v14_agen_distilled`，但 `audit_flags`（行 `342-343`）仍硬编码汇总前置字典并谎报 `rand_ope_touched=False, test_touched=False`；且 `EARLY_STOPPED_P1` 触发后仍继续触碰 `rand_ope` 评测 4 个臂。
  2. **Kill-Rule 漏判 `strict_dm_free_gain_passed`**：行 `312` 计算了 `dm_free_ok`，但行 `313` `pareto_kill_triggered` **未纳入 `or (not dm_free_ok)`**（违背文件头文档契约，且未拦截 `any_feasible_val_ndcg=False` 的回退点；`best_dr < 2.30` 与文档 `item_dr > 2.30` 边界亦不一致）。
  3. **`rand_cal` OOF `std_u` 折内泄漏**：`predict_lcb_and_aux(..., oof_mode=True)` 虽对 `mean_u` 取用户互斥折外预测（探针扰动目标用户在 `rand_cal` 的标签时 `mean_u` diff == `0.0`），但 `std_u = u_preds.std(axis=0)` 混入了其余 `K-1` 个在该用户标签上**折内拟合**的模型预测，导致目标用户 OOF `lcb` 发生 **`89.32`** 的反事实偏移（此外 `expand_candidate_pool` 的 `eb_org/eb_ad` 亦使用全量 `rand_cal` 标签参与 OOF Pareto 选参）。
- **修复要求**：A-GEN 准入门禁须严格基于 `(rand_cal OOF, val_df)`（P1 未过则直接早停不触碰 `rand_ope`）；终局确认门禁补齐 `not dm_free_ok` 与 `best_dr <= kill_dr_threshold`；OOF 模式下的不确定度估计须由**严格不含目标用户所在折**的子集成（如折外 `K-1` 折或折内 Bootstrap）计算，`EB_top` 在 OOF 评估时须按折隔离。

### B4 [Track B+] 冷启动主对比臂解码器不对称混杂（`v14_letter_sid` 开重归一化 vs `random_id_ablation` 关重归一化）
- **定位**：`scripts/run_v14_cold_sid_rootcause.py:345`（`use_renorm = bool(arm_name == "v14_letter_sid")`）。
- **证据**：4 层 `Random-ID` 中冷热物品同样随机共享粗层前缀 `(c0, c1, ...)`，关闭掩码重归一化会令 `random_id_ablation` 继续承受旧版 `trie.py` 热叶节点概率吞噬 Bug。探针实测对 `random_id_ablation` 切换 `renorm=True/False` 会改变 **`25 / 25`（`100%`）** 评测用户的 `cold_30` 推荐列表，导致 `cold_seed_gate` 的 `ΔDR(SID - RID)` 混入了解码器修复增益，无法归因于 SID 表征。
- **修复要求**：主对比中 `v14_letter_sid` 与 `random_id_ablation` 必须统一使用 `renormalize_masked_log_softmax=True` 同口径解码（`renorm=True vs False` 仅保留在独立的 `trie_renorm_ablation` 字段中汇报）。

## 3. 非阻塞改进项（Warnings）

1. **W1（`PermGain` 错位置换未真正消除不动点）**：`eval_ope/v14_guardrails.py:70-72` 对含不动点的随机置换执行 `np.roll(perm, 1)` 会把满足 `perm[i-1]==i` 的位置变成新不动点（`N=20` 抽样 200 次仍残留 **120** 个自映射槽位）。应改为随机打乱索引后在循环序上偏移 `1`（构造严格无不动点单循环/错排）。
2. **W2（`uniform_random_cold` 广告占比口径失配 & 非 `--fast-gate-only` 未前置拦截高碰撞）**：`run_v14_cold_sid_rootcause.py:155-164` 直接对 `cold_ope_df` 取均值（KuaiRand 广告仅占 ~1%，而策略强制 `AdRatio==0.200`，应补充 `0.8*ORG + 0.2*AD` 同预算随机基线）；行 `304` 仅在 `fast_gate_only=True` 时于 SFT 前拦截 `raw_collision_rate >= 5%`，默认模式下会跑完双臂 SFT 才报 `EARLY_STOPPED_COLLISION_GATE`。
3. **W3（时间过滤防御一致性）**：`expand_candidate_pool_with_logprobs` 与 `run_constrained_pareto_sweep` 建议同步复用 `PersonalizedKLLCBReranker.fit` 的 `timestamp > train_max_ts` 过滤，防止非严格先序切分下隐式重叠。
