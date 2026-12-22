# v1.3 终局一战 跨模型严苛审计报告（`e2e6797`）

- 审稿人：Claude Opus 5.5（`high`，跨模型独立审计）｜分支：`xiafan/算法测评`｜范围：Gate 0 审计、Cross-Fit HistGBDT DR、主战 A（KL-LCB 双向交叉重排 + `CF-Margin-DPO`）、主战 B（特征去毒 + 30% 冷启动物品 SID vs Random-ID）
- **最终签核：`FAIL`（1 个 Blocker，9 个 Warning）**。行级跨折隔离和冷启动交互屏蔽都经独立探针验证为零泄漏；不通过的原因是双向交叉拟合的**第 2 折存在时间穿越**（见 B1）。单折 `rand_ope` 结果和主战 B 的 `cold_30` 结果在附带 Warning 的前提下可以使用。

## 1. 基础核验

| 检查项 | 结果 |
| --- | --- |
| `git merge e2e6797 --no-edit` | ✅ fast-forward，14 个文件，+3345/−77 |
| `git diff v0.1-p0 -- eval_locked/` | ✅ 0 行 |
| `uv run pytest -q` | ✅ **101 passed**（87.4 s） |
| 三个 v1.3 脚本 `--smoke`（Gate0 / A / B） | ✅ 全部 EXIT 0（CPU 耗时 1.8 s / 9.6 s / 5.6 s） |
| 审计方自写探针 P1–P5（本地 scratch，未入库） | ✅ 全部符合预期（见 §2、§3） |

## 2. 主战 A：双向交叉拟合与闭式 KL-LCB

**行级跨折隔离：✅ 通过（独立探针验证）。**
- `run_bidirectional_kl_lcb_crossfit`：第 1 折在 `rand_cal` 上训练（含内层 β 选择），产出的 slate 只配对 `(rand_ope, dm_cal_to_ope)`；第 2 折在 `rand_ope` 上训练，只配对 `(rand_cal, dm_ope_to_cal)`。脚本中的 `cf_specs` 对 5 个组都保持这种配对；`CF-Margin-DPO` 是在 `rand_cal` 上训练的，因此被正确排除在 pooled 之外，只在 `rand_ope` 上做单折评测。
- DR 的 DM 同样跨折零重叠：`dm_cal_to_ope` 只用 `rand_cal` 拟合，`dm_ope_to_cal` 只用 `rand_ope` 拟合。EB 表在半样本 A 上统计，树在半样本 B 的 bootstrap 上训练，不存在目标编码泄漏。
- 探针 P1/P2：扰动 `rand_ope` 的标签后第 1 折 slate 完全不变，扰动 `rand_cal` 后第 2 折 slate 完全不变；反向扰动时 slate 会变化（说明探针本身有检测力）。
- 闭式重排：`s = log π0 + (A_LCB − E_{π0}[A_LCB])/β`，取 argmax top-K。中心化只是对整个列表加一个常数，对排序没有影响。探针 P4 验证 `log π0` 整体平移 17 后 slate 不变，因此不需要显式归一化。由于 OPE 把确定性 slate 当作 slate 内均匀分布（`π=1/K`）处理，两者口径一致。β=∞ 时退化为 SFT 的原始排序。
- 硬广告护栏：ORG 和 AD 两个分支各自重排，再交给 `_interleave_mix_slate`。广告候选只可能来自 AD beam。P3 显示 slate 长度恒为 10，每个 slate 恰好 2 个广告，没有重复 item。
- `CF-Margin-DPO`：成对样本限定为同一用户、同一类型；上下文只取 `train_df` 中 `ts < min(t_pos, t_neg)` 的点击（单测已注入未来行验证）。pos/neg 的 item log-prob 各自只以上下文为条件独立计算（`ctx+toks[:-1]`），不存在 neg 以 pos 为条件的串扰。参考模型冻结，ref log-prob 缓存的索引对齐正确；验证集按时间切分，只用于报告；全流程不读 `rand_ope`。✅

**B1（Blocker）双向交叉拟合第 2 折时间穿越，评测的是"预知未来"的策略。**
`_split_rand_cal_ope` 按时间对半切分：`rand_cal` 是较早的一半，`rand_ope` 是较晚的一半。第 2 折用**未来**的 `rand_ope`（包括同一用户后来的随机反馈，即 `user_eb` 表）训练重排器，再到**过去**的 `rand_cal` 上评测。另一方面，`sft` / `random_id` 的 beam 上下文取自 `train_df`，它是标准日志按时间排序后的前 70%。按 KuaiRand-Pure 的数据窗口推算（标准日志 4/08–5/08，约 4/29 截止；随机日志 4/22–5/08，对半切分后 `rand_cal` 约为 4/22–4/30），`train_df` 与 `rand_cal` 在时间上几乎完全重叠。结果是：pooled 估计值、"~2× ESS / MDE≈0.267"以及 `crossfit_paired_ope` 衡量的都是在评测时刻不可部署的策略（或流程）。这会让个性化组相对 `global_top10_floor` 系统性地占便宜。这一点与 `CF-Margin-DPO` 精心实现的严格因果前缀自相矛盾。
**修复要求（任选其一）：** ① 先只保留 `ts > train_max_ts` 的随机行，再改为**按用户互斥**做二折交叉拟合（两折之间没有时间先后，对同一用户也没有未来信息）；② 或者把 pooled 结果降级为敏感性分析，只用单折 `rand_ope` 作为主结论，并在 `preprocess` 或脚本中断言 `train_max_ts < rand_ope_min_ts`。同时补一个回归测试：第 2 折的 slate 必须对评测行之后时间戳的数据不敏感。

## 3. 主战 B：30% 冷启动掩码

**零冷启动交互泄漏：✅ 通过。**
- `mask_cold_items_from_interactions` 对 `train_df` 和 `val_df` 做行级删除，并带 assert。TruncatedSVD 协同谱只用 warm 训练点击拟合（冷启动行全为 0），Ridge 对齐只在活跃的 warm item 上拟合。内容特征的 Z-score 和 TruncatedSVD 都只在 warm item 上拟合。KuaiRand 路径用 `static_video_cols` 或 `video_features_basic` 白名单，显式丢弃 `train_item_stats` 的 4 列（log_exp/ctr/mean_play/hate_rate）和 21 列零填充。
- 探针 P5：向 `train_df` 注入 500 条伪造的冷启动点击行后，去毒特征的最大差异为 **0.0**（仓库单测只覆盖改标签，P5 补充覆盖了加行）。
- RQ-VAE 只读取 `item_features.npy`（去毒后）和 `video_type`。冷启动 item 的输入只有干净内容特征加上内容→协同的 Ridge 投影。SFT 只读掩码后的 `train_df` 历史，训练轮数固定，没有基于评测集的 checkpoint 选择。`items.csv` 中 `popularity` 列（含冷启动 item 的计数）在 RQ-VAE/SFT/trie 链路中没有被读取（已 grep 确认）。✅
- `cold_30` 的条件倾向 `1/|C|` 是正确的：冷启动 item 都从 `rand_ope` 的支撑池 P 中抽取，所以 p(i | i∈C) = (1/|P|)/(|C|/|P|)。

## 4. Gate 0 审计脚本（`scripts/audit_rand_ope_gates.py`）

- 数学口径正确：名义倾向下 `π=1/K`，ESS 等于命中数，因此 `hit_z=(obs−exp)/√exp`。v1.2 的 SFT 结果对应 (582−782)/√782 ≈ **−7.15σ**，与"7σ"一致。`zero_support_cal_slate_frac`、`mean_cal_propensity_ratio`、χ² 均匀性检验和 `ess_empirical_cal_q` 足以区分"推荐了零支撑 item"和"推荐了随机曝光偏低的 item"两类根因。Global Top-10 地板的 4 种模式都不读 `rand_ope`，广告占比 0.2、连续广告 0 次。✅
- 但它**不能独立复现** 582/7σ：默认只审计地板组，SFT 的 slate 需要手工导出 v1.2 全部 27,076 用户的结果，再通过 `--recs-json` 传入。仓库中也没有提交真实数据上的 Gate 0 产物（见 W4）。

## 5. Warning

| # | 问题 | 建议 |
| --- | --- | --- |
| W1 | 策略与评测器共用训练数据：KL-LCB 和 DPO 的策略与 `dm_cal_to_ope` 都在 `rand_cal` 上训练，噪声相关。倾向正确时 DR 仍然无偏；但 Gate 0 本身表明倾向或支撑存在异常，此时 DM 项会高估所选策略 | 主结论要求 DM-free 的 SNIPS/IPS 方向一致；另加一个 DM 在 `rand_ope` 内部做 DML 式 K 折交叉拟合的对照 |
| W2 | "5-Fold Cross-Fit DM"在预测时实际上是 5 个 `rand_cal` 子模型的 bagging 平均，并不是在评测数据上做交叉拟合。没有泄漏，但命名有误导性 | 改名为 bagged DM，或实现真正的 DML 交叉拟合 |
| W3 | provenance 自证标记是写死的：`dm_ope_to_cal` 的 `rand_ope_touched=False`、第 2 折重排器的 `eval_split_touched=False`、`cold_interactions_leaked=0` 都是常量 | 改为根据实际数据计算（例如对掩码后的交互做 `isin(cold)` 计数） |
| W4 | Gate 0 没有检查 slate 长度和重复（重复会直接拉低命中数）；`exp_hits` 用全部 item 数 N 而不是支撑池 \|P\|；`q_cal` 的下限 1e-6 遇到零支撑命中时会让 ESS_emp 塌缩；缺少按经验倾向计算的期望命中 z 值 | 补充这些检查，并提交真实数据上的 `v13_gate0_audit.json` |
| W5 | 主战 B 的 `warm_70` / `full_pool` 用 `1/|W|` 作为倾向，但 W 包含不在 `rand_ope` 支撑内的 item（smoke 中 15/172；KuaiRand 约 32/5.3k）；同时 trie 允许推荐零支撑 item，违反正值性假设 | 分母改为 \|W∩P\|，trie 限制在支撑池 P 内 |
| W6 | 冷启动 item 用 Ridge 投影的协同向量，warm item 用真实 SVD 向量，两者分布不同，SID 可能把"冷"本身编码进去；而且只跑了单 seed | 增加"纯内容 SID"消融组；相变结论至少需要 3 个 seed |
| W7 | 内层 β 以 `min_ess=1` 的 SNIPS 取 argmax，几乎等于噪声选择；两折选出的 β 不同（smoke 中 0.5 和 2.0），所以 pooled 结果是两个不同策略的平均 | 只能表述为流程层面的结论；β 网格或 α 应预先注册 |
| W8 | `rand_ope` 在 v1.2/v1.3 中被大量组反复评测，存在自适应过拟合风险；3 个锚点 × 多个组没有做多重比较校正 | 预注册主比较，对其余比较用 Holm 校正 |
| W9 | 主战 B 中掩码后的模拟器用未掩码的 `rand_cal`（含冷启动行）训练。它只用于 SFT 事后的 `metrics.json`，不影响权重 | 不要引用这些仿真指标，或改为喂掩码后的数据 |

## 6. 结论

`FAIL`：1 个 Blocker（B1，pooled 交叉拟合存在时间穿越），9 个 Warning。修复 B1（按用户互斥加 `ts > train_max_ts` 过滤，或降级 pooled 结果并加断言），再补 W1 的 DM-free 一致性检查后，可以进入复审。复审时需重新执行 §1 的全部检查和探针 P1–P5。
