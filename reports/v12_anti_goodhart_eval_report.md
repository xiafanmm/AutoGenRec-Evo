# v1.2 Anti-Goodhart 跨模型严苛审计报告（commit `ef3a8e5`）

- 审稿人：Claude Opus 5.5（跨模型独立审计）｜分支：`xiafan/算法测评`（fast-forward 合并 `ef3a8e5`）
- 范围：`eval_ope/unbiased_ope.py`、`posttrain/ensemble_lcb.py`、`models/genrec/trie.py`（learned_dynamic）、`models/rqvae/train_rqvae.py`（random-id-ablation）、`posttrain/{grpo,reward,train_posttrain}.py`、`scripts/run_v12_anti_goodhart.py`
- **最终签核：`FAIL`（4 个 Blocker，9 个 Warning）**。代码层面的数学实现大体正确，护栏也硬，但实验设计无法支撑 v1.2 的核心结论（"LCB 抑制 Goodhart"、"learned_dynamic 学会了广告位置"）。

## 1. 基础核验

| 检查项 | 结果 |
| --- | --- |
| `git merge ef3a8e5 --no-edit` | ✅ Fast-forward（15 个文件，+2598/−62） |
| `git diff v0.1-p0 -- eval_locked/` | ✅ 0 行（锁定评测器未被改动） |
| `uv run pytest -q` | ✅ **93 passed**（64.9 s） |
| `python scripts/run_v12_anti_goodhart.py --smoke` | ❌ `ModuleNotFoundError: No module named 'data'`（见 B4）；加 `PYTHONPATH=.` 后可跑通，8 个实验组（arm）全部产出 |

## 2. 审计项结论

**2.1 OPE 数学（`unbiased_ope.py`）**：大体正确。
- 倾向分（propensity）：`rand_ope` 每行 `p=1/num_items`，与均匀随机曝光的定义一致；`is_rand!=1` 的行会被拒绝。Item-IPS `E_μ[π(i|u)/p(i)·r]=Σ_i π(i|u)r(u,i)` 无偏；SNIPS 与 Clipped-SNIPS 的分母正确；DR 用的是 `V_DM(u)+w(r−r̂)` 的标准形式，其中 `V_DM` 按 `Σ_i π(i|u) r̂(u,i)` 计算。目标策略概率按 `1/|S_u|` 归一化，正确。Kish ESS 公式正确。Bootstrap 按用户聚类、向量化重采样，实现正确。
- 只读性：模块内没有任何写操作；`rand_ope` 只进入 OPE，`rand_cal` 全程未用；训练与 GRPO 只用 `train_df`。✅
- 实测功效（smoke）：48 个用户共 161 行 `rand_ope`，命中仅 **4–10 行，ESS=4–10**，SNIPS 的 95% CI 宽度达 ±25（例：`sft 20.6 [2.47, 48.6]`）。按 KuaiRand-Pure 粗估（约 59 万行 rand_ope，2000 个评测用户，K/N=10/7583），期望命中约 55 行，仍然不足（见 B2）。

**2.2 Ensemble-LCB（`ensemble_lcb.py`）**：泄漏防护合格，多样性真实存在。
- 只用 `train` 训练（`is_rand==1` 的行会触发 ValueError，脚本只传入 `train_df`）。✅
- 多样性：3 种架构（PLE / ResSwiGLU / CrossNet-v2）× 2 种隐层宽度（64 / 80）× 5 个不同的 bootstrap 种子。实测：成员之间在同一用户组内的 Spearman 相关为 0.65；`std/mean≈2.45/12.2≈20%`；组内 std 的波动 / 组内 mean 的波动 = 0.67/2.08 ≈ 0.32。所以 β=1 时惩罚项约为信号的 1/3，β=2 时约为 2/3，**既没有完全无感，也没有压过信号**。✅
- 但 std 中约 20% 来自成员之间的系统性偏移：成员 1（resmlp-80）的均值是 9.19，其余成员约 13（见 W5）。

**2.3 learned_dynamic（`trie.py`）**：护栏 100% 生效，但"学习"在实测中退化了。
- 代码层面：`max_ads=min(ad_slot_max, ⌊0.2K⌋)`；`can_ad` 要求上一位不是广告；兜底（fallback）路径同样检查 `prev_was_ad / max_ads`。因此 `ad_ratio≤0.20` 且不出现连续广告，有严格保证。smoke 实测 ConsecAds=0，单用户最大广告占比 ≤0.2。✅
- 位置决策确实来自模型的 `logit(<AD>)−logit(<ORG>)`。但实测（SFT 模型，200 个用户）：**160/160 个用户都只有 1 个广告，且全在第 9 位**，这是 `ad_slot_min` 兜底在最后可行位强制插入的结果，模型一次都没有主动选 `<AD>`。GRPO 之后该组的 ad_ratio 平均值和最大值都是 0.100，同样退化（见 B3）。

**2.4 random-id-ablation（`train_rqvae.py`）**：基本公平。
- 层数 L、codebook 大小、`tokens_per_item`、`<AD>/<ORG>` 类型前缀、dedup 层（碰撞率为 0）都保持一致；同一个种子结果确定；SFT 用同一份 cfg 和同一函数重新训练。只是去掉了语义聚类。✅
- 剩余偏差：dedup 词表大小不同；语义 SFT 可能直接复用了旧的 checkpoint（见 W7）。

## 3. Blockers（必须修复后复审）

**B1 — Vanilla 与 LCB 两组用的奖励模型不同，LCB 的效果无法识别。** 第 3 组 `grpo_vanilla_beta0.0` 用的是单个锁定模拟器（`SimulatorRewardScorer(simulator)`），它同时就是 Proxy Util 的评测器，等于直接在评测 proxy 上优化。β>0 的各组用的则是 K=5 集成。因此 Δproxy、ΔDR 中"换奖励模型"和"悲观惩罚"两种效应完全混在一起。
*修复要求*：新增 `ensemble_mean_beta0.0` 组（`EnsembleLCBRewardScorer(lcb_beta=0.0)`），作为 LCB 的**唯一**对照。单模拟器 vanilla 组保留，但要重命名为 `grpo_locked_sim`。所有 LCB 结论都相对于集成 β=0 组报告。

**B2 — Goodhart 判定建立在噪声上。** `goodhart_warning` 和三个 Spearman 系数都只用点估计，不考虑 CI 或 ESS。smoke 中 ESS=4–10，7 个组里有 6 个被标为 Goodhart；β=0.5/1/2 三组的 SNIPS/IPS 完全相同（命中的 4 行一样）。此外，`eval_users` 取的是 test∪rand_ope 按 ID 排序后的**前 N 个**，人为限制了样本量，而且不是随机子样本。
*修复要求*：(a) OPE 对**所有**有 rand_ope 记录的用户解码评估，与 `max_eval_users` 解耦；(b) 加 ESS 门控（建议 ESS<200 时输出 `inconclusive`，不出结论）；(c) 各组之间做**配对**聚类 Bootstrap（同一组重采样索引），`goodhart_warning` 改为要求 ΔDR 或 ΔNDCG 的 95% CI 上界 <0；(d) 报告中写明 ESS 和命中数。

**B3 — `learned_dynamic_slot` 组退化，且广告负载不一致。** 实测 100% 是"强制在尾部插 1 个广告"，所以这一组实际上就是 `late_nonconsec`、广告数为 1 的策略。同时它的 ad_ratio=0.10，对照组是 0.20，它的 Proxy 提升（+1.65 vs β=1）大概率来自少放一半广告（hate↓），而不是位置学得好，不能作为 H2 的证据。
*修复要求*：(a) 记录并报告**模型主动选的广告 vs 兜底强制插的广告**所占比例，以及广告位置的熵和直方图；(b) 校准 `ad_logit_bias`，或给 `<AD>/<ORG>` 决策加监督或奖励，使主动选择的广告占比 >0；(c) 在**相同广告负载**下比较（例如固定 ad_ratio=0.2 的 interleave 对比 learned_dynamic，或者给 eCPM 补偿后再比）。

**B4 — 交付脚本的入口直接崩溃。** `python scripts/run_v12_anti_goodhart.py` 报 `ModuleNotFoundError: data`。其他 8 个 scripts 都有 `sys.path` 引导，只有这个没有。e2e 测试是 import 调用，所以没有暴露这个问题。
*修复要求*：补上 `sys.path.insert(0, repo_root)`，并加一个 subprocess 入口测试（`--help` 即可）。

## 4. Warnings（建议修复，不阻塞）

- **W1 DR 的直接模型（DM）存在循环依赖**：DM = 同一个 K=5 集成，也就是 LCB 组的奖励模型。命中行极少时，DR≈V_DM，相当于在 OPE 里复读"LCB 组所优化的模型"的意见。期望上仍无偏，但有限样本下偏向 LCB 组。建议用在 `rand_cal` 上 cross-fit 的 DM，或锁定模拟器作为 DM，并报告修正项在 DR 中的占比。
- **W2 "Pseudoinverse/Slate" 标注不准**：日志是单 item 随机曝光，所以 slate 估计量 = K×item-IPS，隐含"奖励可加、与位置无关"的假设（DM 的 ctx 也是固定占位）。因此 OPE **看不到广告位置和 slate 内的交互**，不能用来评估 H2 的位置效应。文档必须写明。
- **W3 Clipped 估计量误导**：在均匀倾向分下，Clipped-SNIPS ≡ SNIPS，裁剪不起作用。真实数据上权重 w=N/K≈758，远大于 clip=50，Clipped-IPS 会被系统性缩小约 15 倍。建议删掉，或令 `clip_max≥N/K` 并在报告中注明 w。
- **W4 倾向分构造**：`1/num_items` 中的 num_items 是三个来源视频 ID 的并集。只有当随机曝光池等于全集时才正确：KuaiRand-Pure 基本成立，KuaiRand-1K 不成立。建议改为 `1/|rand 日志的唯一 item 池|`，并做断言。另外 `round(·,6)` 加 float32 会让 IPS 产生约 −0.1% 的偏差，应保留 float64、不做舍入。
- **W5 集成的标定与 std 估计**：成员之间有 ~4 分的系统偏移，各成员应先在 val 或 rand_cal 上做 affine 标定再算 std。`ddof=0` 在 K=5 时会把 std 低估 10.6%。item 级 LCB 是逐 item 的 std 加和（≥ slate 的 std），与 slate 级不一致。真实数据上需要记录 `std/mean` 和组内比值。
- **W6 CI 细节**：Bootstrap 重采样中如果没有任何命中行，SNIPS 直接回退为 0，会使 CI 向 0 偏移，应剔除这类重采样或单独计数。real-test 的 NDCG CI 也不是配对的。
- **W7 Random-ID 的训练预算**：语义 SFT 只要 `genrec_sft.pt` 存在就复用，可能来自旧配置或旧 epoch 数，与 random-ID 的 SFT 预算不一致。dedup 词表也不同。建议两边都在同一 cfg 哈希下重新训练，并跑 ≥3 个种子。
- **W8 测试强度**：DR 的 Regime-B 测试没有噪声，DM 与 r 恒等，所以必然精确，测不出问题。没有测试 ESS 门控。集成的泄漏防护只认 `is_rand`，挡不住 val/test 行（`is_rand=0`），建议加时间戳或 split 标签断言。
- **W9 统计范围**：全部只跑了单种子；smoke 结论（Spearman −0.07/−0.26/+0.64）没有统计意义，不能写进对外报告。

## 5. 复现命令

```bash
git merge ef3a8e5 --no-edit && git diff v0.1-p0 -- eval_locked/ | wc -l   # 0
uv run pytest -q                                                          # 93 passed
PYTHONPATH=. uv run python scripts/run_v12_anti_goodhart.py --smoke --output-dir /tmp/v12smoke/out
# 探针：集成 std 尺度（组内 std 波动/mean 波动 = 0.32）与 learned_dynamic 广告位置直方图（{9: 160}）
```

**签核：`FAIL`。** 复审条件：B1–B4 全部关闭，并在真实 KuaiRand-Pure 上提交 ESS 达标的配对 CI 结果。
