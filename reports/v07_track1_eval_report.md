# AutoGenRec-Evo v0.7 Track 1 独立算法测评与严谨性审计报告（`04c966b`）

- **被测对象**：`xiafan/算法实现` @ `04c966b`（已合并至 `xiafan/算法测评`）
- **测评范围**：v0.7 Track 1（4 层 Sinkhorn RQ-VAE + 增强 SFT 基座：`user_features` 前缀注入、多目标加权 SFT 损失、4 层 Trie 解码与 `diagnose_oracle_upper_bound.py` 适配）
- **测评环境**：macOS / Python 3.13.13 / `uv` + CPU / `configs/p1_smoke.yaml` 及 `N=7583, D=32, K=256` 聚类压力测试
- **最终签核**：**`FAIL`**（**1 Blocker，2 Warning** —— `eval_locked/` 完整、56/56 单测全绿、3 层向后兼容、KV-cache 数值一致且无测试标签泄漏，但 **B1：全层 Sinkhorn 在聚类数据上将 4 层原始碰撞率恶化至 `9.69%`（远超 `< 1.0%` 门禁且比末层 Sinkhorn 差 147×）**，需修复后再放行至 Colab L4 跑批）

---

## 1. 复现与门禁汇总

| 检查项 | 执行命令 / 条件 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| 代码同步 | `git merge 04c966b --no-edit` | Fast-forward 合并成功，无冲突 | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `eval_locked.verify_harness --verify` | **0 行差异**；SHA256 清单与 `v0.1-p0` Git 锚点双通过 | **PASS** |
| 单元测试全集 | `uv run pytest -v` | **56/56 PASSED**（9.42s，含 `tests/test_v07_track1.py` 4 项） | **PASS** |
| 4 层 Sinkhorn 碰撞率 | `N=7583, D=32, K=256` 聚类压力复测（含 `reset_dead_codes`） | 全层 Sinkhorn `raw_coll=9.6927%`（vs 4L argmax `0.1187%`，末层 Sinkhorn `0.0659%`），触发 **B1** | **FAIL** |
| 3 层旧配置向后兼容 | `configs/p1_smoke.yaml` 端到端 RQ-VAE → SFT → GRPO → Oracle | `tokens_per_item=5`、`offsets={c0..c3}`、无 `user_proj.*` 权重键，全流程通过 | **PASS** |
| `user_features` 与 KV-cache 一致性 | `forward` vs `forward_with_cache`（省略/重复传参/1-token prefill）+ 批 logprob | KV-cache `max_diff ≤ 1.79e-7`；多用户/单用户 item & slate logprob `max_diff = 0.00e+00`；附 **W2** | **PASS** |
| 多目标加权 SFT 泄漏核查 | 静态数据流审计 + `test_interactions.csv` 标签翻转反事实扰动 | 翻转测试集 `click/hate/play_time` 后 SFT 权重差异 **`0.00e+00`**（零泄漏）；附 **W1** | **PASS** |
| 4 层 Oracle 上界诊断 | `diagnose_oracle_upper_bound.py`（4L + `user_feat_dim=16`，3 种 Hate 约束） | `SFT(10.45) ≤ O3(26.22) ≤ O2(29.90)`、`O1(27.70) ≤ O2` 及极严/不可行约束均准确；复用 **W1** | **PASS** |

---

## 2. Blocker 与 Warning 清单

### Blocker

- **`B1`（高危 / 阻塞 L4 跑批）：`RQVAE` 在全部 4 层无条件启用 Sinkhorn 导致聚类特征原始碰撞率飙升至 `9.69%`**
  - **位置**：`models/rqvae/model.py:125-137`（4 层 `VectorQuantizerLayer` 全部透传 `use_sinkhorn=self.use_sinkhorn`）及 `models/rqvae/model.py:49-63`（`sinkhorn_assign`）。
  - **实测证据**：单测 `tests/test_v07_track1.py:33` 仅在 `N=512, D=24, K=128` 各向同性高斯噪声（无 `reset_dead_codes`）上验证 `< 1.0%`；在贴近 KuaiRand-Pure 规模的 **32 簇聚类分布（`N=7583, D=32, K=256`, 15% AD, 30 epochs + 每 5 epoch `reset_dead_codes`，与 `train_rqvae.py` 完全一致）** 上实测：

| 方案（`N=7583, D=32, K=256`, 32 簇） | `recon_mse` | `raw_collision_rate` | 原始碰撞数 | `mean_codebook_util` | `dedup_vocab_size` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 3 层 argmax（v0.6 基线） | — | `2.6375%` | `200 / 7583` | `0.9935` | `6` |
| 4 层 argmax | `0.2518` | `0.1187%` | `9 / 7583` | `0.9932` | `2` |
| **4 层全层 Sinkhorn（`04c966b` 当前默认，`eps=0.05, iters=3`）** | `0.2855` | **`9.6927%`** | **`735 / 7583`** | `0.9854` | **`18`** |
| 4 层全层 Sinkhorn（`eps=0.20, iters=3`） | `0.2958` | `16.7216%` | `1268 / 7583` | `0.9541` | `17` |
| 4 层全层 Sinkhorn（`eps=0.50, iters=3`） | `0.3670` | `17.1436%` | `1300 / 7583` | `0.7764` | `19` |
| **对照修复：仅末层（Layer 3）启用 Sinkhorn（前 3 层 argmax）** | **`0.2537`** | **`0.0659%`** | **`5 / 7583`** | **`0.9941`** | **`2`** |

  - **根因分析**：在聚类/非均匀真实物品特征上，前 3 层强行做 3 步未收敛的列归一化 Sinkhorn 会将同簇样本强制分配到非最近邻码字，产生高度相关的大残差向量；后续层在这些相关残差上继续被推向相同路径，导致大量样本共享完全相同的 4 层前缀 `(c0, c1, c2, c3)`（`dedup_vocab_size` 从 `2` 恶化至 `18`，重建 MSE 恶化 `+13.4%`）。此实现也偏离了 `docs/v07_triple_track_plan.md:33`“支持训练末层/编码阶段按配置启用负载均衡分配”以及 TIGER/LETTER 仅对末层施加 Sinkhorn 的标准做法。
  - **修复建议**：在 `RQVAE.__init__` 与配置中新增 `sinkhorn_last_layer_only: bool = True`（默认仅末层 `layer_idx == eff_layers - 1` 启用 Sinkhorn，前 `L-1` 层用 argmax），并补充聚类分布单测验证 `raw_collision_rate < 0.01`。

### Warning

- **`W1`（中）：`sft_sampling_mode="multi_objective"` 下 SFT 评测与 Posttrain / Oracle 的用户历史上下文口径不一致**
  - **位置**：`models/genrec/train_sft.py:233,336` vs `posttrain/train_posttrain.py:77` & `scripts/diagnose_oracle_upper_bound.py:459`。
  - **实测证据**：`train_sft.py` 在 `multi_objective` 模式下用过滤掉 `click>0 & hate>0 & is_ad==0` 后的 `histories` 同时做训练与评测解码；而 `train_posttrain.py` 与 `diagnose_oracle_upper_bound.py` 均调用未过滤的 `_build_user_token_histories(..., positive_only=True)`。在冒烟数据上实测 **`27/160`（16.9%）** 用户的推理历史上下文不一致。
  - **修复建议**：推理/评测阶段（`train_sft.py` 解码、`train_posttrain.py`、`diagnose_oracle_upper_bound.py`）统一使用 `_build_user_token_histories(..., positive_only=True)`，仅将 `multi_objective` 过滤与加权作用于 SFT 训练样本构建；或三处统一复用同一历史构建函数。

- **`W2`（低）：`resolve_user_feat_dim` 的布尔开关优先级与维度越界保护不足**
  - **位置**：`models/genrec/train_sft.py:36-43`。
  - **实测证据**：
    1. `resolve_user_feat_dim({"use_user_features": False, "user_feat_dim": 16}, uf_16)` 返回 **`16`**（配置中显式关闭 `use_user_features: false` 时仍被激活）；
    2. `resolve_user_feat_dim({"use_user_features": True, "user_feat_dim": 32}, uf_16)` 返回 **`32`**（大于实际 16 列，下游切片 `[:, :32]` 仍为 16 列，会在 `nn.Linear(32, d_model)` 触发运行时维度错误）。
  - **修复建议**：若配置中显式设置 `use_user_features is False` 则直接返回 `0`；返回前校验或截断 `min(dim, int(user_features.shape[1]))`。

---

## 3. 其余专项核查实测详情

### 3.1 3 层旧配置向后兼容性（`PASS`）
- 使用 `configs/p1_smoke.yaml`（未配置任何 v0.7 新字段）在独立临时目录完整跑通 RQ-VAE → SFT → GRPO → `diagnose_oracle_upper_bound`：
  - `semantic_ids.json`：`tokens_per_item = 5`、`num_layers = 3`、`offsets = {"c0", "c1", "c2", "c3"}`、`use_sinkhorn = False`；
  - `genrec_sft.pt`：`state_dict` 不含 `user_proj.weight` / `user_proj.bias`，100% 兼容旧版 checkpoint 加载；
  - 指标输出完整：`SFT = 6.1574`、`GRPO = 8.1721`、`Oracle-2 = 30.4064`、`Oracle-3 = 19.8430`。

### 3.2 `user_features` 前缀注入与 KV-cache 数值一致性（`PASS`）
- 在 `GenRecDecoder(..., dropout=0.0, user_feat_dim=16)`（`B=5, L=20`）上独立核验：
  - **条件注入生效**：替换 `user_features` 后全序列 logits 最大差异 `0.703571`；
  - **KV-cache 数值等价**：
    - 解码步不传 `user_features`：`max_diff = 1.19e-07`；
    - 解码步重复传 `user_features`：`max_diff = 1.19e-07`（`_inject_user_bias` 中 `past_len != 0` 守卫有效）；
    - 1-token prefill 边界：`max_diff = 1.79e-07`；
  - **批处理 logprob 等价（4 层 `tokens_per_item=6` + 混合长度上下文）**：
    - `compute_multi_user_item_logprobs` vs `compute_item_logprobs_batch`：`max_diff = 0.00e+00`；
    - `compute_multi_user_slate_logprobs` vs `compute_slate_logprobs_batch`：`max_diff = 0.00e+00`。

### 3.3 多目标加权 SFT 损失与测试标签泄漏审计（`PASS`）
- **静态审计**：`_build_user_token_histories_with_weights` 仅读取 `train_df`（`train_interactions.csv`），`play_ref`（75% 分位）严格基于 `train_df` 过滤子集计算；`user_features.npy` 由 `data/preprocess.py` 静态白名单特征仅在训练用户上拟合标准化；`test_df` / `rand_df` 仅在 `genrec_sft.pt` 落盘后用于评测。
- **动态反事实扰动测试**：将 `test_interactions.csv` 中 `click`、`hate` 全部取反并将 `play_time` 替换为 `play_time * 100 + 999`，同种子重训 SFT 后逐参数对比权重，**`max_ckpt_weight_diff = 0.00e+00`**，确证零测试标签泄漏。

### 3.4 `diagnose_oracle_upper_bound.py` 4 层准确性验证（`PASS`）
- 在 4 层 Sinkhorn + `user_feat_dim=16`（`tokens_per_item=6`, `num_users=32`, `beam_pool_size=24`）冒烟模型上实测（`SFT Utility = 10.4531`）：

| `baseline_hate_rate` | `Oracle-1 ({3,6})` | `Oracle-2` (`[7, 9]`) | `Oracle-3`（4L Beam Rerank） | `constraint_feasible` | 单调性与约束核验 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `None`（无约束） | `27.7001` | `29.9048` | `26.2236` | `True` | `SFT ≤ O3 ≤ O2` & `O1 ≤ O2` 成立 |
| `0.0080`（严格） | `25.7117` | `28.9907` | `19.1137` | `True` | 正常收紧，无 `lam=0` 静默回退 |
| `0.0001`（不可行） | `21.4307` | `23.5373` | `19.1137` | **`False`** | 准确标记不可行并最小化 Hate |

---

## 4. 终审结论与放行条件

- **当前结论**：**`FAIL`**（禁止直接进入 Colab L4 Track 1 正式跑批）。
- **放行条件**：
  1. **必须修复 `B1`**：将 Sinkhorn 默认限定在末层（`sinkhorn_last_layer_only=True`），并补充聚类分布单测验证 4 层 `raw_collision_rate < 1.0%` 且优于 4 层 argmax；
  2. **建议同步修复 `W1`、`W2`**：统一 `multi_objective` 模式下 SFT 评测与 Posttrain/Oracle 的历史前缀口径，并修正 `resolve_user_feat_dim` 的 `use_user_features=False` 优先级与列数越界保护。
