# AutoGenRec-Evo v1.1 工业 Trick（Pack 1 + Pack 2）独立算法测评与防泄漏审计报告（`4af6aad`）

- **被测对象**：`xiafan/算法实现` @ `4af6aad`（含 Pack 1 `0099e23` 零重训推理优化 `#1/#2/#7` + Pack 2 `4af6aad` 表征/训练升级 `#3/#4/#5/#6` 及 `configs/p{0,1}_kuairand_v11_4090.yaml`，已 fast-forward 合并至 `xiafan/算法测评`）
- **测评环境**：macOS / Python 3.13 / `uv` + CPU（全量单测 + 反事实测试集扰动压测 + 数值/显存建模审计）
- **最终签核**：**`FAIL`**（**2 Blocker `B1–B2`，3 Warning `W1–W3`** —— 门禁基线、`eval_locked/` 零改动、85/85 单测全绿及 Pack 1+2 全链路零测试标签泄漏 **`0.000e+00`** 均通过；**Pack 1 在 v1.0 权重上可独立安全使用**，但 Pack 2 全链路存在 **B1（TTS/GRPO 丢弃 PEPNet `user_features` 破坏 KV-cache 等价且未透传 `dual_feedback`）** 与 **B2（`AntiWindupPIDController` 饱和边界非单调跳变及 NaN 污染状态）**，须修复复验后再放行 Colab L4 v1.1 重训）

---

## 1. 全量门禁与核查清单汇总

| 检查项 | 执行命令 / 审计方法 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| 代码同步 | `git merge 4af6aad --no-edit` | Fast-forward（`c3ddc9e..4af6aad`，17 文件，0 冲突） | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `verify_harness --verify` | **0 行差异**；SHA256 清单与 `v0.1-p0` Git 锚点双 PASS | **PASS** |
| 全量单元测试 | `uv run pytest -q` | **85/85 PASSED**（`55.84s`，含 Pack 1/2 新增 10 项） | **PASS** |
| Pack 1 零测试标签泄漏 | 剧烈反转 `test`/`rand_ope` 标签后复训 `Verifier` + `PCOC` + `tail_quota` | Verifier 权重、`PCOC` 缩放/偏置、护栏与分桶差异均 **`0.000e+00`** | **PASS** |
| Pack 2 零测试标签泄漏 | 同上扰动下复训 SFT（`#3/#4/#5`）+ GRPO（`#6 PID`） | SFT/GRPO 权重、D2Q 分桶/分位点、PID 状态与推荐列表 **`0.000e+00`** | **PASS** |
| `PEPNet` & `dual_feedback` KV-cache | `model.py` + `trie.py` + `tts/search.py` + `posttrain/reward.py` 全链路核查 | `model.py` (`1.19e-7`) 与 `trie.py` (8/8) 精确；**触发 B1**（TTS/GRPO 断链） | **FAIL** |
| `AntiWindupPIDController` | 5,000 步极值压测 + 饱和边界单调性扫描 + NaN/Inf 注入 | 有限输入 0 越界 0 NaN；**触发 B2**（饱和边界非单调 + NaN 污染） | **FAIL** |
| L4 22.03 GiB 显存安全性 | 参数精确核算 + v1.0 L4 实测锚点（`17.88/17.37 GiB`）对比 | `p0` 预估 **~9.5 GiB（SAFE）**；`p1` 预估 **~18.2 GiB**（附 **W2**） | **PASS*** |

---

## 2. 零测试标签泄漏反事实压测明细（PASS：`0.000e+00`）

构造同种子对照实验：对 `test_interactions.csv` 与 `rand_ope_interactions.csv` 执行全量标签反转（`click=1-click`, `hate=1-hate`, `play_time=9999-play_time`, `ecpm_proxy=888`，使 SFT 离线 `NDCG@10` 从 `0.043590` 剧烈跌至 `0.027632`），完整复跑 Pack 1 与 Pack 2 全流程：

| 审计模块 / 工件 | 核查对象 | Clean vs Poison 最大绝对差异 | 判定 |
| :--- | :--- | :---: | :---: |
| Pack 1 — `VerifierTrainer` | `SlateProcessVerifier` 全参数张量 + 仅读 `train/val/rand_cal/items.csv` | **`0.000e+00`** (`zero_test_leakage=True`) | **PASS** |
| Pack 1 — `GroupPCOCCalibrator` | 3 组 `util_scales/biases`, `hate_scales`, `global_*`, `lambda_tts/tau_*` | **`0.000e+00`** | **PASS** |
| Pack 1 — `tail_quota` / 分桶 | `compute_user_activity_buckets` & `compute_item_exposure_tiers` | **`0`**（逐元素一致） | **PASS** |
| Pack 2 — `D2QDurationDeconfounder` | `bucket_edges`、`bucket_quantiles`（`duration_ms` 来自静态视频元数据） | **`0.000e+00`** / **`0.000e+00`** | **PASS** |
| Pack 2 — `GenRec-SFT` (`#3/#4/#5`) | 全参数张量（`PEPNet` + `feedback_emb` + D2Q 权重）及 `recommendations.json` | **`0.000e+00`**（推荐列表逐条一致） | **PASS** |
| Pack 2 — `GRPOTrainer` (`#6 PID`) | 后训练全参数张量及 `pid_state` | **`0.000e+00`**（状态字典完全一致） | **PASS** |

---

## 3. 数值等价性、PID 稳定性与 L4 显存定量明细

| 专项核查指标 | 实测值 / 对比基准 | 判定 |
| :--- | :--- | :---: |
| `GenRecDecoder.forward` vs `forward_with_cache`（`PEPNet` + `dual_feedback`） | `max_diff = 1.192e-07`；AdamW (`wd=0.01`) 后 `feedback_emb.weight[0] = 0.0` | **PASS** |
| `trie_constrained_mix_decode` vs `trie_constrained_mix_decode_batch` | 8/8 用户精确一致（单/批均透传 `decode_uf` 与 `fb_ctx`） | **PASS** |
| `tts/search.py` 与 `posttrain/reward.py` 解码步漏传 `user_features` | `max_logit_diff = 0.3234`；TTS `N=1` 锚点 vs `trie_batch` **8/8 偏离** | **FAIL (B1)** |
| `train_posttrain.py` / `run_tts_scaling.py` 漏接 `dual_feedback` | prefill `feedback_ids=None` 致 **`max_logit_diff = 0.8638`** 且丢失负历史 | **FAIL (B1)** |
| `AntiWindupPIDController` 5,000 步有限极值压测（`±1e6`） | 越界 `0/5000`，NaN `0/5000`；饱和边界单调违约 **`24`**（上界）/ **`30`**（KuaiRand 下界） | **FAIL (B2)** |
| `p0_kuairand_v11_4090.yaml`（SFT, `19.46M`, `+0.27%`, `bs=128×4`） | 对比 v1.0 L4 (`bs=256`, `17,880 MiB`) 预估峰值 **~9.5 GiB**（余量 `>12 GiB`） | **PASS** |
| `p1_kuairand_v11_4090.yaml`（GRPO, `u_bs=4×4, lp_bs=128, ro_bs=128`） | 对比 v1.0 L4 (`u_bs=4, lp_bs=32, ro_bs=64`, `17,374 MiB`) 预估 **~18.2 GiB < 22.03 GiB** | **PASS (W2)** |

---

## 4. Blocker 与 Warning 清单

### Blocker（阻断放行 Colab L4 v1.1 全量重训）

#### `B1`（高危数值/链路缺陷）：TTS 与 GRPO 下游采样丢失 `PEPNetGateNU` KV-cache 一致性且未接入 `dual_feedback`
- **核查事实**：
  1. `models/genrec/model.py` 单体 KV-cache 精确等价（`max_diff = 1.192e-07`，AdamW `wd=0.01` 后 `feedback_emb.weight[0] == 0.0`），且 `models/genrec/trie.py` 单/批解码 **8/8 精确一致**。
  2. **PEPNet 解码步断链**：`models/tts/search.py:366` 的 `_sample_candidates_from_kvs` 已预留 `sub_user_features` 参数，但两处调用方 **`sample_tts_candidates_batch` (`search.py:487-513`)** 与 **`decode_dynamic_n` (`search.py:1007-1046`)** 均遗漏传入 `sub_user_features`；同样 **`posttrain/reward.py:585-716`**（`_sample_branch_batched_users` / `sample_candidate_slates_batch`）在 prefill 后丢弃 `user_features`。结果 prefill 施加了 `gate_in/gate_out`，而解码步 `1..L-1` 未施加门控，导致 **`max_logit_diff = 0.3234`**、TTS `N=1` 贪心锚点与 `trie_constrained_mix_decode_batch` **8/8（100%）偏离**，并造成 GRPO 采样分布与 `compute_multi_user_item_logprobs` 策略错位。
  3. **`dual_feedback` 下游未接线**：`configs/p1_kuairand_v11_4090.yaml` 开启了 `use_dual_feedback_tokens: true`，但 `posttrain/train_posttrain.py:76-82,145-160`、`posttrain/reward.py`、`posttrain/grpo.py`、`scripts/run_tts_scaling.py:255-261` 及 `models/tts/search.py` 仍调用 `_build_user_token_histories(..., positive_only=True)` 且全程未传 `feedback_ids`，导致 SFT 训得的 `feedback_emb(1/2)` 在 GRPO 训练/评测与 TTS 中被静默清零且负向历史被丢弃（**`max_logit_diff = 0.8638`**）。
- **修复建议**：
  - 将切片后的 `sub_uf`（当 `use_pepnet_gate=True`）传入 `search.py` 两处 `_sample_candidates_from_kvs` 及 `reward.py:_sample_branch_batched_users`；
  - 在 `train_posttrain.py`、`grpo.py`、`reward.py`、`run_tts_scaling.py`、`tts/search.py` 中统一调用 `build_user_feedback_histories` 并将 `feedback_ids` 传入 prefill 与 logprob 前向；补 1 条端到端 TTS `N=1` 锚点 == `trie_decode` 及 GRPO rollout/logprob 一致性单测。

#### `B2`（数值稳定性缺陷）：`AntiWindupPIDController` 在饱和边界存在非单调跳变且缺乏 NaN/Inf 防护
- **位置**：`posttrain/grpo.py:84-99`（`AntiWindupPIDController.update`）。
- **实测证据**：
  1. **有限输入稳态**：5,000 步对抗极值（`±1e6`）下 `lam ∈ [0, 20]`、`integral ∈ [-1, 4]` 违约 `0` 次、NaN `0` 次。
  2. **饱和边界非单调违约**：当 `(raw_out > max_lam and err > 0)` 或 `(raw_out < min_lam and err < 0)` 触发抗饱和时，代码用旧 `self.integral` 重算 `raw_out`，把本应饱和限幅的输出拉回区间内部，导致厌恶率上升时惩罚系数反降：
     - 上边界：`init_int=-0.5, prev_e=-0.5` 时 `bh=1.77 → lam=19.97`，而 `bh=1.78 → lam=16.52`（**骤降 `-3.45`**，共检出 `24` 处违约）；
     - 真实 KuaiRand 低厌恶区间下边界（`target=0.02, init_int=-0.01, prev_e=-0.01`）：`bh=0.0190 → lam=0.0010`，而 `bh=0.0191 → lam=0.0001`（检出 **`30` 处单调性违约**）。
  3. **NaN/Inf 污染状态**：传入 `batch_hate=NaN` 时，Python `min(4.0, nan)` 返回 `4.0`，静默将 `integral` 推至上限 `4.0`、`lam` 推至 `20.0` 并令下一步有效输入同样误锁 `20.0`；传入 `+Inf` 后下一步 `deriv=-Inf` 将 `lam` 砸至 `0.0`。
- **修复建议**：入口增加 `if not (math.isfinite(batch_hate) and math.isfinite(target_hate)): return self.lam`；触发同向饱和时直接冻结 `self.integral` 并将 `self.lam` 钳位至 `self.max_lam` / `self.min_lam`（不再用旧积分回算 `raw_out`），即可同时保证全局严格单调与无 NaN 污染。

### Warning（非阻断建议）

| 编号 | 位置 | 观察与建议 |
| :---: | :--- | :--- |
| **W1** | `configs/p1_kuairand_v11_4090.yaml:113-119` | `pid_ki=2.0, pid_integral_max=4.0` 使稳态积分项上限仅 `8.0`；在 KuaiRand 持续高厌恶（`0.05` vs `0.0014` 跑 2,000 步）下 `lam` 最高仅 `8.29`，无法触达 `dual_max=20.0`（仅占 41.5%）；建议调至 `pid_integral_max: 10.0`（或 `pid_ki: 5.0`）使稳态能力覆盖 `dual_max` |
| **W2** | `configs/p1_kuairand_v11_4090.yaml:98-102` | `p0`（`19.46M` 参数，仅增 `+52,192/+0.27%`，`bs=128×4`）预估峰值 **~9.5 GiB** 极安全；`p1` 将 `grpo_user_batch_size` 降至 `4` 后预估峰值 **~18.2 GiB < 22.03 GiB**，但 `logprob_batch_size=128`/`rollout_batch_size=128` 仍高于 v1.0 L4 实测安全值 `32`/`64`（`17.37 GiB`，额外增加 `~424 MiB` FP32 logits 峰值与 `~250 MiB` KV）；建议同步收紧至 `logprob_batch_size: 32, rollout_batch_size: 64` 以预留 ≥4 GiB 余量 |
| **W3** | `models/tts/search.py:1079` & `verifier.py:997-1007` | `decode_dynamic_n` 将 MMR/长尾调整分 `adj_u` 记入 `mean_verifier_utility`（与 `decode_batch` 记原始校准分 `pu` 口径略异）；且标量 `tau_hate` 在 PCOC 拟合前标定（虽有 `anchor_index=0` 相对比例不变性，仅 `decode_dynamic_n` 绝对阈值分支混用标定前后尺度），建议后续统一口径 |

---

## 5. 终审签核与放行建议

- **结论**：**`FAIL`**（**2 Blocker `B1–B2`，3 Warning `W1–W3`**）。
- **分阶段放行意见**：
  1. **Pack 1（`0099e23` 零重训推理 `#1/#2/#7`）**：零泄漏、数值与护栏全部通过，可在现有 v1.0 权重（`use_pepnet_gate=False, use_dual_feedback_tokens=False`）上直接开展零重训消融；
  2. **Pack 2 + v1.1 全量重训（`4af6aad` + `p0/p1_kuairand_v11_4090.yaml`）**：**暂缓上卡**，待 `xiafan/算法实现` 闭合 **`B1`**（TTS/GRPO 补齐 `PEPNet` 与 `dual_feedback` 透传）与 **`B2`**（PID 边界单调性与 NaN 护栏）并建议顺手收紧 **`W1`/`W2`** 后，交回 `xiafan/算法测评` 复验签核 `PASS`。
