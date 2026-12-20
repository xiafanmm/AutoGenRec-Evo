# AutoGenRec-Evo v1.1 工业 Trick（Pack 1 + Pack 2）独立算法测评与复验终审报告（`5c573c1`）

- **被测对象**：`xiafan/算法实现` @ `5c573c1`（Pack 1 `0099e23` 零重训推理 `#1/#2/#7` + Pack 2 `4af6aad` 表征/训练升级 `#3/#4/#5/#6` + 加固修复 `5c573c1`，已合并至 `xiafan/算法测评`）
- **测评环境**：macOS / Python 3.13 / `uv` + CPU（全量单测 + 反事实测试标签扰动 + KV-cache/PID/显存独立复验）
- **最终签核**：**`PASS`**（**0 Blocker，0 遗留 Warning** —— 初审 `4af6aad` 检出的 **B1、B2 及 W1–W3 全部彻底闭合**；`eval_locked/` 零改动、**87/87 单测全绿**、Pack 1+2 零测试标签泄漏 **`0.000e+00`**、L4 `22.03 GiB` 显存安全，**批准放行 Colab L4 v1.1 正式跑批**）

---

## 1. 全量门禁与复验汇总

| 检查项 | 执行命令 / 审计方法 | 初审 (`4af6aad`) | 复验 (`5c573c1`) | 判定 |
| :--- | :--- | :---: | :--- | :---: |
| 代码同步 | `git merge 5c573c1 --no-edit` | PASS | `ort` 合并无冲突（9 文件变更，+449/-42） | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `verify_harness --verify` | PASS | **0 行差异**；SHA256 清单与 `v0.1-p0` 锚点双通过 | **PASS** |
| 全量单元测试 | `uv run pytest -q` | 85/85 | **87/87 PASSED**（`55.24s`，含 B1/B2 回归单测 2 项） | **PASS** |
| Pack 1 零测试泄漏 | 剧烈反转 `test`/`rand_ope` 标签后复训 `Verifier` + `PCOC` + `tail_quota` | `0.000e+00` | Verifier 权重、`PCOC` 缩放/偏置、护栏、分桶均 **`0.000e+00`** | **PASS** |
| Pack 2 零测试泄漏 | 同上扰动下复训 SFT（`#3/#4/#5`）+ GRPO（`#6 PID` + `dual_feedback`） | `0.000e+00` | SFT/GRPO 权重、D2Q 分桶/分位点、PID 状态与推荐 **`0.000e+00`** | **PASS** |
| **B1** KV-cache & 链路 | `model` + `trie` + `tts/search` + `posttrain/reward` 全链路压测 | FAIL (8/8 偏离) | TTS `N=1` & `dyn_n` vs `trie` **0/8 偏离**；GRPO 误差 **`1.19e-07`** | **PASS** |
| **B2 & W1** PID 控制器 | 5,000 步极值 + 33,066 点单调扫描 + NaN/Inf + 稳态可达性 | FAIL (54 违约) | 单调违约 **`0`**；NaN/Inf **状态零污染**；稳态精准达 **`20.0`** | **PASS** |
| **W2 & W3** 显存与口径 | L4 `22.03 GiB` 预算核算 + `decode_dynamic_n` 指标对齐 | W2/W3 | `p0` **~9.5 GiB**、`p1` (`4×4, ro/lp=64`) **~17.6 GiB**；W3 差 `1e-6` | **PASS** |

---

## 2. 零测试标签泄漏反事实压测（`5c573c1` 复测：`0.000e+00`）

对 `test_interactions.csv` 与 `rand_ope_interactions.csv` 执行全量标签反转（`click=1-click`, `hate=1-hate`, `play_time=9999-play_time`, `ecpm_proxy=888`，SFT 离线 `NDCG@10` 从 `0.043590` 跌至 `0.027632`），复跑 Pack 1 与 Pack 2（含新接入 `dual_feedback` 的 GRPO）：

| 审计模块 / 工件 | 核查对象 | Clean vs Poison 最大绝对差异 | 判定 |
| :--- | :--- | :---: | :---: |
| Pack 1 — `VerifierTrainer` / `PCOC` | Verifier 全参数、3 组 `util/hate` 缩放与偏置、`lambda_tts/tau_*` | **`0.000e+00`**（仅读 `train/val/rand_cal/items.csv`） | **PASS** |
| Pack 1 — `tail_quota` / 活跃分桶 | `compute_user_activity_buckets` & `compute_item_exposure_tiers` | **`0`**（逐元素完全一致） | **PASS** |
| Pack 2 — `D2QDurationDeconfounder` | `bucket_edges` 与 `bucket_quantiles`（`duration_ms` 为静态元数据） | **`0.000e+00`** / **`0.000e+00`** | **PASS** |
| Pack 2 — `GenRec-SFT` (`#3/#4/#5`) | 全参数张量及 `recommendations.json` | **`0.000e+00`**（推荐列表逐条一致） | **PASS** |
| Pack 2 — `GRPOTrainer` (`#4/#6`) | 后训练全参数张量及 `pid_state` | **`0.000e+00`**（状态字典完全一致） | **PASS** |

---

## 3. 初审 Blocker（B1–B2）与 Warning（W1–W3）闭环复验

### 3.1 `B1` 闭环：`PEPNetGateNU` 逐增量步透传 + `dual_feedback` 全链路贯通
- **修复核查**：`models/genrec/trie.py`、`models/tts/search.py`（`sample_tts_candidates_batch` & `decode_dynamic_n`）、`posttrain/reward.py`（`_sample_branch_batched_users` / `sample_candidate_slates_batch` / `compute_multi_user_{item,slate}_logprobs`）、`posttrain/{grpo,dpo,train_posttrain}.py` 及 `scripts/run_tts_scaling.py` 均已补齐 `sub_user_features` 解码步透传与 `build_user_feedback_histories` + `feedback_ids` 全链路接线。
- **独立复测结果**（非单位阵 `PEPNetGateNU` + 非零正负 `feedback_emb(1/2)`）：
  - `GenRecDecoder.forward` vs `forward_with_cache`：`max_diff = 1.192e-07`；AdamW (`wd=0.01`) 后 `feedback_emb.weight[0] = 0.0`；
  - `trie_constrained_mix_decode` vs `trie_constrained_mix_decode_batch`：**8/8 精确一致**；
  - `sample_tts_candidates_batch` (`N=1` 锚点) & `decode_dynamic_n` (`N=1`) vs `trie_constrained_mix_decode_batch`：**`0/8` 偏离（8/8 精确一致）**；
  - GRPO KV-cache 采样步 log-prob vs `compute_multi_user_item_logprobs`：**`max_diff = 1.192e-07`**，且 `dual_feedback` 在 rollout 中真实生效（`r_with_fb != r_no_fb`）。

### 3.2 `B2` 与 `W1` 闭环：`AntiWindupPIDController` 严格单调 + NaN/Inf 免疫 + 稳态达 `20.0`
- **修复核查**：`posttrain/grpo.py:92-117` 在入口加入 `math.isfinite` 护栏，同向饱和时直接冻结 `self.integral` 并将 `self.lam` 钳位至 `max_lam`/`min_lam`（不再用旧积分回算拉回区间内部）；`configs/p1_kuairand_v11_4090.yaml:119` 同步调整 `pid_integral_max: 10.0`（`ki * integral_max = 20.0 == dual_max`）。
- **独立复测结果**：
  - 5,000 步有限极值压测（`±1e6`）：`0` 越界、`0` NaN；
  - 饱和边界单调性大网格扫描：上边界 `18 × 501 = 9,018` 点 **`0` 违约**；KuaiRand 低厌恶下边界 `48 × 501 = 24,048` 点 **`0` 违约**；
  - `NaN`/`+Inf`/`-Inf` 注入（`batch_hate` 与 `target_hate` 双向）：直接返回原 `lam=0.32`，`integral`/`prev_error`/`steps` 零污染，下一有效步精确输出 `0.40`；
  - KuaiRand 持续高厌恶（`0.05` vs `0.0014`）稳态验证：`lam` 稳定达到 **`20.000000`**（`100%` 覆盖 `dual_max`）。

### 3.3 `W2` 与 `W3` 闭环：L4 `22.03 GiB` 显存安全与 Dynamic-N 遥测对齐
- **W2（L4 显存安全）**：v1.1 模型 `19,460,320` 参数（较 v1.0 仅增 `+52,192 / +0.27%`）；`configs/p0_kuairand_v11_4090.yaml`（`bs=128×4`）对比 v1.0 L4 实测（`bs=256`, `17,880 MiB`）预估峰值 **~9.5 GiB**；`configs/p1_kuairand_v11_4090.yaml` 已将 `rollout_batch_size` 与 `logprob_batch_size` 由 `128` 收紧至 **`64`**（配合 `grpo_user_batch_size=4, grad_accum_steps=4`），对比 v1.0 L4 实测（`u_bs=4, lp=32, ro=64`, `17,374 MiB`）预估峰值 **~17.6–17.8 GiB**（较 L4 `22.03 GiB` 留有 **`>4.2 GiB` 安全余量**）。
- **W3（遥测对齐）**：`models/tts/search.py` 的 `decode_dynamic_n` 已改用 `best_util` 记录原始校准 Verifier 效用，实测与 `decode_batch` 差值 **`1.0e-06`**（仅 6 位舍入尾差）。

---

## 4. 终审签核结论

- **终审签核**：**`PASS`**（**0 Blocker，0 遗留 Warning**）—— `xiafan/算法实现` @ `5c573c1`（v1.1 Pack 1 + Pack 2 全量工业升级）全面通过防泄漏、数值等价性、PID 单调/鲁棒性与 L4 显存安全门禁，**正式批准放行 Colab L4 实验跑批**。
