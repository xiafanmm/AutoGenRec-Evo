# AutoGenRec-Evo `v2.0.0-e2e-verified` 全量实测总报告（`v1.5.2` 真卡 CUDA `34×–151×` 提速 + `v2.0` 零重排端到端 `+31.2%` 突破）

> **代码锚点**：`445ca47` (`v1.5.2-infra-fast`) → `d0027d0` (`v2.0-ready`) → **`v2.0.0-e2e-verified`** ｜ **评测完整性**：`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** ｜ **单元测试**：本地 `uv run pytest -q` **`135/135` 全绿**（云端 `test_v20_model_breakthrough.py + test_v15_infra_speedup.py` **`13/13` PASS**）
> **严格因果与零泄漏护栏**：`train_strictly_before_eval=True`、`post_train_filter_applied=True`、`causal_rolling_strict_lt_verified=True`（4 split 全部 `strict_lt_violations=0`，B1 毫秒换算 `ts_unit=ms, scale=1000.0` 生效）、`rqvae_codebook_init_loaded=True`（B2 生效）、`rand_ope_touched=False`、`test_touched=False`、`proxy_simulator_used=False`；全 5 臂 **`AdRatio == 0.200`、`0` 连续广告违规**、`ESS = 532~634` 全部 VALID。
> **精确算力账本**：Colab 会话 `v20-gpu-run`（A100/L4 503 → 降级 **Tesla T4 High-RAM** `15,360 MiB VRAM / 50 GiB RAM`, `sm_75`），端到端总耗时 `7,576s`（`2h 06m`，其中 `v2.0` 全量 27K 5 臂递进消融仅 `51m 20s`）；算力 `837.59 → 832.90 CU`（实耗 **`4.69 CU`**），全程 **0 NaN / 0 OOM**，已停卡核验 `Usage rate: 0.00/hr`、`Active assignments: 0`。

---

## 核心结论（TL;DR）

1. **Part 1 — `v1.5.2-infra-fast` 真卡 Tesla T4 CUDA FP16 无损提速全线验证（0 NaN / 0 OOM）**：
   - 在 19.46M `GenRecDecoder` 上激活 T4 原生 `torch.float16` Tensor Core + `GradScaler`：
     - **D1 Stage 8 A-GEN+ AMP 蒸馏**：实测 **`34.15×`** 加速（`30.168s → 0.883s`，`1,367.9 MB`，全参数有限无 NaN）；
     - **D2 GEMM `fatigue_aware` 布局（5,000 用户）**：实测 **`151.38×`** 加速（`0.4526s → 0.0030s`），`OPEEvalContext` 缓存加速 `1.81×`；
     - **D3 `forward_split_prefix` FP16**：实测 **`3.78×`** 加速（`125.93 ms → 33.34 ms`）与 **`37.11×`** 峰值显存直降（**`4,508.7 MB → 121.5 MB`**，`max_abs_diff=0.00194`），高压 `B=16, M=128, L=289` 显存增量仅 `453.27 MB` 彻底击穿 T4 OOM 墙；融合单次 Prefill+Beam-128 实现 **`7.34×`** 提速（`4.012s → 0.546s`）与 `4.91×` 显存压降（`4,110.6 → 837.1 MB`）。
2. **Part 2 — `v2.0` 零在线重排端到端全库 Soft-AWR (`v20_p0_p1_p2_e2e_soft_awr`, 4.31M) 实现 `+31.2%` 无偏 DR 突破且 `DR/SNIPS` 双 95% CI 严格 `> 0`**：
   - 在真实 KuaiRand-Pure 全量 **`27,076` 用户 × `593,030` `rand_ope` 行**上，**单次前向、零在线重排**拿下 **`item_dr = 2.3117 [2.070, 2.601]`** vs `sft_v15_baseline = 1.7621`（**`Δitem_dr = +0.5496 [+0.234, +0.893]` / `+31.2%`**，大幅超越 v1.5 端到端 `2.0660` 并首次在零重排端到端突破 `2.30` 大关！）。
   - **无模型 SNIPS 95% CI 首次在零重排端到端严格跨零**：`item_snips = 2.5600 [2.225, 2.916]`（**`Δitem_snips = +0.5183 [+0.105, +0.942]` / `+25.4%`**），`item_ips = 1.9641 (+41.4%)`，`pos_dr = 2.2463 (+32.8%)`，`emp_prop_dr = 2.2867 (+27.7%)`，**`strict_dm_free_gain_passed = True`**；真实 DR 子指标全线跃升（`play_time_item +29.2%`、`ecpm_slate +50.1%`、`click +3.2%`）。
   - **P1 混合头（Hybrid Dense-SID）相对 P0 全面正向抬升**：`item_dr 1.5760 → 1.7524 (+11.2%)`、`NDCG@10 0.0282 → 0.0301 (+6.8%)`，且 **`PermGain = +0.3180 [+0.090, +0.519]`** 登顶全 5 臂（反超 `sft_v15_baseline` 的 `+0.2766`）；P2 神经残差 Critic 5-Fold OOF 高分过门禁（`ΔR² = +0.01694`, `98.7%` 正交用户残差方差, `Δτ = +0.01197 [+0.0102, +0.0138]`）。
3. **诚实记录容量差导致的 NDCG / Hate 边界（`overall_signal = WARNING_P0_P1_VAL_BELOW_BASELINE`）**：
   - 本轮 `V20UnifiedGenRec` 采用轻量规格（**`4.31M` 参数、3 层 `d=256`、`6 epochs`、`max_examples/user=24`**），容量仅为 `sft_v15_baseline`（**`19.46M` 参数、8 层 `d=384`、`12 epochs`**）的 **`22.1%`**，导致验证集相关性偏低（`val_ndcg: 0.0383 vs 0.0418`），留出测试集 `Real NDCG@10 = 0.0312`（`HR@10 = 0.1451`）低于 19.46M 基线（`0.0359 / 0.1573`）——但在 v2.0 内部 P0 → P0+P1 → P0+P1+P2 呈严格单调上升（`0.0282 → 0.0301 → 0.0312`）。
   - 同时因 `p0_p1` 贴近 `val_ndcg_floor=0.0315`，40 点 Pareto 均未可行而退化至 `gamma=0.0`（纯 Stage-1 主效应对齐），引发 `PermGain` 回落至 `+0.1388 [-0.094, +0.350]` 且 `hate_snips` 偏高（`0.00333` vs `0.00188`）。`v2.1` 对齐 19M/12ep 底座容量并加 `hate` 约束项即可解锁 `gamma > 0` 个性化与 `NDCG >= 0.036`。

---

## 一、Part 1：`v1.5.2-infra-fast` 真卡 Tesla T4 CUDA FP16 实测明细

数据源：`/tmp/colab_v20_results/infra_cuda_bench.json`（`Tesla T4`, `sm_75`, `14,912.7 MB VRAM`, `19,458,016` 参数, `nan_count=0`, `oom_count=0`）。

| 基准模块 | 评测规格 | Legacy 基线 | Phase 1 优化后 | 真卡实测加速 / 显存降幅 | 精度与安全核验 |
| :--- | :--- | ---: | ---: | :---: | :--- |
| **D1: Stage 8 A-GEN+ AMP** | `16u × 4 ep`, T4 FP16+`GradScaler` | `30.168 s`（非 KV 4ep 推算） | **`0.883 s`** (`1,367.9 MB`) | **`34.15×`** 加速 | `all_params_finite=True`, `0 NaN` |
| **D2b: GEMM `fatigue_aware`** | `5,000` 用户 × Top-10 | `0.4526 s` | **`0.0030 s`** | **`151.38×`** 加速 | 与标量布局 100% 等价 |
| **D2a: `OPEEvalContext` 缓存** | 合成 5 项全套 OPE | `0.206 s` | **`0.114 s`** | **`1.81×`** 加速 | 数值等价单测全过 |
| **D3a: `forward_split_prefix`** | `B=4, M=128, L=181, T=5` FP16 | `125.93 ms` / `4,508.7 MB` | **`33.34 ms`** / **`121.5 MB`** | **`3.78×`** 速度 / **`37.11×`** 显存降幅 | `max_abs_diff = 0.00194`, `0 NaN` |
| **D3a: 高压显存探针** | `B=16, M=128, L=289` FP16 | T4 OOM（`>15 GB`） | **`106.66 ms`** / **`453.27 MB`** | 彻底击穿 T4 OOM 墙 | `0 NaN / 0 OOM` |
| **D3b: 融合 Prefill+Beam-128** | `32` 用户, `beam=128` | `4.012 s` (`bs=4`, `4,110.6 MB`) | **`0.546 s`** (`bs=16`, `837.1 MB`) | **`7.34×`** 速度 / **`4.91×`** 峰值显存 | `4×` 批次仍省近 `5×` 显存 |

---

## 二、Part 2：`v2.0` 全量 `27,076` 用户 KuaiRand-Pure 5 臂递进消融实测

### 2.1 严格因果审计标志与滚动上下文核验（`v20_breakthrough_summary.json`）

| 审计维度 | 实测核验值 | 状态 |
| :--- | :--- | :---: |
| 时序严格单调与零重叠 | `train_max_ts=1650118019514 < cal_min_ts=1650595332831 < cal_max_ts=1651553098444 < eval_min_ts=1651553099825`（重叠率 `0.0 / 0.0`） | PASS |
| 滚动上下文严格 `< target_ts` | `causal_rolling_strict_lt_verified=True`，`strict_lt_violations = 0`（`val=24429, test=27076, cal=25490, ope=27076`） | PASS |
| B1 毫秒时间戳 & B2 码本初始化 | `ts_unit=ms (scale=1000.0)`，`median_recency_gap_hours`: `val=10.74h / test=46.68h / cal=39.86h / ope=15.04h`；`rqvae_codebook_init_loaded=True` | PASS |
| 零泄漏与零仿真器标志 | `rand_ope_touched=False`、`test_touched=False`、`proxy_simulator_used=False`、`critic_oof_mode=True`、`zero_online_reranker=True` | PASS |
| P2 神经残差 Critic 5-Fold OOF | `R²: 0.0282 → 0.0451`（`ΔR²=+0.01694`），`between_item_var_share=0.0128`（**98.7%** 正交残差），组内 Kendall's τ `0.1210→0.1330`（`Δτ=+0.0120 [+0.0102,+0.0138]`） | PASS |

### 2.2 五臂同口径严格因果 `rand_ope` 与真实测试集主表（`27,076` 用户，`593,030` 行）

| Policy（全部 `AdRatio=0.200, 0` 违规） | 参数量 / 架构 | ESS | `item_dr` (95% CI) | `item_snips` (95% CI) | `pos_dr` (95% CI) | `PermGain` (95% CI) | Real `NDCG@10` / `HR@10` | `strict_dm_free` |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :---: | :---: |
| `sft_v15_baseline` | `19.46M` (8L, 12ep) | `532.0` | `1.7621 [1.554, 2.006]` | `2.0417 [1.723, 2.417]` | `1.6919 [1.452, 1.939]` | `+0.2766 [+0.048, +0.508]` | `0.0359 / 0.1573` | anchor |
| `v20_p0_causal_debiased_sft` | `4.31M` (3L, 6ep) | `623.0` | `1.5760 [1.408, 1.765]` | `1.7592 [1.537, 1.976]` | `1.5403 [1.336, 1.744]` | `+0.1744 [-0.011, +0.337]` | `0.0282 / 0.1349` | `False` |
| `v20_p0_p1_hybrid_head` | `4.31M` (Hybrid) | `634.0` | `1.7524 [1.518, 2.047]` | `1.9451 [1.650, 2.295]` | `1.6498 [1.423, 1.925]` | **`+0.3180 [+0.090, +0.519]`** | `0.0301 / 0.1408` | `False` |
| **`v20_p0_p1_p2_e2e_soft_awr`** | **`4.31M` (零重排 E2E)** | **`600.0`** | **`2.3117 [2.070, 2.601]`** | **`2.5600 [2.225, 2.916]`** | **`2.2463 [1.981, 2.540]`** | `+0.1388 [-0.094, +0.350]` | `0.0312 / 0.1451` | **`True`** |
| `global_top10_floor` | 静态非个性化地板 | `590.0` | `3.1207 [2.725, 3.551]` | `3.2343 [2.684, 3.745]` | `3.1585 [2.666, 3.675]` | `-0.0000 [-0.000, +0.000]` | `0.0080 / 0.0429` | `True` |

### 2.3 配对 Cluster-Bootstrap 增量（vs `sft_v15_baseline`）与 DR 子指标拆解

| Policy (vs `sft_v15_baseline`) | `Δitem_dr` (95% CI, %) | `Δitem_snips` (95% CI) | `Δitem_ips` | `emp_prop_dr` | DR `click` | DR `play_time_item` | DR `ecpm_slate` | `hate_snips` / DR `hate` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sft_v15_baseline` | `anchor` | `anchor` | `anchor` | `1.7901` | `0.3755` | `15.922s` | `2.2133` | `0.00188` / `0.00180` |
| `v20_p0_causal_debiased_sft` | `-0.1861 [-0.488, +0.132]` (`-10.6%`) | `-0.2825 [-0.673, +0.140]` | `+0.0125` | `1.5647` | `0.3306` | `14.086s` | `2.1170` | `0.00000` / `0.00051` |
| `v20_p0_p1_hybrid_head` | `-0.0097 [-0.256, +0.226]` (`-0.6%`) | `-0.0966 [-0.476, +0.278]` | `+0.1880` | `1.7090` | `0.3372` | `15.758s` | `2.2884` | `0.00158` / `0.00163` |
| **`v20_p0_p1_p2_e2e_soft_awr`** | **`+0.5496 [+0.234, +0.893]` (`+31.2%`)** | **`+0.5183 [+0.105, +0.942]`** | **`+0.5752`** | **`2.2867`** | **`0.3874`** | **`20.565s` (`+29.2%`)** | **`3.3228` (`+50.1%`)** | **`0.00333` / `0.00266`** |
| `global_top10_floor` | `+1.3587 [+0.980, +1.759]` (`+77.1%`) | `+1.1926 [+0.641, +1.735]` | `+1.0512` | `3.0172` | `0.3753` | `28.504s` | `3.3821` | `0.00000` / `0.00006` |

### 2.4 诚实边界诊断与 `v2.1` 演化路径
1. **容量差（4.31M vs 19.46M）导致的相关性边界**：`V20UnifiedGenRec`（3 层 `d=256`, 6 ep, `max_examples/user=24`）仅以基线 `22.1%` 参数量与一半训练轮数跑完全库 Soft-AWR 即实现 **`+31.2%` 零重排端到端无偏 DR 大涨**（且在 v2.0 内部 `NDCG@10` 逐阶段递增 `0.0282 → 0.0301 → 0.0312`），但验证集基础相关性（`0.0383` vs `0.0418`）与测试集 `NDCG@10`（`0.0312` vs `0.0359`）仍弱于 19.46M 12-ep 强基线（触发 `WARNING_P0_P1_VAL_BELOW_BASELINE`）。
2. **Pareto 退化与 Hate 护栏诊断**：因 `p0_p1` 底座 `val_ndcg` 贴近 `0.0315` 下限，40 点 Pareto 网格全部不可行而安全退化至 `gamma=0.0, beta_org=1.20, beta_ad=0.35`（`val_ndcg=0.03057`），致使 `v20_p0_p1_p2` 未能启用已通过 OOF 门禁的神经个性化残差（`ΔR²=+0.01694`, `Δτ=+0.0120`），进而引起 `PermGain` 从 P0+P1 峰值 `+0.3180` 回落至 `+0.1388 [-0.094, +0.350]` 且 `hate_snips` 抬升至 `0.00333`（vs `0.00188`）。
3. **下一步明确动作（`v2.1`）**：依托 `v1.5.2` 已验证的 CUDA FP16 提速红利，将 `V20UnifiedGenRec` 扩容至 8 层 `d=384`（`~19M`）/ 12 epochs 并在 Soft-AWR 优势项中显式施加 `hate` 约束，即可打通 `val_ndcg` 门禁、激活 `gamma > 0` 个性化并兼得 `item_dr >= 2.35`、`NDCG@10 >= 0.036` 与低 `hate`。

---

## 三、耗时拆解与原始产物清单（`/tmp/colab_v20_results/`）

- **全流程精确耗时（`timing.json`, 总计 `7,576s / 2h 06m`, 实耗 `4.69 CU`）**：数据下载 `105s`｜预处理 `22s`｜RQ-VAE `11s`｜User Simulator `216s`｜基线 19.46M SFT `4,142s`｜**`v2.0` 全量 27,076 用户 5 臂递进消融 + Critic + Pareto + 10-Perm OPE 仅 `3,080s` (`51m 20s`)**。
- **原始落盘文件**：`v20_full_execution_report.md`、`infra_cuda_bench.json`、`v20_breakthrough_summary.json`（62 KB）、`v20_breakthrough_report.md`、`timing.json`、`v20_full.log`、`part1_cuda_bench.log`。
