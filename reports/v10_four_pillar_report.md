# AutoGenRec-Evo v1.0.0 四柱前沿实测总报告（Colab L4 真实 KuaiRand-Pure 全闭环）

> **代码锚点**：`d5941cb` (`v1.0-ready`) → `v1.0.0-frontier-verified` ｜ **评测完整性**：`eval_locked/` 相对 `v0.1-p0` **零改动**（运行前后 `git diff` 0 字节 + `verify_harness --verify` PASS）｜ **单元测试**：`75/75 pytest` 全绿
> **实测硬件**：Stage 1 Tesla T4 (`sm_75`, FP32 回退) + Stage 2 NVIDIA L4 (`sm_89`, `22.03 GiB`, 原生 `bf16` + TF32 + fused AdamW；A100 返回 HTTP 503) ｜ **密钥审计**：全仓与日志 **0 密钥泄漏**
> **算力账单**：全程仅实耗 **`10.27 CU`**（Stage 1 `0.09 CU` + Stage 2 `10.18 CU`），账户结余 **`935.14 CU`**（已核验 `Active assignments: 0` / **`0.00 CU/hr`**）

---

## 核心结论（TL;DR）

1. **Pillar B1 — Rec-Test-Time Scaling（Best-of-N + 无泄漏过程验证器）**：
   - 在真实 KuaiRand-Pure `2,000` 评测用户上，仅用训练/验证/校准集训练的 `SlateProcessVerifier-Transformer2L`（`283,756` 参数，`zero_test_leakage=True`）驱动 `N=1→4→8→16→32` 严格单调增益：Utility **`31.5981 → 32.2284`（`+0.6303`）**，WatchTime **`287.87 → 296.53`**，HateRate 同步下降 **`-13.2%`**（`0.00144 → 0.00125`），**`5/5` 护栏全 PASS**，独立异构 **Blind Judge B `Spearman ρ = 1.0000`**。
2. **Pillar A — MAP-Elites 2D 质量-多样性代码级演化（打破长尾塌缩）**：
   - 直面 v0.7 Track 3 暴露的 `tail_cov=0.0` 头部塌缩痛点：在相同 `budget=12`、`500` 用户实测下，Single-Chain 基线 **`2D Hypervolume = 0.0000`、`Max TailCov@10 = 0.0000`**（可行解 `6/12`）；MAP-Elites 2D 跃升至 **`2D Hypervolume = 0.0808`、`Max TailCov@10 = 0.0069`**（可行解 `10/12`），产出 **4 个非支配 Pareto 前沿精英**（全员护栏 PASS，`HateRate = 0.00111–0.00123`），Blind Judge B Pareto **$\rho = 0.6000$**。
3. **Pillar C — 5-Turn Session MDP + Horizon-Aware GRPO（打破短视陷阱）**：
   - 在严格只读封装 `eval_locked/` 的 5 轮会话 MDP（`T=5, γ=0.90`, `Spec SHA256=e8a58f85b2e5a426...`）上，`3-Seed [42, 1024, 2025]` 实测 Primary **`LTV = 70.8237 ± 1.3791`**（较短视 `Myopic_GRPO` `46.3399` 飙升 **`+52.84%`**），5 轮留存 **`Ret_5 = 0.5884 ± 0.0062`（`+52.28 pp`）**，平均会话长度 **`AvgLen = 4.3126 ± 0.0114`（`+1.5432`）**，厌恶率腰斩至 **`0.000717 ± 0.000039`**（`-50.6%`），`AdRatio = 0.100 (PASS)`；Blind Judge B 3-Seed `LTV = 71.3346 ± 1.0224`，四系统 **Spearman $\rho = 1.0000$**。
4. **Pillar D — Multi-Scale Scaling Law（`D × N × C` 缩放律与冷启动分层）**：
   - 在真实 KuaiRand-Pure 上完成 `3×3` 矩阵（`{10%, 33%, 100%}` × `{3.96M, 19.41M, 44.69M}`）+ `3l` vs `4l_sinkhorn` 码本对照共 **12 个 SFT 模型**全训实测：**Loss 幂律拟合 $R^2 = \mathbf{0.9872}$**（`α=0.1783, β=0.1584`，Test CE `3.25 → 2.46 → 1.6614`）；Utility 拟合 $R^2 = 0.5704$ 实证 SFT-only 效用与 Token CE 在 RL 后训练前解耦；数据 `10%→100%` 将 Cold-User **`NDCG@10` 推升 `+231%`**（`base`: `0.0171 → 0.0566`），且 `4l_sinkhorn` 在全部三档参数规模上 Test CE 严格优于 `3l`；全部 12 格 SFT-only `TailCov@10 = 0.0000`，反向印证 Pillar A 不可或缺。

---

## 一、Stage 1 T4 Smoke 与 Stage 2 真实 KuaiRand-Pure 共享基座

### 1.1 Stage 1 — Colab T4 Smoke（`v10-t4-smoke`, `0.09 CU`）
- **环境与门禁**：`HEAD=d5941cb` (`v1.0-ready`)，`git diff v0.1-p0 -- eval_locked/` 为空，`verify_harness --verify` PASS；Tesla T4 (`sm_75`) 自动回退 FP32（`get_cuda_amp_dtype() == None`）；CPU 全量 `pytest -q` **`75/75 PASSED`**（`186.01s`）。
- **四柱 CUDA `--smoke`（0 NaN / 0 Inf / 0 OOM）**：
  - Pillar B1 (`22.92s`)：`N=1 (12.4980) → N=32 (14.4723, +1.9743)`，Blind $\rho = 1.0000$；
  - Pillar A (`66.04s`)：HV `Single-Chain 0.1796 vs MAP-Elites 0.4164`，MaxTailCov `0.0625 vs 0.1875`；
  - Pillar C (`11.40s`)：Horizon vs Myopic `LTV +81.21%, Ret_5 +13.46 pp, AvgLen +1.1978`，Blind $\rho = 0.8000$；
  - Pillar D (`12.58s`)：`4` cells，`Loss R^2 = 0.9957, Util R^2 = 0.9182`。

### 1.2 Stage 2 — 真实 KuaiRand-Pure 共享 v0.7 基座（`v10-gpu-all`, NVIDIA L4 `bf16`）
> 数据集：`KuaiRand-Pure`（`27,285` 用户、`7,583` 物品，`train=1,005,626` / `val=215,491` / `test=215,492` / `rand_cal=593,029` / `rand_ope=593,030`）；独立异构 **Blind Judge B**（`DCNv2-CrossNet+ResGLU`, `seed=819`, `12 ep`, `isolated_from_rl=true`）：`train_loss=2.0792, val_loss=2.5425`。

| 共享基座组件 | 核心实测指标（`num_eval_users=2,000`） | 耗时 | Peak VRAM |
| :--- | :--- | ---: | ---: |
| 防泄漏预处理 | `train=1,005,626` / `test=215,492` / `rand_ope=593,030` | `22.0s` | `3 MiB` |
| 4L 末层 Sinkhorn RQ-VAE (80 ep) | `mean_util=0.997` (`99.71%`), `raw_collision=0.014` (`1.42%`), `recon_mse=0.0020` | `16.2s` | `338 MiB` |
| Frozen PLE Simulator (15 ep) | `train_loss=2.0774`, `val_loss=2.5447` | `192.6s` | `584 MiB` |
| `B0 PLE` 强基线 (10 ep) | `Utility=21.8860`, `WatchTime=219.22`, `eCPM=0.047`, `Hate=0.0018`, `PASS` | `92.4s` | `516 MiB` |
| Enhanced SFT (12 ep, `19.41M`) | `Utility=10.4893`, `WatchTime=97.31`, `eCPM=1.012`, `NDCG@10=0.0393`, `PASS` | `931.9s` | `17,880 MiB` |
| v0.7 Item-Level GRPO (4 ep) | `Utility=31.5980`, `WatchTime=287.86`, `eCPM=3.587`, `Hate=0.0014`, `PASS` | `924.2s` | `17,374 MiB` |

---

## 二、四柱前沿真实 KuaiRand-Pure 完整实测结果

### 2.1 Pillar B1 — Rec-Test-Time Scaling（Best-of-N 推理时缩放）
- **配置与零泄漏核验**：评估 `2,000` 用户；`SlateProcessVerifier-Transformer2L`（`283,756` 参数，`12 ep`, `best_val_loss=0.3058`）仅读取 `train/val/rand_cal/items.csv`（`zero_test_leakage=True`）；验证集标定护栏 `λ_tts=20.0, τ_hate=0.010272, τ_ratio=1.0`。
- **耗时与遥测**：`953.06s` / Peak VRAM `10,340 MiB`（平均 GPU 利用率 `27.8%`，峰值 `100%`）。

| N | Primary Utility | WatchTime | eCPM | HateRate | AdRatio | Guardrails | Blind Utility | Mean ms/u | P95 ms/u |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| `1` | `31.5981` | `287.87` | `3.5866` | `0.00144` | `0.200` | PASS | `29.5581` | `4.926` | `5.300` |
| `4` | `31.8664` | `291.84` | `3.4204` | `0.00134` | `0.189` | PASS | `29.8643` | `19.673` | `21.166` |
| `8` | `31.9800` | `293.52` | `3.3500` | `0.00129` | `0.184` | PASS | `30.0083` | `39.327` | `42.313` |
| `16` | `32.1219` | `295.32` | `3.3001` | `0.00126` | `0.180` | PASS | `30.1941` | `78.627` | `84.599` |
| **`32`** | **`32.2284`** (`+0.6303`) | **`296.53`** | `3.2815` | **`0.00125`** (`-13.2%`) | `0.178` | **PASS** | **`30.3106`** | `157.200` | `169.144` |

- **结论**：主效用与盲评效用同步严格单调上升（**Blind Judge B `Spearman ρ = 1.0000`**），且在提升总效用的同时自动压缩广告厌恶率 `-13.2%`；延迟随 `N` 近线性缩放（`N=4` 时均值仅 `19.67 ms/u` 即可收割 `+0.2683` 净增益，具备线上低延迟甜点区）。

### 2.2 Pillar A — MAP-Elites 2D 质量-多样性代码级演化（打破 `tail_cov=0.0`）
- **配置与遥测**：`500` 评测用户，`budget=12`，`seed=42`，`--no-llm`（结构化 AST 突变/交叉引擎），内环 GRPO `epochs=2, max_train_users=400, grpo_group_size=4`；Ref Point `[10.700544, 0.0]`（SFT 锚点 `U=10.7005, TailCov=0.0007`）；耗时 `1,903.12s` / Peak VRAM `10,050 MiB`（平均 GPU 利用率 `56.3%`，峰值 `100%`）。

| 演化架构（同预算 `budget=12`） | 2D Hypervolume | Max TailCov@10 | Max Utility | 网格占格 | 可行解 (`Guardrails PASS`) | Pareto 前沿数 | Blind Pareto $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-Chain 基线** | `0.0000` | `0.0000` | `22.9525` | `2 / 25` | `6 / 12` | `1` (头部塌缩) | — |
| **MAP-Elites 2D (Ours)** | **`0.0808`** | **`0.0069`** | `22.7539` | **`3 / 25`** | **`10 / 12`** | **`4` 非支配精英** | **`0.6000`** |

| Pareto 精英 | 变异 / 交叉算子 | Primary Utility | TailCov@10 | HateRate | AdRatio | Guardrails | Blind Utility |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| `me_g006` | `crossover+M5_tail_diversity` | `22.1506` | **`0.0069`** | `0.00123` | `0.200` | PASS | `20.9701` |
| `me_g007` | `crossover+M1_adv_clip_rank` | `22.5703` | `0.0026` | `0.00119` | `0.200` | PASS | `20.7720` |
| `me_g011` | `crossover+M1_adv_clip_rank` | `22.6509` | `0.0023` | `0.00122` | `0.200` | PASS | **`21.3584`** |
| `me_g010` | `crossover+M5_tail_diversity` | **`22.7539`** | `0.0020` | **`0.00111`** | `0.200` | PASS | `21.3246` |

- **结论**：Single-Chain 虽然单点效用略高（`22.9525`），但 99.92% 曝光坍缩至头部物品导致 `TailCov@10 = 0.0000`、`HV = 0.0000`；MAP-Elites 通过 `M5_tail_diversity` 与跨格交叉成功打破头部塌缩（`HV: 0.0000 → 0.0808`），在保持高可行率（`10/12`）的同时为业务提供 4 个护栏全过、可按需选点的 Utility–TailCov Pareto 前沿。

### 2.3 Pillar C — 5-Turn Session MDP + Horizon-Aware GRPO（打破短视陷阱）
- **配置与遥测**：`500` 评测用户，`T=5, γ=0.90`（`Spec SHA256=e8a58f85b2e5a426...`），`3 seeds [42, 1024, 2025]`；耗时 `791.42s` / Peak VRAM `9,966 MiB`（平均 GPU 利用率 `69.2%`，峰值 `100%`）。

| 系统（`T=5, γ=0.90`, `500` 用户） | Primary LTV | Ret_5 | AvgLen | Session AdRatio | Mean Hate | Ad OK | Blind LTV | Blind Ret_5 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `B0_PLE_Myopic` | `6.9663` | `0.0224` | `2.1752` | `0.200` | `0.00280` | PASS | `7.7969` | `0.0226` |
| `Myopic_GRPO` (单轮短视基线) | `46.3399` | `0.0656` | `2.7694` | `0.200` | `0.00145` | PASS | `42.7294` | `0.0607` |
| `Heuristic_Ad_Decay` (启发式衰减) | `58.8405` | `0.4237` | `3.9501` | `0.120` | `0.00094` | PASS | `56.8461` | `0.4076` |
| `Horizon_Aware_GRPO` (`seed=2025` 末表) | `69.2797` (`+49.50%`) | `0.5813` (`+51.57 pp`) | `4.3012` (`+1.5318`) | `0.100` | `0.00076` | PASS | `72.0981` | `0.5752` |
| **`Horizon_Aware_GRPO` (3-Seed 均值±标准差)** | **`70.8237 ± 1.3791`** (**`+52.84%`**) | **`0.5884 ± 0.0062`** (**`+52.28 pp`**) | **`4.3126 ± 0.0114`** (**`+1.5432`**) | **`0.100 ± 0.000`** | **`0.000717 ± 0.000039`** | **3/3 PASS** | **`71.3346 ± 1.0224`** | **`0.5763 ± 0.0027`** |

- **3-Seed 分种子明细**：`seed=42` (`LTV=71.9330, Ret_5=0.5929, Blind=71.7326`)、`seed=1024` (`LTV=71.2586, Ret_5=0.5910, Blind=70.1731`)、`seed=2025` (`LTV=69.2797, Ret_5=0.5813, Blind=72.0981`)；四系统跨架构 **Blind Judge B `Spearman ρ = 1.0000`**（注：单表行受终审 W7 影响仅展示末 seed `2025`，3-Seed 汇总均由原始 `v10_multiturn_3seed_agg.json` 精确统计）。

### 2.4 Pillar D — Multi-Scale Scaling Law（`D × N × C` 缩放律与冷启动分层）
- **配置与遥测**：Zenodo 探针 `KuaiRand-1K` `reachable=True`（执行受控 `kuairand_pure_3x3` 模式），`1,000` 评测用户，`epochs=5`，共训 **12 个 SFT 模型**（`3×3` 主矩阵 + `3l` 对照）；耗时 `5,642.37s` / Peak VRAM `17,874 MiB`（平均 GPU 利用率 **`94.8%`**，峰值 **`100%`**）。
- **幂律拟合**：**Loss $L(N,D)$ 达 $R^2 = \mathbf{0.9872}$**（`L_inf=-1.7065, α=0.1783, β=0.1584`）；**Utility $U(N,D)$ 为 $R^2 = 0.5704$**（`U_max=12.3798`，定量印证纯 SFT 似然优化与多目标业务效用在 RL 后训练前解耦）。

| D Frac | D Rows | Model | Params | Codebook | Test CE | Utility | NDCG@10 | Cold NDCG | Cold Util | TailCov@10 |
|---:|---:|:---|---:|:---|---:|---:|---:|---:|---:|---:|
| `0.10` | `100,563` | `small` / `base` / `large` | `3.96M / 19.41M / 44.69M` | `4l_sinkhorn` | `3.2471 / 3.2582 / 3.2871` | `10.64 / 10.11 / 10.52` | `0.0140 / 0.0132 / 0.0146` | `0.0175 / 0.0171 / 0.0177` | `8.21 / 7.79 / 8.32` | `0.0000` |
| `0.33` | `331,857` | `small` / `base` / `large` | `3.96M / 19.41M / 44.69M` | `4l_sinkhorn` | `2.5830 / 2.4601 / 2.5041` | `11.55 / 11.52 / 11.44` | `0.0188 / 0.0172 / 0.0168` | `0.0226 / 0.0197 / 0.0205` | `8.74 / 8.71 / 8.97` | `0.0000` |
| `1.00` | `1,005,626` | `small` / `base` / `large` | `3.96M / 19.41M / 44.69M` | `4l_sinkhorn` | `1.8868 / 1.6614 / 1.7759` | `10.84 / 10.68 / 11.83` | `0.0311 / 0.0347 / 0.0348` | `0.0508 / 0.0566 / 0.0510` | `8.56 / 8.54 / 9.14` | `0.0000` |
| `1.00` | `1,005,626` | `small` / `base` / `large` | `3.89M / 19.31M / 44.56M` | `3l` (对照) | `1.9153 / 1.8156 / 1.9415` | `12.33 / 11.11 / 12.19` | — | — | `9.30 / 8.94 / 9.14` | `0.0000` |

- **关键发现**：(1) **冷启动红利**：数据由 `10% → 100%` 将 `base` 模型 Cold-User `NDCG@10` 从 `0.0171` 推升至 **`0.0566`（`+231%`**），Cold-User Utility 由 `7.79`（`base@10%`）增至 **`9.14`**（`large@100%`）；(2) **码本权衡**：`4l_sinkhorn`（原始碰撞 `1.42%` vs `3l` `8.82%`）在全部 3 档参数量上 Test CE 严格优于 `3l`（`1.6614 vs 1.8156` on `base`），而 `3l` 原始 SFT 效用略高（`11.11–12.33` vs `10.68–11.83`）；(3) **全员长尾盲区**：12 个纯 SFT 格子 `TailCov@10` 全为 `0.0000`，进一步坐实 Pillar A 的必要性。

---

## 三、3 项实测 L4 工程洞见（上游 `v1.0.1` 加固靶点）

全部实验均在未修改任何仓库文件（`v1.0-ready` `d5941cb`，`eval_locked/` 0 字节 diff）的约束下通过运行时安全适配完成，真实 L4（`22.03 GiB`）实测暴露以下 3 项关键工程洞见：
1. **Base `v07_grpo` 6-Token 序列 L4 显存边界（差 `36 MiB` OOM）**：`configs/p1_kuairand_v07_4090.yaml` 默认 `grpo_user_batch_size=8, logprob_batch_size=128` 在 L4 上峰值冲至 `22,460 MiB` 触发 `36 MiB` OOM；切换数学等价的 16-user 有效批次（`grpo_user_batch_size=4, grad_accum_steps=4, logprob_batch_size=32, rollout_batch_size=64`）后峰值降至 **`17,374 MiB`**，全程 0 OOM。
2. **Pillar C `HorizonAwareGRPOTrainer.train` 千级序列 Autograd 图内存爆炸**：上游一次性为 `1,280` 条序列（`64u × 4g × 5t`）构建完整计算图再 `.backward()`，在 `19.41M`（`max_seq_len=320`）策略上会击穿 22 GiB L4；通过数学等价的 `micro_bs=16` 分块梯度累积后峰值稳控于 **`9,966 MiB`**（0 OOM，梯度完全等价）。
3. **Pillar C `decode_horizon_turn` 尖锐收敛 RL 策略采样碰撞**：收敛后的 v0.7 GRPO 策略在随机 rollout 且 `target_ad_slots=0` 时偶发采样去重不足 `top_k=10` 个唯一物品，导致 `step_batch` 报不规则数组 `ValueError`；通过仅在缺额时触发确定性 Beam 回填兜底彻底解决。

---

## 四、完整算力账单与分阶段遥测（已核验 `0.00 CU/hr`）

| 阶段 / 会话 | 硬件与计费率 | 起始 CU | 结束 CU | 实耗 CU | 总墙钟 | Peak VRAM | 平均 / 峰值 GPU 利用率 | 停机状态 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Stage 1: `v10-t4-smoke`** | Tesla T4 (`sm_75`, FP32) | `945.41` | `945.32` | **`0.09 CU`** | `~5 min` | — | — | Terminated |
| **Stage 2: `v10-gpu-all` (共享基座)** | NVIDIA L4 (`2.73 CU/hr`) | `945.32` | — | 计入下项 | `2,179.3s` | `17,880 MiB` | SFT `97.2%` / GRPO `70.1%` | Terminated |
| **Stage 2: Pillar B1 (Rec-TTS)** | NVIDIA L4 (`sm_89`, `bf16`) | — | — | 计入下项 | `953.1s` | `10,340 MiB` | `27.8%` / `100%` | Terminated |
| **Stage 2: Pillar A (MAP-Elites)** | NVIDIA L4 (`sm_89`, `bf16`) | — | — | 计入下项 | `1,903.1s` | `10,050 MiB` | `56.3%` / `100%` | Terminated |
| **Stage 2: Pillar C (5-Turn LTV)** | NVIDIA L4 (`sm_89`, `bf16`) | — | — | 计入下项 | `791.4s` | `9,966 MiB` | `69.2%` / `100%` | Terminated |
| **Stage 2: Pillar D (Scaling Law)** | NVIDIA L4 (`sm_89`, `bf16`) | — | `935.14` | **`10.18 CU`** | `5,642.4s` | `17,874 MiB` | **`94.8%`** / **`100%`** | Terminated |
| **总计（v1.0.0 全四柱实测）** | **`Active assignments: 0`** | **`945.41`** | **`935.14`** | **`10.27 CU`** | **`11,469.3s`** (L4) | **`17,880 MiB`** (0 OOM) | 最高均值 `97.2%` | **Verified `0.00/hr`** |
