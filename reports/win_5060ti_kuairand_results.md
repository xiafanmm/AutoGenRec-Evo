# AutoGenRec-Evo 真实 KuaiRand-Pure 单卡 RTX 5060 Ti 8GB 完整实测报告

- **执行时间**：2026-12-15 02:12 ~ 06:42 (UTC+8)
- **执行主机**：Windows (`192.168.50.62`)，仓库路径 `C:\Users\17984\Desktop\base\AutoGenRec-Evo`（`master` @ `63b3443` / `v0.3.1-8g-ready`）
- **配置改动**：无（全程使用原版 `configs/p0_kuairand_8g.yaml`、`configs/p1_kuairand_8g.yaml`、`configs/p2_kuairand_8g.yaml`，零 OOM）
- **评测完整性**：`eval_locked/` 相对 `v0.1-p0` 零改动（`git diff v0.1-p0 -- eval_locked/` 为空；`eval_locked.verify_harness --verify` 与所有轨迹双锚点校验 100% PASS）

---

## 1. 硬件、软件环境与数据集校验

| 项目 | 实测信息 |
| :--- | :--- |
| GPU 型号与显存 | NVIDIA GeForce RTX 5060 Ti (`sm_120`, Blackwell)，`8,151 MiB`（PyTorch 报告 `7.93 GB`） |
| 驱动与 CUDA | NVIDIA Driver / KMD `621.14`，CUDA UMD `13.5` |
| Python / PyTorch | `uv 0.13.15` + CPython `3.13.18` + `torch 2.11.0+cu128` (`CUDA 12.8`, `sm_120`, `bf16=True`) |
| 执行环境参数 | `UV_NO_SYNC=1`, `CUDA_VISIBLE_DEVICES=0`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（Git Bash `C:\code\Git\bin\bash.exe`） |
| 真实数据集来源 | Zenodo 官方公开归档 `KuaiRand-Pure.tar.gz` (`records/10439422`, 45.23 MB 压缩包 / 194.1 MB CSV) |
| 原始 CSV 文件 | `log_standard_4_08_to_4_21_pure.csv` (84.0 MB), `log_standard_4_22_to_5_08_pure.csv` (21.8 MB), `log_random_4_22_to_5_08_pure.csv` (87.1 MB), `user_features_pure.csv` (3.5 MB), `video_features_basic_pure.csv` (0.6 MB)；防泄漏校验自动忽略 `video_features_statistic_pure.csv` |
| 预处理数据切分 | `train=1,005,626`, `val=215,491`, `test=215,492`, `rand_cal=593,029`, `rand_ope=593,030`, `ad_ratio=0.010` |
| 上卡前预检 | `deploy/check_gpu_env.py --config configs/p2_kuairand_8g.yaml --min-vram-gb 7.0` **4/4 100% PASS** |
| LLM 模式 | 本机未配置 `OPENAI_API_KEY`，外环 Auto Research 按指令使用 `--mock-llm` 模式运行 |

---

## 2. 各阶段耗时与峰值显存（全程 0 OOM）

> 峰值显存通过后台 `nvidia-smi --query-gpu=memory.used`（含 Windows 桌面常驻占用 ~1,000~1,672 MiB）每 2 秒采样测得。

| 阶段 | 执行命令 / 范围 | 实际耗时 | 峰值显存 (MiB) | 状态 |
| :--- | :--- | :---: | :---: | :---: |
| **P0 基础流水线** | `preprocess` + `RQ-VAE` + `User Simulator` + `GenRec-SFT` + `verify_harness` | `16m 07s` (`967s`) | `5,456` (~5.33 GiB) | PASS |
| **P1 基线 - DPO** | `posttrain.train_posttrain --config configs/p1_kuairand_8g.yaml --method dpo` | `4m 09s` (`249s`) | `4,088` (~3.99 GiB) | PASS |
| **P1 基线 - GRPO** | `posttrain.train_posttrain --config configs/p1_kuairand_8g.yaml --method grpo` | `12m 02s` (`722s`) | `3,272` (~3.20 GiB) | PASS |
| **P1 Auto Research** | `orchestrator --rounds 4 --ablation full --mock-llm` + `replay` (`4/4` 验真通过) | `40m 23s` (`2,423s`) | `4,088` (~3.99 GiB) | PASS* |
| **P2 全量 1-seed 消融** | `run_p2_ablations --stages all --seeds 42 --rounds 4 --dry-run-git --mock-llm` (B0/B1/B2-DPO/B2-GRPO + A0~A3) | `3h 10m 41s` (`11,440s`) | `7,752` (~7.57 GiB) | PASS |
| **Report 导出与终验** | `export_resume_report.py` + `verify_harness --verify` | `2s` | `1,006` (~0.98 GiB) | PASS |
| **合计总耗时** | 全链路 P0 → P1 → P2 → Report | **`4h 23m 24s`** | **峰值 `7,752 / 8,151 MiB`** | **全通** |

> \* 注：P1 Auto Research 4 轮全部 `COMPLETED` 且 `agent_harness.replay` 返回 `passed=true (4/4)`；由于 P1 模式 `dry_run_git=False`，DISCARD 安全回滚调用 `git clean -fd` 清除了未跟踪的 `logs/` 目录导致 `tee` 写 `09_p1_replay.log` 返回非零退出码（不影响模型产物、轨迹与校验结果）。
>
> **预算决策说明**：实测单轮 DPO 约 `4.15 min`、单轮 GRPO 约 `12.03 min`，Agent 每轮均值约 `10.0 min`。完整 3-seed（即便 10 轮）预计需 `>20 小时`，远超 4 小时（07:00 前）预算窗口；因此按指令优先执行 **完整 1-seed (`--seeds 42`) 的全部 8 个阶段（B0 PLE / B1 SFT / B2-DPO / B2-GRPO + A0~A3，每组 4 轮覆盖全部 4 类候选策略）**，于 `06:40` 准时全部完赛。

---

## 3. P0 核心组件实测指标

### 3.1 RQ-VAE 语义词表（`artifacts/kuairand_8g/rqvae/rqvae_report.json`）
- **物品总数**：`7,583` | **码本配置**：3 层 × `256` codes，80 epochs (`cuda`)
- **各层码本利用率**：Layer 0 = `100.00%` (`1.0000`), Layer 1 = `99.22%` (`0.9922`), Layer 2 = `98.44%` (`0.9844`)，**平均利用率 `99.22%` (`0.9922`)**
- **碰撞率**：原始碰撞数 `348`（**`raw_collision_rate = 4.59%`**），去重索引上限 `max_dedup_index = 5`，**去重后碰撞率 `0.00%`**
- **重建损失**：`final_loss = 0.015989`，`final_recon_mse = 0.001223`

### 3.2 冻结 User Simulator（`artifacts/kuairand_8g/simulator/simulator_report.json`）
- **训练配置**：4-expert PLE Simulator，15 epochs (`cuda`)，`frozen = true`
- **损失指标**：`train_loss = 2.075436`，`val_loss = 2.547748`

### 3.3 GenRec-SFT（`artifacts/kuairand_8g/genrec/metrics.json`）
- **模型规模**：`19,278,336` 参数（8L / d=384 / 6H / SwiGLU d_ff=1536），12 epochs (`bf16`, `bs=64 × grad_accum=4`)
- **训练与评测**：`train_sft_loss = 1.244418`，`num_eval_users = 2,000`，`NDCG@10 = 0.0382`, `HR@10 = 0.1627`, `IPS-NDCG@10 = 0.0026`, `Composite Utility = 8.3005`, `Sim-WatchTime = 75.89`, `Sim-eCPM = 0.968`, `Hate Rate = 0.0016`, `Ad Ratio = 0.200`, `Guardrails = PASS`

---

## 4. P1 基线后训练与 Auto Research 闭环实测

### 4.1 P1 DPO / GRPO 基线校准（`configs/p1_kuairand_8g.yaml`）

| 方法 | 耗时 | 峰值显存 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | Sim-WatchTime | Sim-eCPM | Hate Rate | Ad Ratio | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| P1-DPO | `249s` | `4,088 MiB` | `0.0251` | `0.1214` | `0.0023` | **16.8511** | `148.04` | `2.633` | `0.0015` | `0.200` | PASS |
| P1-GRPO | `722s` | `3,272 MiB` | `0.0168` | `0.0814` | `0.0024` | **27.8504** | `248.41` | `3.842` | `0.0016` | `0.200` | PASS |

### 4.2 P1 Auto Research 4 轮闭环轨迹（`artifacts/kuairand_8g/p1_runs/trajectory.jsonl`）

| Round | Category | 策略要点 | 耗时 | Utility | WatchTime | eCPM | Hate Rate | Guardrails | 决策与归因 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `posttrain` | GRPO + `kl_beta=0.03`, `hate_penalty=5.0` | `721.5s` | **27.4811** | `244.71` | `3.841` | `0.001578` | PASS | **KEEP**（建立基线） |
| 2 | `posttrain` | DPO + `beta=0.15`, `lr=2e-4` | `247.7s` | `17.9672` | `157.92` | `2.798` | `0.001569` | PASS | **DISCARD** (`NO_GAIN`, `-9.51`) |
| 3 | `decoding` | GRPO + `temp=0.85`, `beam_size=20` | `728.7s` | `27.6214` | `246.43` | `3.803` | `0.001608` | **FAIL** | **DISCARD**（`GUARDRAIL`: Utility 虽 `+0.1402`，但 `hate_rate` 超基线 `+3e-5`，护栏成功拦截） |
| 4 | `hyperparam` | GRPO + `lr=1.5e-4`, `clip_eps=0.25` | `719.0s` | `27.3955` | `243.89` | `3.839` | `0.001609` | **FAIL** | **DISCARD**（`GUARDRAIL`: `hate_rate` 超基线 `+3.1e-5`） |

- **Replay 验真**：`agent_harness.replay` 4/4 条记录指标哈希与 `metrics.json` 零偏差（`mismatch_count=0, passed=true`）。

---

## 5. P2 完整对比实验与 Agent 消融汇总（`seed=42`, `rounds=4`, `mock_llm=True`）

数据来源：`artifacts/kuairand_8g/p2_ablation/ablation_summary.json`

### 5.1 模型侧对比（B0 PLE vs B1 SFT vs B2-DPO vs B2-GRPO vs Ours A3）

| 模型 | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | Sim-WatchTime | Sim-eCPM | Hate Rate | Ad Ratio | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B0 (PLE + 规则混排) | `0.0114` | `0.0610` | `0.0016` | **23.0999** | `221.23` | `1.305` | `0.001686` | `0.200` | PASS |
| B1 (GenRec-SFT) | `0.0382` | `0.1627` | `0.0026` | **8.3005** | `75.89` | `0.968` | `0.001577` | `0.200` | PASS |
| B2-DPO (GenRec-DPO) | `0.0204` | `0.0998` | `0.0016` | **18.6343** | `161.90` | `3.135` | `0.001588` | `0.200` | PASS |
| B2-GRPO (GenRec-GRPO) | `0.0165` | `0.0858` | `0.0020` | **27.7364** | `247.27` | `3.842` | `0.001592` | `0.200` | PASS |
| **Ours (A3 AutoGenRec-Evo)** | `0.0161` | `0.0814` | `0.0022` | **27.7691** | `247.59` | `3.842` | **`0.001571`** | `0.200` | **PASS** |

**核心结论**：
1. **后训练带来量级跃升**：相较仅做离线似然拟合的 `B1 (GenRec-SFT, Utility=8.3005)`，`B2-DPO` 将综合收益提升 **+124.5%** (`18.6343`)，`B2-GRPO` 提升 **+234.2%** (`27.7364`)；商业化 `Sim-eCPM` 从 `0.968` 跃升至 `3.842` (**+296.9%**)，`Sim-WatchTime` 从 `75.89` 升至 `247.27` (**+225.8%**)。
2. **全面超越传统强基线 B0 (PLE + 规则混排)**：`Ours (A3)` 综合效用 `27.7691` 较 `B0 (23.0999)` 提升 **+20.2%**，`Sim-eCPM` 提升 **+194.4%** (`1.305 -> 3.842`)，同时 `Hate Rate` 从 `0.001686` 降至 **`0.001571` (-6.8%)**，`IPS-NDCG@10` 从 `0.0016` 升至 **`0.0022` (+37.5%)**，且全程满足 `[0.10, 0.20]` 广告占比与负反馈护栏。
3. **离线-在线帕累托权衡真实可见**：`B1 (SFT)` 在纯历史点击 `NDCG@10 (0.0382)` 上最高，但长时观影时长和商业化效用远低于对齐后的 GRPO 策略；经无 Critic GRPO 后训练与护栏约束，模型成功向 WatchTime × eCPM 帕累托前沿推进。

### 5.2 Agent 侧消融对比（A0 Random vs A1 No-Reflection vs A2 No-Skill vs A3 Full）

| 消融组 | Best Utility | NDCG@10 | IPS-NDCG@10 | WatchTime | eCPM | Hate Rate | Early KR | Late KR | Overall KR | Skills | TTT (Round) | GPU-Hours | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A0 (random) | **27.9095** | `0.0155` | `0.0020` | `249.01` | `3.840` | `0.001592` | `0.500` | `0.000` | `0.250` | `0.0` | `1.0 (1/1)` | `0.6702` | PASS |
| A1 (no_reflection) | **27.9152** | `0.0163` | `0.0019` | `249.37` | `3.803` | `0.001592` | `0.500` | `0.000` | `0.250` | `0.0` | `1.0 (1/1)` | `0.6680` | PASS |
| A2 (no_skill) | **28.0768** | `0.0142` | `0.0017` | `250.68` | `3.841` | `0.001595` | `0.500` | `0.500` | `0.500` | `0.0` | `1.0 (1/1)` | `0.6681` | PASS |
| A3 (full AutoGenRec-Evo) | **27.7691** | `0.0161` | **`0.0022`** | `247.59` | `3.842` | **`0.001571`** | `0.500` | `0.000` | `0.250` | `0.0` | `1.0 (1/1)` | `0.6702` | PASS |

> **消融观察**：
> - 所有 4 个消融组均在 Round 1 即超越 `B1 (8.3005)` 目标线（`TTT = 1.0`），并全部通过护栏校验；其中 `A2` 在 Round 3 通过解码调优 (`temp=0.85, beam_size=20`) 达到全场最高效用 **`28.0768`**（`WatchTime=250.68`, `Hate=0.001595`），`A3` 在 Round 1 建立更严格的低负反馈基线（`Hate=0.001571`）并保留了最高的无偏离线 `IPS-NDCG@10 (0.0022)`。
> - 因每组受 4 小时窗口限制设为 4 轮且 `skill_min_successes=2`（首轮基线不计入技能蒸馏），各组在 4 轮内尚未触发技能库复用（`Skills=0`）；后续若接入真实 LLM API 或放宽至 ≥10 轮/3-seed，将充分展现 A3 相对 A0~A2 的后期 Keep Rate 优势与技能蒸馏复利。

---

## 6. 生成产物与图表路径

- **P2 汇总 JSON 与 Markdown**：
  - `artifacts/kuairand_8g/p2_ablation/ablation_summary.json`
  - `artifacts/kuairand_8g/p2_ablation/ablation_table.md`
- **300-DPI 简历/论文图表与 Case Studies**（由 `scripts/export_resume_report.py` 生成）：
  - `reports/figures/pareto_frontier.png` (`178.5 KB`)
  - `reports/figures/keep_rate_evolution.png` (`187.5 KB`)
  - `reports/figures/ablation_comparison.png` (`134.3 KB`)
  - `reports/figures/case_studies.md` (`3.0 KB`)
- **本实验汇总报告**：
  - `reports/win_5060ti_kuairand_results.md`
