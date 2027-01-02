# AutoGenRec-Evo (`v0.1 → v2.2`)

受控公开基准上的生成式推荐离散表征（`RQ-VAE`）、离线强化学习代理过优化（Goodhart）因果证伪（`eval_ope/`）、推理前缀注意力优化与防作弊后训练调优框架（`eval_locked/` + `agent_harness/`）实验仓库。

研究提案与演进文档：[docs/research_proposal.md](docs/research_proposal.md) ｜ 去水分技术复盘与面试指南：[docs/interview_and_resume_guide.md](docs/interview_and_resume_guide.md)。

## 核心技术主线与诚实工程边界（De-hyped Scope & Boundaries）

1. **生成式自回归 vs 全库内积检索边界**：
   - **v1.5 A-GEN+（自回归生成主线，`19.47M`）**：保留 8 层 Decoder-only Transformer + Trie 受约束自回归 Beam Search 解码 Semantic ID，结合 `rand_cal` 闭式目标与 8:2 ORG/AD 全 Trie Token-KL 蒸馏，在 `rand_ope` 上取得 `+20.1%` DR（`2.0660`, 95% CI `[+0.106, +0.599]`）且留出测试集 `Real NDCG@10 = 0.0341` 零掉点。
   - **v2.0 / v2.1 `V20UnifiedGenRec`（7.5K 小词表双塔/SASRec 全库内积对照基线）**：输入与打分切换为原子 Item ID Embedding + SID 码本残差相加的全词表矩阵内积（`score_full_catalog` + 全库 Soft-AWR），**并非自回归 Trie 解码**（其 `4.0–4.4s` 耗时对应 7,583 小词表矩阵内积 Top-K，不可与 5-token Trie Beam-24 自回归解码作同范式速度倍数对比，亦不可在千万级大词表上直接全库暴力内积）。
   - **混排范围说明**：仓库内混排为单步 `<ORG>`/`<AD>` 候选生成或打分后的受约束规则版位插槽（固定 `{3,6}` 或 28 布局枚举，严格保证 `AdRatio=0.200` 且零连出广告），未建模列表级多槽位自回归外部性。
2. **商业化代理指标与无偏 OPE 统计显著性边界**：
   - **`ecpm_proxy` 合成代理声明**：KuaiRand-Pure 公开数据集不含真实广告竞价与出价日志，仓库中的 `ecpm_proxy` 系在 `data/preprocess.py` 中基于视频时长、历史 CTR 与曝光统计构造的合成线性商业化代理指标，仅用于受控多目标权衡实验。
   - **DR vs 无模型 SNIPS / `PermGain` 置信区间说明**：`eval_ope/` 在 `593,030` 条随机曝光日志（`is_rand=1`）上提供 IPS/SNIPS/5-Fold Cross-Fit HistGBDT DR 与用户簇 Bootstrap 95% CI。其中 `strict_dm_free_gain_passed` 校验的是 **`Δitem_dr` 95% CI `> 0`** 且无模型 `ΔSNIPS > 0`、`ΔIPS > 0` 点估计同向（并非无模型 SNIPS CI `> 0`）。例如 v2.0 激进版（`4.31M`）的 `ΔDR`（`[+0.234, +0.893]`）与无模型 `ΔSNIPS`（`[+0.105, +0.942]`）双 95% CI 均 `> 0`；而 v2.1 等容量护栏版（`19.5M`, `hate_snips=0.00000`）虽 `ΔDR = +0.3071 [+0.066, +0.552]`（`+18.45%`）显著 `> 0`，但无模型 `Δitem_snips = +0.2416 [-0.086, +0.588]` 与个性化置换检验 `PermGain = +0.1858 [-0.019, +0.424]` 的 95% CI 均微跨零。
3. **GPU / CPU 推理与评测加速的真实归因**：
   - **核心 GPU 推理优化**：`GenRecDecoder.forward_split_prefix` 零拷贝共享前缀两阶段 Online-LSE 注意力（T4 FP16 同批次实测 **`3.78×` 提速**、Beam-128 KV 峰值显存直降 **`37.11×`**，`4,508.7 → 121.5 MB`）与 `SemanticIDTrie.get_chain_tables` 单孩子链折叠（融合单次 Prefill+Beam-128 实测 **`7.34×` 提速**）。
   - **CPU 向量化与基线修复说明**：报告中 D2b 的 `151.38×`（`0.4526s → 0.0030s`）系 **CPU NumPy 矩阵化布局打分替换三层纯 Python 循环**（非 CUDA GEMM 算子优化）；D1 Stage 8 `34.15×` 提速包含修复 Legacy 基线 `batch_size=1` 微批退化与冻结 `ref_policy` 重复前向（纯 FP32 算法修复 `4.55×`，叠加 T4 FP16 AMP 与去 `.item()` 同步达 `34.15×`）。
4. **`agent_harness` 与 `v2.2 Taobao-MM` 真实定位**：
   - **`agent_harness/`**：带 SHA256 只读 `eval_locked/`、双层配置白名单、加固 AST 沙箱（仅允许修改 `posttrain/evolvable_strategy.py` 中的优势变换与 KL 调度标量/逐元素钩子）及失败反思记忆的**后训练超参/优势钩子自动调优框架**（非自主进化模型架构；v1.2 证伪有偏仿真器 `ρ=-0.3167` 后，v1.3+ 转向基于 `rand_cal` 的无仿真器闭式/蒸馏对齐）。
   - **`v2.2 Taobao-MM`（200K 多模态 RQ-VAE 压缩验证与同用户排序修复）**：基于 `<7 GB` 流式子集（`2/161` 训练分片、`1/48` 测试分片、`200,000` 商品）与轻量同骨干 DIN Target-Attention CTR 模型（`d_model=64`，非自回归生成），核心验证 4L 末层 Sinkhorn RQ-VAE 在 20 万多模态 SCL 向量上的 `100%` 码本利用率、`1.66%` 碰撞率与 `195.31×` Embedding 参数压缩（`27.5×` 显存压缩）。`scripts/run_v22_taobao_mm_scaling.py` 已修复为**同用户历史上下文 + 商品池 99 未交互负样本候选排序**计算 `Recall@10 / NDCG@10`（取代早期跨用户全局负采样口径）。

## Directory Layout

- `configs/` — YAML configs (`p0_smoke.yaml` for local CPU/MPS smoke, `p0_kuairand_4090.yaml` / `p1_kuairand_4090.yaml` for KuaiRand-Pure).
- `data/` — `preprocess.py` (strict chronological split + `is_rand=1` `rand_cal`/`rand_ope` + synthetic `ecpm_proxy`), `kuairec_loader.py` (KuaiRec 2.0 Cold-30%), and `taobao_mm_loader.py` (`<7 GB` PyArrow streaming 200K Taobao-MM subset).
- `models/rqvae/` — 3L/4L RQ-VAE with KMeans init, dead-code reset, last-layer log-domain Sinkhorn, and LETTER-style InfoNCE collaborative alignment.
- `models/genrec/` — `GenRecDecoder` (`RMSNorm` + `SwiGLU` + `forward_split_prefix` zero-copy shared-prefix Online-LSE attention), `SemanticIDTrie` (single-child chain folding + constrained Beam Search + rule-based slot layout), and `v20_unified.py` (7.5K catalog atomic-ID + SID residual inner-product baseline).
- `posttrain/` — DPO / GRPO, closed-form `rand_cal` KL-LCB (`unbiased_direct.py`), 8:2 full-Trie Token-KL A-GEN+ (`v15_residual_agen.py`), and AST-sandboxed hooks (`evolvable_strategy.py`).
- `eval_ope/` — Unbiased OPE suite on `is_rand=1` random exposure logs (IPS / SNIPS / 5-Fold Cross-Fit HistGBDT DR, cluster Bootstrap CI, Kish ESS, `PermGain`).
- `eval_locked/` — Read-only SHA256-locked evaluation harness (`verify_harness.py`, `manifest.sha256.json`; strictly zero diff from `v0.1-p0`).
- `agent_harness/` — Guarded post-training hyperparameter & advantage-hook auto-tuning harness (SHA256 pre/post check, config whitelist, AST sandbox, reflection memory, Git Keep/Revert).
- `scripts/` & `tests/` — Smoke/benchmark scripts (including fixed same-user ranking `run_v22_taobao_mm_scaling.py`) and full `pytest` verification suite.

## Environment Setup (`uv`)

Python dependencies are managed via `uv` (`pyproject.toml` + `uv.lock`):

```bash
uv sync
```

## Quickstart: Local Synthetic Smoke (1–2 min on Mac CPU/MPS)

P0 foundation smoke:
```bash
bash scripts/run_p0_smoke.sh
```

P1 DPO/GRPO + 3-round Multi-Agent Auto Research smoke (`--mock-llm`):
```bash
bash scripts/run_p1_smoke.sh
```

P2 full comparison (B0 PLE + B1 SFT + B2 DPO/GRPO + A0~A3 ablations + 3 PNG figures + Case Studies):
```bash
bash scripts/run_p2_smoke.sh
```

Run unit tests:

```bash
uv run pytest -v
```

## Running on Real KuaiRand-Pure (1~4×RTX 4090 GPU)

1. Place KuaiRand-Pure CSV files (`log_standard*.csv`, `log_random*.csv`, `video_features_basic*.csv`, optional `user_features*.csv`) under `data/raw/KuaiRand-Pure/`.
2. Sync environment on the GPU machine (device auto-detects `cuda`):
   ```bash
   uv sync
   ```
3. Run P0 baseline + P1 DPO/GRPO + Multi-Agent Auto Research:
   ```bash
   uv run python -m eval_locked.verify_harness --verify
   uv run python -m data.preprocess --config configs/p1_kuairand_4090.yaml
   uv run python -m models.rqvae.train_rqvae --config configs/p1_kuairand_4090.yaml
   uv run python -m eval_locked.train_simulator --config configs/p1_kuairand_4090.yaml
   uv run python -m models.genrec.train_sft --config configs/p1_kuairand_4090.yaml
   uv run python -m posttrain.train_posttrain --config configs/p1_kuairand_4090.yaml --method grpo
   uv run python -m agent_harness.orchestrator --config configs/p1_kuairand_4090.yaml --rounds 20 --num-workers 4 --ablation full
   uv run python -m agent_harness.replay --trajectory artifacts/kuairand_4090/p1_runs/trajectory.jsonl
   ```
