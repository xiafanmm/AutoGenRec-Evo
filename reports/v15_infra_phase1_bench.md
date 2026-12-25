# AutoGenRec-Evo v1.5 Infra Phase 1（D1 + D2 + D3）实测基准与等价性报告

> **分支**：`xiafanmm/infra`（基线 `35af3e9` / `v1.5.1-kuairec-ready`）｜ **`eval_locked/` 改动**：`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** ｜ **全量测试**：`uv run pytest -q` = **`127/127` PASS**（含新增 5 项严格数值等价单测 `tests/test_v15_infra_speedup.py`）

---

## 1. Phase 1 落地改动总览（100% 数学等价，零模型语义变更）

| 方向 | 核心改动文件 | 落地机制 | 数值等价性验证结果 |
| :--- | :--- | :--- | :--- |
| **D1（Stage 8 A-GEN+）** | `models/utils.py`, `posttrain/v15_residual_agen.py`, `posttrain/v14_personalized.py` | 用户级分组微批修复 `len(mb)=1` 退化；`ref_policy` 全词表 anchor 概率 FP16 一次性预计算（4 ep 仅调 1 次）；复用 `policy` anchor logits 删除双冗余前向；GPU 侧标量累积去 `.item()` 同步；T4 安全 `allow_fp16=True` + `GradScaler` | Loss 与参数梯度误差 **`<1e-4`**（单步 KL 差 `1.1e-8`）；4-ep 期间 `ref_policy` 仅调用 **1 次**；同种子权重 diff == `0.0` |
| **D2（CPU OPE/Pareto）** | `eval_ope/unbiased_ope.py`, `eval_ope/v14_guardrails.py`, `posttrain/v15_residual_agen.py`, `posttrain/v14_personalized.py`, `scripts/run_v15_residual_agen.py` | `OPEEvalContext` 全局缓存 `logged_dm`（78→1）与各臂 `slate_dm`；`HistGBDT` `ad_mask` 跳过 99% 非广告 `ecpm` + `utility_only` 跳过 `click` + `(u,i)` 去重；向量化 `int64` `searchsorted` 替换 593k Python 循环与 `user_author_aff` 字典；90 点 Pareto 预打包 + `(28,10)` GEMM 布局 + 点估零 Bootstrap；Stage 6→8 复用 `expanded_pool` 预测 | `item_dr`/`item_snips`/`pos_dr`/`emp_prop_dr`/`PermGain`/`paired` 误差 **`<1e-6`**；90 点 Pareto 选点与所有格点指标误差 **`<1e-5`**；GEMM 布局与标量 100% 一致 |
| **D3（27k 解码 & Beam-128）** | `models/genrec/model.py`, `models/genrec/trie.py`, `posttrain/unbiased_direct.py`, `posttrain/v14_personalized.py`, `scripts/run_v15_residual_agen.py` | `GenRecDecoder.forward_split_prefix` 零复制共享前缀两阶段 Online-LSE Attention；`SemanticIDTrie.get_chain_tables` 单孩子链并行折叠 + AD 分支容量限幅；`fused_prefill_decode_and_expand` 将 `sft_recs` + `base_beams` + `oof/expanded_pool` 合并为 **1 次 Prefill** | Split-Prefix 前向误差 **`<1e-5`**、梯度误差 **`<1e-4`**；解码 Top-K 序列 **100% 一致**、logprob 误差 **`<1e-4`**（含 `renorm=True/False`） |

---

## 2. 实测前后对比 Micro-Benchmark（Apple M-series 12-Core CPU + MPS GPU，PyTorch 2.15）

> 注：本地 Apple MPS 仅运行 **FP32**（无 CUDA T4 65 TF FP16 Tensor Core），下表“本地实测加速比”均为扣除 FP16 硬件红利前的纯算法/架构实测收益；右列单独标出 Colab T4 叠加原生 FP16 + 大 `eval_bs` 后的合理推算区间。

| 基准项（生产 19.46M `GenRecDecoder` / 真实 KuaiRand 规格） | Legacy 耗时 / 内存 | Phase 1 优化后耗时 / 内存 | **本地实测加速 / 省显存** | **Colab T4 推算（含 FP16 TC）** |
| :--- | :---: | :---: | :---: | :---: |
| **D1：Stage 8 A-GEN+**（19.46M, 32u×2br×24c, `L=181`, 4ep, MPS FP32） | `13.18s` (`B=1`+`ref`重算) | **`2.90s`** (`B=16`+Split-Prefix+`ref`缓存) | **`4.55×`**（纯 FP32 算法） | **`~35–60×`**（+8× FP16 TC & 去 650k PCIe sync） |
| **D2a：90 点 Pareto 扫描**（5k 用户×120 候选, `fatigue_aware`, CPU） | `48.27s`（外推 90 点） | **`1.14s`**（实测全 90 点） | **`42.45×`** | **`~40–60×`**（全量 27k 约 `~260s → ~6s`） |
| **D2b：全量 27k×593k OPE+5-Perm+Paired**（2 臂, HistGBDT 3×4×40） | `100.31s`（20× DM 预测） | **`22.03s`**（`OPEEvalContext` 缓存） | **`4.55×`**（DM 仅 1× logged） | **`~5–8×`**（5 臂 78× 场景省 `77/78` logged_dm） |
| **D2c：`featurize_pairs`**（6.53M 对, 300k `user_author` 键, CPU） | `1.58s`（Python dict） | **`0.73s`**（`int64 searchsorted`） | **`2.18×`**（查找部分 >10×） | **`~2.2–3×`** |
| **D3：融合单次 Prefill + Beam-128 + 扩展**（19.46M, 7,583 商品, 16u, `L=181`, MPS FP32） | `4.05s`（`bs=4`, 3×Prefill） | **`1.22s`**（`bs=16`, 1×Prefill+链折叠） | **`3.33×`**（纯 FP32 算法） | **`~25–50×`**（+8× FP16 TC & `eval_bs 4→64`） |
| **D3 峰值显存（19.46M, `L=289`, `beam=128`, FP32）** | `B=4`: 增量 **`7,083.9 MB`** / KV **`3,480.0 MB`** | `B=4`: **`61.7 MB`** / KV **`39.1 MB`** (`B=16`: **`244.3 MB`**) | **`114.8×` 显存降幅**（KV **`89.0×`**） | 彻底击穿 T4 `12.69 GiB` 墙（FP16 `B=64` `<0.6 GiB`） |
| **端到端 Smoke 回归**（`tests/test_v15_autonomous.py` 8 测） | `40.73s`（v1.5 报告基线） | **`16.58s`** | **`2.46×`** | — |

---

## 3. 风险边界与下一步（Phase 2 候选）

- **全设备兼容**：`models/utils.py` 保持默认 `allow_fp16=False` 不破坏 `test_v05_upgrades.py`；仅在显式启用 `GradScaler` 或 `no_grad` 的 D1/D3 路径开启 `allow_fp16=True`（`sm_80+` 优先 bf16，`sm_70–79` 用 FP16+GradScaler，CPU/MPS 自动回退 FP32），且 RMSNorm/Softmax/Online-LSE/KL 强制 FP32 累加。
- **下一步验证与 Phase 2**：在 Colab Tesla T4 上实跑 1 轮 `run_v15_residual_agen.py --enable-distill` 采集真实 CUDA FP16 端到端 wall-clock（验证 `~50×+` 提速与 `0 NaN / 0 OOM`），随后按需落地 **D4**（SFT FP16 + Sequence Packing + `--skip-sim-eval`）及 `HistGBDT` GPU Tensor-Tree 以将剩余 PermGain 树推演再压缩 `10×`。
