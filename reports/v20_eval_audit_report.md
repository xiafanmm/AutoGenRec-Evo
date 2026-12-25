# AutoGenRec-Evo v2.0 Phase 1+2 独立评测审计与复验签核报告（`927f8d2` → `93edc0f`）

- 初审：`927f8d2`（`FAIL`：3 Blockers `B1–B3` + 3 Warnings `W1–W3`）｜复验：`93edc0f`（已合并至 `xiafan/算法测评`）
- **最终签核结论：`PASS`（0 个 Blocker；`B1–B3` 与 `W1–W3` 全部经独立探针复验闭合，准许进入 T4 全量 KuaiRand-Pure 实跑）**

## 1. 基础红线、单测与反事实零泄漏复验（`93edc0f`）

| 审计维度 | 复验实测证据与状态 |
| :--- | :--- |
| 合并 & `eval_locked/` 红线 | ✅ `xiafan/算法测评` 已合并 `93edc0f`（`3 files, +369/−136`）；`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** |
| 全量单测 (`uv run pytest -q`) | ✅ **`130/130` 全绿**（`154.21s`，含 `B1–B3` 与 `W1–W3` 新增回归单测） |
| P0 因果滚动上下文 (`< target_ts`) | ✅ 原始 `int64` 严格 `searchsorted(..., side="left")` + 硬断言；注入同时间戳 `== target_ts` 与未来行+极值标签后，上下文/隐状态/全库 Logits diff = **`0.0`**；`build_causal_sft_examples` 正负样本严格 `< t_target`；`fit_train_d2q_and_logq_stats` 仅用 `train_df` |
| P1 全库打分 & 广告护栏 | ✅ 混合长度右 padding 批/单一致性误差 **`2.68e-7`**；`fixed_interleave` / `late_nonconsec` / `fatigue_aware` 三策略均严格 **`AdRatio == 0.200`**（min=max=mean）且 **`0`** 连续广告违规；5 臂同口径共享 `eval_users` / `rand_ope` / `test` / `dm_cal` |
| P2 `rand_ope`/`test` 零泄漏 | ✅ 同时**删去 5 个用户并覆写全部标签**（`max_eval_users=24 < 60`），`p0/p1_train_stats`、`p2_critic_gate`、`p2_pareto_selection`、`p2_align_stats` 100% 恒等；内存标签扰动下 Critic LCB / Soft-AWR 权重 diff = **`0.0`**、Slate 恒等 |
| P2 Critic 纯物品零个性化抗偷吃 | ✅ 均匀密 3 种子（`999/1001/2025`）：`delta_r2 ∈ [-0.0055, -0.0039]`（**`<= 0.005`**, 全触发 `fallback_g0=True`），`oof_between_share ∈ [1.20%, 1.79%]`（**`< 5%`**），全网格 `grid_between_share = 0.000000`；强偏态大用户（`U=3000>2048`）：`delta_r2 ∈ [-0.0131, -0.0123]`、`grid_between_share ∈ [0.10%, 0.15%]`；真实 `u×i` 信号敏锐检出（`delta_r2 = +0.2785`, Kendall CI `[+0.266, +0.318]`） |
| T4 15GB 显存 & 全量内存安全 | ✅ GPU：`V20UnifiedGenRec`（`4.31M` 参数，`16.5 MiB`）全流程峰值 **`<= 8.4 GiB`**（`sft_v15` 解码主导，且 `W3` 已逐臂卸载回 CPU + `empty_cache()`）；CPU RAM 经 `B3` 修复已压至 **`0.723 GiB`**（`< 1.5 GiB` 零 OOM） |

## 2. 原 Blocker（`B1–B3`）逐项闭合复验

- **B1（KuaiRand-Pure `time_ms` 毫秒/秒单位错配）→ ✅ 已闭合**：
  - [`v20_unified.py:53-61,150-235`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L53-L61) 新增 `infer_timestamp_unit_scale`（`median > 1e11 → 1000.0`），对 `dt_u`、`rec_b` 及 `gaps_sec` 统一换算为秒后再分桶与统计小时数，并保留原始 `int64` `< target_ts` 硬断言。
  - **独立探针复验**：真实 KuaiRand-Pure 毫秒级（`1.65e12`，含 `0..86400s` 间隔及 5 天 recency gap）实测 `ts_unit_scale = 1000.0`、`dt` 与秒级完全一致（`[1, 1, 3, 5, 6, 9, 11]`）、`rec` 完全一致（`[14, 14, 14, 14, 14, 14, 13]`，零坍缩）、`median_recency_gap_hours = 120.0h`（与秒级精确相等，消除 `1000×` 放大）。
- **B2（`extract_rqvae_codebook_init` 键名错配致真实 `rqvae.pt` 恒为 `None`）→ ✅ 已闭合**：
  - [`v20_unified.py:296-350`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L296-L350) 优先读取 `quantizers.{l}.embedding.weight`（兼容 `codebooks.{l}.weight` 及 `state_dict` 包装），失败时发 `RuntimeWarning` 并在 `strict=True` 抛 `RuntimeError`；[`run_v20_model_breakthrough.py:279-283,385-390`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v20_model_breakthrough.py#L279-L283) 启用 `strict=rqvae_ckpt.exists()` 并写入 `audit_flags.rqvae_codebook_init_loaded`。
  - **独立探针复验**：真实训练 `rqvae.pt` 实测 `cb_weights` 非 `None`（`shape=(3, 16, 32), dtype=float32, finite=True`）；端到端 `audit_flags.rqvae_codebook_init_loaded == True`；错配 checkpoint `strict=True` 准确抛 `RuntimeError`。
- **B3（全量 `27,076 × 7,583` `select_soft_awr_hyperparams_on_cal_val` CPU RAM `35.5–43.6 GiB` OOM）→ ✅ 已闭合**：
  - [`v20_unified.py:949-1170`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L949-L1170) Stage-1 保持 1D `float32`（`~30 KB`），Stage-2 按 `chunk_size=1024` `float32` 流式聚合 5 折方差，Pareto 扫参改为分块流式向量化 `_row_topk`。
  - **独立探针复验**：数值精度对比 `float64` 真值 `s2_mu_err = 4.17e-8`、`s2_std_err = 7.02e-8`（`s1_mu.shape == (7583,), float32`）；全量 **`27,076` cal + `21,431` val × `7,583` 物品 × 40 Pareto 点** `tracemalloc` 实测：`oof=True` 单块峰值 **`297.2 MiB`（`0.290 GiB`）**、`oof=False` 单块峰值 **`356.5 MiB`（`0.348 GiB`）**、40 组全量 Slate 字典 **`383.7 MiB`（`0.375 GiB`）**，合并总峰值 **`0.723 GiB`**（**`< 1.5 GiB`**，较初审 `35.46–43.60 GiB` 下降 **`~49–60×`**）。

## 3. 原 Warning（`W1–W3`）闭合复验与全量实跑要求

| 编号 | 复验状态与实测证据 |
| :--- | :--- |
| **W1** | ✅ **已闭合**：`val_users`/`cal_users` 彻底与 `eval_users` 解耦，新增 `--max-eval-users`（实测 `0` 取全量 `60/60` 用户）；删去 5 名 `rand_ope`/`test` 用户+覆写全标签后 `p0/p1` 训练、Critic、Pareto 选参及 Soft-AWR 对齐均 100% 恒等。 |
| **W2** | ✅ **已闭合**：[`v20_unified.py:1310-1313`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L1310-L1313) `FullCatalogSoftAWRAligner.align` 改为 `user_ids=u_chunk, oof_mode=True`，端到端输出 `p2_align_stats.critic_oof_mode == True`，消除 `rand_cal` 样本内乐观与选训口径偏差。 |
| **W3** | ✅ **已闭合**：[`run_v20_model_breakthrough.py:145-148,231,263,276,288,337-338`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v20_model_breakthrough.py#L145-L148) 在 `p0_model`/`p1_model` 构造前显式 `set_seed(seed)`，并在各臂解码结束后调用 `_offload_model_to_cpu` + `torch.cuda.empty_cache()`。 |

- **全量 T4 实跑规范**：全量 KuaiRand-Pure 实跑须传 `--max-eval-users 0`（覆盖全部 27,076 用户并保证 `sft_v15_val_ndcg` 与 `v20` 在同一 `val_users` 上对比），并核验输出 `audit_flags` 满足 `train_strictly_before_eval=True`、`causal_rolling_strict_lt_verified=True`、`rqvae_codebook_init_loaded=True`、`rand_ope_touched=False`、`test_touched=False` 与 `AdRatio == 0.200`。
