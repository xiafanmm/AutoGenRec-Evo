# AutoGenRec-Evo v2.0 Phase 1+2 独立评测审计报告（`927f8d2`）

- 审计对象：`xiafan/算法实现` @ `927f8d2`（已 fast-forward 合并至 `xiafan/算法测评`）
- **审计结论：`FAIL`**（核心因果零泄漏、Critic 正交性与 T4 GPU 显存均 **PASS**，但检出 **3 个全量实跑前必须修复的 Blocker `B1–B3`** 及 **3 个 Warning `W1–W3`**）

## 1. 基础红线与反事实零泄漏核验

| 审计维度 | 实测证据与状态 |
| :--- | :--- |
| 合并 & `eval_locked/` 红线 | ✅ `xiafan/算法测评` 已合并 `927f8d2`；`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** |
| 全量单测 (`uv run pytest -q`) | ✅ **`127/127` 全绿**（`177.51s`，含 5 项 `test_v20_model_breakthrough.py`） |
| P0 因果滚动上下文 (`< target_ts`) | ✅ `searchsorted(..., side="left")` + 硬断言；注入同时间戳 `== target_ts` 与未来行+极值标签后，上下文/隐状态/全库 Logits diff = **`0.0`**；`build_causal_sft_examples` 正负样本均严格 `< t_target`；`rand_ope`/`test` 从未被任何 builder 摄入；`fit_train_d2q_and_logq_stats` 仅用 `train_df` |
| P1 全库打分 & 广告护栏 | ✅ 混合长度右 padding 批/单一致性误差 **`2.68e-7`**；`fixed_interleave` / `late_nonconsec` / `fatigue_aware` 三策略均严格 **`AdRatio == 0.200`**（min=max=mean）且 **`0`** 连续广告违规；5 臂共享同一 `eval_users` / `rand_ope` / `test` / `dm_cal`（`val_ndcg_gate` 同仅用 `train_df`） |
| P2 `rand_ope`/`test` 标签零泄漏 | ✅ CPU 端到端磁盘标签覆写+未来行追加后，`p0/p1_train_stats`、`p2_critic_gate`、`p2_pareto_selection`、`p2_align_stats` 恒等；内存标签扰动后 Critic LCB diff = **`0.0`**、Soft-AWR 权重 diff = **`0.0`**、推荐 Slate **100% 恒等** |
| P2 Critic 纯物品零个性化抗偷吃 | ✅ 均匀密场景（3 种子 `999/1001/2025`）：`delta_r2 ∈ [-0.0055, -0.0039]`（**`<= 0.005`**, 全触发 `fallback_g0=True`），`oof_between_share ∈ [1.20%, 1.79%]`（**`< 5%`**），全网格 `grid_between_share = 0.000000`；强偏态大用户场景（`U=3000>2048`, 20× 活跃偏斜）：`delta_r2 ∈ [-0.0131, -0.0123]`，`grid_between_share ∈ [0.10%, 0.15%]`（OOF 行级因 `~30` 行/品有限样本噪声为 `5.33–5.75%`）；真实 `u×i` 信号可敏锐检出（`delta_r2 = +0.2785`, Kendall CI `[+0.266, +0.318]`） |
| T4 15GB GPU 显存（27,076×7,583） | ✅ `V20UnifiedGenRec`（`d=256, L=3, I=7583`）仅 **`4.31M` 参数（`16.5 MiB` FP32）**；P0/P1 SFT (`bs=256`) `~1.2 GiB`、Critic 拟合 (`474k` 行) `~1.8 GiB`、Soft-AWR (`bs=128`) `~1.2 GiB`、解码 `~1.2 GiB`；全流程 GPU 峰值由 `sft_v15_baseline`（`beam=24, L=320`）主导约 **`4.7–8.4 GiB`（< 15 GiB 安全）**，但 **CPU RAM 存在 `B3` 级 OOM 风险** |

## 2. Blocker 列表（修复并复验前禁止全量 T4 实跑）

1. **B1（P0 毫秒/秒时间戳单位错配导致真实 KuaiRand-Pure 时间编码坍缩）** — [`v20_unified.py:49-53,198`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L49-L53)：
   - `data/preprocess.py:291` 将真实 KuaiRand-Pure 时间戳存为 **毫秒 `time_ms`**（`~1.65e12`），而 smoke 数据为秒（`~1.7e9`）。`bucketize_delta_seconds` 直接按 `arr / 60.0` 分桶，未做 ms→s 归一化：实测在毫秒数据上任意 **`>= 16.4` 分钟**间隔即触顶截断至桶 `15`（`10s–5d` 探针 `62.5%` 饱和，跨天 `recency` 几乎 **100% 坍缩为常数 `15`**），且 `median_recency_gap_hours` 被放大 **1000×**（`24h` 报 `24,000h`）。
   - **修复要求**：在 `CausalRollingContextBuilder` 中按时间戳量级（如 `median(ts) > 1e11` 自动 `/ 1000.0` 或显式传 `ts_unit_scale`）统一换算为秒后再分桶与统计小时数，并补毫秒时间戳单测。
2. **B2（P1 `extract_rqvae_codebook_init` 键名错配致码本初始化 100% 静默失效）** — [`v20_unified.py:268`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L268)：
   - `extract_rqvae_codebook_init` 查找 `codebooks.{l}.weight`，而 `models/rqvae/model.py` 与 `letter_rqvae.py` 保存到 `rqvae.pt` 的实际键名为 **`quantizers.{l}.embedding.weight`**。对真实训练出的 `rqvae.pt` 探针实测 **`cb_weights is None == True`**，P1 所谓“4L Sinkhorn RQ-VAE 码本初始化混合头”在所有真实运行中均静默退化为随机高斯初始化且无任何告警。
   - **修复要求**：兼容读取 `quantizers.{l}.embedding.weight`（优先）与 `codebooks.{l}.weight`，在 summary 中记录 `rqvae_codebook_init_loaded: bool`，当 `rqvae.pt` 存在却未加载成功时显式报错或告警，并补真实 `rqvae.pt` 回归单测。
3. **B3（P2 全量 27,076×7,583 下 `select_soft_awr_hyperparams_on_cal_val` CPU 内存爆炸至 `35.5–43.6 GiB` OOM）** — [`v20_unified.py:833,856-864,906-918`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L833)：
   - `_compute_item_only_eb_and_se` 返回 `float64`，`_fold_eval` 将其 broadcast 复制为 3 个 `(N_U, 7583)` `float64` 矩阵；`predict_full_catalog_decomposed(..., oof_mode=False)` 构造 `cs = [_fold_eval(h_t, f) for f in range(5)]` 同时常驻 5 折 `24.22 GiB`（`val=21,431`）~ `30.60 GiB`（`27,076`），叠加 `np.mean` 临时栈 `+6.05~7.65 GiB` 与常驻 `cal_logits + cal_dec` `4.59 GiB`，**峰值 CPU RAM 达 `35.46–43.60 GiB`**（标准 Colab T4 12.7 GiB 必崩，50 GiB High-RAM 叠 CSV/PyTorch/SVD 亦极易 OOM）。
   - **修复要求**：Stage-1 `s1_mu`/`s1_std`/`hate` 保持 `(num_items,)` 1D `float32` 向量（`30 KB`，禁止展开成 2D `float64`），`predict_full_catalog_decomposed` 按用户分块（如 `chunk=1024`）流式聚合 5 折 `s2_mu`/`s2_std`（`float32`），并将 Pareto 网格扫参改为按块流式/向量化解码，将峰值 RAM 压至 `< 3 GiB`。

## 3. Warning 列表（建议同批顺手闭合）

- **W1（`cal_eval_ctxs` 与 `rand_ope`/`test` 用户集耦合 & 缺 `--max-eval-users` 参数）** — [`run_v20_model_breakthrough.py:196,286,296`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v20_model_breakthrough.py#L196)：当 `max_eval_users < U`（如 `p1_kuairand_v11_4090.yaml` 默认 `2000`）时，从 `rand_ope`/`test` 删去 5 个用户（保持 `train`/`val`/`rand_cal` 100% 不变）会导致 `eval_users` 变化进而改变 `p2_pareto_selection`（`1.2669 → 1.1560`）与 `p2_align_stats`。建议选参与对齐固定使用 `rand_cal` 用户全集（独立于 `rand_ope`/`test`），并开放 `--max-eval-users` CLI 参数以便 27,076 全量运行。
- **W2（Soft-AWR 对齐使用 `oof_mode=False` 引入 `rand_cal` 样本内乐观偏差）** — [`v20_unified.py:1044`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/models/genrec/v20_unified.py#L1044)：选参阶段在 `rand_cal` 上用 `oof_mode=True`，而 `FullCatalogSoftAWRAligner.align` 对同一批 `rand_cal` 用户改用 `oof_mode=False`（探针测得与 OOF 的 `mean_abs_diff = 0.295, max_abs_diff = 1.894`）。建议改为 `user_ids=u_chunk, oof_mode=True` 消除样本内乐观与选训口径偏差。
- **W3（模型初始化随机种子隔离与 GPU 常驻释放）** — [`run_v20_model_breakthrough.py:244-295`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v20_model_breakthrough.py#L244-L295)：建议在 `p0_model`/`p1_model` 构造前显式 `torch.manual_seed(seed)`，并在 `sft_v15_baseline` 与 `p0_model` 解码结束后移回 CPU + `empty_cache()`，进一步留足 T4 显存安全余量。
