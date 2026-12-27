# AutoGenRec-Evo v2.2 Taobao-MM (MUSE) 独立评测与防泄漏审计报告（`6e48bc2`）

- 审计对象：`xiafan/算法实现` commit `6e48bc2`（已 fast-forward 合并至 `xiafan/算法测评`）
- **最终签核结论：`FAIL`（4 个 Blocker `B1–B4` + 3 个 Warning `W1–W3`；须全部闭合后复验，暂禁进入 Colab T4 全量实跑）**

## 1. 红线、单测、Schema 与基础防泄漏核验

| 审计维度 | 实测结果与证据 |
| :--- | :--- |
| 合并 & `eval_locked/` 红线 | ✅ 已合并 `6e48bc2`；`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** |
| 全量单测 (`uv run pytest -q`) | ✅ **`143/143` 全绿**（`182.10s`） |
| 下载体量 (`<7 GB` 限制) | ✅ HF API 实核 2 train (`348.7+343.6 MB`) + 1 test (`339.3 MB`) + `raw/scl_embedding_int8_p90.parquet` (`5,252.3 MB`) = **`6.28 GB`（`5.85 GiB` < `7 GB`）**，`hf_hub_download` 仅拉取指定分片 |
| Schema & 历史截断方向 | ✅ 对照官方 `alimama-tech/MUSE`（`utils/muse_dataset.py`、`trainer.py:180`）实核：`label_0` `[1,0]→0 / [0,1]→1`、scalar 0/1 解析正确；`150_2_180` 为时间正序，`_encode_history_matrix` 取尾段 `seq[-L:]` 并左侧零填充（实测 1000 长序列精确取 `951..1000`）；`205_c` int8 `/127.0` + L2 norm 对 `-128/127/0/unit` 全有限无 NaN |
| 纯测试标签反事实扰动 | ✅ 翻转全部 `test_labels` 后，RQ-VAE 码本及三臂全部训练权重/预测概率 `max_abs_diff == 0.0` |
| 三臂骨干与训练配置 | ✅ 共享 DIN-style Target-Attention + 3 层 MLP、`AdamW(lr, wd=1e-4)`、同 `epochs/batch_size/seed/FP16 AMP` 与同测试集（但存在 `B2/B4/W2` 评测与初始化缺陷） |

## 2. Blocker 列表（`B1–B4`，须逐项修复并补回归单测）

- **B1（Colab 12 GB RAM OOM：全长历史驻留 + 词表截断前全量过滤 SCL）**：
  - 位置：[`data/taobao_mm_loader.py:364-392, 427-445`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L364-L445)。
  - 实测证据：2 train + 1 test shard 共 `1.423M` 行，`_read_parquet_shards` 将未截断的 `150_2_180`（官方 README 常见长度 `1000`）全量 `to_pandas()` 驻留内存，`tracemalloc` 1/20 缩比外推仅 DataFrame 即占 **`11.03 GiB`**（`L=500` 亦达 `5.73 GiB`）；且 `load_taobao_mm_dataset` 在 `max_items=200k` 截断**前**收集全量 `active_raw`（可达数百万唯一 ID）并构建 `scl_map`（实测 4M 项占 **`2.91 GiB`**，而截断后 200k 项仅 **`0.15 GiB`**），叠加 `train_df`/`test_df` 未释放与 PyTorch/CUDA 运行时总峰值 **`~16 GiB > Colab Free T4 12.7 GB`**。
  - 修复要求：在 `_read_parquet_shards` 分块内即截断 `150_2_180` 至 `[-max_hist_len:]` 并当场转紧凑数组与 `float32` 标签；先构建 `<= max_items` 词表 `raw_to_compact` 并释放原 DataFrame，再仅对 `raw_to_compact.keys()` 用 Arrow 向量化过滤（如 `pc.is_in`）流式读取 SCL。

- **B2（排序指标失真与顺序泄露：`Recall@10`/`NDCG@10` 退化 + 常数 `0.5` 击败 SID + `GAUC` 静默回退）**：
  - 位置：[`scripts/run_v22_taobao_mm_scaling.py:409-434`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L409-L434)、[`data/taobao_mm_loader.py:536-542`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L536-L542)。
  - 实测证据：
    1. `_compute_point_metrics` 无统一负采样候选池、且未排除 `cnt <= K` 或 `n_pos == cnt` 用户。在 1 曝光/用户（Taobao-MM 冷启动切片常态）上，**完全倒排模型（`AUC=0.0000`）仍得 `Recall@10=1.0000`、`NDCG@10=1.0000`**；在 `--smoke`（每切片每用户仅 4 候选）上，`PURE_RANDOM` 与三臂在全部子切片 `Recall@10` **恒为 `1.0000`**。
    2. `generate_synthetic_taobao_mm_smoke` 将 `same_c` 固定排在 `diff_c` 前且未打乱，叠加 `np.argsort(-pu, kind="mergesort")` 稳定平局保原序，实测**常数 `0.5` 预测器（`AUC=0.5000`）在 `--smoke` 上拿到 `all_test Recall@10=0.9722`（超 `SID 0.9555`）、`zero_shot_cold NDCG@10=0.9864`（超 `SID 0.9441`）**。
    3. 当切片内 `gauc_den == 0` 时静默回退全局 `auc` 冒充 `gauc`，且未输出有效用户数。
  - 修复要求：为 `Recall@10`/`NDCG@10` 建立三臂共享的确定性负采样候选池（如每正样本配 `M=99` 共享负样本，共 100 候选排序）或严格限定 `cnt > K` 且 `0 < n_pos < cnt` 并汇报有效用户数；平局采用确定性随机打破或期望秩（并打乱 smoke 候选行序）；`gauc_den == 0` 返回 `None`/`NaN` 并记录 `gauc_valid_users`。

- **B3（Zero-Shot Cold 切片污染：训练历史出现过的物品被划为 `zero_shot_cold`）**：
  - 位置：[`data/taobao_mm_loader.py:243-285`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L243-L285)。
  - 实测证据：`len(train_raw_to_compact) < train_cap` 时，仅出现在 `train_df[150_2_180]` 的物品被加入 `train_raw_to_compact`，但 `train_item_counts` 仅统计目标列 `205`。独立探针实测：物品 `999` 在 `train_hist_items` 出现 6 次、`random_id_baseline` 嵌入已被梯度更新（`Δ=0.003999`），却仍因 `train_item_counts == 0` 被归入 `zero_shot_cold`（同时排除出 RQ-VAE 训练），且 `num_test_only_cold_items` 口径与 `train_item_counts == 0` 不一致。
  - 修复要求：严格确保进入 `zero_shot_cold` 的物品在 `train_item_ids` 与 `train_hist_items` 中均未出现（统计 `train_seen_counts` 或仅将目标列物品计入训练词表/显式区分 `target_cold` 与 `zero_shot_cold`）。

- **B4（测试冷物品增删扰动下 `random_id_baseline` 训练权重非 `0.0` diff）**：
  - 位置：[`scripts/run_v22_taobao_mm_scaling.py:257-261`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L257-L261)。
  - 实测证据：保持 `train_df` 不变、仅增删 `test_df` 未见冷物品导致 `num_items` 变化时，`nn.Embedding(num_items + 1, d_model)` 改变全局 RNG 消耗，使后续 `mlp` 初始化与 `DataLoader(shuffle=True)` 漂移。探针实测 RQ-VAE/`dense`/`sid` 权重 diff = **`0.0`**，但 `random_id_baseline` 的 `mlp` 权重 diff = **`3.19e-1`**、训练物品嵌入 diff = **`6.85e-2`**。
  - 修复要求：将 `random_id_baseline` 训练词表（`0..num_train_vocab_items`）初始化与测试冷物品尾段初始化解耦（独立局部 RNG），并显式固定训练 `DataLoader` 生成器种子，确保任意 `test_df` 增删改下三臂训练权重均精确 `diff == 0.0`。

## 3. Warning 列表（`W1–W3`，建议随 Blocker 一并收敛）

- **W1（Bootstrap CPU 耗时过大）**：[`scripts/run_v22_taobao_mm_scaling.py:437-482`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L437-L482) 每次重采样均逐用户 Python 循环算 AUC/排序；48k 行实测 `1.16s/次`，外推 1 test shard（`478k` 行 × 100 boot × 3 arms × all+slices）需 **`~6,970s（116 min）`**。建议预计算每用户统计量做向量化簇重采样（提速 `>100×`）。
- **W2（归一化不对称 & `sid_table` VRAM 口径）**：[`scripts/run_v22_taobao_mm_scaling.py:257-292`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L257-L292) `dense`/`sid` 输出经 `LayerNorm` 而 `random_id` 无 `LayerNorm`；且压缩统计按 `int16`（2B）计 `sid_code_index_bytes`，模型 `sid_table` 实存 `int64`（8B），建议统一存 `int16` 并在前向转 `long()`。
- **W3（异常值解析 & 缺 SCL 物品碰撞门误杀）**：[`data/taobao_mm_loader.py:71-83, 203-209`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L71-L83) `parse_click_labels` 对 `None/NaN/[]/[0,0]` 静默返回 `0.0`、对浮点 one-hot `[0.2,0.8]` 误用 `int(0.8)==0`；`_encode_history_matrix` 遇 `NaN` 抛 `TypeError`；缺 SCL（全零向量）的历史物品统一落入单一码元会虚高 `raw_collision_rate`，建议碰撞门仅在 `item_has_scl == True` 上考核并单独汇报覆盖率。
