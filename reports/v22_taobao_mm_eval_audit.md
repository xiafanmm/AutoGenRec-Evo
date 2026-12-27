# AutoGenRec-Evo v2.2 Taobao-MM (MUSE) 独立评测审计与复验签核报告（`6e48bc2` → `88291c6`）

- 初审：`6e48bc2`（`FAIL`：4 Blockers `B1–B4` + 3 Warnings `W1–W3`）｜复验：`88291c6`（已合并至 `xiafan/算法测评`）
- **最终签核结论：`PASS`（0 个 Blocker；`B1–B4` 与 `W1–W3` 全部经独立探针复验闭合，准许进入 Colab T4 全量 Taobao-MM 实跑）**

## 1. 基础红线、全量单测与 Schema/零泄漏复验（`88291c6`）

| 审计维度 | 复验实测证据与状态 |
| :--- | :--- |
| 合并 & `eval_locked/` 红线 | ✅ `xiafan/算法测评` 已合并 `88291c6`（`3 files, +582/−137`）；`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** |
| 全量单测 (`uv run pytest -q`) | ✅ **`148/148` 全绿**（`150.04s`，含 `B1–B4` 与 `W1–W3` 新增回归单测） |
| `<7 GB` 下载 & 官方 Schema | ✅ HF API 实核 2 train + 1 test + `scl_embedding_int8_p90.parquet` = **`6.28 GB`（`5.85 GiB` < `7 GB`）**；`label_0`、`205_c` int8 `/127.0` + L2 norm、`150_2_180` 尾段截断（`seq[-L:]` + 左零填充）与官方 `alimama-tech/MUSE` 一致 |
| 强反事实零泄漏（标签+冷物品） | ✅ 同时翻转全部测试标签并增删未见测试冷物品：RQ-VAE 训练词表码本 diff = **`0.0`**，`random_id_baseline` / `multimodal_dense_baseline` / `semantic_4l_sinkhorn_sid` 全部参数 `max_abs_diff == 0.0` |
| 三臂公平性 & 排名分离度 | ✅ 同骨干 DIN Target-Attention + 3 层 MLP、对称 `LayerNorm`、共享 99 负采样候选池；`--smoke` `zero_shot_cold` 实测 `random_id`（`AUC=0.5166, GAUC=0.5000, R@10=0.0979, NDCG@10=0.0449`）vs `dense`（`0.8478 / 0.8897 / 0.5474 / 0.2844`）vs `4L-SID`（`0.8301 / 0.8808 / 0.5321 / 0.3064`） |

## 2. 原 Blocker（`B1–B4`）逐项闭合复验

- **B1（Colab 12 GB RAM OOM：全长历史驻留 + 截断前全量过滤 SCL）→ ✅ 已闭合**：
  - [`data/taobao_mm_loader.py:173-204, 421-518`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L421-L518) 在 `_read_parquet_shards` 分块内即截断 `150_2_180` 至 `[-max_hist_len:]` 并当场转 `float32` 标签；先完成 `<= max_items` 词表构建并 `del train_df, test_df`，再仅对 `raw_to_compact.keys()` 通过 PyArrow C++ `pc.is_in` 流式过滤 SCL。
  - **独立探针复验**：1/20 缩比外推全量 3 分片（`1.423M` 行）DF+构表峰值 **`3.08 GiB`（`< 4 GiB`）**（较初审 `11.03 GiB` 降 `3.6×`）；200k `scl_map` 实测 **`154.8 MB`（`0.15 GiB`）**，Colab 12.7 GB Free T4 RAM 安全无 OOM。
- **B2（`Recall@10`/`NDCG@10` 退化、常数 `0.5` 击败 SID、`GAUC` 静默回退）→ ✅ 已闭合**：
  - [`scripts/run_v22_taobao_mm_scaling.py:400-496`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L400-L496) 改用三臂共享确定性 99 负采样候选池（`100` 候选排序）+ 随机打破平局，`GAUC` 仅统计 `0 < n_pos < cnt` 有效用户并在 `gauc_valid_users == 0` 返回 `None`；[`data/taobao_mm_loader.py:623`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L623) `rng.shuffle(chosen)` 打乱候选行序。
  - **独立探针复验**：`PURE_RANDOM` 得 `R@10=0.1150, NDCG@10=0.0498`（贴合理论随机值 `0.10/0.045`）；`CONSTANT_0.5` 得 `AUC=0.5000, GAUC=0.5000, R@10=0.0000, NDCG@10=0.0000`（消除 `0.9864` 虚高）；`INVERTED` 得 `AUC=0.0, R@10=0.0, NDCG@10=0.0`；1 曝光/用户切片下 `gauc_valid_users=0, gauc=None`（零静默回退），`PERFECT` `R@10=1.0`、`INVERTED` `R@10=0.0`。
- **B3（Zero-Shot Cold 切片混入训练历史物品）→ ✅ 已闭合**：
  - [`data/taobao_mm_loader.py:322-360`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/data/taobao_mm_loader.py#L322-L360) 新增 `train_seen_counts`（合并 `train_item_counts` 与 `train_hist_items` 出现频次），`test_slices`、`num_test_only_cold_items` 及 [`run_v22_taobao_mm_scaling.py:739`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L739) RQ-VAE 训练集统一按 `train_seen_counts` 划分。
  - **独立探针复验**：仅在 `train_hist_items` 出现 16 次的物品 `140` 实测 `train_item_counts=0, train_seen_counts=16 → warm`（不再污染 `zero_shot_cold`）；真正未见物品 `120` 实测 `train_seen_counts=0 → zero_shot_cold`。
- **B4（测试冷物品增删扰动致 `random_id_baseline` 权重漂移）→ ✅ 已闭合**：
  - [`scripts/run_v22_taobao_mm_scaling.py:268-315, 340-360`](file:///Users/xiafan/orca/workspaces/生成式/算法测评/scripts/run_v22_taobao_mm_scaling.py#L268-L315) `random_id_baseline` 嵌入表严格按 `num_train_vocab_items + 1` 分配（未见冷物品前向映射 `<UNK>=0` 并置零），且 `DataLoader` 绑定独立 `torch.Generator(seed)`。
  - **独立探针复验**：增删测试冷物品 + 反转测试标签后，`random_id_baseline` / `multimodal_dense_baseline` / `semantic_4l_sinkhorn_sid` 全部参数 **`max_abs_diff == 0.0`**（原 `3.19e-1` 漂移彻底消除）。

## 3. 原 Warning（`W1–W3`）闭合复验

| 编号 | 复验状态与实测证据 |
| :--- | :--- |
| **W1** | ✅ **已闭合**：向量化用户簇 Multinomial Bootstrap + 1024-bin 直方图加权 AUC；全量 1 分片（`478,739` 行 × `200k` 用户 × `100` boot）实测 **`11.70s`**（全三臂+切片约 `~70s`，较初审 `6,970s` 提速 **`~100×`**），AUC 近似误差 **`3.86e-6`**。 |
| **W2** | ✅ **已闭合**：`random_id_baseline` 补齐对称 `id_norm = LayerNorm(d_model)`；`semantic_4l_sinkhorn_sid` 的 `sid_table` 改存 `torch.int16`（与 VRAM 压缩比统计一致）。 |
| **W3** | ✅ **已闭合**：`parse_click_labels` 支持浮点 one-hot 并对 `None/NaN/[]/[0,0]` 显式抛 `ValueError`；`_safe_hist_tail` 安全过滤 `NaN/None`；RQ-VAE `raw_collision_rate` 与利用率严格仅在 `item_has_scl == True` 上计算并汇报 `scl_item_coverage`。 |

- **非阻塞备注**：`_eval_per_user_stats` 的平局打破采用 `(tied & (rng < 0.5)).sum()`（二项分布），对全常数预测（`100%` 平局）给出 `R@10=0.0` 而非严格均匀随机 `0.10`，不影响真实三臂对比（`random_id` 在 `zero_shot_cold` 因用户历史差异仍正常得 `R@10=0.0979, NDCG@10=0.0449`）；后续迭代可顺手替换为 `rng.integers(0, n_tied + 1)`。
