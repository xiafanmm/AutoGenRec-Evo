# AutoGenRec-Evo v1.5 独立评测审计与复验签核报告（`1fe9899` → `18ba13b`）

- 初审：`1fe9899`（`FAIL`：3 Blockers `B1–B3` + 3 Warnings `W1–W3`）｜复验：`18ba13b`（已合并至 `xiafan/算法测评`）
- **最终签核结论：`PASS`（0 个 Blocker；`B1–B3` 与 `W1–W3` 全部经独立对抗探针复验闭合，准许进入 4090 / Colab 全量实跑）**

## 1. 基础红线、单测与反事实零泄漏复验（`18ba13b`）

| 核验项 | 复验实测结果 |
| --- | --- |
| 分支合并 & `eval_locked/` 红线 | ✅ `xiafan/算法测评` 已合并 `18ba13b`（`5 files, +446/−91`）；`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** |
| 全量单元测试 (`uv run pytest -q`) | ✅ **121/121 全绿**（耗时 126.85s，含 `B1–B3` 及 `W1–W3` 回归单测） |
| Track A++ 外层 `rand_ope`/`test` 零泄漏 | ✅ 同进程覆写磁盘 `rand_ope`/`test` 标签为全劣（`click=0, play_time=0, hate=1, ecpm=0`），`p0_residual_gate`、`pareto_sweep`、`pre_distill_gate` 与 Stage 8 A-GEN+ 蒸馏日志 **100% 恒等（diff = `0.0`）** |
| Track A++ 显存、梯度与门禁 | ✅ T4 15GB FP32（`19.47M` 参数，`distill_batch_size=32`）估算峰值显存 **`<= 2.53 GB`** 无 OOM；26/26 参数梯度有限非零；`gamma=0` 严格等价 Stage 1 LCB；`beta_ad<0.10` 拒绝 Dirac；同臂对比 `strict_dm_free_gain_passed=False` 正确拦截 |
| Track B++ 冷启动零泄漏 & 对称性 | ✅ 缺失数据非 `--smoke` 诚实报错；注入 2,000 条冷品伪造交互并翻转 `small_matrix` 标签，特征/RQ-VAE/SFT 与冷池推荐 diff = **`0.0`**（`cold_leaked=0, small_overlap=0`）；`text_semantic_4l_sid` 与 `random_id_ablation` 共享 4L 几何、SFT 超参、`renorm=True` 与 `small_matrix` 评测口径 |

## 2. 原 Blocker（`B1–B3`）逐项闭合复验

- **B1（`ResidualKLLCBReranker` `tr_idx` 样本内 EB 泄漏与 Stage 2 窃取物品主效应）→ ✅ 已闭合**：
  - `posttrain/v15_residual_agen.py` 改为 `tr_idx` 内嵌套 **3-way user-disjoint 拆袋**（每袋 `s1_tr_oof` 与 `w_bi` 严格仅用另两袋计算），Stage 2 彻底剔除 `item_eb`/`user_eb`/`item_is_ad`，改用用户中心化特征 `_u_svd_c`/`_u_cent_c` 并在训练用户总体上逐物品减去均值偏移 `_estimate_item_offsets`。
  - **独立对抗探针复验**：
    1. 扰动 `tr_idx` 内 `bag_0` 单行 `play_time +500`：`s1_tr_oof` diff = **`0.0`**，`x_tr_s2` diff = **`0.0`**（初审为 `0.6165` / `1.6734`）。
    2. 3 组随机种子（`999/1001/2025`）**100% 纯物品零个性化**数据：`delta_r2 ∈ [-0.0067, -0.0034]`（均 **`<= 0.005`**，全部触发 `recommended_fallback_gamma0=True`），全网格 `s2_mu` 物品间方差占比精确为 **`0.000000`**（**`< 5%`**，初审为 `96.11%` / `+0.1642`）。
    3. 注入真实 `u×i` 个性化信号仍可敏锐检出（`delta_r2 = +0.7796`, Kendall 95% CI `[+0.6593, +0.7649]`）。
- **B2（`_compute_anchor_token_forward_kl` 分桶后错乱样本顺序与 8:2 权重）→ ✅ 已闭合**：
  - `posttrain/v15_residual_agen.py:628-666` 按 `orig_idx` 散射复原 `ordered_kls[orig_idx] = kl[pos]` 后 `torch.stack` 返回。
  - **独立对抗探针复验**：在开启 `use_pepnet_gate=True`、`use_dual_feedback_tokens=True` 的混合长度微批 `[6, 11, 6, 9, 11]` 及 8:2 权重 `[1.6, 0.4, 1.6, 0.4, 1.6]` 下，批量与逐条真值最大 KL 误差 **`5.96e-08`（`< 1e-6`）**，加权梯度最大误差 **`7.15e-07`（`< 1e-6`）**。
- **B3（KuaiRec 缺失字幕静默退化数字 ID 哈希 & 无下载机制）→ ✅ 已闭合**：
  - `data/kuairec_loader.py` 新增 `download_kuairec_dataset`（支持 `--auto-download` / `--download-url` / `KUAIREC_DOWNLOAD_URL` + Zenodo/官方双镜像，仅按 basename 安全解压所需 CSV，全部失败显式抛出 `RuntimeError`）；`discover_kuairec_dir(..., require_caption=True)`、`load_kuairec_dataset(..., require_captions=True)` 与 `_compose_chinese_text_corpus(min_valid_coverage=0.50)` 彻底禁止 `"视频_{idx}"` 退化。
  - **独立对抗探针复验**：本地 `file://` zip 拉取与解压加载通过；删除 `kuairec_caption_category.csv` 后 `discover=None` 且抛出 `FileNotFoundError`；`30%` 低覆盖/空/缺列字幕均抛出 `ValueError`；缺字幕残包下载失败抛出 `RuntimeError`（零静默回退）。

## 3. 原 Warning（`W1–W3`）闭合复验与全量实跑规范

| 编号 | 复验状态与实测证据 |
| --- | --- |
| **W1** | ✅ **已闭合**：`scripts/run_v15_residual_agen.py:233-236` 接入 `recommended_fallback_gamma0`；纯物品 E2E 探针实测 `rec_gamma0=True` 时 `gammas_swept=[0.0]`、`selected_gamma=0.0`，严格锁定强 item-only 分支。 |
| **W2** | ✅ **已闭合**：`scripts/run_v15_kuairec_cold_sid.py:457-468` 跨全部完成 Seeds 聚合信号（`[NEG, NEG, POS]` 3-Seed 探针准确返回 `EARLY_STOPPED_COLD_SEED_NEGATIVE`, `1/3`）；`data/kuairec_loader.py:302-324` 改为 int64 `np.unique` + `np.searchsorted` 向量化剔重，消除 468 万 Python `set` 内存膨胀。 |
| **W3** | ✅ **已闭合**：`AGENPlusDistiller.distill` 入口显式 `torch.manual_seed(seed)`，开启 `dropout` 下同进程重复蒸馏与反事实运行均精确可复现（diff = `0.0`）。 |

- **全量实跑执行要求**：Track A++ 主结论严守 `audit_flags.rand_ope_touched == False`、`test_touched == False`、`strict_dm_free_gain_passed == True` 与 `AdRatio == 0.200`；Track B++ 真实 KuaiRec 2.0 必须带有效中文 `kuairec_caption_category.csv`（禁止降级运行），触发碰撞门禁（`>=5%`）或 Seed-42 负增益早停时按预注册止损协议直接封板归档。
