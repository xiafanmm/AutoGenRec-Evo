# AutoGenRec-Evo v1.5 独立评测审计报告（commit `1fe9899`）

- 审计基线：`1fe9899`（已合并至 `xiafan/算法测评`）｜严禁改动 `eval_locked/`
- **审计结论：`FAIL`（发现 3 个阻断级 Blocker `B1–B3` + 3 个 Warning `W1–W3`；修复并经反事实探针复验闭合前暂缓全量实跑）**

## 1. 基础红线、单测与反事实零泄漏核验

| 核验项 | 独立探针实测结果 |
| --- | --- |
| 分支合并 & `eval_locked/` 红线 | ✅ `xiafan/算法测评` 快进合并 `1fe9899`；`git diff v0.1-p0 -- eval_locked/` = **`0` 字节** |
| 全量单元测试 (`uv run pytest -q`) | ✅ **118/118 全绿**（耗时 130.89s） |
| Track A++ 外层 `rand_ope`/`test` 反事实隔离 | ✅ 独立进程覆写磁盘 `rand_ope`/`test` 标签为全劣（`click=0, play=0, hate=1, ecpm=0`），`p0_residual_gate`、`pareto_sweep`、`pre_distill_gate`、`stage7_cache` 及 Stage 8 A-GEN+ `epoch_logs` 最大差精确为 **`0.0`**；外层 user-disjoint OOF 篡改 Fold-0 用户 diff = **`0.0`** |
| Track A++ A-GEN+ 显存、梯度与门禁 | ✅ T4 15GB FP32（`get_cuda_amp_dtype` 已排除 `sm_75` 伪 bf16）在 `19.47M` 解码器 + `distill_batch_size=32` 下估算峰值显存 **`<= 2.53 GB`**（静态 `371MB` + KV `236MB` + 极端 16×320 tok-KL `<=1.92GB`），无 OOM 隐患；26/26 参数张量梯度有限非零；4-ep 8:2 余弦退火收敛（`loss 0.6888→0.4904`, `w_diff=0.0`）；`gamma=0` 精确等价 Stage 1 LCB；`beta_ad<0.10` 拒绝 Dirac；同臂对比 `strict_dm_free_gain_passed=False` 正确拦截 |
| Track B++ KuaiRec 冷启动零泄漏 & 对称性 | ✅ 缺失 `small/big_matrix.csv` 时非 `--smoke` 诚实抛出 `FileNotFoundError`（不静默回退合成）；向 `big_df` 注入 2,000 条冷品伪造交互（`watch_ratio=4.9`）并翻转 `small_df` 标签，特征/RQ-VAE 权重/SID/SFT 权重与冷池推荐 diff 精确为 **`0.0`**（`cold_leaked=0, small_overlap=0`）；`text_semantic_4l_sid` 与 `random_id_ablation` 严格共享 4L 几何、SFT 超参、`renorm=True` 与 `small_matrix` 口径 |

## 2. Blocker 列表（必须修复后复验）

### B1（Track A++）：`ResidualKLLCBReranker` 存在 `tr_idx` 样本内 EB 泄漏，且 Stage 2 窃取物品主效应破坏正交性
- **位置**：`posttrain/v15_residual_agen.py:157-170, 238-285`
- **根因**：
  1. **`tr_idx` 样本内 EB/Bilinear 泄漏**：L255-256 构造 `s1_tr_oof` 时使用全 `tr_idx` 的 `eb_mu`（含 `bag_a/bag_b` 自身标签）而非对折 `ieb_b/ieb_a`；`reg_s1_ab` 用 `ieb_a` 训练却预测 `bag_a`；L276 Stage 2 `x_tr_s2` 直接输入全 `tr_idx` 样本内 `full_tr_ieb` 及在 `bag_a` 上拟合的 `w_bi`。
  2. **正交性失效与 P0 门禁误报**：Stage 1 收缩 `eb_mu`（`eb_prior=20`）留有大量未解释物品主效应，Stage 2 特征含 `train_log_hist * item_eb_util` 与 `train_ctr * item_eb_click`（正缩放项），导致 Stage 2 树直接恢复物品主效应而非纯 `u×i` 残差。
- **探针实证**：
  - 仅扰动 `bag_a` 单行 `play_time +500`：`eb_mu` 变动 **`1.673425`**、`reg_s1_ab` 变动 **`0.440522`**、`s1_tr_oof[row]` 变动 **`0.616452`**、`full_tr_ieb` 变动 **`1.673425`**（违背零 `tr_idx` 样本内 EB 泄漏）。
  - 构造 **100% 纯物品效用（零个性化）** 数据：`s2_mu` 的物品间方差占比高达 **`96.11%`**（与 `item_true` 相关系数 **`0.9707`**），`p0_residual_gate` 严重误报通过（`delta_r2 = +0.1642`, `residual_target_r2 = 0.4746`）。
- **修复要求**：Stage 1 严格以纯折外对袋估计（`bag_b` 独立子模型预测 `bag_a`，零共享 `eb_mu`/`ieb_a`）构造 `res_target_tr`；Stage 2 仅用折外 `ieb`（或仅纯 `u×i` 特征，剔除 `train_log_hist*ieb` 等主效应放大项并做用户内中心化/严格折外 `w_bi`），并用纯物品反事实单测锁死 `delta_r2 <= 0.005`。

### B2（Track A++）：`_compute_anchor_token_forward_kl` 分桶后未恢复样本顺序，错配 8:2 ORG/AD 权重
- **位置**：`posttrain/v15_residual_agen.py:573-615, 784`
- **根因**：按上下文长度 `len(ctx)` 分桶计算 `kl` 后直接 `torch.cat(per_ex_kls, dim=0)` 返回，**未按原索引 `idxs` 复原顺序**。当微批 `mb` 含 `>=3` 个混合长度样本时，`zip(mb, lps, tok_kls)` 将 ORG（`w=1.6`）与 AD（`w=0.4`）的 Token Forward-KL 张量与权重错位互换（4× 权重失真）。
- **探针实证**：混合长度 `[6, 11, 6]` 微批下，`batched` 返回 `[0.201648, 0.326690, 0.187927]`，而逐条真值为 `[0.201648, 0.187927, 0.326690]`，样本 1 与 2 **精确互换**（`max_abs_diff = 0.138763`）。
- **修复要求**：按 `orig_idx` 散射还原顺序后返回 `torch.stack(ordered, dim=0)`，并补混长微批对齐回归单测。

### B3（Track B++）：`kuairec_caption_category.csv` 缺失静默退化为数字 ID 哈希，且无真实数据下载机制
- **位置**：`data/kuairec_loader.py:55-64, 165-182, 273-295`、`scripts/run_v15_kuairec_cold_sid.py:415-427`
- **根因**：
  1. 文档宣称支持 `optional download`，但代码**无任何 KuaiRec 2.0 下载 URL/拉取逻辑**（仅扫描本地路径）。
  2. `discover_kuairec_dir` 仅检查 `small/big_matrix.csv`，不校验 `kuairec_caption_category.csv`；当字幕文件缺失或命名不匹配时，`load_kuairec_dataset` 不报错，`_compose_chinese_text_corpus` 静默回退为 `"视频_{idx}"`，经字符 n-gram TF-IDF 变成无语义纯数字 ID 编码。
- **探针实证**：删除 `kuairec_caption_category.csv` 后运行加载与编码：`discover=True`, `has_caption_file=False`，**零异常抛出**，且 `unique_embedding_ratio = 1.0` 伪装通过所有语义健康指标。
- **修复要求**：非 `--smoke` 模式下强制校验 `kuairec_caption_category.csv` 存在且有效中文覆盖率达标，缺失/拉取失败立即显式报错（严禁静默退化为 `"视频_{idx}"` 或合成数据）；补齐可验证的下载指引/脚本或移除失实文档描述。

## 3. Warning 列表（建议一并修复）

- **W1（`p0_gate.recommended_fallback_gamma0` 未生效）**：`scripts/run_v15_residual_agen.py:211` 未依据 `p0_gate["recommended_fallback_gamma0"]` 将 `gamma_grid` 锁定为 `(0.0,)`，在残差未过门禁时仍全网格搜索 `gamma>0` 引入多重比较噪声。
- **W2（多 Seed 终局信号与真实 KuaiRec 内存开销）**：`scripts/run_v15_kuairec_cold_sid.py:455` `overall_sig` 仅取 `seed_results[-1]` 而非汇总全部 Seeds；`data/kuairec_loader.py:241-248` 将 468 万条 `small_matrix` 键转 Python `set→list→np.isin` 两次，全量 1,253 万行 `big_matrix` 上易多占 ~1.5–2 GB 内存（建议直接用 int64 ndarray `np.unique` + `np.isin`）。
- **W3（进程内可复现性）**：`AGENPlusDistiller.distill` 未调用 `torch.manual_seed(seed)`，导致同进程内连续调用时 dropout 受前置 RNG 状态影响（跨进程隔离无泄漏，建议在 `distill` 入口显式设种）。
