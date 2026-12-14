# AutoGenRec-Evo P0 独立算法测评与完整性审计报告

- **测评对象**：`xiafan/算法实现` commit `9de1a61`（已合并至 `xiafan/算法测评`）
- **测评环境**：macOS (Apple Silicon `mps`), Python 3.13.13, `uv` + `torch 2.15.0`
- **总体结论**：**有条件放行（Conditional Pass）**。P0 合成 Smoke 全链路可稳定复现、单测全过、核心解码与防篡改机制有效；但存在 **3 项 P0-Blocker**（真实 KuaiRand-Pure 统计特征时间穿越、`hate_rate` 舍入尾差误杀护栏、未提交工作区回滚失败/误回滚），须在登 RTX 4090 跑真实数据及开启 P1 自动进化前修复。

## 1. 基线独立复现结果（`seed=42`）

| 检查项 / 指标 | Run 1 (Baseline) | Run 2 (Repro Check) | 耗时 / 复现性结论 |
| :--- | :---: | :---: | :--- |
| `uv sync` | 26 packages installed | - | `5.95s`，锁定依赖干净 |
| `uv run pytest -v` | 8 / 8 PASSED | - | `36.17s`，全部通过 |
| `scripts/run_p0_smoke.sh` 总耗时 | `13.18s` | `11.12s` | 端到端链路通畅 |
| RQ-VAE `mean_utilization` / `raw_collision_rate` / `recon_mse` | `0.896` / `0.637` / `0.4119` | `0.896` / `0.637` / `0.4119` | 完全一致（`max_dedup_index=11`） |
| User Simulator `train_loss` / `val_loss` | `1.5392` / `1.6647` | `1.5392` / `1.6647` | 完全一致 |
| Offline `NDCG@10` / `HR@10` / `IPS-NDCG@10` | `0.064341` / `0.253968` / `0.020557` | `0.064341` / `0.253968` / `0.020557` | 6 位小数完全一致 |
| SimAB `Utility` / `WatchTime` / `eCPM` | `12.153981` / `128.284091` / `1.943076` | `12.153981` / `128.284091` / `1.943076` | 6 位小数完全一致 |
| SimAB `hate_rate` / `ad_ratio` | `0.055722` / `0.200` | `0.055722` / `0.200` | 完全一致 |
| Harness 判定 (`decision` / `guardrails.all_passed`) | `KEEP` / `true` | `DISCARD` / `false` (**异常!**) | Run 2 `hate_rate_delta=0.0` 却判 `hate_rate_ok=false` |

## 2. 四项专项审计结论

### 2.1 防时间穿越审计（`data/preprocess.py`, `eval_locked/train_simulator.py`）
- **Smoke 模式通过**：`train [1700000000, 1700033384] < val [1700033391, 1700040491] < test [1700040500, 1700047997]`，且 `train/val/test` 中 `is_rand` 均为 `0`，`rand_eval` 严格隔离为 `1`。
- **真实 KuaiRand-Pure 存在泄漏（Blocker）**：`preprocess.py:210-212,288-295` 直接将全周期统计表 `video_features_statistic*.csv`（含未来点击/播放统计）合并进 `item_features` 并做全量 Z-score 标准化，导致 RQ-VAE 与 User Simulator 提前窥见 Val/Test 未来信息。
- **OPE 与模拟器校准集重叠**：`train_simulator.py:72` 取前 50% `rand_df` 校准模拟器，但 `train_sft.py:191` 用全量 `rand_df` 计算 `IPS-NDCG@10`，建议严格拆分为 `rand_cal` 与 `rand_ope`。

### 2.2 只读 Harness 防篡改验证（`eval_locked/verify_harness.py`）
- **实测 100% 拦截**：向 `eval_locked/metrics.py` 末尾追加注释后，`verify_harness.py --verify` 返回退出码 `1`（`MODIFIED: metrics.py`）；`run_experiment.py` 返回退出码 `1`、`status=TAMPER_DETECTED_PRE`、`decision=DISCARD`、`git_action=DRY_RUN_REVERT`。`git checkout -- eval_locked/` 恢复后校验立即回归 `PASS`（退出码 `0`）。
- **信任锚薄弱点**：`manifest.sha256.json` 位于可写工作区且 `--generate` 无保护，且未覆盖 `eval_locked/__init__.py` 及目录内恶意新增文件；P1 自主 Agent 场景下需在 CI / 外部只读锚点（如基线 commit SHA）做二次比对。

### 2.3 护栏与 Revert 逻辑验证（`agent_harness/run_experiment.py`, `eval_locked/user_simulator.py`）
- **规则覆盖通过**：6 组对抗用例（`ad_ratio=0.25`、`ad_ratio=0.05`、`hate_rate` 恶化、utility 退化/持平、合法提升）均准确返回 `DISCARD`/`KEEP`。
- **舍入尾差误杀 Bug（Blocker）**：`user_simulator.py:224-234` 将 `round(mean_hate, 6)` 写入 `best_state.json`，但次轮比较时用未舍入的 `mean_hate` 减舍入后的 `baseline_hate_rate`，当第 7 位小数为正（~50% 概率）时触发 `hate_delta > 1e-12`，导致 Run 2 同指标被误判 `hate_rate_ok=False`。
- **Git Revert 边界缺陷（Blocker）**：隔离仓库实测 `execute_git_revert` 对已提交 commit 可正常 `GIT_REVERTED`，但若工作区有未提交修改则直接 `GIT_REVERT_FAILED`；若工作区干净但未产生新 commit，则会错误回滚上一个 `KEEP` 基线 commit。

### 2.4 生成式推荐质量与 RTX 4090 / KuaiRand-Pure 瓶颈检查
- **解码正确性通过**：Smoke 64 位评估用户全部产出长度 10 的合法 slate，**0 非法 SID、0 重复视频、0 连续广告**，所有用户 `ad_ratio=0.200`（严格 2 条广告）。
- **RQ-VAE 碰撞偏高**：Smoke 原始 3 层碰撞率 `63.75%`（`max_dedup_index=11`），过度依赖第 4 位 `c3` 去重；另 `configs/*.yaml` 中 `ema_decay: 0.99` 与 `length_penalty: 1.0` 在代码中均未实现（死配置）。
- **4090 + 真实 KuaiRand-Pure 适配风险**：
  1. **CSV 边界报错**：`preprocess.py:204` 若缺失 `log_random*.csv` 且 `std_raw` 无 `is_rand` 列，`std_raw[False]` 将抛 `KeyError`。
  2. **特征语义失真**：`preprocess.py:291` 自动抓取所有数值列做 Z-score，会把 `author_id`、`music_id`、`upload_dt` 等高基数 ID/日期当连续变量，且所有 AD 的 `ecpm_proxy` 被硬编码为常量 `2.5`。
  3. **推理与训练吞吐瓶颈**：`GenRecDecoder` 4090 配置实测参数量 `19.29M`（注释误写 `~25M`）；`trie.py` 无 KV-cache，2000 用户 × 2 分支 × 4 步 × `beam=24` 需 16,000 次全序列前向，极易触及 `timeout_seconds: 720`；`SIDSequenceDataset` 每用户仅截断出 1 条样本且 `DataLoader` 未开 `num_workers`/`pin_memory`。

## 3. 缺陷与风险分级清单

| 级别 | 编号 | 位置 | 问题描述 |
| :---: | :---: | :--- | :--- |
| **P0-Blocker** | B1 | `data/preprocess.py:210-212,288-295` | 真实 KuaiRand-Pure 合并全周期 `video_features_statistic*.csv` 并全局标准化，构成严重未来信息泄漏 |
| **P0-Blocker** | B2 | `eval_locked/user_simulator.py:224-234` | `hate_rate` 舍入后再与未舍入值做 `1e-12` 阈值比较，同分布复现 ~50% 概率误判违背护栏 |
| **P0-Blocker** | B3 | `agent_harness/run_experiment.py:78-90` | `git revert HEAD` 未校验 `HEAD` 是否为本轮新提交且不支持脏工作区回滚，P1 自动循环有误回滚基线风险 |
| **P1-Warning** | W1 | `models/genrec/trie.py`, `train_sft.py` | 缺少 KV-cache 与批量用户解码，4090 上 2000 用户评测可能超时；每用户仅 1 条样本训练利用率低 |
| **P1-Warning** | W2 | `data/preprocess.py:204,250,291` | 无 `is_rand` 列时 `KeyError`；`author_id`/`music_id` 被 Z-score；`ecpm_proxy` 全广告常量 `2.5` |
| **P1-Warning** | W3 | `eval_locked/train_simulator.py:72` | Simulator 校准与离线 `IPS-NDCG` 共享 50% `rand_df`，需互斥切分 `rand_cal`/`rand_ope` |
| **P1-Warning** | W4 | `eval_locked/verify_harness.py`, `rqvae` | 需绑定外部只读 manifest 锚点并监控新增文件；清理死配置 `ema_decay`/`length_penalty` 并优化碰撞率 |

## 4. 放行进入 P1 与上 RTX 4090 前置建议

1. **立即修复 B1~B3（上 4090 前必做）**：移除 `video_features_statistic`（或仅用 `train_df` 重算统计特征）且仅在 `train` 集 fit 标准化器；`hate_rate` 比较统一使用未舍入值或放宽容差至 `1e-6`（注意修复后须由维护者重签 `manifest.sha256.json`）；`run_experiment.py` 改为记录基线 `best_commit`，`DISCARD` 时执行 `git reset --hard <best_commit>` 或校验新 commit 后再 revert。
2. **4090 实跑前优化 W1~W2**：为 `trie.py` 增加 KV-cache 或多用户 batch 解码，开启 `DataLoader(num_workers=4, pin_memory=True)`，改滑窗构造 `SIDSequenceDataset`，并白名单筛选 KuaiRand-Pure 静态内容/类别特征。
3. **P1 演进同步加固 W3~W4**：互斥切分 `rand_cal`/`rand_ope`，并将 `eval_locked/` 校验锚定到只读基线 commit，再启动 DPO/GRPO 与四角色 Auto Research 闭环。

---

## 5. P0 修复复验结论（commit `ccf9038`）

- **复验对象**：`xiafan/算法实现` commit `ccf9038`（已合并至 `xiafan/算法测评`）
- **最终放行签核**：**PASS（正式放行进入 P1 与 RTX 4090 真实 KuaiRand-Pure 实验）**

### 5.1 独立复验实测结果
- **`uv sync` & `uv run pytest -v`**：依赖同步 4ms；**13 / 13 PASSED（2.73s）**，新增 B1/B2/B3/W1-W4 回归单测全部通过。
- **连续 2 次 `bash scripts/run_p0_smoke.sh`**（Run 1 `11.82s` / Run 2 `11.45s`）：
  - 数据拆分：`train=3360, val=720, test=720, rand_cal=600, rand_ope=600`（`is_rand=1` 互斥隔离生效）。
  - 指标 6 位小数完全一致：`NDCG@10=0.077151`, `HR@10=0.285714`, `IPS-NDCG@10=0.025146`, `Utility=14.062065`, `WatchTime=134.151855`, `eCPM=2.684409`, `hate_rate=0.037516`, `ad_ratio=0.200`（滑窗数据集显著提升 SFT 离线与模拟指标）。
  - 护栏判定修复验证：Run 1 `KEEP`；Run 2 `ad_ratio_ok=True`, **`hate_rate_ok=True`**, `all_passed=True`, `hate_rate_delta=0.0`，因指标未超越基线正常触发 `DISCARD (Utility did not improve)`，舍入误杀已根除。

### 5.2 缺陷闭环核查
- **B1 已闭环**：`data/preprocess.py` 彻底移除 `video_features_statistic*.csv` 合并，改由 `train_df` 重算统计特征、仅在训练集 fit Z-score scaler，并启用静态白名单排除 `author_id`/`music_id`/`upload_dt`。
- **B2 已闭环**：`user_simulator.py` 统一 6 位舍入 + `1e-6` 容差；`rand_cal`/`rand_ope` 严格按时间互斥切分；`verify_harness.py` 纳入 `__init__.py` 并拦截 `UNEXPECTED` 新增文件，`manifest.sha256.json` 已重签通过。
- **B3 已闭环**：`run_experiment.py` 追踪 `best_commit`，支持脏工作区清理且不再误回滚基线 commit，仅对新于 `best_commit` 的祖先链执行 `git reset --hard`。
- **W1-W4 已闭环**：`GenRecDecoder` + `trie_constrained_mix_decode_batch` 已实现 KV-cache 与同长度 batch prefill、`SIDSequenceDataset` 已改滑窗采样、CUDA 下 `DataLoader` 自动开启 `num_workers=4, pin_memory=True`、修复无 `is_rand` 列 `KeyError` 与差异化 `ecpm_proxy`、清理死配置 `ema_decay`/`length_penalty` 并修正 `~19.3M` 参数注释。（P1 开启自主 Agent 改代码时，建议补充外部只读 commit 锚点校验 `manifest.sha256.json`。）

