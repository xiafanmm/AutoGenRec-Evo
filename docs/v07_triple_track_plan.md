# AutoGenRec-Evo v0.7 三线并行攻坚方案（破顶 × 真 LLM 代码演化 × 分布漂移自恢复）

> **基线锚点**：`v0.6.3-kuairand-verified` (`f4dd969`) ｜ **现有实证**：`arm1_v06_iter1` 3-Seed `31.0166 ± 0.5236`（单 Seed `31.6189`，Blind Judge B $\rho=1.0000$，护栏 `3/3`）
> **算力结余**：Colab 剩余 **`86.35 CU`**（v0.7 总预算上限 **`48.0 CU`**，保留 `≥ 38 CU` 安全垫）｜ **硬红线**：`git diff v0.1-p0 -- eval_locked/` 恒为空，原有 **`52/52 pytest`** 全绿

---

## 一、全局总览与并行实施优先级

| 轨道 | 核心目标 | 拟解决 v0.6 痛点 | 关键里程碑指标 | 优先级 / 依赖 | 预估 CU |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Track 1（破顶）** | 4 层 Sinkhorn RQ-VAE + 增强 SFT 基座 + v0.6 GRPO | `Oracle-3=20.66` 偏低；3 层 RQ-VAE 原始碰撞 `4.6%~5.5%` 锁死候选覆盖 | Raw Collision `< 1.0%`；`Oracle-3 ≥ 24.5`；GRPO Utility **`33.0~35.0+`** | **P0**（独立重构 P0→P1 基座） | `14.0 CU` |
| **Track 2（杀手锏）** | 真 LLM（Gemini/OpenAI）驱动 v0.6 扩展代码演化（A0~A3） | `weight_item_advantages` + `update_hate_multiplier` 尚未由真 LLM 在真实数据超越人工 | `A3 > v0.6-arm1` 且真 LLM `code_edits` `≥ 1` 有效 `KEEP`；Blind Judge B $\rho \ge 0.85$ | **P0**（基于 `v0.6.3` 立即启动） | `20.0 CU` |
| **Track 3（工业泛化）** | 独立 `eval_shift/` 分布漂移自恢复 + 长尾压力评测 | 静态离线评测无法证明 Agentic Rec 在线上分布突变时的持续自愈能力 | 3 漂移场景恢复轮次 `≤ 3`、护栏修复率 `100%`、漂移后 Utility 挽回 `≥ +1.5` | **P1**（不碰 `eval_locked/`，并行开发） | `14.0 CU` |

**并行推进与合流策略**：
1. **Wave 1（三线同步开发 + Mac/T4 冒烟）**：以 `f4dd969` 为共同基线，Track 1/2/3 在各自模块解耦并行落地，互不阻塞。
2. **Wave 2（L4 门禁实测）**：Track 2 优先基于现有 `v0.6.3` checkpoint 跑通真 LLM 闭环；Track 1 先过 Step 1A（碰撞）与 Step 1B（`Oracle-3`）双门禁再进入 3-Seed GRPO；Track 3 复用冻结 `user_simulator.pt` 零重训跑 3 漂移场景。
3. **Wave 3（合流与终审）**：若 Track 1 新基座达标，将新 `genrec_sft.pt` 与 `semantic_ids.json` 合流至 Track 2/3 做最终增益复核并归档报告。

---

## 二、Track 1 — 破顶：无碰撞 Sinkhorn / 4 层 RQ-VAE + 增强 SFT 基座

### 1. 出发点与核心假设
- **出发点**：v0.6 Step 0 诊断表明 `P0 SFT = 8.7279`、`Oracle-3 (SFT Beam 候选池) = 20.6627`，与联合槽位上界 `Oracle-2 = 36.6598` 存在 `16.0` 分候选覆盖缺口；3 层 RQ-VAE 原始碰撞达 `4.6%~5.5%`，迫使大量异质物品依赖无语义的 `dedup` 尾码区分，限制了 19.3M 自回归模型在 7,583 物品上的泛化与 Beam 召回质量。
- **假设 H1.1（离散表征）**：升级 RQ-VAE 为 `num_layers=4` + Sinkhorn-Knopp 均衡最优传输分配（对负距离矩阵 $S=-D/\varepsilon$ 执行 $T$ 步行列归一化），可将原始碰撞压至 `< 1.0%`、码本利用率提升至 `≥ 0.95`，显著减少 Beam Search 在尾码层的概率弥散。
- **假设 H1.2（生成基座）**：扩大历史窗口（`max_history_len: 32 → 48`，`max_seq_len: 256 → 320`），叠加可选用户侧特征前缀投影（`user_feat_dim`）与多目标加权 SFT 采样（优先高 `play_time`、非厌恶正样本并保留点击广告样本），可将 `SFT` 抬升至 `≥ 13.0`、`Oracle-3` 抬升至 `≥ 24.5`，再叠加 `item_level GRPO + fatigue_aware` 冲击 `33.0~35.0+` Utility。

### 2. 具体改动文件与兼容性保障
- **`models/rqvae/model.py`**：
  - `VectorQuantizerLayer.__init__` 新增可选参数 `use_sinkhorn: bool = False, sinkhorn_eps: float = 0.05, sinkhorn_iters: int = 3`（默认全关闭，100% 保持旧版 argmax 行为）。
  - 新增 `sinkhorn_assign(dists)`（log-domain 数值稳定实现），支持训练末层/编码阶段按配置启用负载均衡分配。
- **`models/rqvae/train_rqvae.py`**：
  - 移除 `if num_layers != 3: raise ValueError` 限制，泛化 `assign_semantic_ids` 支持任意 `num_layers ∈ {3, 4}`，动态构建 `offsets` 与 `tokens_per_item = num_layers + 2`（3 层为 `5`，4 层为 `6`）。
  - **严格向后兼容**：当 `num_layers=3` 且 `use_sinkhorn=False` 时，导出的 `semantic_ids.json`（含 `offsets: {c0,c1,c2,c3}`、`tokens_per_item=5`）与 `v0.6.3` 逐字段等价；下游 `trie.py` / `grpo.py` / `reward.py` / `diagnose_oracle_upper_bound.py` 已全部动态读取 `tokens_per_item`，无需破坏性改动。
- **`models/genrec/model.py`**：
  - `GenRecDecoder.__init__` 新增可选 `user_feat_dim: int = 0`（默认 `0` 关闭，现有权重 `load_state_dict` 零不兼容）。
  - 当 `user_feat_dim > 0` 时，通过 `user_proj = nn.Linear(user_feat_dim, d_model)` 将用户侧特征投影为条件偏置注入序列首 token，同步兼容 `forward` 与 `forward_with_cache`。
- **`models/genrec/train_sft.py`、`models/genrec/trie.py`、`posttrain/reward.py`**：
  - 新增配置 `genrec.sft_sampling_mode: "click_only" | "multi_objective"`（默认 `"click_only"`），`multi_objective` 模式下对 `play_time` 高分位且 `hate == 0` 的交互做确定性重采样/加权，同时保留有效广告点击样本以增强 `<AD>` 分支表征。
  - 当 `user_feat_dim > 0` 时透传 `user_features` 给解码与 rollout（默认 `None`，对旧测试零影响）。
- **新增配置与单测**：新增 `configs/p0_v07_4layer_l4.yaml`、`configs/p1_v07_4layer_l4.yaml`（沿用 L4 防 OOM 参数 `grpo_user_batch_size=8, grad_accum_steps=2, logprob_batch_size=128`）；新增 `tests/test_v07_track1_rqvae_sft.py` 覆盖 3 层兼容、4 层 Sinkhorn 碰撞率、侧特征 KV-cache 一致性。严禁触碰 `eval_locked/`，原有 `52/52` 单测全绿。

| 配置档 | `num_layers` | `use_sinkhorn` | `tokens_per_item` | `max_history_len` / `max_seq_len` | `user_feat_dim` | `sft_sampling_mode` | 兼容性 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v0.6 默认（旧）** | `3` | `False` | `5` (`type+c0..c2+c3`) | `32` / `256` | `0` | `click_only` | 100% 逐字段兼容旧 ckpt/单测 |
| **v0.7 Track 1（新）** | `4` | `True` | `6` (`type+c0..c3+dedup`) | `48` / `320` | `16` | `multi_objective` | 通过配置开关启用，独立目录 |

### 3. 冒烟门槛、正式实验与验收/止损标准
- **T4 冒烟门槛**：在 `configs/p0_smoke.yaml` 覆盖 `num_layers=4, use_sinkhorn=True, user_feat_dim=16, sft_sampling_mode="multi_objective"`，端到端跑通 RQ-VAE → SFT → `diagnose_oracle_upper_bound.py` → GRPO（`< 120s`），验证 `tokens_per_item == 6`、`post_dedup_collision_rate == 0.0`、零 OOM/shape 异常，全套 pytest（`52 + 新增`）全绿。
- **L4/A100 正式实验方案**（真实 KuaiRand-Pure，`num_eval_users=2000`）：
  1. **Step 1A（表征门禁，`~3 min`）**：训练 4 层 Sinkhorn RQ-VAE（`codebook_size=256, num_layers=4, use_sinkhorn=True, sinkhorn_eps=0.05, sinkhorn_iters=3`），对比 3 层基线 raw collision、码本利用率与重建 MSE。
  2. **Step 1B（SFT + Oracle-3 门禁，`~18 min`）**：训练增强 SFT（`max_history_len=48, max_seq_len=320, user_feat_dim=16, multi_objective`），运行 `diagnose_oracle_upper_bound.py` 测定 `SFT` 与 `Oracle-3`。
  3. **Step 1C（GRPO 冲顶 + 3-Seed + Blind Judge B，`~45 min`）**：在 `seeds=[42, 1024, 2025]` 上跑 `item_level + fatigue_aware` GRPO，并经异构 `DCNv2-CrossNet+ResGLU` Blind Judge B 审计。
- **验收 / 止损标准**：
  - **验收**：Raw Collision `< 1.0%`；`Oracle-3 ≥ 24.5`（较 `20.66` 净增 `≥ +3.8`）；3-Seed GRPO Utility 均值 `≥ 33.0`（单 Seed 冲击 `34~35+`）、护栏 `3/3`、Blind Judge B $\rho \ge 0.90$。
  - **止损**：Step 1A 若碰撞 `> 2.0%`，仅做 1 次 `sinkhorn_eps ∈ {0.02, 0.05}` 扫描；Step 1B 若 `Oracle-3 < 22.0`（增幅 `< +1.3`），立即止损不启动 3-Seed GRPO，算力转投 Track 2/3。

---

## 三、Track 2 — 杀手锏：真 LLM 驱动 v0.6 扩展代码演化面（A0~A3 + Blind Judge B）

### 1. 出发点与核心假设
- **出发点**：v0.6 已扩展 `posttrain/evolvable_strategy.py` 四钩子（`transform_advantages`、`schedule_kl_beta`、`weight_item_advantages`、`update_hate_multiplier`）并加固 W1 严格 AST 白名单（8/8 红队载荷全拦截），但真实 KuaiRand-Pure 上 `A0~A3` 仍停留在 4 轮 `mock-llm`，亟需真 LLM 端到端自主演化出超越人工基线（`v0.6-arm1`）的可审代码 patch。
- **假设 H2.1（自主代码演化）**：真 LLM 借助 `EpisodicMemory` 失败反思与 `SkillLibrary` 成功经验复用，能在 `item_level` GRPO 场景下自主演化出区分广告/自然槽位的非线性 `weight_item_advantages`、自适应 `schedule_kl_beta` 与稳健 `update_hate_multiplier`，在同预算下实现 `A3 > A2 ≥ A1 > A0` 且超越人工基线 `v0.6-arm1`。
- **假设 H2.2（抗 Goodhart 验证）**：真 LLM 演化出的代码 patch 在独立异构 Blind Judge B 上保持正向效用增益与高秩相关，排除针对 PLE 仿真器的投机过拟合。

### 2. 具体改动文件与兼容性保障
- **`agent_harness/llm_client.py`**：
  - `OpenAICompatibleLLMClient` 新增原生 `GEMINI_API_KEY` 兼容路由：优先级为显式入参 → `OPENAI_API_KEY` → `GEMINI_API_KEY`（自动切换至 `https://generativelanguage.googleapis.com/v1beta/openai`，默认模型 `gemini-2.5-flash`，可由 `LLM_MODEL` 覆盖）。
  - **零落盘安全契约**：API Key 仅允许通过运行时环境变量注入内存，严禁写入 `.yaml`/`.json`/日志/ckpt；HTTP 异常与轨迹落盘前强制执行正则脱敏。
  - 修复 `WHITELIST_TUNING_GUIDE` 硬编码 `configs/p1_kuairand_8g.yaml` 缺陷，改为动态绑定当前 `target_config_path`；显式向真 LLM 提供 v0.6 四钩子接口、当前 `best_state` 指标诊断与 W1 白名单规则，并记录 `code_edit_attempts` / `ast_reject_count` / `token_usage` 遥测。
- **`agent_harness/orchestrator.py` & `scripts/run_p2_ablations.py`**：
  - 新增 `--llm-provider auto|openai|gemini` 与 `--init-strategy-from-v06`（使 `A0~A3` 统一从 `item_level + fatigue_aware` 强基线起步，避免浪费轮次重复发现已知机制）。
  - 将 `configs/p2_kuairand_4090.yaml` 同步更新为 L4 安全参数（`grpo_user_batch_size=8, grad_accum_steps=2, logprob_batch_size=128`），杜绝 22.03 GiB L4 OOM。
- **兼容性与单测**：`--mock-llm` 路径完全保留；W1 AST 白名单与子进程 1D+2D 冒烟强制开启；新增 `tests/test_v07_track2_real_llm.py`（mock HTTP 验证 Gemini/OpenAI 路由、密钥脱敏、动态 `target_config_path`）。`eval_locked/` 零改动，`52/52` 单测全绿。

### 3. 冒烟门槛、正式实验与验收/止损标准
- **T4 冒烟门槛**：运行时注入 `GEMINI_API_KEY` 在 `configs/p2_smoke.yaml` 跑 2 轮真 LLM `A3`：JSON 解析成功率 `100%`、至少产出 1 个通过 W1 AST + 2D 冒烟的 `evolvable_strategy.py` patch、仓库及日志 `grep` 密钥零泄露。
- **L4/A100 正式实验方案**（真实 KuaiRand-Pure，`num_eval_users=2000`）：
  - **Phase 2A（4-Arm 主消融，`seed=42`, `rounds=8`）**：并行/串联评测 `A0 (random)`、`A1 (no_reflection)`、`A2 (no_skill)`、`A3 (full 真 LLM + 四钩子代码演化)`，以 `v0.6-arm1 (31.62)` 为强锚点（32 次 GRPO，`~11.5 CU`）。
  - **Phase 2B（多 Seed 显著性 + Blind Judge B）**：对 `A0` 与 `A3` 扩展 `seeds=[1024, 2025]`（`rounds=6`），在 `fair_round_best` 与 `final_best` 双口径运行 `eval_judge_b/blind_judge.py` 盲评（`~8.5 CU`）。
- **验收 / 止损标准**：
  - **验收**：3-Seed 统计满足 `A3 > A2 ≥ A1 > A0` 且配对超越 `v0.6-arm1`（均值 `Δ ≥ +0.50`，`≥ 2/3` Seed 胜出）；真 LLM 至少演化出 `1` 个 `KEEP` 级有效 `evolvable_strategy.py` patch（完整 diff 归档至 `reports/v07_llm_evolved_patches.md`）；护栏 `100%` 通过；Blind Judge B Spearman $\rho \ge 0.85$。
  - **止损**：前 4 轮若真 LLM `code_edits` AST/冒烟失败率 `> 50%` 或 `0 KEEP`，立即暂停 L4 跑批，仅做 1 次 Prompt/样例校准后重试；若 8 轮后仍 `A3 ≤ A0`，诚实记录失败归因并止损。

---

## 四、Track 3 — 工业级泛化：动态分布漂移自恢复（`eval_shift/`）+ 长尾分层压力评测

### 1. 出发点与核心假设
- **出发点**：静态离线评测仅反映单一稳态分布，无法展示推荐系统线上遭遇用户疲劳加剧、厌恶敏感度突增或冷启动长尾扶持流量突变时，静态模型失灵而 **AutoGenRec-Evo 在线自我诊断 + 代码级自恢复** 的核心优势。
- **假设 H3.1（漂移自恢复）**：在冻结仿真器权重上注入确定性环境漂移后，静态 `B0 PLE`、`B2-GRPO`、`v0.6-arm1` 会出现 Utility 骤降或护栏违约；而 `AutoGenRec-Evo` 通过数轮自主诊断（调优 `primal_dual` + 演化 `weight_item_advantages`/`update_hate_multiplier` + 槽位重排）可在 `≤ 3` 轮内恢复 `100%` 护栏合规并显著挽回 Utility。
- **假设 H3.2（长尾冷启动增益）**：按训练集曝光频次将物品划分为 `Head (Top 20%) / Mid (20%~60%) / Tail (Bottom 40%)` 分层统计，长尾扶持漂移下 `AutoGenRec-Evo`（及 Track 1 无碰撞 SID）的 Tail 覆盖与效用增益显著高于静态基线。

### 2. 具体改动文件与兼容性保障
- **绝对隔离 `eval_locked/`**：新建独立包 **`eval_shift/`**，仅只读调用 `eval_locked.train_simulator.load_frozen_simulator` 加载冻结 `user_simulator.pt`，严禁修改 `eval_locked/` 任何源码或 SHA256 清单。
- **`eval_shift/scenarios.py`**：封装 3 个种子锁定、可复现的分布漂移 rollout 包装器（底模权重冻结，在 rollout 后处理与护栏层确定性注入）：
  1. **`fatigue_2x`**：疲劳衰减加倍（`fatigue_alpha: 0.15 → 0.30`，`consecutive_ad_penalty: 0.20 → 0.40`），模拟高敏疲劳流量期。
  2. **`hate_spike_1.5x`**：全局厌恶概率放大 `1.5×`（`eff_hate = clip(1.5 * eff_hate, 0, 1)`）并收紧护栏 `max_hate_rate_delta = -0.0002`，模拟负反馈激增期。
  3. **`longtail_boost`**：基于 `train_interactions.csv` 曝光分位，对 Bottom 40% 长尾物品施加 `1.6×` 效用加权、Top 20% 头部施加 `0.7×` 衰减，模拟冷启动扶持期。
- **`eval_shift/longtail_metrics.py`**：计算 `Head / Mid / Tail` 分层 `Utility`、`WatchTime`、`HateRate`、`Tail-Coverage@10` 与长尾相对增益 $\Delta_{\text{tail}}$。
- **`eval_shift/run_shift_benchmark.py`**：统一评测静态 `B0 PLE`、`B2-GRPO`、`v0.6-arm1` vs **`AutoGenRec-Evo`（漂移触发后 5 轮在线自恢复）**，自动输出四大核心恢复指标：
  - **恢复轮次（Recovery Rounds）**：首次同时满足 `guardrails.all_passed=True` 且超越静态 `v0.6-arm1` 的轮次；
  - **护栏修复率（Guardrail Recovery Rate）**：跨场景×Seed 成功将违约状态修复至 `all_passed=True` 的比例；
  - **漂移后 Utility 挽回幅度（Post-Shift Utility Gain）**：`AutoGenRec-Evo` 恢复后 Utility 相对静态 `v0.6-arm1` 的净增量；
  - **长尾冷启动分组增益**：`Tail` 分组 Utility 与 `Tail-Coverage@10` 净增量。
- **兼容性与单测**：新增 `tests/test_v07_track3_eval_shift.py` 验证 3 场景确定性、分层统计口径与 `eval_locked/` 零修改；原有 `52/52` 单测全绿。

### 3. 冒烟门槛、正式实验与验收/止损标准
- **T4 冒烟门槛**：运行 `eval_shift/run_shift_benchmark.py --config configs/p2_smoke.yaml --rounds 3 --mock-llm`，3 场景全跑通 `< 180s`，确认静态基线在 `hate_spike_1.5x` 稳定触发护栏违约且 `AutoGenRec-Evo` 能触发对偶/策略自修复，产出完整 JSON + Markdown 对比表。
- **L4/A100 正式实验方案**（真实 KuaiRand-Pure，`num_eval_users=2000`）：
  1. 对静态 `B0 PLE`、`B2-GRPO`、`v0.6-arm1` 在 3 漂移场景完成基准打分（`< 5 min`）。
  2. 在 3 场景下分别启动 `AutoGenRec-Evo`（真 LLM 驱动，`rounds=5`, `seeds=[42, 1024]`），完整记录每轮恢复曲线与 `Head/Mid/Tail` 分层表（约 `30` 次 GRPO，`~12~14 CU`）。
- **验收 / 止损标准**：
  - **验收**：3 场景下静态基线均出现明显退化或护栏违约；`AutoGenRec-Evo` 在 `fatigue_2x` 与 `hate_spike_1.5x` 的**护栏修复率 `100%`**、**恢复轮次 `≤ 3`**，3 场景漂移后 Utility 相对静态 `v0.6-arm1` 净挽回 **`≥ +1.5`**，`longtail_boost` 中 Tail 分组 Coverage 与 Utility 显著正增。
  - **止损**：若某漂移场景过弱（静态 `v0.6-arm1` 退化 `< 5%` 且护栏全过），仅校准 1 次场景倍率后锁定；若 5 轮自恢复仍无法修复 `hate_spike_1.5x` 护栏，立即停止扩 Seed，归因至 `dual_max` / `target_ad_slots` 策略上界并如实报告。

---

## 五、统一交付门禁、分枝归档与算力熔断清单

### 1. 三线交付物与验证命令
| 轨道 | 代码/评测交付物 | 核心报告产物 | 合并前必跑门禁命令 |
| :--- | :--- | :--- | :--- |
| **Track 1** | `models/rqvae/`, `models/genrec/`, `configs/p{0,1}_v07_4layer_l4.yaml`, `tests/test_v07_track1_rqvae_sft.py` | `reports/v07_track1_rqvae_sft_report.md` | `pytest -q` + `diagnose_oracle_upper_bound.py` |
| **Track 2** | `agent_harness/llm_client.py`, `orchestrator.py`, `scripts/run_p2_ablations.py`, `configs/p2_kuairand_4090.yaml`, `tests/test_v07_track2_real_llm.py` | `reports/v07_track2_real_llm_report.md` + `v07_llm_evolved_patches.md` | `pytest -q` + `grep` 密钥零泄露检查 |
| **Track 3** | `eval_shift/{__init__,scenarios,longtail_metrics,run_shift_benchmark}.py`, `tests/test_v07_track3_eval_shift.py` | `reports/v07_track3_shift_recovery_report.md` | `pytest -q` + `eval_locked.verify_harness --verify` |

### 2. 硬红线与算力熔断
1. **不可变门禁**：每条线合入前强制核验 `git diff v0.1-p0 -- eval_locked/` 为空 + `python -m eval_locked.verify_harness --verify` 通过 + `pytest -q` 全绿（原有 `52` + v0.7 新增单测）。
2. **显存与密钥安全**：L4 (22.03 GiB) 所有 GRPO 配置统一默认 `grpo_user_batch_size=8, grad_accum_steps=2, logprob_batch_size=128`（峰值 `< 16.5 GB`）；真 LLM 密钥仅运行时内存注入，零落盘、零日志回显。
3. **总算力熔断**：v0.7 累计消耗达 **`48.0 CU`**（Track 1 `14 CU` + Track 2 `20 CU` + Track 3 `14 CU`）或单线触发止损条件即刻收口，确保总账户结余 `≥ 38.0 CU`。
4. **独立终审闭环**：三线合入后由「算法测评」执行统一复核（0 Blocker / 0 新增 Warning），再交由「线上」执行最终 Colab L4/A100 跑批与 `records/iteration_ledger.md` 归档。
