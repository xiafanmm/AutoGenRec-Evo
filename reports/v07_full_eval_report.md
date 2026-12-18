# AutoGenRec-Evo v0.7 全三线终审独立算法测评报告（`240c0f7`）

- **被测对象**：`xiafan/算法实现` @ `240c0f7`（含 Track 1 B1/W1/W2 修复 + Track 2 + Track 3，已合并至 `xiafan/算法测评`）
- **测评范围**：
  - **Track 1**：4 层 Sinkhorn RQ-VAE（B1 默认 `sinkhorn_last_layer_only=True` 修复）+ 增强 SFT 基座（W1 多目标历史口径对齐、W2 `resolve_user_feat_dim` 开关优先级与列数截断）
  - **Track 2**：4-Hook Gemini/OpenAI 兼容客户端、日志/异常密钥脱敏、动态 `target_config_path` 与 L4 防 OOM `configs/p2_kuairand_v07_4090.yaml`
  - **Track 3**：独立 `eval_shift/` 分布漂移评测包（3 场景漂移 + Head/Mid/Tail 分层）与 `scripts/run_shift_recovery.py` 自恢复基准
- **测评环境**：macOS / Python 3.13.13 / `uv` + CPU / 聚类 `N=7583` 压力测试 + 合成冒烟
- **最终签核**：**`PASS`**（**0 Blocker，0 新增 Warning**；Track 1 B1/W1/W2 全部闭合，Track 2 与 Track 3 严谨性门禁全部通过，批准放行进入 Colab L4 三线正式跑批）

---

## 1. 全量门禁与复现汇总

| 检查项 | 执行命令 / 条件 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| 代码同步 | `git merge 240c0f7 --no-edit` | 合并成功（`ort` 策略，无冲突，15 文件变更） | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `eval_locked.verify_harness --verify` | **0 行差异**；SHA256 清单与 `v0.1-p0` Git 锚点双通过 | **PASS** |
| 单元测试全集 | `uv run pytest -v` | **62/62 PASSED**（12.12s，含 Track 1 6 项 + Track 2/3 4 项） | **PASS** |
| Track 1 B1 复验 | 聚类 `N=7583, D=32, K=256`（32 簇 + `reset_dead_codes`） | 默认 4L 末层 Sinkhorn 原始碰撞 **`0.0659%`（5/7583）**（较 `04c966b` 的 `9.6927%` 降低 **147×**），`mean_util=0.9941` | **PASS** |
| Track 1 W1 & W2 闭合 | `multi_objective` 历史一致性 + `resolve_user_feat_dim` 边界 | SFT/Posttrain/Oracle/Shift 四处历史口径 100% 一致；`use_user_features=False` 返回 `0`，超界维数安全截断至 `16` | **PASS** |
| Track 3 `eval_shift/` 审计 | 只读性 + 无漂移等价 + 3 场景单调性 + Head/Mid/Tail + 合成自恢复 | 冻结仿真器权重 0 改动；`none` 与 `eval_locked` 误差 `< 1e-4`；3 场景严格单调；分层 `20%/40%/40%` 精确；合成自恢复 3/3 正向挽回（均值 `+0.1737`） | **PASS** |
| Track 2 客户端与配置审计 | 4-Hook 提示词 + Gemini 路由 + 密钥脱敏 + 全仓密钥扫描 + `p2` 配置 | 4 钩子完整且无旧路径硬编码；`__repr__` 与异常全脱敏；全仓 `grep` 0 密钥泄露；L4 24GB OOM 安全参数合法 | **PASS** |

---

## 2. 分轨道独立审计实测证据

### 2.1 Track 1：B1 / W1 / W2 闭环复验

1. **B1（4 层 Sinkhorn 碰撞率修复）**：
   - `models/rqvae/model.py` 新增 `sinkhorn_last_layer_only: bool = True`（默认仅 Layer 3 开启 Sinkhorn，前 3 层保持 argmax：`[False, False, False, True]`）；`configs/p0_kuairand_v07_4090.yaml` 与 `configs/p1_kuairand_v07_4090.yaml` 同步显式开启 `sinkhorn_last_layer_only: true`。
   - 在与初审完全相同的 **32 簇聚类 `N=7583, D=32, K=256`** 基准上复测对比：

| 版本 / 配置 | `recon_mse` | `raw_collision_rate` | 原始碰撞数 | `mean_codebook_util` | `dedup_vocab_size` | 门禁 (`< 1.0%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `04c966b`（初审：全层 Sinkhorn） | `0.2855` | `9.6927%` | `735 / 7583` | `0.9854` | `18` | FAIL |
| **`240c0f7`（终审：默认末层 Sinkhorn）** | **`0.2537`** | **`0.0659%`** | **`5 / 7583`** | **`0.9941`** | **`2`** | **PASS** |

2. **W1（`multi_objective` 历史上下文对齐）**：
   - `_build_user_token_histories` 新增 `sampling_mode` 参数；`posttrain/train_posttrain.py`、`scripts/diagnose_oracle_upper_bound.py`、`scripts/run_shift_recovery.py` 均统一透传 `gcfg.get("sft_sampling_mode", "click_only")`，实测与 `_build_user_token_histories_with_weights(..., sampling_mode="multi_objective")[0]` 逐用户完全一致。
3. **W2（`resolve_user_feat_dim` 开关优先级与越界截断）**：
   - 实测 `resolve_user_feat_dim({"use_user_features": False, "user_feat_dim": 16}, uf_16) == 0`；
   - 实测 `resolve_user_feat_dim({"use_user_features": True, "user_feat_dim": 32}, uf_16) == 16`。

---

### 2.2 Track 3：`eval_shift/` 与 `scripts/run_shift_recovery.py` 独立审计

1. **严格只读封装 `eval_locked/`**：
   - `git diff v0.1-p0 -- eval_locked/` 为空；`eval_shift/shifted_simulator.py` 仅引用冻结 `MultiTaskPLEUserSimulator` 执行 `@torch.no_grad()` 前向推理，实测调用 `run_shifted_ab` 与 `ShiftedRewardScorer` 前后仿真器全部 `state_dict` 张量逐位相等（0 修改）。
   - 无漂移基线 `run_shifted_ab(..., scenario="none")` 与 `eval_locked.user_simulator.run_simulated_ab` 在同一批推荐列表上的五项指标（`composite_utility`, `sim_watch_time`, `sim_ecpm`, `hate_rate`, `ad_ratio`）偏差均 `< 1e-4`。
2. **3 种漂移数学单调性与 Head/Mid/Tail 分层**：
   - **分层切分**：80 物品按 `train_interactions.csv` 曝光频次确定性切分为 `Head=16 (20%)`、`Mid=32 (40%)`、`Tail=32 (40%)`，互斥完备。
   - **`fatigue_2x`**：疲劳衰减与连续广告惩罚均加倍，复合效用严格下降（`-1.3302 → -1.8557`），观看时长单调下降。
   - **`hate_spike_1.5x`**：厌恶概率精准放大 `1.5×`（`0.119528 → 0.179292`），护栏收紧为 `max_hate_rate_delta = -0.0002`，稳定触发 `hate_rate_ok=False`。
   - **`longtail_boost`**：施加 `0.7× Head / 1.0× Mid / 1.6× Tail` 权重后，纯 Head 列表效用严格下降（`0.3231 → -1.3360`），纯 Tail 列表效用严格上升（`-0.5332 → +1.6250`）。
3. **合成自恢复冒烟与安全清理**：
   - `EVOLVED_SHIFT_STRATEGY_CODE` 通过 `CodingAgent.scan_python_ast_security` 严格白名单 AST 校验；`run_shift_recovery_benchmark(rounds=2, smoke=True)` 结束后 `finally` 块完整还原 `posttrain/evolvable_strategy.py`（逐字节一致）。
   - 3 漂移场景在 2 轮在线恢复内均实现正向 Utility 挽回（`fatigue_2x: +0.0409`、`hate_spike_1.5x: +0.0994`、`longtail_boost: +0.3810`，均值 `+0.1737`）。

---

### 2.3 Track 2：4-Hook Gemini 客户端与 L4 配置审计

1. **4-Hook 提示词与动态路径绑定**：
   - `OpenAICompatibleLLMClient.build_system_prompt("full")` 完整声明 `transform_advantages`、`schedule_kl_beta`、`weight_item_advantages`、`update_hate_multiplier` 四钩子签名及 W1 白名单规则，并将 `target_file` 动态替换为 `configs/p2_kuairand_v07_4090.yaml`（不含旧版 `configs/p1_kuairand_8g.yaml` 硬编码）。
2. **Gemini 自动路由与零密钥泄漏**：
   - `provider="auto"` 在仅设置 `GEMINI_API_KEY` 时自动切换至 `https://generativelanguage.googleapis.com/v1beta/openai` 与 `gemini-2.5-flash`；
   - `repr(client)` 及模拟 `URLError`（内含伪造 `AIza...` 与 `sk-...`）均经 `redact_secrets` 脱敏为 `[REDACTED]`；
   - 全仓 `grep -rnE "AIza[0-9A-Za-z_\-]{16,}|sk-[A-Za-z0-9_\-]{16,}"` 扫描结果：**0 命中**。
3. **`configs/p2_kuairand_v07_4090.yaml` 合法性与 L4 显存安全**：
   - 显式配置 `grpo_user_batch_size=8`、`grad_accum_steps=2`、`logprob_batch_size=128`、`grpo_credit_mode="item_level"`、`primal_dual_enabled=True`、`ad_slot_strategy="fatigue_aware"`、`ablation_rounds=8`、`seeds=[42, 1024, 2025]`，产物隔离于 `artifacts/kuairand_v07_p2/`，符合 L4 22.03 GiB 防 OOM 规范。

---

## 3. 终审签核

- **Blocker**：**0**
- **新增 Warning**：**0**
- **终审结论**：**`PASS`** —— `xiafan/算法实现` @ `240c0f7` 完整达成 v0.7 Track 1（含 B1/W1/W2 修复）、Track 2 与 Track 3 全部工程与算法严谨性门禁，批准交由线上执行 Colab L4 正式跑批与结果归档。
