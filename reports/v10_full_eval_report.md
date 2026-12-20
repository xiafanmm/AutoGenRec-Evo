# AutoGenRec-Evo v1.0 全四柱终审独立算法测评报告（`1e0c32d`）

- **被测对象**：`xiafan/算法实现` @ `1e0c32d`（含 Wave 1 全部 B1/B2 与 W1–W4 修复 + Wave 2 Pillar C 5-Turn Session RL 与 Pillar D Multi-Scale Scaling Law，已合并至 `xiafan/算法测评`）
- **测评环境**：macOS / Python 3.13.13 / `uv` + CPU
- **最终签核**：**`PASS`**（**0 Blocker，3 项低优先级非阻断建议 W5–W7**；Wave 1 B1/B2 与 W1–W4 全部闭合，Pillar B1/A/C/D 四柱零泄漏、数学精确性与护栏门禁全数通过，**批准放行 Colab L4/A100 正式跑批**）

---

## 1. 全量门禁与四柱复现汇总

| 检查项 | 执行命令 / 审计方法 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| 代码合并 | `git merge 1e0c32d --no-edit` | `ort` 合并无冲突（15 文件变更，含 `f07a154` + `1e0c32d`） | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `verify_harness --verify` | **0 行差异**；SHA256 清单与 `v0.1-p0` Git 锚点双通过 | **PASS** |
| 全量单元测试 | `uv run pytest -v` | **75/75 PASSED**（48.40s，含 `test_v10_b1_a.py` + `test_v10_c_d.py`） | **PASS** |
| Wave 1 **B1 & W1** 复验 | 9 类对抗逃逸载荷 + RCE PoC + `Runner` 入口恶意代码测试 | **9/9 绕过载荷 100% 拦截**；`Runner` 入口拒绝恶意 `base_code`（附 **W5**） | **PASS** |
| Wave 1 **B2 & W2–W4** 复验 | 120u 压测 + 3-Seed 冒烟 + W2/W3/W4 专项校验 | 120u `fb=0/40`、**4/4 护栏 PASS**、`VerU` 严格单调；3-Seed `rho=1.0`；W2/W3/W4 闭环 | **PASS** |
| Pillar C (`eval_multiturn/`) | 只读仿真器 + 5-Turn 单调性 + GRPO 梯度 + 测试集扰动零影响 | 仿真器逐位不变；广告/厌恶/时长单调性成立；测试集扰动权重误差 **`0.000e+00`**（附 **W6/W7**） | **PASS** |
| Pillar D (`run_scaling_law.py`) | 90% 尾部破坏子集反事实 + 参数量核验 + Power-Law 压力测试 | 10% 子集逐位零泄漏；`3.96M/19.41M/44.69M` 精确吻合；拟合 `R^2=0.9998` | **PASS** |

---

## 2. Wave 1 B1/B2 与 W1–W4 闭环复验

### 2.1 `B1`（W1 AST 沙箱加固）与 `W1`（Runner 入口防护）
- **B1 复验**：`agent_harness/roles.py` 收缩 `ALLOWED_BARE_IMPORTS = {"math", "torch"}`（禁裸 `import typing`），禁用全部 `_` 前缀属性、栈帧属性（`gi_frame/tb_frame/f_builtins` 等）及 `FORBIDDEN_IO_EXEC_ATTRS`（`os/sys/save/load/hub/modules` 等）。复测初审全部 **9 类逃逸载荷**（`torch.os`、`torch.sys`、`typing.sys`、`torch.save/load`、`torch.hub`、`gi_frame.f_builtins`、`tb_frame.f_builtins`、`__mro__`、`eval_locked` RCE PoC）及 `from torch import os` / `from typing import sys`，结果均为 **`ast_ok=False, full_ok=False`（100% 拦截）**。
- **W1 复验**：`MAPElitesEvolutionRunner._eval_to_genome` 已前置校验配置键与 `validate_strategy_code`，恶意 `base_code` 直接返回 `CODE_PATCH_REJECTED`（不触发 `eval_fn`）。

### 2.2 `B2`（Pillar B1 单调缩放修复）与 `W2–W4`
- **B2 复验**：`select_best_candidate_index` 统一 `val` 标定与推理决策，采用用户级锚点预算 `pred_h[anchor] * tau_ratio` + 软约束 Lagrangian 回退，并配合 `decode_nested_scaling_curve` 嵌套候选池：
  - **120u（40 eval users）压测**（`tau_ratio=1.0, lam=20.0`）：

| N | Primary Utility | Blind Utility | Verifier `VerU` | HateRate (`ok`) | AdRatio | `hate_fallbacks` |
|---:|---:|---:|---:|:---:|---:|---:|
| `1` | `18.9451` | `17.5597` | `18.6848` | `0.04118 (True)` | `0.200` | `0 / 40` |
| `4` | **`19.3299`** | **`18.8042`** | `19.0367` | `0.03230 (True)` | `0.200` | `0 / 40` |
| `8` | `19.0436` | `18.6519` | `19.0571` | `0.03206 (True)` | `0.198` | `0 / 40` |
| `16` | `18.6172` | `18.1966` | **`19.1939`** | `0.03226 (True)` | `0.200` | `0 / 40` |

  - **3-Seed 冒烟（`N=1,4,8,16`）**：三组种子主效用、`VerU` 与 `BlindU` 均严格单调递增且 **`Spearman rho = 1.0000`（3/3）**（`seed=42: 9.994→12.758, fb=0, 4/4 PASS`；`seed=100: 15.181→15.787, fb=0`；`seed=2025: 8.704→11.697, 4/4 PASS`）。
- **W2–W4 复验**：`run_map_elites.py` 改用 `ShiftedRewardScorer.score_slates_detailed` 传入真实 `eff_play`（实测 SFT head `mean_utility=2.1327` vs `mean_watch_time=20.8064`）；`anchor_slate` 经 `is_slate_structurally_valid` 校验并追踪 `retained_anchor`；单点扫描 `spearman_rho` 返回 `None`。

---

## 3. Wave 2 独立深度审计（Pillar C & Pillar D）

### 3.1 Pillar C：`eval_multiturn/` 与 `scripts/run_multiturn_rl.py`
1. **严格只读封装 `eval_locked/`**：调用 `evaluate_policy_fn` 与 `HorizonAwareGRPOTrainer.train` 前后，冻结 PLE 仿真器全参数张量逐位相等（`torch.equal = True`）；`MultiTurnSessionEnv` 无缝支持切换 `Blind Judge B`。
2. **5-Turn 留存与退出概率单调性**（`SessionSpec.sha256_hash` 锁定 64 位哈希）：
   - 广告负荷扫描（`0, 1, 2, 3 ads/turn`）：`Ret_5` 严格下降 `[0.5527, 0.1641, 0.0006, 0.0]`，`AvgLen` 严格下降 `[3.893, 2.924, 1.803, 1.377]`，首轮 `p_exit` 严格上升 `[0.1034, 0.1666, 0.3701, 0.6391]`；
   - 厌恶率扫描（`0.01→0.10`）：`Ret_5` 严格下降 `[0.2412, 0.0175, 0.0001]`；观看时长扫描（`5→25`）：`Ret_5` 严格上升 `[0.0906, 0.1481, 0.2957]`；重复曝光 `0.3×` 衰减生效。
3. **Horizon-Aware GRPO 梯度与零测试泄漏**：`policy` 与 `adapter.quota_head` 均获有限非零梯度（`grad_norm=0.1614`）并正确更新；剧烈破坏 `test_interactions.csv` 与 `rand_ope_interactions.csv` 后重训，`policy` 与 `adapter` 权重**逐位完全一致（`0.000e+00`）**。

### 3.2 Pillar D：`scripts/run_scaling_law.py`
1. **子集统计零泄漏反事实核验**：将 `train_df` 后 90% 交互的 `user_id`/`item_id` 全部篡改后调用 `build_leakfree_train_subset(..., frac=0.10)`，得到的 `sub_user_features`、`sub_item_features`、`cold_users`、`item_tiers` 与未篡改版本**逐位完全相等（`True`）**。
2. **精确参数量核验**（`vocab=1036, max_seq_len=320, user_feat_dim=16`）：
   - `small`：`3,958,272`（**`3.96M`**）｜`base`：`19,408,128`（**`19.41M`**）｜`large`：`44,689,408`（**`44.69M`**），与方案完全一致。
3. **Power-Law 拟合数值可靠性**：精确 3×3 网格拟合 **`R^2 = 0.999840`**（反代公式最大误差 `8.76e-06`）；加噪 3×3 `R^2 = 0.9954`；常量序列 `R^2 = 1.0000`；10% Large 过拟合压力点 `R^2 = 0.9208`；Zenodo 探针离线优雅降级为 `kuairand_pure_3x3`。

---

## 4. 非阻断建议（Warning）与终审签核

| 编号 | 位置 | 观察与建议（不阻塞 Colab 跑批，可随后续迭代清理） |
| :---: | :--- | :--- |
| **W5** | `agent_harness/roles.py:124-156` | `torch.inspect`/`torch.platform`/`typing.functools` 仍为未列黑名单的非下划线模块属性（因 `_` 属性与 `f_builtins/os/sys` 均已封死，无法构成 RCE）；建议顺手将 `inspect/platform/textwrap/warnings/functools/types/collections` 加入 `FORBIDDEN_IO_EXEC_ATTRS` |
| **W6** | `eval_multiturn/horizon_grpo.py:62-64` | `HorizonSessionAdapter.state_bias_proj` 为零初始化且未在 forward 中调用（死参数），当前会话状态仅经 `quota_head` 与历史漂移生效；建议清理或正式接入首 token 偏置 |
| **W7** | `scripts/run_multiturn_rl.py:321` | 多 seed 运行时 `results_by_sys["Horizon_Aware_GRPO"]` 仅取 `horizon_seed_res[-1]`（末 seed）；在 Colab L4 跑 `3 seeds` 时建议汇总均值 ± 标准差入表 |

- **终审结论**：**`PASS`**（0 Blocker）—— 批准 `xiafan/算法实现` @ `1e0c32d` 进入 Colab L4/A100 全四柱正式实验跑批。
