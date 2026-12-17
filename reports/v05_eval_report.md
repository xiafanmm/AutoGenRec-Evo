# AutoGenRec-Evo v0.5 独立算法测评与安全对抗审计报告

- **被测对象**：`xiafan/算法实现` @ `9c8d087`（已 fast-forward 同步至 `xiafan/算法测评`）
- **测评环境**：macOS / Python 3.13.13 / `uv` + MPS / `configs/p2_smoke.yaml`
- **最终签核**：**`PASS`**（0 Blocker，3 Warning；核心功能、安全拦截与独立复现均达标）

---

## 1. 独立复现汇总

| 检查项 | 执行命令 / 条件 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `verify_harness` | 0 行差异；本地 SHA256 与 `v0.1-p0` Git 锚点双通过 | **PASS** |
| 单元测试全集 | `uv sync && uv run pytest -v` | **35/35 PASSED**（6.40s，含 4 项 v0.5 专项测试） | **PASS** |
| v0.5 端到端 Smoke | `bash scripts/run_v05_smoke.sh`（2-seed `42,1024`, 3 rounds） | 全 5 阶段退出码 0（2m9s）；`posttrain/evolvable_strategy.py` 无残留 | **PASS** |
| Code-Level 进化生效 | A3 轨迹 `code_patch_applied` 核查 | 2/2 seed 在 R1 真实生效并 `KEEP`（`diff_len=1500`） | **PASS** |
| 同预算配对统计 | `fair_round=3`；2-seed 配对差值 | `a3_vs_a0`: `-0.0944±0.0944`；`a3_vs_a1/a2`: `+0.0353±0.0353` | **PASS** |
| Blind Judge B 交叉检验 | `DCNv2-CrossNet+ResGLU`（8 系统，seed=819） | **Spearman $\rho = 0.7831$**；`isolated_from_rl=true` | **PASS** |

> 注：Smoke 模式在合成小数据 + MockLLM 下运行 3 轮，重点验证工程链路与统计口径；模型绝对收益以真实 KuaiRand-Pure GPU 跑批为准。

---

## 2. 专项深度审计结论

### 2.1 Code-Level AST 安全沙箱对抗测试（`agent_harness/roles.py`）
- **必测 13 项对抗用例 100% 拦截且零残留回滚**：
  - 静态 AST/白名单拦截（8/8）：`import os`、`__import__('os')`、`open()`、`eval()`、`from eval_locked import ...`、字符串 `'eval_locked/...'`、`SyntaxError`、越权修改 `eval_locked/user_simulator.py`。
  - 子进程接口冒烟拦截（5/5）：返回 `NaN`、`Inf`、错误 shape (`a[:2]`)、非 Tensor 类型、负 `kl_beta`，以及额外红队测试 `.__subclasses__()` 与死循环超时（`smoke_timeout`），全部触发 `CODE_PATCH_REJECTED` 并将 `posttrain/evolvable_strategy.py` 原样恢复。
- **红队逃逸发现（见 W1）**：`scan_python_ast_security` 采用导入**黑名单**（`FORBIDDEN_IMPORT_ROOTS`），导致 `import posix`、`import _io`、`import linecache` 及字符串拼接 `'eval_' + 'locked'` 可通过静态扫描。虽有 `eval_locked` 前后置 SHA256 + Git 锚点兜底防篡改，但仍建议改为严格导入白名单。

### 2.2 独立盲评裁判 B 防泄漏与独立性（`eval_judge_b/blind_judge.py`）
- **架构确属异构**：主模拟器为 Multi-Task PLE（共享/任务专属 `_ExpertMLP` + Softmax Gate）；裁判 B 为 `DCNv2-CrossNet+ResGLU`（3 层低秩显式特征交叉 `_CrossNetV2Layer` 并行 2 层 SiLU 门控残差块 `_ResidualGatedBlock`），结构完全解耦。
- **数据严格防泄漏**：`train_blind_judge` 仅读取 `train_interactions.csv` + `rand_cal_interactions.csv` 训练（`val_interactions.csv` 仅记验证 loss），未触碰 `rand_ope` 与 `test`，且采用独立随机偏移种子（`seed + 777`）。
- **零 RL 奖励耦合**：全仓库 `git grep` 确认 `eval_judge_b` 未被 `posttrain/`、`models/`、`agent_harness/` 导入，仅在 `scripts/run_p2_ablations.py` 所有训练结束后做 post-hoc 盲评。

### 2.3 同预算 `fair_round` 与多 Seed 统计严谨性（`scripts/run_p2_ablations.py`）
- **切分与配对准确**：自动 `fair_round = min(len(curve))` 覆盖全部现存消融组与种子；独立构造非对称多 Seed 曲线验证 `a3_vs_a0` 的 `fair_round=2` 与 `final` 配对均值/标准差，与手工解析值误差 `< 1e-6`。
- **细节边界（见 W2/W3）**：小样本标准差使用 `ddof=0`，以及全轮次护栏失败时曲线以 `0.0` 占位，需在后续统计展示中留意。

---

## 3. 问题分级（Blocker / Warning）

| 级别 | 编号 | 问题描述与位置 | 建议修复方向 |
| :---: | :---: | :--- | :--- |
| **Blocker** | 无 | 未发现阻断合并或破坏测评公正性的严重缺陷 | — |
| **Warning** | **W1** | `agent_harness/roles.py:43-67` 使用导入黑名单，`import posix`/`_io`/`linecache` 可绕过 AST 扫描（实测 `PASSED_SANDBOX`） | 改为严格白名单 `ALLOWED_IMPORT_ROOTS = {"__future__", "math", "torch", "typing"}` |
| **Warning** | **W2** | `scripts/run_p2_ablations.py:37` 使用 `ddof=0` 总体标准差（2-3 seed 下偏保守），且 `analyze_agent_trajectory:131` 全轮护栏失败时曲线填 `0.0` | 多 seed 报告注明 `ddof=0` 或改为 `ddof=1`；无有效解时记 `None` 避免拉偏均值 |
| **Warning** | **W3** | `run_p2_ablations.py:565-579` 中 Blind Judge B 评估 `final-best` 而非 `fair_round-best` 推荐列表，且与主模拟器共享 `train+rand_cal` 训练集 | 不等轮次实验时注明裁判 B 口径为 final-best（或增加 fair-round 推荐导出） |

---

## 4. 签核结论

- **签核状态**：**`PASS`**
- **结论说明**：AutoGenRec-Evo v0.5（`9c8d087`）在 `eval_locked/` 零篡改前提下完整通过 35/35 单测与 2-seed 端到端 smoke 复现，Code-Level AST 安全沙箱 100% 拦截全部必测恶意与异常载荷并无残留回滚，Blind Judge B 满足架构异构、防泄漏与零 RL 耦合要求，同预算配对统计逻辑正确。建议下一迭代优先收敛 **W1**（AST 导入白名单化）。
