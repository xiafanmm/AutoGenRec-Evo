# AutoGenRec-Evo v1.0 Wave 1 独立算法测评与严谨性审计报告（`9342c37`）

- **被测对象**：`xiafan/算法实现` @ `9342c37`（v1.0 Wave 1：Pillar B1 Rec-Test-Time Scaling + Pillar A 2D MAP-Elites + `eval_shift` float64 边界修复，已 fast-forward 合并至 `xiafan/算法测评`）
- **测评范围**：
  - **门禁基线**：`eval_locked/` 不可变锚点与 SHA256 清单 + 全量 69 项单元测试
  - **Pillar B1 (`models/tts/`, `scripts/run_tts_scaling.py`)**：Slate Process Verifier 零测试集泄漏（含测试集标签扰动零影响验证）、Best-of-N Trie 与广告护栏合规性、推理期缩放曲线与 `Blind Judge B` 一致性
  - **Pillar A (`agent_harness/map_elites.py`, `agent_harness/roles.py`, `scripts/run_map_elites.py`)**：代码级交叉/变异 W1 严格 AST 白名单沙箱对抗红队测试、2D Hypervolume 与 `TailCov@10` 数学精确性
  - **`eval_shift/shifted_simulator.py`**：`float64` 精度与 `1e-6` 边界容差修复闭环验证
- **测评环境**：macOS / Python 3.13.13 / `uv` + CPU
- **最终签核**：**`FAIL`**（**2 Blocker，4 Warning** —— `eval_locked/` 零改动、69/69 单测全绿、Pillar B1 零测试标签泄漏（权重误差 `0.000e+00`）、Pillar A 2D Hypervolume/TailCov@10 数学精确、`eval_shift` float64 修复彻底闭环；但发现 **B1（W1 AST 沙箱存在 9 类对抗绕过，已构造读取 `eval_locked/manifest.sha256.json` 的 RCE PoC 通过校验）** 与 **B2（Pillar B1 `eff_tau = min(tau_hate, ph[0])` 导致 40%~83% 高基础厌恶用户退化为纯 `argmin(ph)` 而忽略效用、在多规模/多种子测试上引发 Best-of-N 负缩放与护栏失守）**，需修复并复验后再放行 Colab L4 正式跑批）

---

## 1. 全量门禁与专项核查汇总

| 检查项 | 执行命令 / 审计方法 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| 代码同步 | `git merge 9342c37 --no-edit` | Fast-forward（`90a1f46..9342c37`，无冲突） | **PASS** |
| `eval_locked/` 完整性 | `git diff v0.1-p0 -- eval_locked/` + `eval_locked.verify_harness --verify` | **0 行差异**；SHA256 清单与 `v0.1-p0` Git 锚点双通过 | **PASS** |
| 单元测试全集 | `uv run pytest -v` | **69/69 PASSED**（33.61s，含 `tests/test_v10_b1_a.py` 6 项） | **PASS** |
| Pillar B1 零测试泄漏 | `pd.read_csv` OS 级探针 + `test`/`rand_ope` 剧烈扰动反事实复训 | 仅读 `train/val/rand_cal/items`；扰动前后 Verifier 权重**逐位相等（`max_diff=0.000e+00`）**，`(lambda_tts, tau_hate)` 严格一致 | **PASS** |
| Pillar B1 Trie 与广告护栏 | 正常 SFT（`N=16, 20u, 319 slates`）+ 8× 尖锐策略压测 | `trie/dup/len/ad_ratio/consec_ad` 违约均为 **`0`**；8× 尖锐策略保留 `11~15/16` 合法候选（附 **W3**） | **PASS** |
| Pillar B1 缩放曲线与 Blind B | 80u 多种子（`42/100/2025`）+ 120u 40 eval users（`N=1..16`） | **触发 B2**：40%~83% 用户命中 `hate_fallback` 纯最小化厌恶；`seed=100` `rho=0.0` 且 `N≥4` 护栏 FAIL；120u 上 `VerU`/`U` 随 `N` 倒退（`18.95→17.80`） | **FAIL** |
| Pillar A W1 AST 沙箱红队 | 18 组对抗载荷（`torch.os`, `typing.sys`, `gi_frame`, `tb_frame`, `torch.save/hub` 等）+ 直接调用 `Runner` 审计 | **触发 B1**：9 组高级绕过载荷**全数穿透** `scan_python_ast_security` 与 `validate_strategy_code`；RCE PoC 成功在沙箱内读取 `eval_locked/manifest.sha256.json`（另附 **W1**） | **FAIL** |
| Pillar A 2D HV & `TailCov@10` | 独立坐标压缩 2D 网格并集（50 随机 + 6 边界）+ 手算分层核验 | 2D Hypervolume 最大绝对误差 **`0.00e+00`**；`TailCov@10` 精确无误（附 **W2** `mean_watch_time` 传参错位） | **PASS** |
| `eval_shift` float64 边界修复 | 9 组精确边界（含 `U=2000, 0.20/0.10`）+ 越界 `0.2001/0.0999` + `none` 等价性 | 9/9 精确边界 PASS 且 `ad_viol` 惩罚差 `0.0`；越界全部 FAIL；与 `eval_locked.run_simulated_ab` 5 指标差 **`0.0`** | **PASS** |

---

## 2. Blocker 与 Warning 清单

### Blocker（阻断放行 Colab L4）

#### `B1`（高危安全）：Pillar A W1 AST 白名单沙箱存在 9 类对抗绕过，允许任意 OS 执行与读取 `eval_locked/`
- **位置**：`agent_harness/roles.py:37-115, 282-332`（`CodingAgent.scan_python_ast_security`）及 `agent_harness/map_elites.py:546-594`（`StructuredCodeMutator.validate_strategy_code`）。
- **实测证据**：
  1. 虽然 `import os`、`from subprocess import ...`、`eval()`、`getattr()` 与 `.__class__.__bases__[0].__subclasses__()` 被正确拦截，但以下 **9 组对抗载荷全部绕过静态 AST 扫描与子进程冒烟校验（`ast_ok=True, full_ok=True`）**：
     - **白名单模块二次导出绕过**：`torch` 内部直接导出了 `os`/`sys` 句柄，`typing` 导出了 `sys` 句柄。由于 `scan_python_ast_security` 对 `ast.Attribute` 仅检查 `FORBIDDEN_DUNDER_ATTRS` 与 `FORBIDDEN_CALL_NAMES`（未检查 `FORBIDDEN_IMPORT_ROOTS` 及危险 I/O 属性），以下均畅通无阻：
       - `import torch; _ = torch.os.getcwd()`（可任意调用 `torch.os.system(...)`）
       - `import torch; _ = list(torch.sys.modules.keys())`
       - `import typing; _ = typing.sys.modules['os'].getcwd()`
       - `torch.save` / `torch.load` / `torch.hub`（任意文件读写、反序列化 RCE、网络下载）
     - **零 import 栈帧内置函数逃逸**：`FORBIDDEN_DUNDER_ATTRS` 缺失帧/回溯/MRO 属性，导致无需任何危险 import 即可还原完整 `__builtins__`：
       - `g = (x for x in (1,)); _ = g.gi_frame.f_builtins['open']`
       - `try: 1/0\nexcept Exception as e: _ = e.__traceback__.tb_frame.f_builtins['open']`
       - `int.__mro__`
     - **字符串拼接绕过 `eval_locked` 字面量检测 + 实测 RCE PoC**：
       - 构造载荷结合 `typing.sys.modules['os']`、`(x for x in (1,)).gi_frame.f_builtins['op'+'en']` 与 `'eval_' + 'locked/manifest.sha256.json'`，调用 `StructuredCodeMutator().validate_strategy_code(rce_poc)` 返回 **`(True, [])`**，并在子进程冒烟阶段实际读取了 `eval_locked/manifest.sha256.json` 内容。
- **风险说明**：Pillar A 接入了真实 LLM 代码生成（`_try_llm_offspring`），且验证通过后的代码不仅在子进程执行，还会在主进程 `importlib.reload(evolvable_strategy)` 执行；当前沙箱在面对对抗提示或越界代码时无法守住 W1 隔离边界。
- **修复建议**：
  1. 在 `CodingAgent.scan_python_ast_security` 中：
     - 禁止所有 `ast.Attribute` 访问以下属性：所有以 `_` 开头的 dunder/私有属性（如 `__*__`, `_C` 等），全部栈帧/协程/回溯属性（`gi_frame`, `cr_frame`, `ag_frame`, `tb_frame`, `f_builtins`, `f_globals`, `f_locals`, `f_back`, `f_code`, `gi_code`, `cr_code`），全部 `FORBIDDEN_IMPORT_ROOTS` 同名属性（`os`, `sys`, `subprocess`, `builtins`, `io`, `pathlib`, `shutil`, `ctypes`, `pickle`, `importlib`, `socket`, `urllib`, `http`, `requests`, `tempfile`, `glob`, `signal`, `threading`, `multiprocessing`），以及危险模块/IO/执行属性（`modules`, `system`, `popen`, `spawn`, `save`, `load`, `hub`, `serialization`, `jit`, `package`, `deploy`, `distributed`, `compiler`, `utils`, `cuda_load`）；
     - 禁止裸 `import typing`（仅允许 `from typing import ...` 白名单类型注解符号），避免通过 `typing.sys` 暴露 `sys`；
  2. 在 `tests/test_v10_b1_a.py` 中补充上述 9 类绕过载荷的红队回归单测，确保 100% 拦截。

#### `B2`（高危算法缺陷）：Pillar B1 `eff_tau = min(tau_hate, ph[0])` 叠加 `hate_fallback` 导致高基础厌恶用户完全丢弃效用打分，引发 Best-of-N 负缩放
- **位置**：`models/tts/search.py:337-349`（`score_and_select_best_slate`）及 `models/tts/verifier.py:456-459`（`_calibrate_guardrail_params`）。
- **根因分析**：
  1. `_calibrate_guardrail_params` 在 `val` 上将全局标量 `tau_hate` 标定在全体用户锚点厌恶率的**中位数附近**（`med_h * {0.80..1.05}`）。
  2. 推理期 `score_and_select_best_slate` 对每个用户执行 `eff_tau = min(float(tau_hate), float(ph[anchor_index]))`，并在 `np.all(ph > eff_tau + 1e-6)` 时直接执行 `best_local = int(np.argmin(ph))`（`hate_fallback`）。
  3. 对任何固有基础厌恶率高于全局中位数 `tau_hate` 的用户（约占全体用户的 **40%~83%**），其全部 $N$ 条候选页的预测厌恶率均大于 `eff_tau`，导致 Best-of-N **彻底丢弃 `pred_u`（效用预测）**，退化为“无视效用的纯最小厌恶搜索”；当效用与厌恶存在正相关（如高时长/高 eCPM 略带更高厌恶风险）时，$N$ 越大反而选出效用越差的页！
  4. 此外，`_calibrate_guardrail_params`（`verifier.py:456-459`）并未包含 `if np.all(ph > eff_tau): argmin(ph)` 回退分支，导致 `val` 标定与推理决策规则不一致。
- **实测证据**：
  1. **默认冒烟（`80u, 24 eval users`）多种子测试（`N = 1, 4, 8, 16`）**：

| Seed | `tau_hate` / `lambda_tts` | Primary Utility (`N=1,4,8,16`) | Blind Judge B Utility | Verifier `VerU` | `hate_fallbacks` (`/24`) | Guardrails (`N=1,4,8,16`) | Spearman $\rho$ |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| `42` | `0.0498` / `10.0` | `[9.994, 10.934, 11.606, 11.241]` | `[11.691, 13.385, 14.541, 13.641]` | `[10.804, 11.964, 12.766, 12.236]` | **`[20, 20, 18, 19]` (75%~83%)** | `[T, T, T, T]` | `1.00` |
| `100` | `0.0583` / `100.0` | `[15.181, 15.540, 15.466, 15.026]` | `[11.441, 13.344, 14.578, 14.257]` | `[14.226, 15.056, 15.853, 15.748]` | `[12, 5, 5, 5]` | **`[T, F, F, F]`** | **`0.00`** |
| `2025` | `0.0700` / `50.0` | `[8.704, 9.860, 11.373, 10.657]` | `[8.850, 9.783, 11.022, 10.222]` | `[10.568, 11.823, 12.702, 12.954]` | `[10, 5, 2, 2]` | `[T, T, T, T]` | `1.00` |

  2. **中等规模对照及反事实根因验证（`120u, 160 items, 40 eval users`, `N = 1, 4, 8, 16`）**：

| 决策阈值方案 | `N=1` (U / VerU / Hate / FB) | `N=4` (U / VerU / Hate / FB) | `N=8` (U / VerU / Hate / FB) | `N=16` (U / VerU / Hate / FB) | 护栏通过 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **当前实现 `min(tau_hate, ph[0])`** | `18.945 / 18.028 / 0.0412 / 16` | `18.457 / 17.704 / 0.0344 / 13` | **`17.797 / 17.498 / 0.0415(F) / 11`** | `17.929 / 17.551 / 0.0368 / 12` | `3/4` |
| **反事实对照 `eff_tau = ph[0]`（单用户锚点）** | `18.945 / 18.566 / 0.0412 / 0` | **`19.060 / 18.930 / 0.0353 / 0`** | `18.906 / 19.005 / 0.0374 / 0` | `18.810 / 19.091 / 0.0319 / 0` | **`4/4`** |

  - 可见：当前实现下甚至连 **Verifier 自身的 `VerU` 都随 `N` 单调下滑（`18.028 → 17.498`）**、主 Utility 净跌 `-1.15`；而改为单用户锚点阈值 `eff_tau = ph[0]` 后，`hate_fallbacks` 归零（`0/40`），`VerU` 恢复严格单调递增（`18.566 → 18.930 → 19.005 → 19.091`），`BlindU` 提升 `+0.77 ~ +0.95`，且 `4/4` 护栏全过。
- **修复建议**：
  1. 当 `anchor_index is not None`（默认包含 `N=1` 贪心锚点）时，使用**用户级锚点预算** `eff_tau = float(ph[anchor_index]) * tau_ratio`（在 `val` 上校准无量纲乘子 `tau_ratio ∈ [0.90, 1.02]` 与 `lambda_tts`，而非用全局中位数 `tau_hate` 截断高基础厌恶用户）；仅当 `anchor_index is None` 时回退到全局 `tau_hate`；
  2. 使 `_calibrate_guardrail_params` 与 `score_and_select_best_slate` 共用完全一致的决策与回退逻辑；
  3. 建议在 `run_tts_scaling.py` 中对各 `N` 采用嵌套前缀候选池（一次采样 `max(N)` 切片 `[:N]` 或固定每流种子），消除非嵌套抽样导致的 `N=16 < N=8` 随机回撤。

---

### Warning（建议同步修复）

| 编号 | 精确位置 | 问题描述与实测证据 | 建议修复方向 |
| :---: | :--- | :--- | :--- |
| **W1** | `agent_harness/map_elites.py:688-710, 760-795` | `MAPElitesEvolutionRunner._build_seed_proposals` 与 `run_single_chain_baseline` 未调用 `self.mutator.validate_strategy_code`；实测直接向 `Runner` 注入含 `os.system` 的恶意 `base_code` 时，种子与单链个体直接送入 `eval_fn`（`scripts/run_map_elites.py` 虽在 `evaluate_genome` 中通过 `CodingAgent` 二次兜底，但直接调用类接口无防护） | 在 `_eval_to_genome` 入口统一强制校验 `self.mutator.validate_strategy_code(code)`，未通过直接拒绝 |
| **W2** | `scripts/run_map_elites.py:168` | `_eval_recs_with_tail` 调用 `compute_tiered_metrics(slates, item_utils, item_utils, item_hates, item_tiers)`，误将 `item_utils` 重复作为 `item_plays` 传入；实测 `sft_anchor.tiered_metrics.head` 中 `mean_utility == mean_watch_time == 2.132655`（真实整页 `watch_time = 171.70`）。不影响 `TailCov@10` 与主 Utility，但污染分层时长统计 | 改用 `ShiftedRewardScorer(..., scenario="none").score_slates_detailed` 获取真实 `eff_play` 后传入 `compute_tiered_metrics` |
| **W3** | `models/tts/search.py:245-252, 95` | 1) `anchor_slate` 仅检查 `len(anchor_slate) == top_k` 而未调用 `is_slate_structurally_valid`；若极端配置下 `anchor_slate` 在 `score_and_select_best_slate` 中被过滤，`anchor_index=0` 将静默错位到随机候选；2) `oversample = max(K+4, 1.5*K)` 在 `8×` 尖锐策略下保留 `11~15/16` 候选，若真实 GRPO 策略更尖锐可能出现候选池缩水 | `anchor_slate` 入池前显式校验结构合法性；仅当锚点合法且留存在首项时传 `anchor_index=0`；尖锐策略下可适当提高 `oversample` 或补采至 `N` |
| **W4** | `scripts/run_tts_scaling.py:310` & `scripts/run_map_elites.py:409` | 有效对比点 `< 2` 时 `spearman_rho` 默认填 `1.0` 而非 `None`，易在单点退化场景下掩盖不可计算状态 | 改为 `< 2` 点时返回 `None`（Markdown 渲染为 `N/A`） |

---

## 3. 已通过专项审计的详细实测证据

### 3.1 Pillar B1 零测试集泄漏与 Trie/护栏合规性（`PASS`）
1. **静态与 OS 级文件读取审计**：
   - `models/tts/verifier.py` 与 `models/tts/search.py` 全文零引用 `eval_locked` 与 `eval_judge_b`。
   - 对 `pd.read_csv` 挂钩拦截 `VerifierTrainer.train` 全程文件读取，实测仅打开 `['train_interactions.csv', 'val_interactions.csv', 'rand_cal_interactions.csv', 'items.csv']`，`FORBIDDEN_VERIFIER_FILES` 命中集为空 `set()`。
2. **测试集剧烈扰动零影响验证**：
   - 复制完整数据集至 `run_a` / `run_b`，在 `run_b` 中将 `test_interactions.csv`、`rand_ope_interactions.csv`、`rand_eval_interactions.csv` 的 `click` 取反、`play_time × 100 + 50`、`hate = 1`、`ecpm_proxy = 999`、`item_id` 偏移 `+17 mod N`，同种子训练 `SlateProcessVerifier` 后逐张量比对：
   - **全部参数 `torch.equal` 为 `True`（`max abs diff = 0.000e+00`）**，`lambda_tts = 50.0`、`tau_hate = 0.079164`、`best_val_loss = 4.17772` 完全逐位一致。
3. **Trie 与广告硬护栏压测**：
   - 在 `N=16, 20 users` 共 `319` 条候选页上逐条核验：`trie_violations = 0`、`dup_violations = 0`、`len_violations = 0`、`ad_ratio_violations = 0`、`consec_ad_violations = 0`。

### 3.2 Pillar A 2D Hypervolume 与 `TailCov@10` 精确性（`PASS`）
1. **2D Hypervolume 独立暴力对账**：
   - 使用不依赖 Pareto 预排序的独立坐标压缩 2D 网格并集算法，在 **50 组随机种群**（含混合不可行解、负参考点、非零 `ref_tc`）及 **6 组对抗边界**（相同 Utility 不同 TailCov、相同 TailCov 不同 Utility、完全重复点、同格室多 Pareto 点、全低于参考点、压在参考点边界）上交叉验证 `MAPElitesArchive.compute_hypervolume`：**56/56 精确吻合，最大绝对误差 `0.00e+00`**。
2. **`TailCov@10` 与端到端冒烟验证**：
   - 构造 10 物品人工训练集（含 2 个零曝光冷门物品）手算校验 `compute_item_exposure_tiers`（`Head=2 / Mid=4 / Tail=4`）与 `compute_tiered_metrics`：`tail_coverage_at_k = 0.5`（`{6, 8} / {6, 7, 8, 9}`）、`exposure_share = 0.3`，精确无误。
   - `run_map_elites_benchmark(..., budget=6, use_llm=False, smoke=True)` 零 API 闭环跑通：`HV` 由单链 `0.7443` 提升至 MAP-Elites **`1.0433`（`+40.2%`）**，`MaxTailCov@10` 由 `0.10` 提升至 **`0.15`**，Pareto 前沿 `Blind Judge B` 秩相关 $\rho = 1.0$。

### 3.3 `eval_shift/shifted_simulator.py` float64 精度边界修复闭环（`PASS`）
1. **精确边界与越界压测**：
   - 测试 9 组精确边界组合（`K=10, n_ads=2` @ `U ∈ {1, 17, 2000}`；`K=10, n_ads=1` @ `U ∈ {1, 2000}`；`K=5/1`、`K=15/3`、`K=20/4`、`K=20/2`）：**9/9 全部 `ad_ratio_ok = True`**，且 `ShiftedRewardScorer` 在 `ad_ratio_penalty = 1000.0` 下边界惩罚严格为 **`0.0`**。
   - 测试轻微越界样本（`U=1000, K=10` 下 `2001/10000 = 0.2001` 与 `999/10000 = 0.0999`）：均精确判定 **`ad_ratio_ok = False`**。
2. **与 `eval_locked` 无漂移精确等价**：
   - 在 50 用户、精确 `0.20` 广告占比下对比 `run_shifted_ab(..., scenario="none")` 与 `eval_locked.user_simulator.run_simulated_ab`：`composite_utility / sim_watch_time / sim_ecpm / hate_rate / ad_ratio` 五项指标差异均为 **`0.0`**，`hate_rate_ok = True`（`delta = 0.0`）。

---

## 4. 终审结论与放行条件

- **终审签核**：**`FAIL`**（暂缓放行至 Colab L4 正式跑批）。
- **必须满足的放行条件**：
  1. **修复 `B1`**：加固 `CodingAgent.scan_python_ast_security` 拦截 `torch.os`/`torch.sys`/`typing.sys`/`gi_frame.f_builtins`/`tb_frame.f_builtins`/`torch.save|load|hub` 等 9 类绕过载荷，并在 `tests/test_v10_b1_a.py` 增加对应对抗红队单测；
  2. **修复 `B2`**：修正 `models/tts/search.py` 与 `models/tts/verifier.py` 的 `eff_tau` 锚点阈值与标定一致性，消除高基础厌恶用户的全局中位数截断与纯 `argmin(ph)` 退化，复测确认多规模/多种子下 `VerU` 与主/盲效用稳定正向缩放；
  3. **建议同步修复 `W1`–`W4`**（尤其 `W1` Runner 入口校验与 `W2` `mean_watch_time` 传参错位）。
