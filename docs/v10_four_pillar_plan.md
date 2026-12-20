# AutoGenRec-Evo v1.0 四大前沿方向统一技术方案

> **代码锚点**：`v0.7.1-triple-track-verified` (`7f50315`) ｜ **v0.7 基线**：`B0 PLE = 21.90`，`v0.7 SFT = 10.46`，`v0.7 GRPO 3-Seed = 32.07 ± 0.44`（`seed=42: 32.47 > Oracle-1 32.32`），`GRPO Oracle-3 = 36.03`；Track 2 真 Gemini 4-Hook KEEP `32.23`；Track 3 漂移挽回 `+21.85` 但 `tail_cov = 0.0`
> **硬红线**：`git diff v0.1-p0 -- eval_locked/` 恒为空，`eval_locked.verify_harness --verify` PASS，原有 **`63/63 pytest`** 全绿；严禁任何环节接触 `test`/`rand_ope` 标签；`Blind Judge B` (`DCNv2-CrossNet+ResGLU`) 仅作事后异构盲审
> **算力结余与预算**：Colab 剩余 **`945.64 CU`**；v1.0 预估实耗 **`~86 CU`**（硬熔断上限 **`120 CU`**，保留 `> 825 CU`）

---

## 一、四柱总览与分波实施顺序

| 柱 | 模块边界（新增/受控改动） | 解决痛点 | 核心验收指标 | 实施波次 | 预估 CU |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Pillar B1 (Rec-TTS)** | `models/tts/` + `scripts/run_tts_scaling.py` | `Oracle-3 (36.03)` vs 单次解码 `32.07` 存在 `~4.0` 分推理落差 | `N=16/32` 达 **`34.0~35.5+`**，Guardrails `3/3`，Blind $\rho \ge 0.95$ | **Wave 1 (P0)** | `~6 CU` (L4) |
| **Pillar A (MAP-Elites)** | `agent_harness/map_elites.py` + `scripts/run_map_elites.py` + `eval_shift` 精度修复 | 单链 Keep/Revert 陷局部最优且 Track 3 `tail_cov=0.0` 头部塌缩 | 打破 `0.0`（`TailCov ≥ 0.05`），2D Hypervolume **`≥ +35%`**，零 API 可闭环 | **Wave 1 (P0)** | `~22 CU` (L4) |
| **Pillar C (Multi-Turn RL)** | `eval_multiturn/` + `scripts/run_multiturn_rl.py` | 单页评估忽略跨页广告疲劳与用户中途流失的 LTV 博弈 | 5-Turn **LTV `≥ +15%`**、留存 `Ret_5 ≥ +8 pp`、均值会话长 `≥ +0.4` | **Wave 2 (P1)** | `~20 CU` (L4) |
| **Pillar D (Scaling Law)** | `scripts/run_scaling_law.py` | 缺少数据规模 $D$ × 模型参数 $N$ × 码本粒度 $C$ 的幂律与冷启动实证 | Power-Law 拟合 **$R^2 \ge 0.90$**；4L Sinkhorn 显著放大冷启动增益 | **Wave 3 (P1)** | `~38 CU` (A100) |

**分波推进策略**：
1. **Wave 1（B1 + A 并行，最高 ROI）**：B1 零重训策略模型、直接复用 `v0.7 GRPO` ckpt 率先冲顶 `34~35.5+`；A 同步搭建 2D 精英档案库与无 API 结构化代码变异，并修复 `eval_shift/shifted_simulator.py` 中 `float32(0.2)` 精度边界（改为 `float64` + `1e-6` 容差），打破 `tail_cov=0.0`。
2. **Wave 2（C 长期留存范式升维）**：完全独立于 `eval_locked/` 构建 5-Turn Session MDP，以 `Horizon-Aware GRPO` 对比短视单页基线，并用 `Blind Judge B` 替换底层环境验证抗 Goodhart。
3. **Wave 3（D 规模定律封顶 + 统一终审）**：优先探测 Zenodo `KuaiRand-1K` 直拉，保底在 `KuaiRand-Pure` 跑齐 3×3 矩阵 + 3L/4L 码本对比（建议 Colab A100 40GB）；全仓合流后由「算法测评」执行零 Blocker 验收与 `Blind Judge B` 全链路审计。

---

## 二、Pillar B1 — Rec-Test-Time Scaling（推理期算力缩放）

### 1. 模块边界与核心接口
- **`models/tts/__init__.py`**：导出 `SlateProcessVerifier`、`VerifierTrainer`、`TTSBestOfNDecoder`。
- **`models/tts/process_verifier.py`**：
  - `SlateProcessVerifier(nn.Module)`：轻量序列交互验证器（2 层 Transformer Encoder, `d=128, n_heads=4, d_ff=256`, `~0.42M` 参数，完全独立于 `eval_locked` PLE 与 `Blind Judge B` DCNv2）。
  - 输入张量：`[user_feat(16), item_feat(32), is_ad, pos_norm, ads_so_far, ad_density, prev_ad]`，形状 `(B, K, 53)`。
  - 输出头：逐槽过程效用 $\hat{r}_t \in \mathbb{R}^K$、逐槽厌恶概率 $\hat{h}_t \in (0,1)^K$，汇总整页效用 $\hat{U}(u,S)=\sum_{t=1}^K \hat{r}_t$ 与整页厌恶风险 $\hat{H}(u,S)=\frac{1}{K}\sum_{t=1}^K \hat{h}_t$。
- **`models/tts/tts_decoder.py`**：
  - `TTSBestOfNDecoder`：复用 `models/genrec/trie.py` 的单次 KV-cache 预填充，按温度/核采样并行解码 $N$ 条合法 Trie 候选页（$N \in \{1, 4, 8, 16, 32\}$），在解码层前置剔除连续广告（`consec_ad > 0`）与广告占比越界页，再以 `SlateProcessVerifier` 执行护栏感知重排。
- **`scripts/run_tts_scaling.py`**：CLI 参数 `--config --ckpt --n-list 1,4,8,16,32 --verifier-epochs 12 --output`；训练独立 Verifier → 扫描 $N$ 并统计 `Utility / P95 Latency(ms/user) / Guardrails / Blind Judge B` → 输出 `reports/v10_tts_scaling.{json,md}`。

### 2. 数学定义、无泄漏训练样本构造与决策准则
- **独立训练监督构造（零 `eval_locked` 依赖）**：在 `train_interactions.csv + rand_cal_interactions.csv` 上训练独立轻量特征回归教师 $f_{\text{tea}}$（与 `eval_locked` PLE 架构及权重均隔离），对 `train` 用户滑窗真实轨迹与 SFT 温度采样页组合打分并叠加解析疲劳公式生成 $(U_{\text{obs}}, H_{\text{obs}}, r_{1:K,\text{obs}})$；在 `val_interactions.csv` 上早停并网格标定 $(\lambda_{\text{tts}}, \tau_{\text{hate}})$。
- **过程监督 + 排序联合损失**：
  $$\mathcal{L}_{\text{PV}} = \text{SmoothL1}(\hat{U}, U_{\text{obs}}) + \alpha\,\text{SmoothL1}(\hat{H}, H_{\text{obs}}) + \beta\frac{1}{K}\sum_{t=1}^{K}\text{SmoothL1}(\hat{r}_t, r_{t,\text{obs}}) + \gamma\,\mathbb{E}_{i\succ j}\!\big[\log(1+e^{-(\hat{U}_i-\hat{U}_j)})\big]$$
  默认 $\alpha=10.0,\; \beta=0.5,\; \gamma=0.5$。
- **护栏感知 Best-of-N 决策准则**：
  $$S^*_N(u) = \arg\max_{S \in \mathcal{C}_N(u),\; r_{\text{ad}}(S)\in[0.10,0.20]} \Big[\hat{U}(u,S) - \lambda_{\text{tts}}\max\big(0, \hat{H}(u,S) - \tau_{\text{hate}}\big)\Big]$$
  其中 $\lambda_{\text{tts}}, \tau_{\text{hate}}$ 仅在 `val` 上网格校准；若全部 $N$ 候选超阈值，回退选择最小 $\hat{H}(u,S)$ 候选以保护栏。

### 3. 防泄漏约束（铁律）
1. **严格零 test 接触**：Verifier 训练监督 **严禁** 读取 `test_interactions.csv`、`rand_ope_interactions.csv`、冻结 `eval_locked` 仿真器打分或 `Blind Judge B`；所有单点期望标签与伪页轨迹监督仅由 `train_interactions.csv + rand_cal_interactions.csv` 独立拟合的点级教师 + 真实 `train` 窗口构造，早停与 $(\lambda_{\text{tts}}, \tau_{\text{hate}})$ 校准严格限定在 `val_interactions.csv`。
2. **推理期隔离**：`TTSBestOfNDecoder` 推理期仅调用 `GenRecDecoder` + `SlateProcessVerifier`，零调用 `eval_locked`；最终效果由 `eval_locked.run_simulated_ab` 与 `Blind Judge B` 双盲验真。

### 4. T4 冒烟门槛与 Colab L4/A100 协议
- **T4 冒烟**（`configs/p1_smoke.yaml`, `< 90s`）：跑通 Verifier 训练 + `N ∈ {1,4,8}` 扫描，验证 `Utility(N=8) ≥ Utility(N=1)`、护栏 `all_passed=True`、新增单测 `tests/test_v10_pillar_b1_tts.py` 校验无 test 文件访问与延迟计数。
- **Colab L4 正式实验**（`v0.7 GRPO 3-seed` ckpt, `num_eval_users=2000`, `N ∈ {1,4,8,16,32}`, `~6 CU`）：
  - **验收**：`N=16/32` 达 **`34.0~35.5+`**（较 `32.07` 净增 `≥ +2.0`），Guardrails `3/3 PASS`，Blind Judge B 随 $N$ 单调上升且跨 $N$ 秩相关 $\rho \ge 0.95$，单用户 P95 延迟 `< 25 ms`（`batch=128`）。
  - **止损**：若 `N=16` 较 `N=1` 增益 `< +0.5` 或 Blind Judge B 出现负增益（Goodhart），停止扩至 `N=64`，复查 Verifier 校准偏差。

---

## 三、Pillar A — 推荐版 AlphaEvolve：MAP-Elites 二维进化种群

### 1. 模块边界与核心接口
- **`agent_harness/map_elites.py`**：
  - `Genome`：不可变/可序列化个体，记录 `(genome_id, parent_ids, generation, config_overrides, strategy_code, utility, tail_cov, hate_rate, guardrails_passed, cell_xy)`。
  - `MAPElitesArchive`：维护 `5 × 5` 二维精英网格（行为轴 $x = \text{TailCov@10}$ 分箱 `[0, 0.005, 0.015, 0.03, 0.06, 1.0]`，$y = \text{Composite Utility}$ 分箱 `[10, 22, 27, 30, 32, \infty)`），另设不可行解缓冲池（Infeasible Buffer，保留近护栏边界个体用于交叉修复），内置 `compute_pareto_frontier()` 与精确 2D `compute_hypervolume(ref_point)`。
  - `StructuredCodeMutator`（**无外部 API 完整闭环**）：在严格 W1 AST 白名单（`CODE_EDIT_WHITELIST = ("posttrain/evolvable_strategy.py",)`，仅允许 `__future__/math/torch/typing`）下支持：
    1. **双亲函数级交叉**：从 Archive 中采样 2 个精英父代（优先高新颖度/空格室邻域），按 AST 函数定义交叉拼接 `transform_advantages`/`schedule_kl_beta`（Parent A）与 `weight_item_advantages`/`update_hate_multiplier`（Parent B）及 `config_overrides`；
    2. **结构化代码算子变异**：在原有 4 钩子 + 新增可选第 5 钩子 `compute_tail_diversity_bonus(item_tiers: torch.Tensor, batch_exposure_counts: torch.Tensor, tail_lambda: float = 0.0) -> torch.Tensor`（缺省自动跳过，100% 兼容原有 63 单测与 `CodingAgent` 子进程冒烟）上执行 5 类合法 AST 模板变异：`M1` 优势裁剪/秩归一化、`M2` cosine/指数 KL 退火、`M3` 广告/自然分槽差异化厌恶惩罚、`M4` 动量投影对偶更新、`M5` 逆流行度长尾曝光奖励；所有候选强制通过 `CodingAgent.scan_python_ast_security` + 子进程 1D/2D 冒烟检查；
    3. **真 LLM 兼容层**：当传入 `OpenAICompatibleLLMClient` 时，将双亲源码 diff 与目标空格室坐标注入提示词，强制输出代码级交叉/变异提案（解决 v0.7 1/64 低提案率）。
- **`scripts/run_map_elites.py`**：CLI 参数 `--config --budget 16 --seeds 42,1024 --no-llm | --llm-provider gemini --output`；统一对比 `Single-Chain Keep/Revert` vs `MAP-Elites (Structured, 无 API)` vs `MAP-Elites (+ Real Gemini)`，导出 2D 网格热力图、Pareto 前沿、Hypervolume 曲线及最优可审代码 diff 至 `reports/v10_map_elites.{json,md}`。
- **联动修复**：修复 `eval_shift/shifted_simulator.py` 中 `mean_ad` 为 `float64` 且容差 `1e-6`；`posttrain/grpo.py` 可选接入 `compute_tail_diversity_bonus`（默认关闭，100% 兼容原有 63 单测）。

### 2. 数学定义与防泄漏约束
- **2D 适应度与 Pareto 超体积**：可行域 $\mathcal{F}=\{g \mid \text{guardrails}(g)=\text{True}\}$，格室内按 $F(g) = U(g) + \eta\cdot\text{TailCov@10}(g)$（$\eta=10.0$）竞争替换；以参考点 $\mathbf{r}_0=(U_{\text{SFT}}, 0.0)$ 计算 2D Pareto 前沿 $\mathcal{P}$ 的超体积：
  $$\text{HV}(\mathcal{P}; \mathbf{r}_0) = \sum_{i=1}^{|\mathcal{P}|} \big(U_{(i)} - U_{(i-1)}\big)\cdot \text{TailCov}_{(i)}, \quad U_{(0)} = U_{\text{SFT}}$$
- **防泄漏约束**：`Tail`（Bottom 40%）物品分层严格由 `train_interactions.csv` 曝光频次经 `compute_item_exposure_tiers` 生成；W1 AST 白名单与 `eval_locked` 外部 Git 锚点双校验每轮强制执行；最终 Pareto 精英统一过 `Blind Judge B` 复核。

### 3. T4 冒烟门槛与 Colab L4/A100 协议
- **T4 冒烟**（`configs/p2_smoke.yaml`, `--no-llm`, `eval_budget=6`, `< 150s`）：验证零 API 闭环跑通双亲交叉与 AST 变异、红队恶意载荷 `100%` 拦截、Archive 占格 `≥ 3`、`TailCov > 0`、`HV(MAP-Elites) > HV(Single-Chain)`，新增单测 `tests/test_v10_pillar_a_map_elites.py` 全绿。
- **Colab L4 正式实验**（KuaiRand-Pure, `2000` users, `eval_budget=16` × `2 seeds`, `~22 CU`）：
  - **验收**：彻底打破 `tail_cov=0.0`（Pareto 前沿同时出现高分精英 `U ≥ 32.0` 与均衡精英 `U ≥ 30.0, TailCov@10 ≥ 0.05`），2D Hypervolume 相对单链提升 **`≥ +35%`**，Blind Judge B $\rho \ge 0.90$。
  - **止损**：若前 8 次评估 `TailCov` 仍 `< 0.01`，提升 `tail_lambda` 上界至 `1.0` 并启用解码期长尾配额约束再测 8 轮；不盲目扩轮。

---

## 四、Pillar C — 多轮会话长期留存博弈（5-Turn Session MDP & Horizon-Aware GRPO）

### 1. 模块边界（严禁改动 `eval_locked/`）
- **`eval_multiturn/__init__.py`**：导出 `MultiTurnSessionEnv`、`SessionSpec`、`HorizonAwareGRPOTrainer`。
- **`eval_multiturn/session_env.py`**：
  - `MultiTurnSessionEnv`：只读调用 `eval_locked.train_simulator.load_frozen_simulator`（且支持无缝切换 `eval_judge_b.blind_judge.load_blind_judge` 作异构多轮盲审），实现固定参数、哈希锁定的 **5-Turn Session MDP ($T=5, \gamma=0.90$)**。
  - 状态 $s_t = (u, h_t, F_t, D_t, \mathcal{V}_t)$：历史 token 序列 $h_t$（每轮将上一页点击期望 Top-2 物品追加至 $h_{t+1}$ 驱动兴趣漂移）、跨页累计广告疲劳 $F_t$、跨页负反馈记忆 $D_t$、会话已曝光物品集 $\mathcal{V}_t$（跨页重推同物品施加 `0.3×` 重复衰减）。
- **`eval_multiturn/horizon_grpo.py`**：
  - `HorizonAwareGRPOTrainer`：轻量会话状态适配器（仅在输入首 token 注入线性投影 `[F_t/5, D_t*10, t/T]`，零初始化以无缝继承 `v0.7 GRPO` 权重且零修改 `GenRecDecoder` 旧接口），辅以状态条件广告配额头选择每轮 `target_ad_slots ∈ {0, 1, 2}`（实现前期低广告保留存、中后期精准变现，且满足整会话平均 `ad_ratio ∈ [0.10, 0.20]`），采样 $G$ 条 5-turn 完整轨迹按折扣 Return-to-Go 执行跨页 GRPO。
- **`scripts/run_multiturn_rl.py`**：CLI 参数 `--config --turns 5 --gamma 0.90 --seeds 42,1024,2025 --output`；以统一接口封装短视基线（`B0 PLE`、`v0.7 GRPO`、`Heuristic Ad-Decay`）vs **`Horizon-Aware GRPO`**，输出 5-turn 留存曲线、会话长度、总 LTV 与 `Blind Judge B` 异构多轮复核至 `reports/v10_multiturn_ltv.{json,md}`。

### 2. 数学定义与防泄漏约束
- **跨页疲劳、流失与 LTV 动力学**：
  $$F_{t+1} = 0.75\,F_t + n_{\text{ad},t} + 0.5\,c_{\text{consec},t}, \qquad D_{t+1} = 0.70\,D_t + \bar{h}_t$$
  页内有效疲劳乘子 $\exp(-\alpha_0 \text{ads\_so\_far} - 0.12\,F_t - \beta_c\text{consec})$；每轮中途退出概率与解析生存概率：
  $$p_{\text{exit}}(s_t, a_t) = \sigma\!\Big(-1.8 + 0.55\,F_{t+1} + 18.0\,D_{t+1} - 0.006\,W_t\Big), \qquad P(\text{alive}_{t+1}) = P(\text{alive}_t)\big(1 - p_{\text{exit}}(s_t, a_t)\big)$$
  $$\text{LTV} = \sum_{t=0}^{4} \gamma^t P(\text{alive}_t)\, U_t, \quad \text{Ret}_5 = P(\text{alive}_4), \quad \mathbb{E}[\text{Len}] = \sum_{t=0}^{4} P(\text{alive}_t)$$
- **Horizon-Aware GRPO 优势**：对用户 $u$ 的 $G$ 条轨迹，每轮计算生存加权 Return-to-Go $R_{g,t} = \sum_{\tau=t}^{4} \gamma^{\tau-t}\frac{P_g(\text{alive}_\tau)}{P_g(\text{alive}_t)} U_{g,\tau}$，同 turn 组内标准化 $\hat{A}_{g,t} = (R_{g,t} - \mu_t)/(\sigma_t + 10^{-8})$，配 PPO-Clip (`eps=0.2`) + k3 KL (`beta=0.05`) 优化，并受整会话平均广告占比 `[0.10, 0.20]` 与负反馈护栏约束。
- **防泄漏约束**：`eval_locked/` 零改动；MDP 动力学常量写入 `SessionSpec` 冻结并校验 SHA256；训练会话起点仅取 `train` 用户历史，评估用户取 `test/rand_ope` 隔离集；双环境（PLE 主环境 + `Blind Judge B` 盲环境）均须一致占优。

### 3. T4 冒烟门槛与 Colab L4/A100 协议
- **T4 冒烟**（`configs/p1_smoke.yaml`, `T=5, max_train_users=24, G=4`, `< 120s`）：验证短视高广告策略触发跨页流失（`Ret_5 < 0.60`），`Horizon-Aware GRPO` 跑通无 NaN/OOM 且 `LTV > Myopic GRPO`，新增单测 `tests/test_v10_pillar_c_multiturn.py` 全绿。
- **Colab L4 正式实验**（KuaiRand-Pure, `num_eval_users=1000`, `3 seeds`, `~20 CU`）：
  - **验收**：相对短视 `v0.7 GRPO`，总 **LTV 净增 `≥ +15%`**、**`Ret_5` 净增 `≥ +8 pp`**、**平均会话长度净增 `≥ +0.4 turns`**，且在 `Blind Judge B` 异构 5-turn 环境下保持全序领先（$\rho = 1.0$）。
  - **止损**：若 `p_exit` 校准过平（短视 vs 启发式 `Ret_5` 差 `< 3 pp`），仅在正式训练前锁定 1 次 `SessionSpec` 灵敏度并全基线重评；严禁训练中改动环境参数。

---

## 五、Pillar D — 多尺度 Scaling Law 实证

### 1. 模块边界与双模式自动探测
- **`scripts/run_scaling_law.py`**：CLI 参数 `--config --data-fracs 0.10,0.33,1.00 --model-sizes small,base,large --codebooks 3l,4l_sinkhorn --skip-network-probe --allow-1k-download --smoke --output`；端到端编排探测 → 分层构数 → 训练评测 → 幂律拟合 → 冷启动切片，输出 `reports/v10_scaling_law.{json,md}`。
- **阶段 0 — Zenodo `KuaiRand-1K` 自动探测**：以 `HEAD` 请求（`timeout=10s`, 支持 `--skip-network-probe`）探测 `https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz?download=1`：
  - **模式 A（可直拉且 `--allow-1k-download`）**：流式拉取并经 `data/preprocess.py` 同构管线执行 `KuaiRand-Pure (1.0M) → KuaiRand-1K (~4.3M+)` 跨数据量级 Scaling Law；
  - **模式 B（不可直拉 / 默认保底可控矩阵）**：在真实 `KuaiRand-Pure` 上运行严格可控的 **3×3 矩阵 + 码本粒度对比**：

| 维度 | 档位设置（严格精确参数量，基于 `vocab=1036, max_seq_len=320, user_feat_dim=16`） |
| :--- | :--- |
| **数据比例 $D$** | `10%` (`~100K` train) ｜ `33%` (`~332K` train) ｜ `100%` (`1,005K` train) —— 时间前缀/分层确定性截取 |
| **模型规模 $N$** | **`Small (3.96M)`** `d=256,h=4,L=4,ff=832` ｜ **`Base (19.41M)`** `d=384,h=6,L=8,ff=1536` ｜ **`Large (44.69M)`** `d=512,h=8,L=11,ff=1920` |
| **码本粒度 $C$** | `3-level (5 tok/item, raw_coll=4.59%)` vs `4-level Sinkhorn (6 tok/item, raw_coll=1.42%)`（在 `100% D × {Small, Base, Large}` 对比） |

### 2. 数学定义与防泄漏约束
- **幂律拟合**：在统一 `test_interactions.csv` SFT 交叉熵损失 $L(N,D)$ 与下游 `SimAB Utility` $U(N,D)$ 上以非线性最小二乘拟合：
  $$L(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}, \qquad U(N) = U_{\max} - c\,N^{-\alpha_u}$$
  计算拟合优度 $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$；同时按 `train` 交互频次切分 **Cold-User (Bottom 30%)** 与 **Tail-Item (Bottom 40%)**，统计重度长尾冷启动分组的 `NDCG@10` 与 `Utility` 随 $(N,D,C)$ 的边际斜率。
- **防泄漏约束**：所有 `(D, N, C)` 配置共享同一冻结 `eval_locked` 仿真器与 `val/test/rand_ope`；各数据比例子集 `train_sub` **必须重算自身 Z-score 特征与物品统计量**，杜绝 `10%` 子集偷看 `100%` 训练集统计量；`Large (44.69M)` 在 L4 上自动启用 `batch_size=64, grad_accum_steps=8` 防 OOM（A100 40GB 用 `128 × 4`）。

### 3. T4 冒烟门槛与 Colab L4/A100 协议
- **T4 冒烟**（`configs/p0_smoke.yaml --smoke --skip-network-probe`, `2×2` 微型矩阵, `< 120s`）：验证探针降级、`train_sub` 统计量独立重算、幂律拟合 $R^2$ 与冷启动分组输出，新增单测 `tests/test_v10_pillar_d_scaling.py` 全绿。
- **Colab A100/L4 正式实验**（12 组实验：3×3 4L SFT + 3 点 3L 对比 + 核心轴 GRPO，A100 40GB `~38 CU`）：
  - **验收**：Loss / Utility 幂律拟合 **$R^2 \ge 0.90$**；单调验证 `Large > Base > Small`、`100% > 33% > 10%`；`4-level Sinkhorn` 在 `Large` 与重度长尾冷启动分组上相对 `3-level` 取得更大斜率与净增益。
  - **止损**：若 `Large (44.69M)` 在 `10%` 数据上明显过拟合（`val_loss` 反升），按 Chinchilla 数据受限区如实拟合 $L(N,D)$ 并以早停最优 epoch 入表，不强行调参粉饰。

---

## 六、统一交付门禁、单测清单与算力熔断

| 波次 / 柱 | 核心新增单测（与原有 `63/63` 并跑） | T4 冒烟门槛命令 | 合并前硬门禁 |
| :--- | :--- | :--- | :--- |
| **W1 · Pillar B1** | `tests/test_v10_pillar_b1_tts.py`（零 test 泄漏、护栏剪枝、延迟） | `python scripts/run_tts_scaling.py --config configs/p1_smoke.yaml --n-list 1,4,8` | `Utility(N=8) ≥ Utility(N=1)` & 护栏 PASS |
| **W1 · Pillar A** | `tests/test_v10_pillar_a_map_elites.py`（W1 AST 红队、双亲交叉、HV） | `python scripts/run_map_elites.py --config configs/p2_smoke.yaml --no-llm --budget 6` | `TailCov > 0` & `HV > Single-Chain` |
| **W2 · Pillar C** | `tests/test_v10_pillar_c_multiturn.py`（MDP 确定性、退出率单调性、GRPO） | `python scripts/run_multiturn_rl.py --config configs/p1_smoke.yaml --turns 5 --smoke` | `LTV(Horizon) > LTV(Myopic)` & 零 NaN |
| **W3 · Pillar D** | `tests/test_v10_pillar_d_scaling.py`（探针降级、子集零泄漏、幂律 $R^2$） | `python scripts/run_scaling_law.py --config configs/p0_smoke.yaml --smoke --skip-network-probe` | $R^2$ 有效 & 冷启动分层统计无泄漏 |

1. **不可变门禁（每波合入必跑）**：`git diff v0.1-p0 -- eval_locked/` 恒为空 + `python -m eval_locked.verify_harness --verify` PASS + `pytest -q` 全绿（原有 `63` + v1.0 新增 4 柱单测）。
2. **密钥与显存安全**：所有 LLM 调用沿用环境变量注入与 `redact_secrets` 脱敏，零落盘；L4 峰值显存严控 `< 18 GB`（`Large 44.69M` 用 `64×8` 梯度累积），A100 40GB 严控 `< 32 GB`。
3. **跨柱合流与终审**：Wave 1 完成后可直接将 Pillar A 演化出的最优策略叠加 Pillar B1 推理缩放验证联合增益；全四柱归档后由「算法测评」执行统一盲审（0 Blocker / 0 Warning / `Blind Judge B` 全链路复核）。
4. **总算力熔断**：v1.0 累计消耗达 **`120.0 CU`**（Wave 1 `28 CU` + Wave 2 `20 CU` + Wave 3 `38 CU` + `34 CU` 机动缓冲）立即收口，任何单柱触发止损即刻归档诚实归因报告，严禁粉饰指标。
