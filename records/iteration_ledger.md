# AutoGenRec-Evo 演进账本（v0.1-p0 → v0.5-ready）

> 维护分支：`xiafanmm/迭代记录` ｜ 锚定基线：`v0.5-ready`（Mac 侧开发与双路验收 PASS） ｜ 评测完整性：`eval_locked/` 相对 `v0.1-p0` **零改动**。
> 所有量化指标均严格摘自仓库实测报告（`reports/p{0,1,2}_eval_report.md`、`reports/v05_eval_report.md`、`reports/win_5060ti_{kuairand,real_llm}_results.md`、`deploy/vram_budget_audit.md`）。

---

## 一、版本里程碑总览表

| 版本 Tag | Commit | 核心新增能力与里程碑目标 | Pytest | 显存 / 费用状态 |
| :--- | :---: | :--- | :---: | :--- |
| **`v0.1-p0`** | `0fe4ba2` | P0 全链路底座：防泄漏预处理、RQ-VAE、冻结 PLE User Simulator、GenRec-SFT + Trie 约束混排、只读 `eval_locked/` SHA256 校验；修复 P0 B1~B3 / W1~W4 | `13/13` | 本地 MPS 跑通；4090 纯 FP32 初估 SFT `17.5–21.5 GB`（近 OOM） |
| **`v0.2-p1`** | `65f8c95` | P1 后训练（DPO + 无 Critic GRPO）+ 四角色 Auto Research 闭环 + 外部 `v0.1-p0` Git 锚点 + B1 双层防配置注入 + O1~O3 单卡 24G 优化 | `26/26` | 单卡 4090 峰值压至 `2.5–7.0 GB`；预计全量 `140.4 元`（<200 元上限） |
| **`v0.3-p3-ready`** | `c41cb40` | P2 强基线 B0 PLE + 4 消融（A0~A3）+ 300-DPI 图表/Case 导出；P3 上卡前加固（变长曲线、TTT 达标率、断点续跑、`validate_kuairand.py`） | `31/31` | 单卡 4090 峰值 `≤7.0 GB`；3-seed 全量预计 `84.0–121.5 元` |
| **`v0.3.1-8g-ready`** | `63b3443` | 新增 RTX 5060 Ti 8GB（Blackwell `sm_120`, `cu128`）专用配置 `configs/p{0,1,2}_kuairand_8g.yaml`、预检脚本与一键启动器 | `31/31` | 8G 核算峰值 `≤4.5 GB`；自有本机 `0` 算力费 |
| **`v0.4-kuairand-real-llm`** | `fdc3626` | 真实 KuaiRand-Pure（194.1 MB CSV）在 5060 Ti 8GB 跑通 P0→P1→P2（mock 4h23m + 真实 `gemini-3.5-flash-lite` 39 轮 7h37m）；加固 `llm_client.py` | `31/31` | 实测峰值 `7,752 MiB`（P2 全量）/ `4,413 MiB`（39 轮真实 LLM），0 OOM，`0` 算力费 |
| **`v0.5-ready`** | `9c8d087` / `38319b9` / `a0aeca4` | Code-Level Patch（`code_edits` AST 安全沙箱落盘与无残留回滚）+ 异构独立盲评裁判 B（`DCNv2-CrossNet+ResGLU`）+ 同预算多 Seed 对齐消融；Mac 侧开发与独立测评/线上显存双路验收 **PASS** | `35/35` | 显存审计 PASS：5060 Ti `≤5.5 GB` / 4090 `≤7.0 GB`（真实 KuaiRand-Pure 待连上 Windows 5060 Ti 实跑） |

---

## 二、核心指标演进总表

### 2.1 本地 Synthetic Smoke 口径（`seed=42`, macOS MPS, `Ad Ratio=0.200`, Guardrails 全 PASS）
- **RQ-VAE**（`p0_eval_report.md`）：`mean_utilization=0.896`，`raw_collision_rate=0.637`（63.75%, `max_dedup_index=11`），`recon_mse=0.4119`。
- **P0 修复复验基线（`ccf9038` 滑窗生效）**：SFT `NDCG@10=0.0772`, `HR@10=0.2857`, `IPS-NDCG@10=0.0251`, `Utility=14.0621`, `WatchTime=134.15`, `eCPM=2.684`, `Hate=0.0375`。

| 模型 / 消融（P2 统一口径 `d8f3ec9`, 3r `--mock-llm`） | NDCG@10 | HR@10 | IPS-NDCG@10 | Utility | WatchTime | eCPM | Hate Rate | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0 (PLE + 规则混排)** | `0.0829` | `0.3175` | `0.0257` | `22.0224` | `207.50` | `3.423` | `0.0367` | 与 Simulator 同构无损特征（小库 240 物品全打分） |
| **B1 (GenRec-SFT)** | `0.0643` | `0.2540` | `0.0224` | `12.4894` | `131.77` | `1.935` | `0.0559` | 纯离线似然基线 |
| **B2-DPO (GenRec-DPO)** | `0.0737` | `0.2698` | `0.0251` | `14.1451` | `128.69` | `3.368` | `0.0355` | Utility 较 SFT `+13.3%`，Hate `-36.5%` |
| **B2-GRPO (GenRec-GRPO)** | `0.0966` | `0.3016` | `0.0278` | `17.5273` | `154.04` | `4.051` | `0.0279` | Utility 较 SFT `+40.3%`，Hate `-50.1%` |
| **A0~A3 (mock-llm, 3 轮)** | **`0.1044`** | **`0.3810`** | **`0.0332`** | `16.7428` | `145.18` | **`4.136`** | **`0.0271`** | 短程 mock 4 组一致（`KR=0.333`, `Skills=0`, `TTT=1.0`） |

### 2.2 真实 KuaiRand-Pure 口径（RTX 5060 Ti 8GB, `seed=42`, `num_eval_users=2,000`, `Ad Ratio=0.200`, Guardrails 全 PASS）
- **数据切分**：`train=1,005,626` / `val=215,491` / `test=215,492` / `rand_cal=593,029` / `rand_ope=593,030`（自动忽略 `video_features_statistic_pure.csv`）。
- **RQ-VAE（7,583 物品, 3×256）**：`mean_utilization=99.22%`（L0 `100%`/L1 `99.22%`/L2 `98.44%`），`raw_collision_rate=4.59%`（去重后 `0.00%`, `max_dedup_index=5`），`recon_mse=0.001223`。
- **Frozen User Simulator（4-expert PLE, 15 ep）**：`train_loss=2.075436`，`val_loss=2.547748`。

| 模型侧基线（19.28M GenRec） | NDCG@10 | HR@10 | IPS-NDCG@10 | Composite Utility | Sim-WatchTime | Sim-eCPM | Hate Rate | 相对 B1 SFT / B0 PLE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **B0 (PLE + 规则混排)** | `0.0114` | `0.0610` | `0.0016` | `23.0999` | `221.23` | `1.305` | `0.001686` | 传统多任务强基线 |
| **B1 (GenRec-SFT)** | **`0.0382`** | **`0.1627`** | **`0.0026`** | `8.3005` | `75.89` | `0.968` | `0.001577` | 离线点击最高，但长时与商业化弱 |
| **B2-DPO (GenRec-DPO)** | `0.0204` | `0.0998` | `0.0016` | `18.6343` | `161.90` | `3.135` | `0.001588` | Utility `+124.5%` vs SFT |
| **B2-GRPO (GenRec-GRPO)** | `0.0165` | `0.0858` | `0.0020` | `27.7364` | `247.27` | `3.842` | `0.001592` | Utility `+234.2%` vs SFT / `+20.1%` vs PLE |
| **Ours (A3 Real LLM 15r)** | `0.0164` | `0.0776` | `0.0016` | **`28.3981`** | **`253.87`** | **`3.842`** | **`0.001566`** | **Utility `+242.1%` vs SFT / `+22.9%` vs PLE** |

| Agent 消融组 | 驱动模式 & 轮数 | Best Utility | WatchTime | eCPM | Hate Rate | Early / Late / Overall KR | Skills | GPU-Hours | 关键结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A0 (`random`)** | mock-llm (4r) | `27.9095` | `249.01` | `3.840` | `0.001592` | `0.500 / 0.000 / 0.250` | `0` | `0.6702` | 短程 mock 轮询池无法拉开差距 |
| **A1 (`no_reflection`)** | mock-llm (4r) | `27.9152` | `249.37` | `3.803` | `0.001592` | `0.500 / 0.000 / 0.250` | `0` | `0.6680` | 同上 |
| **A2 (`no_skill`)** | mock-llm (4r) | `28.0768` | `250.68` | `3.841` | `0.001595` | `0.500 / 0.500 / 0.500` | `0` | `0.6681` | R3 解码调优达 mock 最高 |
| **A3 (`full`)** | mock-llm (4r) | `27.7691` | `247.59` | `3.842` | `0.001571` | `0.500 / 0.000 / 0.250` | `0` | `0.6702` | `IPS-NDCG=0.0022` 最高，4 轮未达晋升门槛 |
| **A0 (`random`)** | **Real Gemini (8r)** | `27.3302` | `245.50` | `3.554` | `0.001567` | `0.500 / 0.000 / 0.250` | `0` | `1.4634` | R2 后完全停滞 |
| **A1 (`no_reflection`)** | **Real Gemini (8r)** | `27.2413` | `242.75` | `3.785` | `0.001544` | `0.500 / 0.000 / 0.250` | `0` | `1.5993` | 无反思记忆，R3 后停滞 |
| **A2 (`no_skill`)** | **Real Gemini (8r)** | `27.6799` | `246.73` | `3.837` | `0.001566` | `0.500 / 0.000 / 0.250` | `0` | `1.4658` | 反思带来 `+0.4386` vs A1，但后期停滞 |
| **A3 (`full AutoGenRec-Evo`)** | **Real Gemini (15r)** | **`28.3981`** | **`253.87`** | **`3.842`** | `0.001566` | `0.429 / 0.125 / 0.267` | **`1`** | `3.0380` | **唯一 Late KR>0**；前 8 轮已达 `27.8376` 领先 A0~A2；R6 蒸馏 `skill_4d317c01`（复用 3 次，`avg_gain=+0.2705`），R12 跃升 `+0.5605` |

---

## 三、关键踩坑与质量门禁闭环记录（工程亮点）

| 阶段 | 编号与缺陷现象（发现） | 根因与修复措施（修复） | 回归验证结果（闭环） |
| :--- | :--- | :--- | :--- |
| **P0** | **B1 时间穿越泄漏**：真实 KuaiRand 合并全周期 `video_features_statistic*.csv` 并全量 Z-score | 移除统计表，改由 `train_df` 重算统计特征并仅在训练集 fit scaler；静态白名单排除 `author_id`/`music_id`/`upload_dt`；`rand_cal`/`rand_ope` 互斥切分 | `ccf9038` 13/13 pytest PASS；真实 KuaiRand 预处理自动忽略统计表 |
| **P0** | **B2 舍入尾差误杀护栏**：Run 2 同指标复现 `hate_delta=0.0` 却 ~50% 判 `hate_rate_ok=False` | `best_state.json` 存 6 位舍入值，比较时却用未舍入值减舍入值（阈值 `1e-12`）；改为统一 6 位舍入 + `1e-6` 容差并重签 `manifest.sha256.json` | 连续 2 次 smoke `hate_rate_ok=True`，舍入误杀根除 |
| **P0** | **B3 脏工作区误回滚**：`git revert HEAD` 遇脏工作区失败、干净时无新提交会误回滚基线 | `run_experiment.py` 追踪 `best_commit`，清理脏工作区并仅对新于 `best_commit` 的祖先链执行 `git reset --hard` | 回归单测 PASS；真实 39 轮多次 `DISCARD` 零误回滚 |
| **P1** | **B1 `config_overrides` 注入漏洞**：LLM 可改 `simulator.utility_weights`/`paths.*` 绕过只读 `eval_locked` 刷分 | 双层纵深防御：`CodingAgent` 白名单仅放行 `posttrain.*`/`genrec.*`；`EvaluationAgent` 校验 `simulator`/`paths`/`data` 不可变段漂移返 `CONFIG_TAMPER_DETECTED` | `35631d6` 26/26 pytest PASS；对抗注入 100% 拦截 |
| **P1** | **O1~O3 单卡 24G OOM 与超时**：`num_workers=4` 抢卡 OOM；FP32 SFT `bs=256` 达 `17.5–21.5 GB`；GRPO `B=1` 串行超 `720s` | O1 改 `num_workers=1`、`timeout=1200`；O2 启用 CUDA `bf16` + `grad_accum=2`；O3 实现批量 Trie KV-cache rollout 与 batched logprob | SFT 峰值降至 `5.5–7.0 GB`，GRPO 单轮压至 3–6 min，smoke 提速 ~3× |
| **P2/P3** | **变长曲线崩溃、TTT 虚低、续跑覆写与数据缺预检**：预算熔断致曲线不等长抛 `ValueError`，未达标 seed 被忽略 | `3d3c233` 实现末值 forward-fill 曲线对齐、补 `target_reach_rate`、`--stages` 元数据保护，新增 `data/validate_kuairand.py` 接入 `check_gpu_env.py` | 31/31 pytest PASS；KuaiRand-Pure 秒级预检 4/4 PASS |
| **v0.3.1 / v0.4** | **Blackwell 8G `sm_120` 适配 & 真实 LLM 稳定性**：5060 Ti 需 `cu128` 且防 8G OOM；API 存在 Markdown 围栏/429/`reasoning_effort` 400 | 推出 `configs/p{0,1,2}_kuairand_8g.yaml`（`bs=64×4`/`16×4`）+ `sm_120` matmul 自检；`llm_client.py` 增加剥离围栏、429/5xx 退避重试、400 降级重发与白名单提示 | 真实 KuaiRand 39 轮峰值 `4,413 MiB`（全量 `7,752 MiB`），0 OOM，39/39 Replay 零偏差 |

---

## 四、`v0.5` 迭代追踪记录（`v0.5-ready` Mac 侧开发与双路验收 PASS）

> **当前里程碑状态（`v0.5-ready`）**：算法实现（`9c8d087`）、独立算法测评与安全审计（`38319b9`、`reports/v05_eval_report.md`）、单卡 8G/24G 部署与显存审计（`a0aeca4`、`deploy/vram_budget_audit.md`）三路签核 **PASS**；`eval_locked/` 零改动，`35/35` pytest 全过，`13/13` 恶意 AST 注入拦截，Blind Judge B smoke Spearman $\rho = 0.7831$，显存核算 5060 Ti `≤5.5 GB` / 4090 `≤7.0 GB`。真实 KuaiRand-Pure 实测待连上 Windows 5060 Ti 实跑。

| 迭代项 | 目标与关键改动 | 对应 Commit / Tag | Mac 侧 Smoke 与安全/显存验证 | 真实 KuaiRand-Pure 实测（vs `v0.4` `Utility=28.3981`） | 门禁与复验状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`v0.5-1` Code-Level Patch** | 打通 `CodingAgent` 的 `code_edits` 真实落盘、`posttrain/evolvable_strategy.py` AST/白名单守门与沙箱无残留回滚，突破纯超参搜索上限 | `9c8d087` / `38319b9` / `v0.5-ready` | `35/35` pytest PASS；`13/13` 恶意 AST 注入与异常载荷 100% 拦截并原样回滚；2-seed smoke 中 A3 R1 真实生效并 `KEEP` | 待连上 Windows 5060 Ti 实跑 | `[x] 35/35 pytest` `[x] 13/13 AST拦截` `[x] eval_locked=0` |
| **`v0.5-2` 独立盲评裁判 B** | 引入异构架构 `DCNv2-CrossNet+ResGLU` 盲评裁判 B（`eval_judge_b/blind_judge.py`），解耦 GRPO 训练奖励与最终评测，量化 Goodhart 过拟合度 | `9c8d087` / `38319b9` / `v0.5-ready` | Smoke 交叉检验 **Spearman $\rho = 0.7831$**；`isolated_from_rl=true`，未触碰 `rand_ope`/`test` 零泄漏 | 待连上 Windows 5060 Ti 实跑 | `[x] 盲评隔离` `[x] ρ=0.7831` `[x] 零RL耦合` |
| **`v0.5-3` 同预算多 Seed 对齐与 8G/24G 部署** | A0~A3 统一 `fair_round` 同预算 × 多 Seed 配对统计（`mean ± std`），接入单卡 8G/24G 启动脚本与显存预算审计 | `9c8d087` / `a0aeca4` / `v0.5-ready` | 2-seed (`42,1024`) `fair_round=3` 配对统计精度 `<1e-6`；显存审计 **5060 Ti `≤5.5 GB` / 4090 `≤7.0 GB`** | 待连上 Windows 5060 Ti 实跑 | `[x] fair_round` `[x] 5060Ti≤5.5G / 4090≤7.0G` |
