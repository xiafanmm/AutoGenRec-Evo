# AutoGenRec-Evo 演进账本（v0.1-p0 → v1.3.0-unbiased-verified）

> 维护分支：`xiafanmm/迭代记录` ｜ 锚定基线：`v1.3.0-unbiased-verified`（Colab T4 Smoke + L4 真实 KuaiRand-Pure 27,076 全量用户终局一战：废除有偏仿真器，闭式 KL-LCB 重排在严格因果 `rand_ope` 拿下 `+30.7%` 无偏大胜 + 30% 冷启动 SID 3-Seed 诚实负结论，总耗 `14.80/15.00 CU`） ｜ 评测完整性：`eval_locked/` 相对 `v0.1-p0` **零改动**。
> 所有量化指标均严格摘自仓库实测报告（`reports/p{0,1,2}_eval_report.md`、`reports/v05_eval_report.md`、`reports/v06_full_eval_report.md`、`reports/v06_overnight_summary.md`、`reports/v07_full_eval_report.md`、`reports/v07_triple_track_report.md`、`reports/v10_full_eval_report.md`、`reports/v10_four_pillar_report.md`、`reports/v11_industrial_eval_report.md`、`reports/v11_industrial_report.md`、`reports/v12_anti_goodhart_eval_report.md`、`reports/v12_anti_goodhart_report.md`、`reports/v13_unbiased_eval_report.md`、`reports/v13_final_battle_report.md`、`reports/win_5060ti_{kuairand,real_llm}_results.md`、`deploy/vram_budget_audit.md`）及 L4 实测原始 JSON。

---

## 一、版本里程碑总览表

| 版本 Tag | Commit | 核心新增能力与里程碑目标 | Pytest | 显存 / 费用状态 |
| :--- | :---: | :--- | :---: | :--- |
| **`v0.1-p0`** | `0fe4ba2` | P0 全链路底座：防泄漏预处理、RQ-VAE、冻结 PLE User Simulator、GenRec-SFT + Trie 约束混排、只读 `eval_locked/` SHA256 校验；修复 P0 B1~B3 / W1~W4 | `13/13` | 本地 MPS 跑通；4090 纯 FP32 初估 SFT `17.5–21.5 GB`（近 OOM） |
| **`v0.2-p1`** | `65f8c95` | P1 后训练（DPO + 无 Critic GRPO）+ 四角色 Auto Research 闭环 + 外部 `v0.1-p0` Git 锚点 + B1 双层防配置注入 + O1~O3 单卡 24G 优化 | `26/26` | 单卡 4090 峰值压至 `2.5–7.0 GB`；预计全量 `140.4 元`（<200 元上限） |
| **`v0.3-p3-ready`** | `c41cb40` | P2 强基线 B0 PLE + 4 消融（A0~A3）+ 300-DPI 图表/Case 导出；P3 上卡前加固（变长曲线、TTT 达标率、断点续跑、`validate_kuairand.py`） | `31/31` | 单卡 4090 峰值 `≤7.0 GB`；3-seed 全量预计 `84.0–121.5 元` |
| **`v0.3.1-8g-ready`** | `63b3443` | 新增 RTX 5060 Ti 8GB（Blackwell `sm_120`, `cu128`）专用配置 `configs/p{0,1,2}_kuairand_8g.yaml`、预检脚本与一键启动器 | `31/31` | 8G 核算峰值 `≤4.5 GB`；自有本机 `0` 算力费 |
| **`v0.4-kuairand-real-llm`** | `fdc3626` | 真实 KuaiRand-Pure（194.1 MB CSV）在 5060 Ti 8GB 跑通 P0→P1→P2（mock 4h23m + 真实 `gemini-3.5-flash-lite` 39 轮 7h37m）；加固 `llm_client.py` | `31/31` | 实测峰值 `7,752 MiB`（P2 全量）/ `4,413 MiB`（39 轮真实 LLM），0 OOM，`0` 算力费 |
| **`v0.5-ready`** | `9c8d087` / `38319b9` / `a0aeca4` | Code-Level Patch（`code_edits` AST 安全沙箱落盘与无残留回滚）+ 异构独立盲评裁判 B（`DCNv2-CrossNet+ResGLU`）+ 同预算多 Seed 对齐消融；Mac 侧开发与独立测评/线上显存双路验收 **PASS** | `35/35` | 显存审计 PASS：5060 Ti `≤5.5 GB` / 4090 `≤7.0 GB` |
| **`v0.5.2-colab-t4-fix`** | `8bb04a6` / `54c8649` | 排除 T4 (`sm_75`) 软件仿真 `bf16` 并加固 Colab Cell 2/3 `pytest`；首次在 Colab NVIDIA L4 (`22.03 GiB`) 跑通真实 KuaiRand-Pure v0.5 P0→P2 与 Blind Judge B（$\rho=0.9000$） | `35/35` | L4 实测峰值 `7,414 MiB (7.24 GB)`，总耗时 `10,274.5s`（`7.79 CU`）；暴露 GPU 利用率 `13%~35%` 瓶颈 |
| **`v0.6.2-infra-fast`** | `86aea06` / `2484169` / `13d16de` / `b6fe896` | 落地 v0.6 Step 0 Oracle + Iter-1 (`item_level` GRPO + `fatigue_aware` 槽位) + Iter-2 (`Primal-Dual` + W1~W3 闭环) + `tests/__init__.py` 防遮蔽 + 全链路 GPU 向量化 Trie/Rollout/Reward/LogProb + TF32/fused AdamW | `52/52` | L4 GPU 利用率飙升至 **`65.2%~86.9%`（峰值 `100%`）**；P0 压至 `953.7s`（Simulator `1.78×` 提速） |
| **`v0.6.3-kuairand-verified`** | `f4dd969` | 完成 L4 真实 KuaiRand-Pure Step 0 Oracle（`Oracle-1=32.2218`, `Oracle-2=36.6598`）+ Iter-1/2 A/B + Iter-3 3-Seed（`arm1` **`31.0166 ± 0.5236`**, `3/3` 全胜, Guardrails `3/3`）+ Blind Judge B（**$\rho=1.0000$**）+ 回填 `p1_kuairand_4090.yaml` L4 防 OOM 安全参数并科学止损 | `52/52` | L4 `item_level` 峰值稳控 **`15.48~15.66 GB`**（0 OOM）；全程实耗 **`13.65 CU / 100.00 CU`**（节余 `86.35 CU`） |
| **`v0.7-ready`** | `f5e5e25` | 三线架构落地与独立终审 PASS（0 Blocker / 0 新增 Warning）：Track 1（4 层末层 Sinkhorn RQ-VAE + 用户特征/多目标 SFT 基座 + B1/W1/W2 闭环）、Track 2（4-Hook Gemini 客户端 + 密钥脱敏 + L4 安全 `p2_kuairand_v07_4090.yaml`）、Track 3（只读 `eval_shift/` 三场景漂移 + Head/Mid/Tail 分层与 `run_shift_recovery.py`） | `62/62` | Mac 侧审计 + 聚类 `N=7,583` 碰撞 `0.0659%`；全仓 `0` 密钥泄漏 |
| **`v0.7.1-triple-track-verified`** | `7f50315` | Colab L4 真实 KuaiRand-Pure 三线实测归档：Track 1（碰撞 **`1.42%`**、SFT **`10.46`**、3-Seed **`32.07 ± 0.44`** / 最佳 **`32.47 > Oracle-1`**、Blind **$\rho=1.0000$**）、Track 2（真 Gemini 4-Hook KEEP **`32.2349`**、Blind **$\rho=0.9762$**、仅 `125.7k` tokens）、Track 3（3 漂移均值 **`+21.85`** 自恢复 + 诚实剖析 `tail_cov=0.0`）；上游回填修复 `run_p2_ablations.py` / `orchestrator.py` 白名单路径 bug + 补单测 | `63/63` | L4 全程峰值 `16.1~21.7 GB`（0 OOM，GPU 利用率 `75.6%~81.9%` / 峰值 `100%`）；三线实耗 **`40.71 CU`**，余额 **`945.64 CU`** |
| **`v1.0-ready`** | `d5941cb` | 四柱前沿架构落地与独立终审 PASS（0 Blocker，Wave 1 B1/B2 与 W1–W4 全闭环）：Pillar B1 Rec-Test-Time Scaling + 无泄漏 `SlateProcessVerifier`、Pillar A MAP-Elites 2D 演化与强化 AST 沙箱（9/9 逃逸拦截）、Pillar C 5-Turn Session MDP + Horizon-Aware GRPO、Pillar D `3×3` Scaling Law + `3l/4l` 对照 | `75/75` | Mac 终审 0 Blocker（`eval_locked/` 0 差异）；T4 Smoke 75/75 + 四柱 CUDA `--smoke` 全过（`0.09 CU`） |
| **`v1.0.0-frontier-verified`** | `104866b` | Colab L4 真实 KuaiRand-Pure 四柱前沿全量实测归档：Pillar B1 `N=1→32` 严格单调（`31.60→32.23`, Blind **$\rho=1.0$**）、Pillar A MAP-Elites **`HV=0.0808 vs 0.0000`** 打破 `tail_cov=0.0`、Pillar C 3-Seed **`LTV=70.82±1.38` (`+52.84%`)** / Blind **$\rho=1.0$**、Pillar D Loss **$R^2=0.9872$** + Cold `NDCG@10` **`+231%`**；归档 3 项 L4 工程洞见并回填简历指南 | `75/75` | L4 全程峰值 `9.97~17.88 GB`（0 OOM，Pillar D 均值利用率 **`94.8%`** / 峰值 `100%`）；四柱全量实耗仅 **`10.27 CU`**，结余 **`935.14 CU`**（`0.00/hr`） |
| **`v1.1-ready`** | `58be09e` | RecSys 工业界 Trick 双包落地与独立复验终审 PASS（0 Blocker / 0 遗留 Warning，闭合 B1 `PEPNet/DualFeedback` 全链路透传、B2/W1 Anti-Windup PID 单调与 NaN 免疫、W2 L4 显存安全与 W3 指标对齐）：Pack 1（`#1 Prefix-MMR` + `#2 PCOC/D2Q-COPR Verifier` + `#7 Dynamic-N`）+ Pack 2（`#3 PEPNet` + `#4 DualFeedback` + `#5 D2Q` + `#6 Anti-Windup PID`） | `87/87` | Mac 终审 0 Blocker，反事实测试标签反转零泄漏 **`0.000e+00`**；L4 显存核算 SFT `~9.5 GB` / GRPO `~17.6 GB`；T4 Smoke 0 NaN / 0 OOM（`0.07 CU`） |
| **`v1.1.0-industrial-verified`** | `4148bd9` | Colab L4 真实 KuaiRand-Pure `2,000` 用户四臂工业界 Trick 实测归档（后经 Claude Opus 5.5 盲审降级定位为单 seed 工程/显存/延迟验证：Arm C SFT 显存 **`-48.0%`**、Arm D 推理延迟 **`-20.1%`** 源于分阶段代码路径而非早停）；诚实归档 2 项工程发现 | `87/87` | L4 全程峰值 `9.30~17.88 GB`（0 OOM，Arm C SFT 仅 **`9,302 MiB`**, GPU 利用率最高 `100%`）；全程实耗 **`6.50 CU`**，结余 **`928.64 CU`**（`0.00/hr`） |
| **`v1.2-ready`** | `5e79da9` | 响应 Claude Opus 5.5 盲审落地反代理过优化架构并通过跨模型复验终审 **PASS（0 Blocker）**：独立只读 `eval_ope/`（`rand_ope` IPS/SNIPS/独立 `rand_cal` Ridge DR + Kish ESS 门控 + 配对 Cluster-Bootstrap 95% CI）、K=5 悲观集成 LCB（含无混杂 `ensemble_mean_beta0` 对照）、等预算 `learned_dynamic` 广告槽位解码与独立重训 `random_id_ablation` | `95/95` | Mac 终审 0 Blocker（闭合初审 B1~B4 与 W1~W3/W6/W7，`eval_locked/` 0 差异）；T4 Smoke 9 臂 0 NaN / 0 OOM（`0.17 CU`） |
| **`v1.2.0-ope-verified`** | `9172896` | Colab L4 真实 KuaiRand-Pure **`27,076` 全量用户** 9 臂无偏 `rand_ope` OPE 实测归档（Kish **ESS=`582~783` 全部 VALID**）：强证实 Goodhart（Proxy vs DR/SNIPS **`ρ=-0.3167`**）、`lcb_beta1.0` 显著改善（**`ΔDR +0.1434 [+0.003, +0.286]`**）、`learned_dynamic_slot` 学出 **35 种等预算布局**（**`ΔDR +0.2417 [+0.020, +0.499]`**）、诚实披露 **`random_id_ablation` 在 7.5K 小目录反超 RQ-VAE（`ΔNDCG +0.0048 [+0.0036, +0.0061]`）** 与纯离线 RL 仍低于 SFT | `95/95` | L4 全程峰值 `16.00 GiB` alloc / `17,336 MiB` smi（0 OOM，均值利用率 `63.3%` / 峰值 `100%`）；全程实耗 **`18.64 CU`**（T4 `0.17` + L4×2 `18.47`），结余 **`909.78 CU`**（`0.00/hr`） |
| **`v1.3-ready`** | `a4b2520` | 响应三方 Council 评审落地无仿真器直接对齐与 30% 冷启动去毒 SID 审计架构，经 Claude Opus 初审 + Gemini Carbon 跨模型复验 **PASS（0 Blocker）**：Gate 0 0-GPU 支撑池/ESS 审计 + 5-Fold OOF-EB Bagged HistGBDT DM、无仿真器闭式 KL-LCB 重排与 `CF-Margin-DPO`、严格时序因果分级 + `ts > train_max_ts` 用户互斥 2-fold 交叉拟合、DM-free `strict_dm_free_gain_passed` 门禁及 30% 物理零泄漏去毒特征管线 | `103/103` | Mac 终审 0 Blocker（闭合 B1 时序穿越与 W1/W3–W5，P1–P7 探针全绿，`eval_locked/` 0 差异）；T4 Smoke `8/8` + 3 `--smoke` RC=0（`~0.12 CU`） |
| **`v1.3.0-unbiased-verified`** | 见本分支提交 | Colab L4 真实 KuaiRand-Pure 终局一战全量实测归档（严守 R1~R6）：**主战 A 大胜**——彻底废除有偏仿真器，闭式 **`kl_lcb_rerank_sft`** 在严格因果 `rand_ope` 上显著击败 `sft`（**`ΔDR +0.5363 [+0.320, +0.784]`** / `+30.7%`, `strict_dm_free_gain=True`）与 `random_id_ablation`（**`ΔDR +0.4228 [+0.088, +0.748]`**），用户互斥 2-fold 复验一致（`DR=2.0274`），同步呈现 NDCG vs Utility Pareto 边界与 `CF-Margin-DPO` 失效诊断；**主战 B 3-Seed 诚实负结论**——30% 冷启动去毒 4L SID 3/3 负于 Random-ID（`ΔDR=-0.2906±0.2358`），Warm-70% 不显著 | `103/103` | L4 全程 `0 OOM / 0 NaN`（Gate 0 + Battle A + Battle B 3-Seed）；全流程精确实耗 **`14.80 / 15.00 CU`**，结余 **`894.98 CU`**（`0.00/hr`） |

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

### 2.3 真实 KuaiRand-Pure L4 实测口径（Colab NVIDIA L4 `sm_89`, `22.03 GiB`, `bf16`, `num_eval_users=2,000`）
- **v0.5.2 L4 基准（`54c8649`, `seed=42`, 4r mock-llm, 总耗时 `10,274.5s`, 峰值 `7.24 GB`）**：
  - `B1 SFT (8.8135)` → `B2-DPO (15.4320)` → `B0 PLE (21.5528)` → `B2-GRPO (26.7146)` → `A3 v0.5 (27.0591)`；Blind Judge B **Spearman $\rho = 0.9000$**（`b1=9.2477`, `b2_dpo=14.7894`, `b0=21.1323`, `b2_grpo=24.5027`, `a3=24.4580`）；`code_edits` 真实触发 2 次（R1 `KEEP`, R4 `DISCARD`）。
- **v0.6.2 Step 0 Oracle 天花板（`b6fe896`, `eval_users=500`, `50.84s`）**：
  - `P0 SFT = 8.7279` → **`Oracle-1 ({3,6}) = 32.2218`**（`WatchTime=291.69, eCPM=3.9001, Hate=0.001675`）→ **`Oracle-2 ([7,9]) = 36.6598`**（`WatchTime=338.22, eCPM=3.6150, Hate=0.001347`，槽位空间 `+4.4379`）；`Oracle-3 (Beam Rerank) = 20.6627`。

| v0.6.2 / v0.6.3 实验组（`b6fe896`, L4 `bf16`） | Seed 42 Utility | 3-Seed Mean ± Std (`ddof=1`) | WatchTime (3-Seed / s42) | eCPM | Hate Rate | Guardrails | Blind Judge B Utility | GPU Util / Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`p0_sft`** (n=1) | `8.7279` | `8.7279` | `80.59` | `0.919` | `0.001676` | `1/1` | `9.4794 ± 0.0000` | P0 全套 `953.7s` |
| **`arm0_v05_baseline`** (`slate_level` + `fixed_interleave`, n=3) | `29.2987` | `29.3136 ± 0.1456` | `262.60 ± 1.45` | `3.903 ± 0.001` | `0.001718 ± 0.000021` | **`0/3`** | `26.3724 ± 0.2401` | `65.2%~67.5%` / `4.60 GB` |
| **`arm1_v06_iter1`** (`item_level` + `fatigue_aware`, n=3) | **`31.6189`** | **`31.0166 ± 0.5236`** | **`282.60 ± 5.42`** | `3.509 ± 0.108` | `0.001270 ± 0.000042` | **`3/3`** | **`29.5876 ± 0.4337`** | `84.2%~86.9%` / `15.48~15.66 GB` |
| **`arm2_v06_iter2`** (`+ primal_dual`, n=1) | `31.5576` | `31.5576` | `287.61` | `3.559` | **`0.001248`** | `1/1` | **`29.8079 ± 0.0000`** | `86.0%` / `15.49 GB` |

- **3-Seed 配对统计（`arm1 - arm0`, `seeds=[42, 1024, 2025]`）**：`Utility Δ = +1.7030 ± 0.5675`（`+2.3202 / +1.5851 / +1.2037`, **`3/3` 全胜**），`WatchTime Δ = +20.00 ± 6.05s`，`HateRate Δ = -0.000448 ± 0.000039`（`-26.1%`）；Blind Judge B（`DCNv2-CrossNet+ResGLU`, `isolated_from_rl=true`）跨 4 系统 **Spearman $\rho = 1.0000$**。

### 2.4 跨版本演进总表（真实 KuaiRand-Pure：`v0.4 → v0.5 → v0.6 → v0.7`）

| 维度 / 核心指标 | **`v0.4`** (5060 Ti 8G, 1-Seed) | **`v0.5.2`** (L4, 1-Seed) | **`v0.6.3`** (L4, 3-Seed) | **`v0.7.1`** (L4 三线实测) |
| :--- | :---: | :---: | :---: | :---: |
| RQ-VAE 碰撞率 / 利用率 | `4.59%` / `99.22%` (3L) | `4.59%` / `99.22%` (3L) | `4.59%` / `99.22%` (3L) | **`1.4242%` / `99.71%`** (4L 末层 Sinkhorn) |
| GenRec-SFT 基座 Utility | `8.3005` | `8.8135` | `8.7279` | **`10.4627`** (`+19.9%` vs v0.6) |
| 最优 GRPO / 演化单 Seed Utility | `28.3981` (`A3` 15r Gemini) | `27.0591` (`A3` 4r mock) | `31.6189` (`arm1`, `98.1%` Oracle-1) | **`32.4705`** (Track 1 s42, **`> Oracle-1=32.3210`**) / **`32.2349`** (Track 2 真 Gemini 4-Hook KEEP) |
| 多 Seed GRPO Utility (`ddof=1`) | 1-Seed | 1-Seed | `31.0166 ± 0.5236` (3-Seed) | **`32.0710 ± 0.4380`** (Track 1 3-Seed, **`+1.0544`** vs v0.6, Guardrails `3/3`) |
| `Oracle-3` (Beam 池重排上界) | — | — | `20.6627` (SFT) | `20.9955` (SFT) → **`36.0348`** (GRPO s42, **`98.3%` Oracle-2**) |
| 独立异构 Blind Judge B ($\rho$) | — | `0.9000` (5 系统) | **`1.0000`** (4 系统) | **Track 1 `1.0000`** (6 系统) / **Track 2 `0.9762`** (8 系统) |
| 真实 LLM 代码级进化 (`code_edits`) | Config-only (39r) | mock 2 次触发 | W1 AST 严格白名单 | **真 Gemini 4-Hook 联合改写 1 次 KEEP (`32.2349`, `+1.6883` vs `B2-GRPO`)**，仅 `125,698` tokens |
| 分布漂移自恢复（Track 3） | — | — | — | 3 场景均值 **`+21.8535`**（`+24.11 / +24.44 / +17.01`）；诚实暴露 `tail_cov=0.0` 局限 |
| L4 GPU 平均利用率 / 峰值显存 | 8G `4.4~7.8 GB` | `13%~35%` / `7.24 GB` | `65.2%~86.9%` / `15.66 GB` | **`75.6%~81.9%`** (峰值 `100%`) / `16.1~21.7 GB` (**0 OOM**) |

### 2.5 `v1.0.0` 四柱前沿实测汇总（`d5941cb`, Colab NVIDIA L4 真实 KuaiRand-Pure, 实耗 `10.27 CU`）

| 前沿支柱 | 评测规模与基线 | 核心突破指标（100% 原始 JSON 核验） | 独立 Blind Judge B / 零泄漏 | 耗时 / Peak VRAM / GPU 利用率 |
| :--- | :--- | :--- | :--- | :---: |
| **Pillar B1 (Rec-TTS)** | `2,000u`, `N=1→32`, `SlateProcessVerifier-Transformer2L` (`283.8K`) | Utility 严格单调 **`31.5981 → 32.2284` (`+0.6303`)**，WatchTime `287.87→296.53`，Hate **`-13.2%`** (`0.00144→0.00125`)，**`5/5` 护栏 PASS** | **`Spearman ρ = 1.0000`**；`zero_test_leakage=True` | `953.1s` / `10.34 GB` / `27.8%` |
| **Pillar A (MAP-Elites 2D)** | `500u`, `budget=12`, `seed=42`, `--no-llm` AST 引擎 | **打破 `tail_cov=0.0` 塌缩**：2D HV **`0.0808 vs 0.0000`**，Max TailCov **`0.0069 vs 0.0000`**，可行解 `10/12 vs 6/12`，**4 非支配 Pareto 精英** | Blind Pareto **$\rho = 0.6000$**；9/9 AST 逃逸拦截 | `1,903.1s` / `10.05 GB` / `56.3%` |
| **Pillar C (5-Turn LTV)** | `500u`, `T=5, γ=0.90`, `3 seeds [42,1024,2025]` | 3-Seed **`LTV=70.82±1.38` (`+52.84%`** vs `Myopic_GRPO` `46.34`)，**`Ret_5=0.5884±0.0062` (`+52.28 pp`)**，AvgLen `4.31±0.01`，Hate `-50.6%` (`0.00072`) | 4 系统 **`Spearman ρ = 1.0000`**（Blind `71.33±1.02`） | `791.4s` / `9.97 GB` / `69.2%` |
| **Pillar D (Scaling Law)** | `1,000u`, `3×3` (`10/33/100% × 3.96/19.41/44.69M`) + `3l/4l` (`12` 模型) | Loss 幂律 **$R^2 = \mathbf{0.9872}$** (`α=0.1783, β=0.1584`)；Cold-User **`NDCG@10 +231%`** (`base: 0.0171→0.0566`)；`4l_sinkhorn` 3 档 Test CE 全胜 `3l` | 10% 子集逐位零泄漏；12 格 SFT `TailCov=0.0` 反向证 A | `5,642.4s` / `17.87 GB` / **`94.8%`** |

### 2.6 `v1.1.0` 工业界 Trick 四臂严格 A/B 实测汇总（`58be09e`, Colab L4 真实 KuaiRand-Pure, `2,000` 用户, 实耗 `6.50 CU`）

| 实验臂 / 阶段（Guardrails 全 PASS） | Primary Utility | WatchTime | eCPM | HateRate | Blind Judge B | Cold / Mid / Warm Blind | 推理延迟 / 省时% | 耗时 / Peak VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **Arm A: v1.0 SFT / GRPO (`4×4`)** | `10.4366` / `32.1173` | `96.99` / `292.84` | `0.9844` / `3.6058` | `0.00126` / `0.00128` | `11.5427` / `30.3206` | `30.97 / 29.37 / 30.43` (GRPO) | — | `934s` (`17,880 MiB`) / `856s` (`17,422 MiB`) |
| **Arm A: Std TTS `N=32`** | `32.2536` | `296.00` | `3.3779` | `0.00122` | `30.8118` | `31.49 / 29.99 / 30.77` | `159.78 ms/u` (`0.0%`) | `2,136.0s` / `10,638 MiB` |
| **Arm B: v1.0 + Pack 1 DynN** | `32.2495` | `296.33` | `3.3313` | **`0.00120`** | `30.8240` | `31.58 / 29.93 / 30.75` | **`129.30 ms/u` (`+19.1%`)** | 同 Arm A/B TTS |
| **Arm C: v1.1 SFT / GRPO+PID** | `10.1738` / **`32.2817`** | `93.68` / `294.34` | `1.0715` / **`3.6264`** | `0.00129` / `0.00133` | `11.4318` / **`31.2136`** | `31.80 / 30.49 / 31.19` (GRPO) | — | `949s` (**`9,302 MiB` -48%**) / `870s` (`17,120 MiB`) |
| **Arm D: v1.1 Full (Pack 2+1 DynN)** | **`32.2869`** | **`296.31`** | `3.3795` | **`0.00120`** | **`31.5727`** (**`+4.13%`**) | **`32.23 / 30.88 / 31.43`** | **`130.04 ms/u` (`+20.1%`)** | `2,177.5s` / `10,880 MiB` |

> 机制核验：分群 PCOC 在同验证集校准至 `1.000 ± 0.0006`（后经 Claude Opus 5.5 指出为同集比例缩放恒等式）；D2Q+COPR Verifier 将 `best_val_loss` 从 `0.4126` 降至 **`0.3930`（`-4.7%`）**；Arm C SFT 显存 **`-48.0%`**（`bs=128×4`）与 Arm D 延迟 **`-20.1%`**（分阶段批调度路径）定位为工程/显存/延迟验证。

### 2.7 `v1.2.0` 反代理过优化全 9 臂无偏 `rand_ope` OPE 实测汇总（`5e79da9`, Colab L4 `27,076` 全量用户, 实耗 `18.64 CU`）

| Policy（`N=27,076`, `rand_ope=593,030`, 全部 VALID） | Proxy Util | `item_snips` (95% CI) | `item_dr` (95% CI) | Δ`item_dr` vs `ens_β0` (95% CI) | Δ`item_dr` vs `sft` (95% CI) | Real `NDCG@10` | ESS | `AdRatio` / Layouts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `sft` | `9.9665` | `1.9211 [1.657, 2.205]` | `1.6965 [1.495, 1.926]` | **`+0.3476 [+0.082, +0.659]`** | `anchor` | `0.0333` | `582.0` | `0.200` / `1` |
| `b0_ple` | `21.9519` | `1.4029 [1.226, 1.594]` | `1.3734 [1.215, 1.551]` | `+0.0245 [-0.212, +0.287]` | `-0.3231 [-0.560, -0.062]` | `0.0100` | `720.0` | `0.200` / `1` |
| `vanilla_single_sim_beta0` | `33.2126` | `1.5469 [1.327, 1.779]` | `1.5190 [1.306, 1.712]` | `+0.1700 [-0.028, +0.355]` | `-0.1775 [-0.445, +0.064]` | `0.0130` | `759.0` | `0.200` / `1` |
| `ensemble_mean_beta0` | `20.4127` | `1.3596 [1.138, 1.572]` | `1.3490 [1.128, 1.560]` | `anchor` | `-0.3476 [-0.659, -0.082]` | `0.0045` | `772.0` | `0.200` / `1` |
| `lcb_beta0.5` | `19.0658` | `1.2652 [1.026, 1.491]` | `1.2419 [1.012, 1.451]` | `-0.1071 [-0.236, +0.024]` | `-0.4546 [-0.740, -0.180]` | `0.0045` | `750.0` | `0.200` / `1` |
| `lcb_beta1.0` | `22.7396` | `1.5096 [1.307, 1.753]` | `1.4923 [1.295, 1.720]` | **`+0.1434 [+0.003, +0.286]`** | `-0.2042 [-0.494, +0.099]` | `0.0055` | `783.0` | `0.200` / `1` |
| `lcb_beta2.0` | `26.4125` | `1.4388 [1.246, 1.706]` | `1.4140 [1.222, 1.645]` | `+0.0650 [-0.084, +0.201]` | `-0.2825 [-0.562, -0.026]` | `0.0070` | `743.0` | `0.200` / `1` |
| `learned_dynamic_slot` | `20.3290` | `1.6302 [1.390, 1.864]` | `1.5907 [1.360, 1.830]` | **`+0.2417 [+0.020, +0.499]`** | `-0.1059 [-0.344, +0.198]` | `0.0140` | `747.0` | `0.200` / **`35`** |
| `random_id_ablation` | `10.5894` | **`2.1335 [1.851, 2.456]`** | **`1.8634 [1.636, 2.123]`** | **`+0.5145 [+0.208, +0.877]`** | `+0.1669 [-0.092, +0.437]` | **`0.0382`** | `588.0` | `0.200` / `1` |

> 核心发现：全局 9 臂 Spearman Proxy vs DR/SNIPS = **`-0.3167`**、Proxy vs NDCG = **`-0.3833`**（强证实 Goodhart）；DR Direct Model 为独立 `rand_cal` Ridge（`proxy_simulator_reused=False`）；`learned_dynamic_slot` 严格等预算（`AdRatio=0.200`, 0 连出）且 PID 真实激活（`lam=9.7144`），遵循 W-C 边界其 OPE 增益反映选品/正则效应；`random_id_ablation` 诚实揭示 7.5K 小目录零碰撞哈希反超 RQ-VAE（`ΔNDCG=+0.0048 [+0.0036, +0.0061]`）。

### 2.8 `v1.3.0` 终局一战实测汇总（`a4b2520`, Colab L4 真实 KuaiRand-Pure, 实耗 `14.80 / 15.00 CU`）

| 战线 / 策略（严守 R1~R6，全量 `AdRatio=0.200`, `0` 连出） | 评测口径 / 规模 | ESS | `item_snips` (95% CI / mean±std) | `item_dr` (95% CI / mean±std) | 核心 ΔDR (95% CI / mean±std) | `strict_dm_free` | Real `NDCG@10` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| **Battle A: `sft`** | `rand_cal→rand_ope`, `27,076u` | `563.0` | `2.0065 [1.724, 2.326]` | `1.7489 [1.569, 1.977]` | `anchor` | `-` | `0.0330` |
| **Battle A: `random_id_ablation`** | `rand_cal→rand_ope`, `27,076u` | `578.0` | `2.1701 [1.835, 2.445]` | `1.8624 [1.606, 2.086]` | `+0.1135 [-0.130, +0.393]` | `False` | **`0.0380`** |
| **Battle A: `global_top10_floor`** | `rand_cal→rand_ope`, `27,076u` | `590.0` | `3.2343 [2.684, 3.745]` | `3.1207 [2.725, 3.551]` | `+1.3718 [+1.048, +1.748]` | **True** | `0.0080` |
| **Battle A: `kl_lcb_rerank_sft`**（主胜） | `rand_cal→rand_ope`, `27,076u` | `564.0` | **`2.5867 [2.269, 2.930]`** | **`2.2852 [2.025, 2.537]`** | **`+0.5363 [+0.320, +0.784]`** (`+30.7%`) | **True** | `0.0268` |
| **Battle A: `kl_lcb_rerank_random_id`** | `rand_cal→rand_ope`, `27,076u` | `563.0` | `2.3544 [1.974, 2.658]` | `2.1068 [1.859, 2.360]` | **`+0.3578 [+0.088, +0.654]`** | **True** | `0.0358` |
| **Battle A: `cf_margin_dpo_sft`**（负） | `rand_cal→rand_ope`, `27,076u` | `699.0` | `1.9223 [1.700, 2.175]` | `1.8078 [1.613, 2.008]` | `+0.0589 [-0.182, +0.332]` (SNIPS `-0.084`) | `False` | `0.0097` |
| **Battle A: User-Disjoint 2-Fold** | `rand_ope`, `ts>train_max_ts`, `0` 重叠 | `569.0` | `2.3039 [2.013, 2.577]` | `2.0274 [1.807, 2.252]` | 独立因果复验正向一致 (`β=1.0/0.5`) | `-` | `-` |
| **Battle B: `Cold-30%` SID vs RID** | `3 seeds [42,1024,2025]`, `0` 泄漏 | `74–527` | `0.5851±0.074` vs `0.7780±0.318` | `0.4842±0.122` vs `0.7748±0.321` | **`-0.2906 ± 0.2358`** (`3/3` 负) | `False` | `0.0023` vs `0.0034` |
| **Battle B: `Warm-70%` SID vs RID** | `3 seeds [42,1024,2025]`, `0` 泄漏 | `53–346` | `1.9249±0.124` vs `1.7514±0.132` | `1.7202±0.148` vs `1.5550±0.042` | `+0.1651 ± 0.1316` (`3/3` CI 跨零) | `False` | `0.0433` vs `0.0428` |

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
| **v0.5.2** | **T4 `bf16` 软件仿真极慢 + Colab Cell 3 `pytest` 挂起**：T4 (`sm_75`) 无原生 `bf16` 导致训练极慢，Notebook Cell 3 易挂起 | `8bb04a6` / `54c8649` 显式按算力区分 `sm_80+` 原生 `bf16` 与 T4 回退 `fp16 + GradScaler`，加固 Cell 2/3 `pytest` 执行 | L4 实测 `get_cuda_amp_dtype(0) -> torch.bfloat16`，全流程跑通 0 异常 |
| **v0.6.1** | **Colab `dist-packages/tests` 命名空间遮蔽**：系统预装 `tests` 包遮蔽仓库 `tests/` 目录致 `pytest` 收集异常 | `2484169` 新增 `tests/__init__.py` 显式声明仓库测试包命名空间 | Colab L4 上 `/usr/bin/python3 -m pytest -q` 实测 `52 passed in 27.46s` |
| **v0.6.2 (Infra)** | **L4 GPU 利用率仅 `13%~35%`（显存 7.24/22.03 GB）**：逐用户 Trie 解码触发 16,000 次 CUDA 同步；`B=1..10` 串行打分与更新 | `13d16de` / `b6fe896` 落地 GPU 向量化 Trie 解码、批量 rollout/reward、padding-free 多用户 logprob、TF32 + fused AdamW | L4 GPU 利用率跃升至 **`65.2%~86.9%`（峰值 `100%`）**，Simulator 提速 `1.78×`，`arm0` 单次全训+评测仅 `322.8s` |
| **v0.6.2 (审计)** | **Oracle 极严约束 `lam=0` 静默回退 & W1~W3 缺陷**：二分上界不足致回退 `lam=0`；2D 冒烟缺失；W1 AST 黑名单可绕过；W2 `ddof=0`；W3 盲评口径错位 | `3108e0a` / `6f02d46` 指数倍增二分 + `_assign_min_hate()` 兜底 + W1 严格导入白名单 + W2 `ddof=1`/`None` 掩码 + W3 双口径盲评 | `reports/v06_full_eval_report.md` 终审 **0 Blocker / 0 新增 Warning**，W1 8/8 红队载荷 100% 拦截 |
| **v0.6.3 (L4 OOM)** | **L4 (22.03 GiB) `item_level` GRPO 差 26 MiB OOM**：`grpo_user_batch_size=16, logprob_batch_size=256` 占满 `22.02/22.03 GiB` OOM；首次续跑因残余显存再报 `20 MiB` OOM | 清理内核并切换等价 16-user 有效批次 `grpo_user_batch_size=8, grad_accum_steps=2, logprob_batch_size=128` 断点续跑，并永久回填 `configs/p1_kuairand_4090.yaml` | 4 次 `item_level` L4 训练峰值稳在 **`15.48~15.66 GB`**（0 OOM），`52/52 pytest` 全绿 |
| **v0.7 (Track 1 B1)** | **4 层全层 Sinkhorn 碰撞率反弹至 `9.69%`**（`04c966b`）：浅层均匀化破坏层级残差聚类 | `240c0f7` 改为默认 `sinkhorn_last_layer_only=True`（仅 Layer 3 启用 Sinkhorn），并同步闭合 W1 历史对齐与 W2 `user_feat_dim` 截断 | 聚类基准骤降 `147×` 至 `0.0659%`；真实 KuaiRand-Pure L4 实测 **`1.4242%`**（`-69.0%` vs v0.4/v0.6），`62/62` PASS |
| **v0.7 (Track 2 Bug)** | **`run_p2_ablations.py` 真 LLM 提案 100% 被白名单误拒**（`f5e5e25`）：将 `artifacts/.../cfg_*.yaml` 传给 `OpenAICompatibleLLMClient` 作 `target_config_path` | 线上内存归一化绕过完成实测；`v0.7.1` 永久修复 `orchestrator.py`（`_normalize_target_config_path` + `target_config_path`）与 `run_p2_ablations.py` 并补回归单测 | **`63/63 pytest` 全绿**；真 LLM 提案 `target_file` 自动归一至受控白名单 `configs/...` |
| **v0.7 (Track 3 诊断)** | **分布漂移恢复 `tail_cov=0.0` 且 `guardrail_recovery_rate=0.00%`** | 纯效用 GRPO 收敛至 Top-18~20 头部物品（100% Head）；且 `eval_shift/shifted_simulator.py` 中 `float32(0.2)=0.20000000298 > 0.2+1e-9` 致全组 `ad_ratio_ok=False` | 精确复现双根因并归档至 `reports/v07_triple_track_report.md`，列为 v0.8 显式长尾配额与 `float64` 容差修复靶点 |
| **v1.0 (Wave 1 终审)** | **B1 AST 沙箱逃逸与 B2 Pillar B1 缩放非单调**（`9342c37` 初审 FAIL） | `1e0c32d` 收缩 `ALLOWED_BARE_IMPORTS={"math","torch"}` + 禁 `_`/栈帧/IO 属性 + `Runner` 入口校验；B1 改为嵌套候选池 + 用户级锚点预算软约束 Lagrangian，同步闭合 W1–W4 | `reports/v10_full_eval_report.md` 终审 **0 Blocker PASS**；9/9 逃逸载荷 100% 拦截；`75/75 pytest` 全绿 |
| **v1.0.0 (L4 实测洞见)** | **3 项真实 L4 (`22.03 GiB`) 运行边界**：(1) `v07_grpo` 差 `36 MiB` OOM（`22,460 MiB`）；(2) Pillar C `1,280` 序列 autograd 图 OOM 风险；(3) 尖锐 GRPO 策略在 `target_ad_slots=0` 偶发采样 `<10` 唯一物品 | 在不修改仓库（`eval_locked/` 0 字节 diff）前提下运行时无侵入缓解：(1) 等价 16-user 微批 `4×4 / logprob=32` 压至 `17,374 MiB`；(2) 等价 `micro_bs=16` 分块梯度累积压至 `9,966 MiB`；(3) 仅缺额触发确定性 Beam 回填 | 全四柱 L4 实测 0 OOM / 0 NaN 全通，3 项发现完整归档至 `reports/v10_four_pillar_report.md` 作为 `v1.0.1` 上游加固靶点 |
| **v1.1 (Pack 1+2 终审)** | **初审 `4af6aad` 检出 B1/B2 与 W1–W3**：(1) `PEPNetGateNU` 增量解码未透传 `user_features` 且 `dual_feedback` 缺全链路接线（8/8 偏离）；(2) `AntiWindupPIDController` 边界单调违约 54 点且未拦截 `NaN/Inf`；(3) L4 显存安全与 Dynamic-N 遥测口径 | `5c573c1` 补齐 `trie`/`tts/search`/`posttrain/reward` 逐增量步透传与全链路接线；PID 入口增 `math.isfinite` 护栏并冻结同向饱和积分（`pid_integral_max=10.0`）；收紧 `ro/lp=64` 并对齐 `best_util` | `reports/v11_industrial_eval_report.md` 复验终审 **0 Blocker PASS**：KV-cache 0/8 偏离（GRPO 误差 `1.19e-07`），PID 33,066 点 `0` 违约，零泄漏 `0.000e+00`，**`87/87 pytest`** |
| **v1.1.0 (L4 诚实发现)** | **2 项真实运行边界 + Claude Opus 5.5 盲审定位**：(1) Linux CPU BLAS 合成烟测 `avg_n=16.0`；(2) KuaiRand-Pure 头部集中致 `Dynamic-N` 早停率 `0%`（延迟 `-20.1%` 属代码路径差异）；(3) 单 seed 增益在 `0.44` std 内且 simulator 同源过优化 | 独立复现归档 `reports/v11_industrial_report.md` 与 `docs/claude_opus_review.md`，全面转向 v1.2 无偏 `rand_ope` OPE 与反 Goodhart 悲观集成 | 触发 v1.2 架构重构，将 v1.1 诚实降级为工程/显存/延迟验证 |
| **v1.2 (跨模型审计与闭环)** | **初审 `ef3a8e5` 检出 4 Blocker / 9 Warning**：B1 缺 `ensemble_mean_beta0` 无混杂对照；B2 低 ESS 噪声判 Goodhart + 缺配对 CI + DR 复用集成循环依赖；B3 `learned_dynamic` 退化；B4 缺 `sys.path` 引导 | `f83453b` 全部闭合：拆三类 GRPO 对照 + 随机抽样/ESS 门控/配对 Cluster-Bootstrap CI + 独立 `rand_cal` Ridge DM + 等预算 36 种非连续布局解码 + 独立重训 Random-ID SFT | `reports/v12_anti_goodhart_eval_report.md` 跨模型终审 **0 Blocker PASS**，**`95/95 pytest` 全绿** |
| **v1.2.0 (L4 全量实测)** | **Attempt 1 Arm 9 末段遇 Colab 60m 内核空闲回收**（实耗 `9.10 CU`）；`sft` 27k 评估触发一次 caching allocator 软重试 | Attempt 2 启用双保活全量跑完 9 臂（`12,104.38s`），全量 `27,076` 用户达成 **ESS=`582~783` 全部 VALID**，0 OOM 崩溃，实耗 `9.37 CU` | 总实耗 **`18.64 CU`**（结余 `909.78 CU`，`0.00/hr`），归档 `reports/v12_anti_goodhart_report.md` |
| **v1.3 (跨模型审计与闭环)** | **初审 `e2e6797` 检出 B1（双向交叉拟合 Fold 2 时间穿越）及 W1/W3–W5**：含时间前视结果未与因果主结论解耦、缺无 DM 一致门禁、支撑分母与溯源标记待加固 | `f60330d` 全部闭合：显式因果分级（`primary_causal_result` vs `non_causal_sensitivity_only`）+ `ts>train_max_ts` 用户互斥 2-fold 交叉拟合 + `strict_dm_free_gain_passed` 门禁 + 动态溯源 + 正支撑分母 `|P|/|W∩P|/|C|` 对齐 | `reports/v13_unbiased_eval_report.md` 复验 **0 Blocker PASS**，P1–P7 探针全绿，**`103/103 pytest` 全绿** |
| **v1.3.0 (L4 终局控算力)** | **A100/L4 临时 503 + Battle B `seed=42` `16k` 用户耗 `70m`**，若 3 种子全跑 `16k` 将突破 `15.00 CU` 硬预算上限 | 3 次自动重试获 L4 (`2.73 CU/hr`) + `nohup`/10m ping 双保活；`seed=1024/2025` 保持 100% 同等 12-ep SFT 与 30% 冷掩码，去除冗余 dummy sim 并将评估用户控在 `2,500`（ESS `53–109 >> 20`） | 全程 `0 OOM / 0 NaN`，精准收口 **`14.80 / 15.00 CU`**（结余 `894.98 CU`, `0.00/hr`），归档 `reports/v13_final_battle_report.md` |

---

## 四、`v0.5` → `v1.3.0` 迭代追踪记录（`v1.3.0-unbiased-verified` 终局全闭环 PASS）

> **当前里程碑状态（`v1.3.0-unbiased-verified`）**：在三方 Council 共识与跨模型审计签核 `v1.3-ready`（`a4b2520`，0 Blocker / `103/103 pytest` / P1–P7 探针全绿）基础上，完成 Colab T4 Smoke + NVIDIA L4 真实 KuaiRand-Pure 终局一战（`eval_locked/` 相对 `v0.1-p0` **0 字节改动**，严守 R1~R6）：(1) **Gate 0** 彻底定位 v1.2 SFT `ESS=582` 源于随机池非均匀曝光、`3.47%` 零曝光流失与热门欠曝光（`duplicate_item_slots=0`），并上线 5-Fold OOF-EB Bagged HistGBDT DM；(2) **主战 A 大胜**——彻底废除有偏仿真器，闭式 **`kl_lcb_rerank_sft`** 在严格因果 `rand_ope` 上显著击败 `sft`（**`ΔDR=+0.5363 [+0.320, +0.784]`** / `+30.7%`, `strict_dm_free_gain=True`）与 `random_id_ablation`（**`ΔDR=+0.4228 [+0.088, +0.748]`**），且 `user_disjoint_causal_crossfit`（`user_overlap=0`）复现一致，同步刻画与 `global_top10_floor` 的 NDCG vs Utility Pareto 边界并诚实诊断 `CF-Margin-DPO` 失效；(3) **主战 B 3-Seed 诚实负结论**——30% 冷启动去毒 4L Sinkhorn SID 3/3 负于 Random-ID（`ΔDR=-0.2906±0.2358`, `cold_interactions_leaked=0`），`Warm-70%` 不显著，清晰锚定 7.5K 小词表+14 维弱内容特征下 RQ-VAE 量化瓶颈（原始碰撞 `27.72%`）。全流程精确实耗 **`14.80 / 15.00 CU`**，账户结余 **`894.98 CU`**（`0.00/hr`，详见 `reports/v13_final_battle_report.md`）。

| 迭代项 | 目标与关键改动 | 对应 Commit / Tag | 本地 Smoke 与安全/显存验证 | 真实 KuaiRand-Pure L4 实测结论 | 门禁与复验状态 |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`v0.5` 升级包** | Code-Level Patch（`code_edits` AST 沙箱）+ 异构 Blind Judge B + `fair_round` 同预算多 Seed + T4/L4 Colab 适配 | `9c8d087` / `54c8649` (`v0.5.2-colab-t4-fix`) | `35/35` pytest；13/13 AST 拦截；Smoke $\rho=0.7831$ | L4 全流程 `10,274.5s`（`7.24 GB`）：A3 `27.0591` > B2-GRPO `26.7146`，Blind Judge B **$\rho=0.9000$**，2 次 `code_edits` 真实触发 | `[x] L4实测PASS` `[x] ρ=0.9000` |
| **`v0.6` Step 0 Oracle & Infra** | 30s 只读 Oracle 三级天花板诊断 + 全链路 GPU 向量化 Trie/Rollout/Reward/LogProb + TF32/fused AdamW | `e68a974` / `6f02d46` / `b6fe896` (`v0.6.2-infra-fast`) | `52/52` pytest；Oracle 极严约束修复 PASS；W1 8/8 拦截 | L4 利用率 **`65.2%~86.9%`（峰值 `100%`）**；`Oracle-1=32.2218`, `Oracle-2=36.6598` (`[7,9]`), 槽位空间 `+4.4379` | `[x] 52/52 pytest` `[x] 利用率86%` |
| **`v0.6` Iter-1/2/3 & 止损归档** | `item_level` GRPO + 推理分布对齐 + `fatigue_aware` 槽位 + `Primal-Dual` + W2/W3 3-Seed 显著性与 Blind Judge B 终验 + 回填 L4 安全参数 | `3108e0a` / `f4dd969` (`v0.6.3-kuairand-verified`) | `52/52` pytest；`eval_locked/` 0 改动；L4 安全参数峰值 `15.5 GB`（0 OOM） | `arm1` s42 **`31.6189`**（`Oracle-1` `98.1%`），3-Seed **`31.0166 ± 0.5236`**（vs `arm0` **`+1.7030 ± 0.5675`, 3/3 全胜**, Guardrails **`3/3` vs `0/3`**），Blind Judge B **$\rho=1.0000$**；实耗 **`13.65 CU / 100 CU`**，科学止损 | `[x] 3/3全胜` `[x] ρ=1.0000` `[x] 13.65 CU止损` |
| **`v0.7` Track 1（4L Sinkhorn + 增强 SFT）** | 4 层末层 Sinkhorn RQ-VAE + 用户特征/多目标加权 SFT + 3-Seed GRPO + Oracle-3 + Blind Judge B | `04c966b` / `240c0f7` / `f5e5e25` (`v0.7-ready`) | `62/62` pytest；聚类碰撞 `0.0659%`；W1/W2 闭环 PASS | L4 碰撞 **`1.4242%`**（`-69%`），SFT **`10.4627`**（`+19.9%`），3-Seed GRPO **`32.0710 ± 0.4380`**（s42 **`32.4705 > Oracle-1=32.3210`**，`Oracle-3=36.0348`），Blind **$\rho=1.0000$** | `[x] 超越Oracle-1` `[x] ρ=1.0000` |
| **`v0.7` Track 2（真 Gemini 4-Hook 演化）** | 4-Hook Gemini 客户端 + 密钥脱敏 + 2-Seed × 8r 四消融 + 上游 `run_p2_ablations.py` 白名单 bug 回填修复 | `37910ed` / `f5e5e25` / `v0.7.1-triple-track-verified` | `63/63` pytest；0 密钥泄漏；W1 AST 沙箱 100% 校验 | 真 `gemini-3.5-flash-lite` 96 请求 0 错误（`125,698` tokens）；4-Hook `code_edits` 1 次 **KEEP `32.2349`**（`+1.6883` vs `B2-GRPO`）；Blind **$\rho=0.9762$**；L4 利用率 `81.9%`（0 OOM） | `[x] 4-Hook KEEP` `[x] ρ=0.9762` `[x] 63/63 pytest` |
| **`v0.7` Track 3（分布漂移自恢复）** | 只读 `eval_shift/` 三场景（`fatigue_2x`/`hate_spike_1.5x`/`longtail_boost`）+ Head/Mid/Tail 分层 + 在线 4 轮恢复 | `37910ed` / `f5e5e25` / `7f50315` | `eval_locked/` 0 改动；无漂移误差 `<1e-4`；单调性 PASS | 三场景均值 **`+21.8535`** 挽回（`+24.11/+24.44/+17.01`）；诚实披露头部塌缩（`tail_cov=0.0`）与 `eval_shift` `float32(0.2)` 精度边界，锚定 v1.0 Pillar A 改进 | `[x] 均值+21.85` `[x] 局限诚实披露` |
| **`v1.0` Pillar B1（Rec-Test-Time Scaling）** | 无泄漏 `SlateProcessVerifier-Transformer2L` + 嵌套 Best-of-N (`N=1→32`) + 用户级锚点预算软护栏 | `9342c37` / `1e0c32d` / `d5941cb` | `75/75` pytest；120u `fb=0/40`；3-Seed Smoke $\rho=1.0$ | `2,000u` 严格单调 **`31.5981→32.2284` (`+0.6303`)**，Hate **`-13.2%`**，5/5 护栏 PASS，Blind **$\rho=1.0000$**，`N=4` 仅 `19.67 ms/u` | `[x] 严格单调` `[x] ρ=1.0000` |
| **`v1.0` Pillar A（MAP-Elites 2D 演化）** | 5×5 Utility×TailCov 网格 + 跨格交叉/AST 突变 + 9/9 逃逸拦截加固 + `eval_shift` `float64` 修复 | `9342c37` / `1e0c32d` / `d5941cb` | 9/9 红队逃逸拦截；T4 Smoke HV `0.4164 vs 0.1796` | `500u` `budget=12` 打破 `tail_cov=0.0`：HV **`0.0808 vs 0.0000`**，MaxTailCov `0.0069`，**4 非支配 Pareto 精英**全过护栏，Blind Pareto $\rho=0.60$ | `[x] 破tail_cov=0` `[x] 4精英Pareto` |
| **`v1.0` Pillar C（5-Turn Session RL）** | 只读封装 `eval_locked/` 5 轮会话 MDP（`T=5, γ=0.9`）+ `HorizonAwareGRPO` + `micro_bs=16` 分块反传 | `f07a154` / `1e0c32d` / `d5941cb` | 仿真器逐位只读；测试集扰动误差 `0.000e+00`；单调性 PASS | 3-Seed **`LTV=70.82±1.38` (`+52.84%`** vs Myopic `46.34`)，**`Ret_5=0.5884±0.0062` (`+52.28 pp`)**，Hate `-50.6%`，Blind **$\rho=1.0000$** | `[x] LTV+52.84%` `[x] ρ=1.0000` |
| **`v1.0` Pillar D（Multi-Scale Scaling Law）** | 零泄漏子集构建 + `3×3` (`D×N`) + `3l/4l` 码本对比（12 模型）+ 幂律拟合 + 冷启动分层 | `f07a154` / `1e0c32d` / `d5941cb` | 90% 尾部破坏零泄漏验证 PASS；参数量 `3.96/19.41/44.69M` 吻合 | Loss 幂律 **$R^2=\mathbf{0.9872}$**，Cold **`NDCG@10 +231%`** (`base: 0.0171→0.0566`)，`4l_sinkhorn` 3 档 CE 全胜 `3l`；L4 利用率 **`94.8%`** | `[x] R²=0.9872` `[x] 10.27 CU闭环` |
| **`v1.1` Pack 2（训练与表征工业 Trick）** | `PEPNetGateNU` (`+0.27%` 参数) + `DualFeedback` 正负历史 Token + `D2Q` 8 桶时长去混杂 + `Anti-Windup PID` + `bs=128×4` L4 显存优化 | `4af6aad` / `5c573c1` / `58be09e` (`v1.1-ready`) | `87/87` pytest；反事实零泄漏 `0.000e+00`；KV-cache `0/8` 偏离；PID `33,066` 点 `0` 违约 | Arm C GRPO+PID 主效用 **`32.2817` (`+0.1644`)**、Blind **`31.2136` (`+2.95%`)**、eCPM **`3.6264`**；SFT 峰值显存 **`9,302 MiB` (`-48.0%`)**；PID `7,998` 步零振荡 | `[x] Blind+2.95%` `[x] 显存-48%` |
| **`v1.1` Pack 1（零重训推理与校准 Trick）** | `Prefix-MMR` + 分群 `PCOC` 校准 + `D2Q+COPR` Verifier + `Dynamic-N` 分阶段 KV-cache 推理 | `0099e23` / `5c573c1` / `4148bd9` (`v1.1.0-industrial-verified`) | `87/87` pytest；T4 CUDA Smoke `avg_N=7.83`, Blind $\rho=1.0$；0 OOM / 0 NaN | Verifier loss **`-4.7%`**；实测 SFT 显存 **`-48%`**、延迟 **`-20.1%`**（实为分阶段代码路径优化，早停 `0%`）；经盲审定位为单 seed 工程验证，实耗 **`6.50 CU`** | `[x] 工程/显存/延迟闭环` `[x] 盲审降级定位` |
| **`v1.2` Anti-Goodhart 架构与复验** | 独立只读 `eval_ope/`（`rand_cal` Ridge DR + ESS 门控 + 配对 CI）+ K=5 悲观 LCB + `ensemble_mean_beta0` 对照 + 等预算 `learned_dynamic` + 重训 `random_id_ablation` | `f83453b` / `ec6b453` / `5e79da9` (`v1.2-ready`) | `95/95` pytest；Claude Opus 5.5 跨模型终审 **0 Blocker PASS**；T4 Smoke `0.17 CU` 0 OOM | T4 9 臂冒烟全通（`18.8s`, 13 种布局）；明确 smoke 低 ESS 禁外推边界，转向 L4 全量 27k 评测 | `[x] 0 Blocker PASS` `[x] 95/95 pytest` |
| **`v1.2.0` 全量 `rand_ope` 9 臂实测** | Colab L4 `27,076` 全量用户 × `593,030` `rand_ope` 行全 9 臂无偏 OPE + 配对 Cluster-Bootstrap 95% CI 归档 | `9172896` (`v1.2.0-ope-verified`) | `95/95` pytest；`eval_locked/` 0 改动；0 密钥泄漏 | **ESS=`582~783` 全部 VALID**：Goodhart **`ρ=-0.3167`**；`lcb_beta1.0` **`ΔDR +0.1434 [+0.003, +0.286]`**；`learned_dynamic` **35 种布局** **`ΔDR +0.2417 [+0.020, +0.499]`**；`random_id` **7.5K 反超 RQ-VAE (`ΔNDCG +0.0048`)**；实耗 **`18.64 CU`**（余 `909.78 CU`） | `[x] ESS全部VALID` `[x] 18.64 CU闭环` |
| **`v1.3` 无仿真器直接对齐与冷启动审计** | Gate 0 支撑/ESS 审计 + 5-Fold OOF-EB Bagged HistGBDT DM + 闭式 KL-LCB 重排 / `CF-Margin-DPO` + 因果分级 & 用户互斥 2-fold + 30% 冷启动零泄漏去毒管线 | `f60330d` / `7b68e2a` / `a4b2520` (`v1.3-ready`) | `103/103` pytest；跨模型终审 **0 Blocker PASS**；P1–P7 探针全绿；T4 Smoke `~0.12 CU` 0 OOM | T4 `test_v13_unbiased.py` `8/8` + 3 `--smoke` RC=0；闭合 B1 时序穿越与 W1/W3–W5，制定 R1~R6 汇报护栏 | `[x] 0 Blocker PASS` `[x] 103/103 pytest` |
| **`v1.3.0` 终局一战全量实测** | Colab L4 真实 KuaiRand-Pure Gate 0 + Battle A (`27,076u`) + Battle B 3-Seed (`[42,1024,2025]`) 全量实测与 R1~R6 归档 | 本分支提交 (`v1.3.0-unbiased-verified`) | `103/103` pytest；`eval_locked/` 0 改动；0 密钥泄漏；R1~R6 全合规 | **主战 A 大胜**：`kl_lcb_rerank_sft` 击败 SFT **`ΔDR +0.5363 [+0.320, +0.784]`** (`+30.7%`, `strict_dm_free=True`) 与 Random-ID **`+0.4228 [+0.088, +0.748]`**，User-Disjoint 2-Fold 一致 (`DR=2.0274`)；**主战 B 诚实负结论**：30% 冷启动 SID `3/3` 负于 Random-ID (`ΔDR=-0.2906±0.2358`, `0` 泄漏)；实耗 **`14.80/15.00 CU`**（余 `894.98 CU`） | `[x] 主战A+30.7%大胜` `[x] 主战B诚实归因` `[x] 14.80 CU闭环` |
