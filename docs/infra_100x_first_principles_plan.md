# AutoGenRec-Evo v1.5 端到端 100× 加速：第一性原理诊断与架构方案

> **目标与红线**：不增加硬件（同款 Colab **Tesla T4 High-RAM**：15.36 GiB VRAM / 8.1 TF FP32 / **65 TF FP16 TC** / 300 GB/s HBM / 50 GiB RAM）、不改 `eval_locked/`（0 字节 diff）、不牺牲功能/正确性/稳定性/可维护性，将全量 `27,076` 用户端到端（P0 底座 + Track A++ + Stage 8 A-GEN+ + 5 臂 OPE）从实测 **`7h 56m 47s`（`28,607s`, `19.35 CU`）** 推进至 **`100×`（`~4.8 min`）** 量级。

---

## 1. 摸清现状：一手实测耗时拆解与缺失基线采集

### 1.1 真实 Colab T4 耗时账本与本地 CPU 实测证据
- **一手运行证据**：`/tmp/colab_v15_results/track_a/v15_track_a.log`（UTC）、`/tmp/colab_v15_results/stage7_backup/` mtime（`21:17:08 CST = 13:17:08Z`）、`v15_full_execution_report.md`、`v142_full_execution_report.md`（1-ep Stage 8 = `~62m` 交叉印证 4-ep = `~263m`）。
- **本地全量 CPU 微基准**（`27,076` 用户 × `593,029` `rand_cal` × `215,491` `val`；12 核 Apple Silicon，Colab 2–8 vCPU Xeon 预计慢 `2–3×`）：`HistGBDT DM` 单次 593k 预测 **`9.26s`**（拟合 `30.47s`）→ 78 次调用累计 **`1,047.2s`**；90 点 Pareto 仅 `fatigue_aware` 布局 **`69.2s`** + 无 DM OPE **`46.3s`** + `val_ndcg` **`15.2s`**；`featurize_pairs` dict 查找 11 遍 **`17.1s`**；`_within_user_kendall_gain` **`7.65s`**。

| 阶段 | 一手时间出处 | 实测耗时 | 占比 | 根因与硬件利用率诊断（源码锚点） |
| :--- | :--- | ---: | ---: | :--- |
| **Step 1–3b** 数据/RQVAE/Sim | `v15_track_a.log` `09:43:28→09:48:23Z` | `4m 55s` (`295s`) | `1.0%` | `eval_locked.train_simulator` 占 `212s`，但 Track A++ `proxy_simulator_used=False` 全程未用 |
| **Step 3c** GenRec SFT (12ep) | `v15_track_a.log` `09:48:23→10:54:46Z` | **`66m 23s` (`3,983s`)** | **`13.9%`** | `models/utils.py:18-33` 禁 T4 bf16 后回退纯 FP32（失 8× TC）；`train_sft.py:199,204` 静态补零到 `T=319`（~65–70% PAD FLOPs） |
| **Step 4a** Track A++ S1–S7 | `10:54:46→~13:17:08Z` (`stage7_backup`) | **`~142m` (`~8,542s`)** | **`~29.9%`** | **GPU(`~70–95m` 估)**：3 次重复 27k Prefill + `model.py:65`/`trie.py:230` 128× KV 复制致 `12.69 GiB` 显存墙迫使 `eval_bs=4` FP32；**CPU(`~45–65m` 推算)**：78× `HistGBDT DM` + 90× 无缓存 Pareto |
| **Step 4b** Stage 8 A-GEN+ (4ep) + 27k 解码 | `~13:17:08→17:40:15Z`（印证 v142 1ep `62m`） | **`~263m` (`~15,787s`)** | **`~55.2%`** | `v15_residual_agen.py:835` `ex_seqs=24, d_bs=32` 退化为 **`len(mb)=1`**（**216,608 次 `B=1` 前反向**, 显存仅 **`1.23/15.36 GiB` = 8%**）+ `649,824` 次 `.item()` 同步 + `L603` 重复双前向/8× `ref_policy` 重算 + FP32 |
| **端到端总计** | `09:43:28→17:40:15Z` (`19.35 CU`) | **`7h 56m 47s` (`28,607s`)** | **`100%`** | **SFT(14%) + S1–S7(30%) + Stage 8(55%) 构成 99% 主体；100× 目标 ≈ `286s` (`4.8m`)** |

### 1.2 缺失基线指标与一次性采集命令（实测补齐，严禁编造）
当前 `v15_track_a.log` 缺少 Stage 1–8 内部子阶段时间戳、T4 `nvidia-smi` SM/TC/HBM 利用率、`SIDSequenceDataset` 非 PAD 长度分布（p50/mean/p95）与 Stage 8 实际 micro-batch 计数。落地前需在 T4 采集：
```bash
# 1) 后台 1Hz 采集 T4 SM/显存/带宽利用率
nvidia-smi dmon -s um -d 1 -o DT > /tmp/t4_dmon.log &
# 2) 用 torch.profiler 采 10 步 SFT + 10 批 beam-128 + 20 步 Stage 8（核实 FP32 kernel 占比与 sync 气泡）
python3 scripts/profile_gpu_util.py --device cuda --scale 4090 --steps 10 --num-users 128
# 3) 统计 train_interactions 有效非 PAD token 长度分布与 Stage 1-8 分段 wall-clock（只读探针）
python3 -u -m cProfile -s cumtime scripts/run_v15_residual_agen.py --config /tmp/p1_v15_t4_track_a.yaml --enable-distill --distill-batch-size 32
```

---

## 2. 跳出原框架：三大突破轴与阿姆达尔端到端账本

1. **消灭多余工作**：删 Stage 8 重复 `policy`/`ref_policy` anchor-KL 双前向与 `ref_policy` 跨 4 epoch 重算；消 `logged_dm` 78→1 重复扫描与 90 点 Pareto 18,000 次无用 Bootstrap；合 SFT 3 次重复 27k Prefill 为 1 次；跳过无模拟器 Track A++ 废弃的 212s Simulator 训练；消 SFT ~65–70% PAD token 计算。
2. **切换范式/层级**：T4 启用原生 **FP16 Tensor Core + GradScaler**（8.1→65 TF，**8×**）；KV-Cache 从「按 beam/候选物理复制」切至 **Split-Prefix 零复制 Attention（FlashDecoding 范式，显存降 180×）**；CPU `HistGBDT` 推理切至 **GPU 5 步 Tensor-Tree Traversal（Hummingbird 范式）**；Pareto 布局切至常量 `(28,10)` 矩阵 GEMM；可选架构层将 48×6 历史展开压缩为 48 个 **Item-Level Prefix Token**（6× 序列压缩）。
3. **阿姆达尔总账（严格区分 100% 数学等价路径 vs 架构跃迁路径）**：

| 阶段 | 现状实测/推算 | **D1–D4 无损等价栈** | **D1–D4 + D5 架构跃迁** | 加速比（无损 / +D5） |
| :--- | ---: | ---: | ---: | :---: |
| Step 1–3b (Prep/RQVAE/Sim) | `295s`（实测） | `~32s`（跳过无用 Sim） | `~11s`（缓存预处理） | `9× / 27×` |
| Step 3c (GenRec SFT 12ep) | `3,983s`（实测） | `~160–220s`（Roofline 估算） | `~35–50s`（Roofline 估算） | `18–25× / 80–114×` |
| Step 4a-GPU (27k 全量解码+扩展) | `~4,800–5,500s`（拆分估算） | `~35–50s`（Roofline 估算） | `~15–20s`（Roofline 估算） | `~100× / ~250×` |
| Step 4a-CPU (Reranker/Pareto/OPE) | `~3,000–3,700s`（实测外推） | `~45–70s`（实测+GPU 估算） | `~45–70s` | `~50–75×` |
| Step 4b (Stage 8 4ep + 27k 解码) | `~15,787s`（实测） | `~125–155s`（Roofline 估算） | `~40–60s`（Roofline 估算） | `~100–125× / ~260×` |
| **全链路端到端总耗时** | **`28,607s` (`7h 57m`)** | **`~400–527s` (`6.7–8.8m`)** | **`~146–211s` (`2.4–3.5m`)** | **`54–72×` (Track A++ `90–118×`) / `135–196×`** |

> **关键结论**：纯工程无损等价栈 **D1–D4** 即可让 6h45m Track A++ 本身实现 **`90–118×`**、含从零 SFT 端到端 **`54–72×`**；受阿姆达尔定律约束，要让**含 12-ep SFT 在内的全链路稳定突破 `100×`（<4.8m）**，必须叠加 **D5** 击穿 SFT/Stage 8 剩余的 6-token 历史展开底噪。

---

## 3. 按性价比排序的 Top 5 优化方向

### 方向 1（P0｜最高 ROI）：Stage 8 A-GEN+ 重构 — 消除 `len(mb)=1` 退化、重复双前向与 `ref_policy` 重算
- **【现状与证据】** Stage 8 耗时 **`~263m`（占总时长 55.2%）**，T4 显存仅用 **`1.23/15.36 GiB`（8%）**（`v15_full_execution_report.md:12`）。`posttrain/v15_residual_agen.py:835` 中每个样本含 `24` 候选，当 `d_bs=32` 时 `24+24>32` 强制 **`len(mb)==1`**，造成 **216,608 次 `B=1` 前反向** + `L875` **649,824 次 `.item()` 同步**；`L603` `_compute_anchor_token_forward_kl` 对已在 `toks_list` 内的 `anchor_toks` 额外重跑 1 次完整 `policy` 前向 + 每 epoch 重算冻结 `ref_policy`（每用户 8 次）；ORG/AD 拆分打乱导致历史 prefill 算 2 遍，且 `posttrain/v14_personalized.py:757` 将 KV 复制 24×；`models/utils.py:18-33` 令 T4 跑纯 FP32。
- **【第一性原理方案】** 推翻「按分支拆分微批 + 逐候选拷贝 KV + 每 epoch 重算冻结 teacher」旧假设：(1) 一次性 FP16 批量预计算冻结 `ref_policy` 在 `anchor_toks` 的精确概率 `ref_p`（`54,152×5×1040×2B = 563 MB`，精确零损存 50 GiB Host RAM，`<3s`）；(2) 直接复用 `score_conditional_item_logprobs` 产出的 `sft_anchor_pos` logits 计算 Token-KL，**删掉 2 次全序列冗余前向**；(3) 按用户聚合（1 次 prefix 覆盖 24 ORG + 24 AD）并构建候选 **Trie-Tree 去重 Mask**（共享 `<ORG>/<AD>` 与 `c0..c2` 节点，240→~140 token），配合 **Shared-Prefix Split-SDPA**（0 KV 复制）与 **T4 原生 FP16 + `GradScaler`**（长度分桶 `B=32` 用户，每 epoch 仅 1 次 `.item()` 同步）。
- **【收益与风险边界】** Stage 8 **`~263m → ~2.1–2.6m`（~100–125×）**（估算：T4 FP16 Roofline `25M tok × 121 MF / 27 TF ≈ 112s`，与结构乘子 `8× FP16 × 4× 消B=1/sync × 2× 去anchor双前向 × 2× 共享前缀树 ≈ 128×` 吻合）。100% 数学等价；风险在于 FP16 下需强制 RMSNorm/softmax/KL 走 FP32 防下溢，且用户级成对采样需确认 4-ep `token_fkl` 收敛轨迹一致。
- **【独立验证方法】** 加载真实 `stage7_candidate_pool_cache.pt` 跑 1,000 用户 1-ep 对照：断言 `|loss_diff|<1e-3`、`token_fkl` 偏差 `<2e-3`、0 NaN、峰值显存 `<8 GiB`、步吞吐 `>=80×`。

### 方向 2（P0｜极低风险高收益）：CPU OPE / PermGain / 90 点 Pareto — 缓存去重 + GPU Tensor-Tree HGBDT + 矩阵化评估
- **【现状与证据】** `scripts/run_v15_residual_agen.py:285-295,364-365` 对 5 臂调 `_eval_arm_full` + `compute_paired_ope_comparison` 触发 **78 次** `HistGBDTCrossFitDirectModel.__call__`（`eval_ope/unbiased_ope.py:740`，`eval_ope/v14_guardrails.py:68` 单 `PermGain` 占 55 次），本地 12 核实测单次 593k 行 `9.26s` → 78 次 **`1,047s`**（Colab Xeon 推算 **`30–45m`**），且 `logged_dm(593k)` **78 次完全相同**；`posttrain/v15_residual_agen.py:524` 90 点 Pareto 每次重做 200 次无用 Bootstrap、纯 Python `for idx in range(593029)`（`unbiased_ope.py:828`，实测 `46.3s`）、重分组 `val_df`（`15.2s`）及 244 万次 `_select_ad_positions("fatigue_aware")`（`models/genrec/trie.py:290,334`，实测 `69.2s`）；`v14_personalized.py:182` `user_author_aff` 字典查找 11 遍（实测 `17.1s`）且 Stage 6/8 重复算 `predict_decomposed(6.53M)`。
- **【第一性原理方案】** 推翻「每指标/每格点从原始 DataFrame 独立重算 + CPU 逐行遍历 20 棵树」旧假设：(1) 引入只读 `OPEEvalContext`：`logged_dm` 全局仅算 **1 次**（78→1），每臂 `slate_dm` 缓存跨 `pos_dr/emp_prop/PermGain/paired` 复用，`PermGain/paired` 走 utility-only 路径；(2) 将已拟合的 sklearn `HistGBDT`（depth≤5, ≤80 树）无损导出为规则张量，在 T4 GPU 上执行 **5 步向量化 Tensor-Tree Traversal**（`593k` 行 `<0.05s`，同步加速 `ResidualKLLCBReranker.predict_decomposed` 与 `_estimate_item_offsets`）；(3) 90 点 Pareto 预索引 CSR/int64 数组 + 点估零 Bootstrap + 常量 `(28,10)` 非连续布局矩阵一次 GEMM（`0.77s → <2ms`），并缓存 Stage 6 `expanded_pool` 打分直供 Stage 8；(4) `user_author_aff` 换排序 `int64` 键 `(u<<32)|a` + `np.searchsorted`。
- **【收益与风险边界】** CPU 评估+Pareto+Reranker 推理 **`~50–65m`（Colab 推算，M-series 实测 `~20m+`）→ `~45–70s`（~50–75×）**。100% 数值等价且 `eval_locked/` 零改动；风险边界为 Tensor-Tree 需严格对齐 sklearn 分箱阈值与 NaN 路由分支。
- **【独立验证方法】** 对比新旧 `dm_cal` 与 `ResidualKLLCBReranker` 预测（`max_abs_err < 1e-6`）；全量 90 点 Pareto 选参 `(gamma, beta_org, beta_ad)`、`item_dr`、`PermGain`、`NDCG@10` 逐位一致（`<1e-6`），`tests/test_v15_autonomous.py` 全绿。

### 方向 3（P0｜击穿显存墙）：27k 全量解码 — Split-Prefix 零复制 KV-Attention + 单次流式融合 + Trie 单链折叠
- **【现状与证据】** `v15_full_execution_report.md:12` 实测 `eval_bs=4, beam=128` 峰值显存 **`12.69/15.36 GiB`**，迫使全部 3 次 27k 解码锁死 `eval_bs=4`（6,769 批 FP32，估算占 Stage 1–7 **`~70–95m`**）。根因：`models/genrec/model.py:65` `torch.cat([pk, k])` 与 `models/genrec/trie.py:153,230` `_gather_kv_cache` 将前缀 KV **物理复制 128×** 且 3 份副本并存（`3×3.64 GB`）；`scripts/run_v15_residual_agen.py:200,208,214` 对同一冻结 `sft_model` 重复跑 **3 次全量 27k Prefill**；AD 仅 76 商品却跑 `beam=128`；`7,583` 商品落在 `256^3=16.7M` 桶（碰撞 `1.6%`），第 2 步后绝大多数 beam 为单子确定性链却仍逐 token 拷贝 KV 跑 3 步。
- **【第一性原理方案】** 推翻「按 beam 复制整段历史 KV + 分阶段重做 prefill + 单链逐 token 解码」旧假设：(1) **Split-Prefix FP16 Attention**：分离只读 `K_prefix (B,H,L_p,Dh)` 与极短 `K_gen (B,beam,H,≤5,Dh)`，`Q (B,H,beam,Dh)` 对 `K_prefix` 执行单次 Tensor Core GEMM 并以 online-LSE 合并 `K_gen`——`B=64, beam=128` FP16 总 KV 仅 **`73 MB`（降 180×）**，`eval_bs` 放大至 `64–128`；(2) **单次流式融合 Pass**：单次 prefill 驻留 `K_prefix`，当场完成 ORG(128)/AD(cap=76) 搜索、`sft_recs` 生成与 `~37` 扩展项 logprob 评分（3 次 prefill → 1 次）；(3) **Trie 单链折叠**：`out_degree==1` 后缀链改为 1 次并行 teacher-forcing 前向求精确 log-prob 和。
- **【收益与风险边界】** 全部 27k 解码（Stage 3/4 + Stage 8 后置）**`~75–100m` → `~45–55s`（~80–120×）**（Roofline 估算：`29M tok × 40.3 MF / 26 TF ≈ 45s`，HBM 读带宽降 ~100×）。数学等价；风险在于 LSE 合并需 FP32 累加，且 `sft_recs` 复用同 `K_prefix` 跑精确 beam-24（仅多 `<3s`）以保证与旧 anchor 零剪枝差异。
- **【独立验证方法】** 2,000 真实上下文对照：Top-10 slate 完全一致率 `100%`、候选 `log_pi0` `max_abs_err < 1e-3`、`eval_bs=64, beam=128` 峰值显存 `<2.5 GiB`、T4 吞吐 `>=60×`。

### 方向 4（P1｜SFT 底座加速）：T4 原生 FP16+GradScaler + 动态长度分桶/Packing + 跳过无用 Simulator
- **【现状与证据】** `v15_track_a.log` 实测 Step 3c GenRec SFT **`66m 23s`（`3,983s`, 13.9%）**，Step 3b User Simulator **`3m 32s`（`212s`）**。`models/utils.py:18-33` 仅对 `major>=8` 开 bf16，令 T4 (`sm_75`) 回退纯 FP32（丢 8× TC）；`models/genrec/train_sft.py:199,204` 静态补零至 `T=319`，但 `train` 均长仅 37.1 条交互（正+负反馈约 12–18 项 ≈ `75–110` tok），浪费 **~65–70% PAD FLOPs**；无模拟器 Track A++ 仍强跑 `train_and_freeze_simulator` 与 SFT 末尾 2k 模拟评估（`train_sft.py:641`）。
- **【第一性原理方案】** 推翻「T4 禁混合精度 + 静态最大长补零 + 强绑定代理模拟器」旧假设：(1) 为 `sm_75` 启用 **FP16 autocast + `GradScaler`**（RMSNorm/CE 保持 FP32）+ `torch.compile(mode="reduce-overhead")`；(2) `SIDSequenceDataset` 切换 **Sequence Packing（块对角因果掩码）或动态长度分桶**消除 PAD 计算；(3) 为无模拟器轨道增加 `--skip-sim-eval`（不碰 `eval_locked/`），跳过废弃 212s 模拟器训练与重复 2k 解码。
- **【收益与风险边界】** Step 3b+3c **`4,195s (70m) → ~160–220s (2.7–3.7m)`（~19–26×）**（Roofline 估算：`35M 有效 tok × 121 MF / 28 TF ≈ 151s`）。100% 同架构同超参（`eff_bs=512`）；风险在 FP16 `GradScaler` 初始几步可能跳过溢出更新，需校验 12-ep 收敛曲线。
- **【独立验证方法】** T4 完整 12-ep SFT 对比：`train_sft_loss` 差 `<0.01`、27k `Real NDCG@10 >= 0.0341`、0 NaN、壁钟耗时 `<240s`。

### 方向 5（P2｜冲刺 >100× 全链路）：范式跃迁 — 历史项级 SID 压缩（Hierarchical Item-Level Prefix）
- **【现状与证据】** D1–D4 落地后总耗时已降至 `~6.7–8.8m`（`54–72×`），剩余最大阿姆达尔瓶颈为 SFT（~3m）与 Stage 8（~2m）中 **48 历史项 × 6 token/item = `289` 历史 token 展开**（`models/rqvae/train_rqvae.py:72`，且 `dedup` 位 98.4% 恒为 0）。
- **【第一性原理方案】** 推翻「已知历史商品必须展开为 6 个自回归子 token 逐位注意」旧假设：历史侧将每个商品的 6 个 SID token 嵌入求和/线性融合为 **1 个 Item-Level Prefix Token**（历史长度 `289 → 48`，**压缩 6×**），仅目标项保留 6-token 自回归 Trie 头（完整保留 PEPNet、双反馈、零重排 A-GEN+ 与 Trie 约束）。
- **【收益与风险边界】** 在 D1–D4 基础上将 SFT（`~180s → ~35–50s`）、Prefill 与 Stage 8（`~125s → ~40–60s`）再提速 **3–4×**，全链路端到端压至 **`~2.4–3.5m`（`135–196×`）**（Roofline 估算）。**风险边界**：属模型架构变更，不兼容旧 checkpoint，必须经严格精度门禁后方可替换默认主干。
- **【独立验证方法】** 同数据同种子 A/B 对照，硬门禁：`v15_agen_plus_e2e` `Real NDCG@10 >= 0.0341`、`item_dr >= 2.066`、`strict_dm_free_gain_passed=True`、`AdRatio=0.200 / 0` 违规。

---

## 4. 落地优先级与分期里程碑

| 阶段 | 组合 | 预估端到端耗时 (T4) | 端到端加速比 | 正确性/稳定性门槛 |
| :--- | :--- | ---: | :---: | :--- |
| **Phase 1（P0 无损冲刺）** | **D1 + D2 + D3**（不动 SFT 权重） | `477m → ~74m`（Track A++ `405m → ~3.4–4.5m`） | Track A++ **`~90–118×`**（E2E `~6.4×`） | 复用现有 `genrec_sft.pt`，零权重漂移，逐字段回归 `<1e-3`/`<1e-6` |
| **Phase 2（P1 全链路无损）** | **+ D4**（FP16+Packing+跳 Sim） | **`~6.7–8.8 min`** | 全链路 **`~54–72×`** | 12-ep SFT 复现 `NDCG@10 >= 0.0341`，0 NaN / 0 OOM |
| **Phase 3（P2 破百倍架构）** | **+ D5**（Item-Level Prefix） | **`~2.4–3.5 min`** | 全链路 **`~135–196×`** | 完整 Track A++ 无偏 OPE 门禁持平或超越 `v1.5.0-agen-verified` |
