# AutoGenRec-Evo：去水分技术复盘、简历与面试指南（`v0.1 → v2.2` 诚实校准版）

> **项目定位（去水分口径）**：面向受控公开基准的「生成式推荐离散表征（RQ-VAE）× 离线 RL 代理过优化（Goodhart）因果证伪 × 推理前缀注意力优化」科研工程验证平台，**绝不冒充千万级线上混排生产落地，绝不夸大算子或统计显著性边界**。

## 一、核心技术指标与诚实工程边界总表（`eval_locked/` 零改动）

| 模块 / 阶段 | 真实代码实现与实验硬数据 | 必须主动说明的诚实边界（防面试暴雷红线） |
| :--- | :--- | :--- |
| **Goodhart 因果证伪（v1.2）** | `593,030` 条 `is_rand=1` 随机曝光日志构建 IPS/SNIPS/5-Fold HistGBDT DR；9 臂仿真器分数 vs 无偏 DR **`ρ = -0.3167`**，无约束 GRPO 代理涨 `3.33×` 但真实 `SNIPS -0.374 / NDCG -60.9%` | `ecpm_proxy` 系公开集无竞价日志下由时长、历史 CTR 与曝光线性构造的**合成商业化代理指标**，非真实广告竞价收入 |
| **自回归生成式端到端（v1.5 A-GEN+）** | **`19.47M` 8 层 Decoder-only + Trie 受约束自回归 Beam-24 解码**；结合 `rand_cal` 闭式目标与 8:2 ORG/AD 全 Trie Token-KL 蒸馏，**`item_dr = 2.0660 (+20.1%, [+0.106, +0.599])`** 且 **`Real NDCG@10 = 0.0341` 零掉点** | 仓库内混排为 `<ORG>`/`<AD>` 独立生成后的受约束规则插槽（固定 `{3,6}` 或 28 布局枚举，保 `AdRatio=0.200`、0 连出广告），未建模列表级多槽自回归外部性 |
| **7.5K 小词表全库内积对照（v2.0 / v2.1）** | `V20UnifiedGenRec` 切换为 **7,583 原子 ID Embedding + SID 残差的双塔/SASRec 全词表矩阵内积 (`score_full_catalog`) + 全库 Soft-AWR**：v2.0 (`4.31M`) `ΔDR +31.2%` / `ΔSNIPS [+0.105,+0.942]` 双 CI `>0`；v2.1 (`19.5M`) `ΔDR +18.45% [+0.066,+0.552]`、`hate_snips = 0.00000` | **并非自回归生成解码**（不可吹“自回归解码比 Trie 快 `17.4×`”，千万级大词表下全库暴力内积不可行）；`strict_dm_free_gain_passed` 仅校验 `ΔDR` 95% CI `>0` 与 `ΔSNIPS/ΔIPS > 0` 点估计，v2.1 无模型 `ΔSNIPS [-0.086,+0.588]` 与 `PermGain [-0.019,+0.424]` **95% CI 均微跨零** |
| **RQ-VAE 碰撞治理与适用边界（v1.3 → v2.2）** | 4L 末层 log-domain Sinkhorn + InfoNCE：KuaiRand 7.5K 低熵脱敏表格碰撞 `27.7%→50.9%`（3/3 负于 Random-ID）；KuaiRec 2.0 融合 `bge-small-zh-v1.5` + 12 静态属性碰撞 **`0.65%–0.75%`**，Cold-30% 3-Seed 胜 Random-ID (`+34.0% WR / +39.3% NDCG`)；Taobao-MM 200K 多模态 SCL 实现 **`100%` 码本利用、`1.66%` 碰撞、`195.31×` 参数压缩（`27.5×` 显存压缩）** | KuaiRec 下游解码器为轻量 `<1M` 模型（无广告混排）；**v2.2 Taobao-MM** 仅用 `2/161` 训练分片（`687K` 行，`~1.2%` 子集）跑 `d=64` 微型 DIN CTR（非生成式），且已修复历史跨用户负采样 Bug 为**同用户上下文 + 商品池 99 未交互负样本候选排序**（旧报告 `Recall/NDCG` 不可引用） |
| **GPU 推理优化 vs CPU 向量化（v1.5.2）** | **真 GPU 核心亮点**：`GenRecDecoder.forward_split_prefix` 零拷贝共享前缀两阶段 Online-LSE 注意力（T4 FP16 同批次 **`3.78×` 提速、Beam-128 KV 峰值显存降 `37.11×`**，`4,508.7→121.5 MB`）+ `SemanticIDTrie.get_chain_tables` 单孩子链折叠（融合单次 Prefill+Beam-128 **`7.34×` 提速**） | **严禁吹“`151.38×` CUDA GEMM”**：D2b `151.38×`（`0.45s→3ms`）实为 **CPU NumPy `(5000,8)@(8,28)` 矩阵化替换三层 Python 循环**；D1 `34.15×` 含修复 Legacy 基线 `bs=1` 退化与冻结 `ref_policy` 重复前向（纯 FP32 修复 `4.55×` + T4 FP16 AMP） |
| **防作弊调优框架（`agent_harness`）** | `eval_locked/` SHA256 只读锁 + 双层配置白名单 + 加固 AST 沙箱（9/9 逃逸拦截）+ 失败反思记忆 + 反事实测试篡改 `0.0` 泄漏单测 | **实为后训练超参（15 项 YAML）与 `evolvable_strategy.py` 标量/逐元素优势钩子自动调优框架**（非自主进化模型架构；v1.2 证伪仿真器后 v1.3+ 改为基于 `rand_cal` 闭式/蒸馏对齐） |

---

## 二、去水分简历 STAR 模板（校招 / 实习稳健可深挖版）

**AutoGenRec-Evo：生成式推荐 RQ-VAE 离散表征、离线 RL Goodhart 因果证伪与共享前缀推理优化**
- **Situation & Task**：针对推荐后训练中离线用户模拟器 **Goodhart 代理过优化**、RQ-VAE 语义 ID 碰撞及适用边界不清、以及自回归 Trie Beam Search 前缀 KV 显存膨胀问题，在 **KuaiRand-Pure**（`59.3` 万随机曝光 OPE）、**KuaiRec 2.0**（`99.6%` 稠密冷启动）与 **Taobao-MM**（20 万商品多模态码本压缩）公开集上开展方法论实证与推理优化。
- **Action**：
  1. **离线 RL 代理过优化证伪与无仿真器自回归对齐（v1.2 → v1.5 A-GEN+）**：基于随机曝光日志构建 IPS/SNIPS/5-Fold Cross-Fit HistGBDT DR 与簇 Bootstrap 评估器，量化揭露同源模拟器 GRPO 的负相关（`ρ = -0.3167`）；废除有偏模拟器，提出先序 `rand_cal` 闭式 KL-LCB 目标与 **8:2 ORG/AD 全 Trie Token-KL 自回归蒸馏（`19.47M` Decoder-only）**，并与 7.5K 小词表原子 ID + SID 残差双塔全库内积 Soft-AWR（v2.0/v2.1）做跨范式边界对照（采用合成 `ecpm_proxy` 与受约束规则版位插槽）。
  2. **4L Sinkhorn RQ-VAE 碰撞治理与跨数据集边界实证**：实现 KMeans 初始化、死码重置、末层 log-domain Sinkhorn 与 InfoNCE 对齐；对比 7.5K 低熵表格、KuaiRec 2.0 中文语义冷启动及 Taobao-MM 200K 多模态向量码本压缩，并将 v2.2 排序评测规范为严谨的**同用户历史上下文 + 99 未交互商品候选排序**。
  3. **共享前缀注意力推理加速与防泄漏评测沙箱**：实现 `forward_split_prefix` 零拷贝两阶段 Online-LSE 注意力与 Trie 单孩子链折叠；通过 CPU NumPy 矩阵化与 `OPEEvalContext` 缓存加速离线评测；构建 SHA256 只读锁 + AST 白名单沙箱的后训练超参/优势钩子调优 Harness。
- **Result**：
  - **无偏对齐与诚实统计区间**：自回归生成主线 **v1.5 A-GEN+** 在 `rand_ope` 上取得 **`+20.1%` DR（`[+0.106, +0.599]`）且 `Real NDCG@10` 零掉点**；小词表内积对照线 v2.1 在 `hate_snips = 0` 护线下取得 `+18.45%` DR（同时如实观测到无模型 `ΔSNIPS` 与 `PermGain` 95% CI 微跨零的统计边界）。
  - **离散表征边界与参数压缩**：明确划定低熵小词表负结论边界；在 KuaiRec 2.0 Cold-30% 上碰撞率压至 **`0.65%–0.75%`**，3-Seed 击败 Random-ID（`+34.0% WR / +39.3% NDCG`）与 Text-kNN；在 Taobao-MM 200K 多模态向量上达成 **`100%` 码本利用率、`1.66%` 碰撞率与 `195.31×` Embedding 参数压缩（`27.5×` 显存压缩）**。
  - **推理显存与延迟优化**：T4 FP16 下 `forward_split_prefix` 实现同批次 **`3.78×` 解码提速与 Beam-128 KV 峰值显存直降 `37.11×`（`4,508.7 → 121.5 MB`）**，融合单次 Prefill+Beam-128 提速 **`7.34×`**；CPU NumPy 矩阵化将 5,000 用户 28 布局打分从 `0.45s` 降至 `3ms`。

---

## 三、资深面试官 6 大高频追问与诚实应答口径

1. **Q1：v1.5 A-GEN+ 和 v2.0/v2.1 `V20UnifiedGenRec` 在底层解码上有什么本质区别？到了千万级商品库怎么办？**
   - **诚实答法**：必须严格区分范式——**v1.5 A-GEN+** 是真正的自回归生成式推荐（8 层 Decoder-only 在 `SemanticIDTrie` 上跑 5-token Beam Search 解码 Semantic ID，无原子 Item ID 表，天然支持大词表扩展）；而 **v2.0/v2.1 `V20UnifiedGenRec`** 是为测试 7,583 小词表效用上限构建的「原子 ID Embedding + SID 码本残差」双塔/SASRec 全词表矩阵内积检索基线（`score_full_catalog` + `topk`）。千万级商品库下全库矩阵内积与全库 Soft-AWR 不可行，工业落地必须走 v1.5 自回归分层束搜索或双塔 ANN 粗排召回。

2. **Q2：GPU 推理优化的核心算子细节是什么？报告里的 `151.38×` 和 `34.15×` 怎么来的？**
   - **诚实答法**：真正硬核的 GPU 优化有两项：① **`GenRecDecoder.forward_split_prefix`** 避免把长度为 `L` 的用户前缀为 `M=128` 条 Beam 复制 `M` 份，而是分别计算 `Prefix-KV` 与 `Suffix-KV` 的注意力并用两阶段 **Online Log-Sum-Exp (`m_new = max(m_p, m_s)`)** 精确合并，在 T4 FP16 同批次下实测提速 **`3.78×`**、KV 峰值显存从 `4,508.7 MB` 压至 **`121.5 MB`（`37.11×`）**；② **`SemanticIDTrie.get_chain_tables`** 将 Trie 中单孩子确定性路径预编译折叠为跳转表，融合单次 Prefill+Beam-128 提速 **`7.34×`**。至于 D2b 的 `151.38×`（`0.4526s → 0.0030s`）是把 **CPU 上三层 Python `for` 循环布局打分替换为 NumPy `(5000, 8) @ (8, 28)` 矩阵乘法**，并非 CUDA GEMM；D1 的 `34.15×` 则包含修复早期 Legacy 基线 `batch_size=1` 微批退化与冻结 `ref_policy` 重复前向（纯 FP32 修复占 `4.55×`）再叠加 T4 FP16 AMP。

3. **Q3：公开数据集没有真实广告出价，你们的商业化收益和混排是怎么做的？**
   - **诚实答法**：KuaiRand-Pure 不含真实广告竞价日志，`ecpm_proxy` 是在预处理阶段基于视频时长、训练集历史 CTR 与曝光频次构造的合成线性代理，仅用于受控多目标冲突（时长 vs 变现 vs 负反馈）方法论验证。当前混排也不是列表级自回归逐槽生成，而是分别生成/打分 `<ORG>` 与 `<AD>` 候选后，通过受约束规则插槽（固定 `{3,6}` 或 28 种非连出广告布局带疲劳衰减打分）组装 Top-10，尚未建模真实线上槽间外部性。

4. **Q4：`strict_dm_free_gain_passed=True` 是否代表无模型 SNIPS 也统计显著？为什么静态爆款地板 `DR=3.12` 更高？**
   - **诚实答法**：不夸大门禁含义——源码中 `strict_dm_free_gain_passed` 要求的是 **配对 Cluster-Bootstrap `Δitem_dr` 95% CI 下界 `> 0`**（依赖 `rand_cal` 5-Fold Cross-Fit HistGBDT Direct Model 降方差），而对无模型 `ΔSNIPS` 和 `ΔIPS` 仅要求**点估计 `> 0` 同向**。在 v2.0 激进版中 `ΔSNIPS` 95% CI（`[+0.105, +0.942]`）确实严格 `> 0`；但在 v2.1 等容量护栏版中，虽然 `ΔDR = +0.3071 [+0.066, +0.552]` 显著，无模型 **`ΔSNIPS = +0.2416 [-0.086, +0.588]`** 与个性化置换检验 **`PermGain = +0.1858 [-0.019, +0.424]`** 的 95% CI 均微跨零。这也呼应了单品可加性随机日志天然偏爱全站高时长热门品（静态 `global_top10_floor` `DR=3.12` 但 `NDCG@10` 暴跌 `-75.8%`），因此必须同时汇报 `Real NDCG@10` 与 `PermGain` CI 边界。

5. **Q5：`v2.2 Taobao-MM` 实验的真实规模与负采样评测口径是什么？**
   - **诚实答法**：`v2.2` 旨在受限显存/磁盘（`<7 GB`）下验证 **200,000 真实淘宝多模态 SCL 向量上 4L 末层 Sinkhorn RQ-VAE 的码本压缩能力**（实测 `100%` 码本利用率、`1.66%` 碰撞率、`195.31×` 参数压缩 / `27.5×` 显存压缩）。需要坦诚说明三点边界：① 仅流式抽取了 `2/161` 训练分片（`687K` 行，约占全量 `1.2%`）且下游为 `d=64` 轻量 DIN Target-Attention CTR 模型（非生成式解码）；② `Random-ID` 基线为无类目特征、同超参 4-Epoch 对照（存在稀疏 ID 多轮过拟合，工业界 CTR 通常采用 One-Epoch + 类目交叉）；③ 早期脚本从全局测试集跨用户抽负样本预测分算 `Recall@10 / NDCG@10` 存在口径污染，现已在 `scripts/run_v22_taobao_mm_scaling.py` 中修复为**同一用户历史上下文下从商品池随机抽取 99 个未交互商品打分排序**，并通过用户偏置不变性单测验证。

6. **Q6：`agent_harness` 多 Agent 闭环到底自动改了什么？为什么 v1.3 之后没继续跑它？**
   - **诚实答法**：`agent_harness` 的真实定位是**带防篡改锁与 AST 白名单沙箱的后训练超参/优势钩子自动调优框架**——它只允许修改 15 个 YAML 超参/权重以及 `posttrain/evolvable_strategy.py` 中的 4–5 个标量/逐元素数学钩子（如组内优势标准化、KL 系数退火），绝非自主发明新神经网络架构。早期它在受控模拟器上验证了防作弊自动化流程（9/9 AST 逃逸拦截，`eval_locked/` 零改动）；v1.2 发现同源模拟器存在严重 Goodhart 负相关（`ρ = -0.3167`）后，后续 v1.3–v2.2 聚焦于先序随机日志 `rand_cal` 上的闭式重排、Token-KL 蒸馏与双约束 Pareto 网格搜索。
