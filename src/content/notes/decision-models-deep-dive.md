---
title: "零输出 Token 的「智能 if 语句」：2026 年决策模型（Decision Model）技术全景与图解"
description: "从谷歌 Gemini Decision 1/2 出发，深度拆解 Mammoth-1、Valen-Decision-1.5、Rev 与 this-that-model-1.0 四篇技术报告中的架构设计、Attention Mask、Prefix Trie、概率校准训练与数据构造配方。"
pubDate: 2026-12-17
category: "架构与调研"
tags: ["decision models", "llm", "attention mask", "prefix trie", "architecture"]
---

2026 年下半年，AI 工程界冒出了一个极其务实的新物种——**决策模型（System One Decision Model）**。

从 9 月 TypeSafe 推出 `Jev` 与 System One API，到 10 月 Base Labs 开源刷榜的 `Mammoth-1 / Elephant-1`，再到 11–12 月谷歌连续发布 `Gemini Decision 1` 和 `Gemini Decision 2`（端到端延迟压到 120–170ms、输入每百万 Token 仅 $0.10、**输出免费**），以及学术界与开源社区的 `Valen-Decision-1.5`、`Rev`、`this-that-model-1.0` 等工作——大家都在解决同一个生产痛点：

> 软件系统里充满了「写不进正则、但又不需要写一篇小作文」的条件分支：这条客服工单该分给哪个队列？这条 Shell 命令能不能无人值守执行？这张商品图有没有违规？
>
> 用传统生成式大模型（LLM）做这件事，要经历自回归逐字解码、漫长的等待、按输出 Token 计费，还要在业务代码里写一堆 JSON 解析器和失败重试逻辑。

**决策模型直接砍掉了解码循环（Decoding Loop）和解析器。** 调用方在请求里声明好封闭的候选集合（是/否、单选、有序量规评分，甚至视觉定位框），模型只做**一次前向传播（Single Forward Pass）**，**生成 0 个输出 Token**，直接返回一个经过概率校准的分布，供业务代码卡阈值自动路由。

![现代决策模型全景技术栈](/assets/notes/decision-models/fig4_decision_model_pipeline.png)

目前谷歌针对 `Gemini Decision 1/2` 尚未发表独立的学术级 Technical Report PDF（官方信息主要来自 Google DeepMind 博客和 Gemini Decisions API 文档），但同期开源与学术界已经放出了四篇含金量极高的硬核技术报告：

1. **Base Labs — *Mammoth-1 and Elephant-1***（Technical Report 005，2026.10，9B / 27B）
2. **Valen Team（上交 & 复旦）— *Valen-Decision-1.5***（`arXiv:2612.19976`，2026.12，0.8B–27B 多模态 + 视觉定位）
3. **Delip Rao & Chris Callison-Burch（UPenn）— *Removing Position Bias in Decision Models (Rev)***（`arXiv:2612.17970`，2026.12，4B / 27B）
4. **FLock.io & Oxford — *this-that-model-1.0***（`arXiv:2609.23886`，2026.09，1.88B 本地极速推理）

这篇文章结合这四篇报告，用配图把最容易卡壳的 **Schema-first、Prefix Trie、四种 Attention Mask、混合架构隐状态泄漏** 彻底讲透，再系统梳理它们的**输出头、校准损失函数与数据构造配方**。

---

## 1. 序列怎么排？彻底搞懂 State-first vs Schema-first

决策模型的每次请求包含两部分信息：

- **State（状态 $S$）**：等待判断的对象，比如一条用户工单、一份长 JSON 日志、一张图或 16 帧视频；
- **Schema（问题与选项定义 $P$）**：你要问的 $N$ 个问题及各自的候选选项描述。

在推理引擎（如 vLLM / SGLang）里，**Prefix Caching（前缀缓存）** 只能复用「开头完全一模一样」的那段 Token 的计算结果（KV Cache 和循环状态）。因此，**把谁放在前面，完全取决于你的业务里“谁不变、谁在变”**：

![State-first 与 Schema-first 对比图](/assets/notes/decision-models/fig1_state_vs_schema_first.png)

### State-first（状态在前）：1 份长状态 × 问 N 个不同问题

- **直觉场景**：拿一张 640×480 的图片（约 300 个视觉 Token）或一份 16K 的长工单，同时问 7 个问题——“这是什么运动？”“有人在踢球吗？”“比赛激烈程度几分？”“踢球的人在画面哪个位置？”
- **排布方式**：`[System | State S]` 放前面作为公共前缀，后面接问题后缀（Mammoth-1 每题一个独立后缀复用前缀缓存；Valen-1.5 直接把 $Q_1 \dots Q_N$ 打包进同一条后缀）。
- **省在哪**：长状态 $S$ 只编码一次，直接省去 $(N - 1) \times |S|$ 个 Token 的预填充（Prefill）计算。

### Schema-first（Schema 在前）：1 套固定规则 × 批处理 M 条不同短工单

- **直觉场景**：电商客服系统上线了一个固定分类器，里面写了 **50 条路由规则 + 20 个意图选项的详细定义**（光 Schema 就有 2,000 个 Token），接下来每天要处理 **100 万条长度只有 30 个字的短工单**。
- **为什么 State-first 在这里会亏惨**：如果把工单（State）放前面，每来一条新工单，序列开头就变了，Prefix Cache **彻底命中不了**！后面那 2,000 个 Token 的复杂 Schema 每条工单都要重算一遍。
- **Schema-first 的做法**（`this-that-model-1.0` 提出）：反过来排——

$$
\underbrace{\big[\,q_1, A_1, \dots, q_N, A_N\,\big]}_{\text{固定前缀 } P\text{（字节完全一致）}} \;\Big\|\; \underbrace{\big[\,S_i\,\big]}_{\text{第 } i \text{ 条新工单}} \;\Big\|\; \underbrace{\big[\,\text{slot}_1, \dots, \text{slot}_N\,\big]}_{\text{答案读取槽}}
$$

- **省在哪**：前缀 $P$ 的 Attention KV Cache 和线性层循环状态**全量请求只算一次并常驻显存**！处理 $M$ 条工单的总计算量从 $M \cdot (|P| + |S| + N)$ 断崖式降到 $|P| + M \cdot (|S| + N)$，省去了 $(M - 1) \times |P|$。而且选项越多、规则越复杂，省得越狠。
- 训练时把两种排布混在一起喂给模型，同一个权重就能同时胜任两种线上流量形态。

---

## 2. 为什么基座清一色是 Qwen3.5 / 3.8？

四篇开源报告不约而同选了 **Qwen3.5（0.8B–27B）或 Qwen3.8（27B）** 作为基座。它们都是典型的**混合架构（Hybrid Architecture）**：每 4 层为一组，前 3 层是 **Gated DeltaNet（GDN）因果线性循环层**，第 4 层才是标准 **Full Attention 层**。

GDN 层用一个固定大小的矩阵隐状态 $S_t$ 滚动压缩历史信息：

$$
S_t = S_{t-1}\,\alpha_t\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t
$$

复杂度是线性的 $O(L)$ 而非二次方的 $O(L^2)$，这让模型吞下 16K–32K 的长状态（整段对话记录、长日志、多页文档）变得非常便宜。但正如后面会看到的，**GDN 的循环状态也会带来一个极其隐蔽的架构陷阱**。

---

## 3. 图解四种 Attention Mask 设计

传统语言模型为了逐字生成，在 Full Attention 层用的是严格的下三角 **Causal Mask**（每个位置只能看自己和左边）。但决策模型**根本不需要逐字生成**，死守 Causal Mask 反而会白白损失大量信息。

下图把四篇报告里出现的四种 Full-Attention Mask 放在同一个 11-Token 的玩具序列上做横向对比（横轴是 Key，纵轴是 Query，深色表示允许关注，浅灰表示屏蔽）：

![决策模型的四种 Attention Mask 对比图](/assets/notes/decision-models/fig2_attention_masks.png)

逐个拆解它们的权衡：

### (a) Causal Mask（传统下三角）

- **缺陷一（状态理解不全）**：视频第 1 帧（`S1`）看不到第 4 帧（`S4`），长文档开头看不到结尾，缺乏全局上下文。
- **缺陷二（题干盲视选项）**：读到问题指令 `q1` 时还没看到后面的候选选项，模型不知道自己要关注状态的哪一维特征。
- **缺陷三（题间单向污染）**：排在后面的 `q2` 会看到前面 `q1` 的文本。

### (b) Block-Bidirectional（Base Labs `Mammoth-1 / Elephant-1`）

Base Labs 的核心架构创新：**保留 GDN 层为因果，仅把 1/4 的 Full-Attention 层改成“两块双向掩码”**：

- **Prefix 块（State）内部全双向可见**，但右上角整块全白——**Prefix 绝对不能看 Suffix**！这保证了只要状态不变，Prefix 的隐藏态和 KV Cache **零漂移**，跨问题/跨请求 100% 可复用。
- **Suffix 块（问题+选项）内部全双向可见**，且能看整个 Prefix。这样问题一上来就能结合所有候选选项去审视状态。
- **实测收益**：Base Labs 在固定数据下做消融，仅把 Causal 换成 Block-Bidirectional，Jev Decision Index 就从 **44.8 跳到 48.6**；Valen-1.5 在 0.8B 消融中也在 DecisionBench 涨了 **+4.10**、16 帧视频涨了 **+1.32**，训练耗时只多了 2.3%。
- **致命隐患**：Valen-1.5 在把多道题打包进同一个 Suffix 块时发现了一个惊人的外推崩溃——训练时每个状态最多打包 5–8 道题，但评测集 ACOS 一条状态塞了 **~58 道题**！因为 Block-Bidirectional 让 58 道题在后缀块里互相乱看，0.8B 模型在 ACOS 上精度直接暴跌 **19.21 个百分点**！

### (c) Question-Blocks / Bbox-Blocks（Valen-1.5 块隔离）

为了既保留 State 内部的双向理解与 Prefix Cache 复用，又防止多题互扰，Valen-1.5 引入了块隔离掩码：

- 每个问题块（`q1,r1`、`q2,r2`、`q3,r3`）都能看共享的 `Prefix` 和分隔符 `g`，**但不同问题块之间互不可见**（图中红色虚线框全灰）。
- 在其开源权重里，Valen-1.5 采用了 `bbox_blocks` 策略（非定位题共享块 1，后续每个视觉定位 `bbox` 题各占独立块），并在部署指南中建议：单次打包超过 8 题时，拆分成多个 $\le 8$ 题的小块并复用 Prefix Cache。

### (d) Prefix-Trie Tree Mask（UPenn `Rev` 树状选项隔离）

前面三种 Mask 虽然隔离了“不同问题”，但**同一道选择题的多个选项（A / B / C）仍然排在同一段文本里互相可见**，这就引出了决策模型最头疼的顽疾——**位置偏置（Position Bias）**，以及彻底解决它的 **Prefix Trie**。

---

## 4. 彻底搞懂 Prefix Trie 与混合架构的「隐状态泄漏」

### 为什么要折腾 Prefix Trie？

UPenn 的 `Rev` 论文实测了 9 个决策模型，仅把选择题的 4–5 个选项做循环移位（Cyclic Shift），**5 个商用模型里有 4 个改变了 10% 到 41% 的答案**（某商用 API 甚至高达 41.2%，正确答案放第 1 位答对 69%，放最后 1 位直接掉到 47%）。哪怕在训练时随机打乱选项（如开源模型 `Kev`），测完所有排列后仍有 **~27%** 的题会因为选项顺序不同而翻盘。

想要**从数学构造上 100% 根治位置偏置**，最直接的思路其实很朴素：

> **别把 A、B、C 写进同一个 Prompt！把每个选项拆成一条独立输入，各自单独给它打一个「是否匹配」的分数，最后把几个分数一起过 Softmax。**

这样一来，算选项 B 的得分时，模型压根不知道选项 A 和 C 的存在，更不知道它们谁排前面——只要精确计算，任意打乱选项顺序，概率分布绝对纹丝不动！

**但问题来了：太费算力。** 如果一段状态+题干有 72 个 Token，每个选项只有 9 个 Token，3 个选项独立跑 3 遍就要算 $3 \times 81 = 243$ 个 Token（如果一个请求里有 3 题共 8 个选项，就要重复算 8 遍大段状态）。

于是 **Prefix Trie（压缩前缀树）** 登场了——它其实就是数据结构里的字典树（Trie）：

![Prefix Trie 与混合架构 GDN 泄漏及 Path-GDN 解法图解](/assets/notes/decision-models/fig3_prefix_trie_gdn_leak.png)

如上图上半部分所示：

1. 先把每个选项按独立输入拼好并分别 tokenize；
2. 把开头一模一样的公共 Token 前缀合并成一个节点——`System + State` 合并成唯一的 **Root（54 tokens）**，同一道题的题干合并成中间节点 **Q1（18 tokens）**，到选项文本才分叉成 3 片叶子（各 9 tokens）；
3. 整棵树只剩 $54 + 18 + 27 = 99$ 个 Token（在多题复杂请求下，Rev 实测省去约 **7×** 的前向 FLOPs）；
4. **位置编码对齐**：3 片兄弟叶子 `Leaf A / B / C` 的位置编码都从父节点末尾 `72` 重新开始（`pos: 72..80`），而不是顺着往下排！

### 纯 Transformer 够用了，为什么 Qwen3.5 会“漏水”？

为了送进 GPU，压缩前缀树最终要按深度优先（DFS）展平成一条 1D 序列：`[Root P] [Q1] [Opt A] [Opt B] [Opt C]`。

- 在**纯 Attention 的 Transformer** 上，只要加上图二 (d) 的 **Tree Attention Mask**（让每个 Token 只看自己在树上的祖先 + 自己）并复用位置编码，兄弟分支之间就彻底隔离了。
- 但在 **Qwen3.5 这种混合架构** 上，**只加 Attention Mask 会彻底翻车**！因为它的 **3/4 网络层是 Gated DeltaNet（GDN）循环层**，GDN 包含一个宽度为 4 的因果卷积和矩阵循环状态 $S_t$，**这两个算子压根不读 Attention Mask**！
- 顺着展平序列往前算时，`Opt A` 最后 3 个 Token 的卷积窗口和最终循环状态 $S_A$ 会像水流一样直接灌进紧跟在后面的 `Opt B` 和 `Opt C`（图三左下角）。Rev 论文一测吓一跳：把已经训好的 Rev 权重关掉 GDN 隔离、仅靠 Tree Attention Mask 跑，400 道单选题里 4B 模型瞬间有 **189 题翻盘**、27B 有 **126 题翻盘**，而且强烈偏向排在最前面、唯一没被污染的选项 A！

### Rev 的解法：Trie Attention + Path-GDN + 逐比特确定性

Rev 在混合架构上给出了优雅的工程解法（图三右下角）：

- **Attention 与 FFN/投影层**：依然直接在压缩 Trie 上跑一次（用 PyTorch FlexAttention + DFS 区间判断 $\ell_a \le \ell_v < u_a$），吃满前缀共享的红利；
- **GDN 循环层采用 Path-GDN**：把每条「根→叶」路径的索引 gather 出来，按长度分桶补零，**每条路径独立从全零卷积窗口和零状态 $S_0$ 并行跑完 GDN**，再 scatter 回 Trie。论文对比了直觉上更省计算的「按树深度逐层分叉状态（Level-by-level state forking）」，发现 Path-GDN 虽然在 GDN 层重复算了前缀，但 CUDA kernel 启动次数少了 **17.9×**、异步内存拷贝少了 **205×**，实际训练吞吐反而快了 **10.4×**！
- **干掉最后的 bf16 浮点抖动**：即使数学上完全等价，GPU 在 bf16 下求和顺序不同仍会让极少数近乎平局的题翻盘（4B 翻 1 题、27B 翻 3 题）。Rev 补上最后两刀——① **Canonical Packing**（建 Trie 前按选项 key 排序，固定 FlexAttention 128-token 分块累加顺序），② 把 B200 上偶发非确定性的 FLA Triton 输出核替换成 **FP32 cuBLAS**——最终在 600 题全部 $K!$ 种排列（共 20,000 次请求）上实现 **0 翻盘、bf16 概率逐比特完全一致（Bit-identical）**！

> 一个小彩蛋：Rev 论文实测谷歌的 `gemini-decision-1` 之所以循环移位不变，是因为其 API 服务端在送进模型前直接按 option key 排序了；固定 key 名只调换选项描述内容时，底层模型本身依然存在顺序效应。

---

## 5. 不生成 Token，答案从哪读出来？（四大 Readout Head 流派）

既然没有自回归解码，模型前向传播结束后，怎么从隐藏态 $h_t$ 里变出概率分布？四篇报告展示了四种主流设计：

| 流派 | 代表模型 | 实现机制 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **1. Unembedding 字母切片** | Mammoth-1 / Elephant-1、this-that-model-1.0 | 选项映射为单 Token 标签（$\le 10$ 用 `A..J`，最多 255 个单 Token 字符串），在答案槽 $h_{t^*}$ 只取 LM Head 对应这 $k$ 行的内积做 Softmax | **零新增参数**；输出支持集严格等于声明选项，非法格式在数学上不可表示 |
| **2. Yes/No Log-odds 逐项打分** | Rev、Prism-1 | 每个选项走独立路径，在路径末尾直接读 $z_{jk}=(E_{\text{YES}}-E_{\text{NO}})^\top h_{jk}$，跨选项统一做 Softmax | **零新增参数**（复用词表 `YES/NO` 嵌入行并联合微调）；天然匹配 Prefix Trie 选项隔离 |
| **3. Pointer / MLP-Mixer 专用头** | Kev（Pointer）、Valen-1.5（MLP-Mixer） | Valen-1.5 把 `[状态均值, 指令均值, 候选均值, readout]` 四路角色向量投影至 $\mathbb{R}^{4\times 256}$，过 2 层 FP32 MLP-Mixer 独立输出每个候选的 logit | 不依赖选项字母 Token；需新增少量头参数并在微调初期先冻结 Backbone 热身 |
| **4. Anchor-Free 视觉定位头** | Valen-1.5 独有 | 借鉴检测器 FCOS，双层 MLP 让 readout 给每个视觉网格 Token 打分布 $\pi_n$ 并回归四边距离 $\delta_n=(l,t,r,b)$；取最高概率网格的框，框内所有网格概率质量之和即为置信度 | **同一次前向同时做分类与定位**，无需先抽候选框（27B 处理 1 图 6–7 题仅 ~142ms） |

---

## 6. 训练方法：如何训出“敢卡阈值”的校准概率？

对决策模型来说，**准确率高但乱自信的模型在生产环境里是灾难**。你希望当模型说“95% 确定是退款工单”时，真实正确率真的接近 95%，这样才能放心把高置信请求全自动放行、低置信请求转人工或大模型。

### 损失函数标配：Cross-Entropy + Brier Score（严格正常评分规则）

`Mammoth-1 / Elephant-1`、`Valen-1.5`、`this-that-model-1.0` 一致采用**交叉熵 + Brier Score 联合损失**：

$$
\mathcal{L}_{\text{dec}} = -\sum_{k=1}^{K} y_k \log p_k \;+\; \lambda \sum_{k=1}^{K} (p_k - y_k)^2
$$

- Base Labs 直接取 $\lambda = 1$。纯交叉熵在极少数难例上容易梯度爆炸或把概率推向极端（0.9999），Brier Score 直接在概率空间做 L2 平方惩罚，强迫模型“拿不准就老实给平滑分布”，只有输出真实后验概率时损失才唯一最小。
- **有序评分题（`score`）加 RPS**：Valen-1.5 针对 0–4 分这类有序量规，额外加上 **Ranked Probability Score（RPS）**，比较累积分布函数之差的平方，让“把 0 分猜成 4 分”的惩罚远大于“猜成 1 分”。
- **视觉定位损失**：Valen-1.5 在真值框内以中心点建截断高斯分布 $y_n^{\text{tok}}$ 作为软权重，联合优化 `Token CE + 5·L1 + 2·(1 - GIoU)`。
- **单次随机结果下的无偏训练**：`this-that-model-1.0` 考虑了强化学习/线上反馈场景——环境不会告诉你真实概率 $q$，只反馈一次成败 $y \sim \text{Bern}(q)$。作者用 $M=32$ 次采样构造 U-statistic 无偏估计 Brier 奖励中的 $\|p\|^2$ 项，并减去配对控制变量（paired control variate）降方差，让模型只看单次 0/1 结果也能把概率逼近真实解析概率 $q$。

### 训练配方：全参微调 + 极少 Epoch + 极低学习率

一个非常反直觉但一致的工程发现是：**把一个强 LLM 改造成顶尖决策模型，其实只需要全参微调 1 个 Epoch！**

- **Mammoth-1 (27B) / Elephant-1 (9B)**：在 6.21M 样本上**只训 1 Epoch**（冻结视觉编码器），AdamW（$\beta=(0.9,0.95)$，weight decay = 0），峰值学习率极低——9B 用 **$3.5\times 10^{-6}$**，27B 用 **$2.7\times 10^{-6}$**（3% 线性 warmup + cosine decay，grad clip 1.0，bf16 + FSDP + gradient checkpointing）。9B 用 128×H100 跑 5,546 步，27B 用 72×GB300 跑 9,859 步，一周内即冲上 Jev Decision Index 榜首。
- **Valen-1.5**：因加了随机初始化的 MLP-Mixer 与 FCOS 头，采用**两阶段训练**——先冻结主干训 1 Epoch Head Warm-up，再全量联合微调。
- **this-that-model-1.0（消费级单卡 + 无损回滚）**：1.88B 模型用 8-bit Adam + gradient checkpointing + token-bucketed batching（把 $(B,T)$ 形状锁在约 24 种，防止反复重编译 kernel），直接塞进**单张 16GB 笔记本显卡**做全参微调；上线时采用权重插值 $\theta(\lambda) = \theta_0 + \lambda(\theta_\star - \theta_0)$，只需改一个标量 $\lambda$ 就能逐比特精确回滚。

---

## 7. 数据构造：真正拉开代差的“补奶酪洞”工程

Base Labs 在报告第一句话就点破了真相：**“Training a frontier decision model is about data, data, data.”**

他们记录了 9B 模型从 Mix 1 到 Mix 8 的完整进化曲线：

- **暴力扩量阶段**（Mix 1 的 254K → Mix 4 的 4.19M，扩量 16 倍）：Jev Decision Index 从 **45.5 → 66.0**；
- **精修数据与加拒答阶段**（Mix 4 → Mix 7 的 5.98M）：数据量涨幅不大，**光靠加入拒答训练 + 审计修错标/删捷径题，又硬生生涨了 +7.9 分**（其中 Mix 5 只多 4% 数据就飙升 5.5 分！），Mix 8 最终定格在 **74.0**。

### 数据配比长什么样？（以 Base Labs 6.21M Mix 8 为蓝本）

- **核心决策技能合成数据（3.62M / 58.3%）**：按知识推理、语言、工具自动化、检索分类、审美五大类拆解难题成因，用强模型（如 DeepSeek V4-Pro、GLM-5.3）定向生成。
- **安全与拒答（1.00M / 16.1%）**：有害内容拦截、无合适工具时的 tool-call refusal、知识盲区拒答。
- **裁判与垂直专业领域（1.00M / 16.1%）**：Rubric 打分、双回答盲测、可验证数学评判，以及法律/金融/医疗专业决策。
- **公开数据改写 + 程序精确计算题（0.59M / 9.5%）**：61 个商用许可公开集的 93 个任务 + 25 个社区决策集（其中 **1/3 保留了人类投票的软标签 soft labels**，对校准极其珍贵）+ 程序精确算真值的合成题（比如给定欺诈先验和条件概率，程序算精确贝叶斯后验）。

多模态方面，Valen-1.5 把 RefCOCO/COCO 框和 Mind2Web / OS-Atlas / ShowUI 的 GUI 截图与常规 `choice`/`predicate` 混编在同一个多题请求里（限制 $\le 8,000$ tokens 且每块 $\le 8$ 题），清洗后沉淀出 1.70M 记录（2.80M 题）。

### 工业级数据质检与去污染流水线

- **Base Labs 的五步铁律 + Agentic 闭环（“Plugging the holes in the Swiss cheese”）**：
  1. **Label（多裁判投票）**：能用程序算就用程序算；否则找 **5 个裁判模型打乱选项独立投票，至少 4/5 一致**才保留；
  2. **Clean**：剔除歧义或存在多个正确答案的废题；
  3. **Decontaminate**：严格剔除与评测榜单重叠的样本；
  4. **Review（抓捷径审计）**：派独立 Agent 反推标签，专门抓“**不看 State、光看选项长短或措辞就能蒙对**”的捷径题（giveaways）；
  5. **Pilot（240 步小试准入）**：任何新数据源进主池前，先拿上一代权重混训 **240 步**验证确实涨点再合入！
- **多模态防泄漏**（Valen-1.5）：除了文本规范化哈希和图像 SHA-256，专门加了 **64-bit 感知哈希（pHash）** 抓取缩放/重新压缩后的评测图，外加 COCO Image ID 和 ScreenSpot 哈希，合计剔除 14.1% 记录（34.3% 问题）。
- **防格式过拟合**（this-that-model-1.0）：模拟器生成精确均衡标签，并把同一份状态**随机渲染为 ASCII、JSON、自然语言三种表面格式**——训练后模型在 JSON 格式上的准确率从瞎猜（0.373）直接跃升到 **0.936**。

### 拒答（Abstention）专项构造：治好“胡说八道还 99% 自信”

所有团队都踩过同一个坑：如果线上用户的意图根本不在候选列表里（比如只有「物流/退款/账单」，用户却问「怎么改收货地址」），未做拒答训练的模型会以 **99.1% 的极高置信度**把工单塞进「物流」。

两篇报告给出了极简且高效的解决配方：

- **Base Labs 不确定性感知构造**：实验发现基模型最靠谱的不确定性信号就是**最大选项概率 $< \tau$**（$\tau$ 略小于 0.5）。构造数据时，随机插入 `"I don't know"` 选项并随机删除正确答案——**只要正确答案被删，或者虽保留但基模型预测 $P(\text{correct}) < \tau$，就把目标设为 100% 选 `"I don't know"`**，否则保持原分布且 `"I don't know"` 为 0%。
- **this-that-model-1.0 无泄露拒答**：按比例插入 `"none of the above"`，但**严格只在拒答为真时移除原正确答案**，防止模型偷学“只要看到以上都不是就选它”的作弊捷径。

---

## 8. 清醒看待能力边界：什么时候该用、什么时候不该用？

这几篇报告最难得的地方在于都非常坦诚地汇报了**失败案例**：

1. **单次前向天生干不了多步搜索与算术**：`this-that-model-1.0` 做了一个堪称教科书级的诊断实验——同一批迷宫里问最短路径所属区间（训练过）模型答得很好，但换问同一个路径长度是奇数还是偶数（未见过），准确率直接跌成 **51.3%**（跟抛硬币一样）。这证明单次前向是在做直觉模式匹配（System One），而不是真在内部跑 Dijkstra 搜索。Valen-1.5 也测出多步算术仅 66–81%（而查长规则表高达 99–100%）。
   - **工程建议**：把**语义判断、意图分类、规则核查、内容审核、视觉定位**交给决策模型，把**加减汇总、时长计算、图搜索**留在确定性代码里。
2. **闭集外意图与视觉指代混淆必须加护栏**：高风险不可逆操作（如直接退款、自动点击）前，不要只看 `choice` 的最高概率，建议补问一个独立的 `predicate`（“用户是否明确要求退款？”），视觉点击前可先裁剪局部图像二次确认。
3. **控制单次打包题数**：若使用 `block_bidirectional` 掩码，避免在一次请求里塞进远超训练分布的几十道题，拆批复用 Prefix Cache 更稳妥。

归根结底，正如 `this-that-model-1.0` 的结语所说：**前沿大模型是更好的裁判，却往往是糟糕的软件组件；而现实工程里绝大多数条件分支，真正需要的正是一个 30–150 毫秒、零输出 Token、概率可信赖的组件。**

---

## 参考资料

- **Google DeepMind 官方博客**：*Gemini Decisions API: Fast, calibrated multimodal decisions*（2026.11）& *Gemini Decision 2: A frontier decision model*（2026.12）
- **Base Labs Technical Report 005**：M. Kirkby et al., [Mammoth-1 and Elephant-1: frontier decision models](https://labs.baseten.co/005)（2026.10）
- **Valen Team (SJTU & Fudan)**：[Valen-Decision-1.5 Technical Report](https://arxiv.org/abs/2612.19976)（`arXiv:2612.19976`，2026.12）
- **Delip Rao & Chris Callison-Burch (UPenn)**：[Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970)（`arXiv:2612.17970`，2026.12）
- **Zehua Cheng, Wei Dai, Jiahao Sun (Oxford & FLock.io)**：[this-that-model-1.0: A typed decision model that decides in 30 ms, for a millionth of a cent](https://arxiv.org/abs/2609.23886)（`arXiv:2609.23886`，2026.09）
- **相关评测论文**：[Can Decision Models Replace LLMs in Real-World Contact Center Classification and Judging Tasks?](https://arxiv.org/abs/2611.22949)（`arXiv:2611.22949`）；[Decision Models: An Introduction and Capability Evaluation](https://arxiv.org/abs/2611.32368)（`arXiv:2611.32368`）
