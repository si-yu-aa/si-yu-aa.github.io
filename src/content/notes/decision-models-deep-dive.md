---
title: "深入理解决策模型（Decision Model）：原理、架构、训练与数据配方"
description: "一份面向工程与算法开发者的决策模型技术科普：从谷歌 Gemini Decision 1/2 出发，结合 Mammoth-1、Valen-Decision-1.5、Rev 与 this-that-model-1.0 四篇技术报告，系统讲清接口设计、序列排布、Attention Mask、Prefix Trie、输出头、概率校准训练与数据构造。"
pubDate: 2026-12-17
category: "架构与调研"
tags: ["decision models", "llm", "attention mask", "prefix trie", "architecture"]
---

写业务系统时，你经常会撞上一类尴尬的条件分支：这条用户工单该分给哪个队列？这条 Shell 命令能不能自动执行？这张商品图有没有违规？它们写不进正则表达式，却也完全不需要大模型洋洋洒洒写一段解释。

过去的常规做法是调一次生成式 LLM，再把返回的文本解析成标签。这样做有三个绕不开的代价：模型必须进入自回归解码循环逐字生成，端到端延迟动辄几百毫秒到几秒；输出按 Token 计费；只要出口是自由文本，调用方就得写解析器、兜底空回复和格式重试。

**决策模型（System One Decision Model）把这件事重新定义了一遍。** 它砍掉了自回归解码循环，只跑**一次前向传播（Single Forward Pass）**、生成 **0 个输出 Token**，直接在调用方声明好的候选集合上返回一组经过校准的概率分布。你可以把它理解成一种由神经网络驱动的「类型化条件分支」：格式在数学上不可能出错，响应时间压到几十到一百多毫秒，并且附带的概率可以直接拿来卡阈值做自动路由。

2026 年下半年，这条路线迅速落地。TypeSafe 率先推出 `Jev` 和 System One API；Base Labs 开源了刷榜的 `Mammoth-1 / Elephant-1`；谷歌在 11–12 月连续发布 `Gemini Decision 1` 和 `Gemini Decision 2`（端到端延迟 120–170ms，输入 $0.10 / 1M tokens，输出免费）。谷歌目前只公开了官方博客和 API 规格文档，没有发布独立技术报告；而同期开源与学术界已经给出了四篇细节非常完整的报告：

1. **Base Labs — *Mammoth-1 and Elephant-1***（Technical Report 005，2026.10，9B / 27B）
2. **Valen Team（上交 & 复旦）— *Valen-Decision-1.5***（`arXiv:2612.19976`，2026.12，0.8B–27B 多模态 + 视觉定位）
3. **Delip Rao & Chris Callison-Burch（UPenn）— *Removing Position Bias in Decision Models (Rev)***（`arXiv:2612.17970`，2026.12，4B / 27B）
4. **FLock.io & Oxford — *this-that-model-1.0***（`arXiv:2609.23886`，2026.09，1.88B 本地极速推理）

这篇文章结合这四篇报告，沿着**接口定义 → 输入排布与基座 → Attention Mask 与 Prefix Trie → 输出头 → 概率校准训练 → 数据构造与拒答 → 能力边界**的顺序，把现代决策模型的完整技术栈讲清楚。

![现代决策模型全景技术栈](/assets/notes/decision-models/fig4_decision_model_pipeline.png)

---

## 1. 接口长什么样？共享状态与四种题型

在看内部架构之前，先明确决策模型对外长什么样。一次典型的 API 请求（例如谷歌的 `/v1beta/decisions` 或 `Jev` / `Valen` 的接口）把输入拆成两部分：

- **State（共享状态 $S$）**：等待判断的原始内容，可以是纯文本、JSON 工单、Agent 执行轨迹，也可以是图片、音频、PDF 或 16 帧视频（Gemini Decision 系列最高支持 256K 上下文）。
- **Questions（类型化问题列表）**：针对这份状态同时提出 $N$ 个独立问题（Gemini Decisions API 单次请求最多支持 1,000 题）。

主流接口统一抽象出了三种基础题型，`Valen-1.5` 在此基础上扩展了第四种视觉定位题型：

| 题型 | 输入定义 | 返回内容 | 典型用途 |
| :--- | :--- | :--- | :--- |
| **`noul` / `predicate`** | 一个二元判断条件（可附带 true/false 描述） | $p(\text{true}) \in [0,1]$ 及置信度 | 政策合规核查、危险操作拦截、意图存在性确认 |
| **`choice`** | $2 \sim 255$ 个无序候选选项及描述 | 完整概率分布 $p$ 与最高概率项 | 工单路由、意图分类、工具选择 |
| **`score`** | $K$ 个有序等级（如 0–4 分量规及档位描述） | 各档位概率分布与期望分 $\sum_{k=0}^{K-1} k\,p_k$ | 回答质量打分、情绪强度评估、LLM-as-a-Judge |
| **`bbox`**（Valen-1.5 扩展） | 一段视觉指代表达（如“正在踢球的人”） | 归一化边界框 $(x_1,y_1,x_2,y_2)$ 与置信度 | GUI 元素定位、图像目标核验 |

因为每道题的答案都不再写回上下文，多道题在给定状态 $S$ 下条件独立，模型可以在**同一次前向传播**里把所有问题一起算完。

---

## 2. 基座选型与输入排布：State-first vs Schema-first

### 为什么开源基座清一色是 Qwen3.5 / 3.8？

上面提到的四篇开源报告，全部基于 **Qwen3.5（0.8B–27B）或 Qwen3.8（27B）** 微调。它们采用的是**混合架构（Hybrid Architecture）**：每 4 层为一组，前 3 层是 **Gated DeltaNet（GDN）因果线性循环层**，只有第 4 层是标准 **Full Attention 层**。

GDN 层用一个定长矩阵隐状态 $h_t$ 滚动压缩历史序列：

$$
h_t = h_{t-1}\,\alpha_t\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad o_t = h_t q_t
$$

线性复杂度 $O(L)$ 和恒定状态内存，让模型处理 16K–32K 的长工单、日志或视频帧非常便宜。不过，GDN 的循环状态也会在后面引入一个需要单独处理的隔离问题。

### 序列怎么排？State-first 与 Schema-first

把状态 $S$ 和问题定义（Schema $P$）拼成一条 Token 序列喂给模型时，推理引擎（如 vLLM、SGLang）里的 **Prefix Caching（前缀缓存）** 只能复用「序列开头字节完全一致」的那段计算结果（包括 Attention 的 KV Cache 和线性层的循环状态）。因此，谁排在前面，直接取决于你的业务里**谁不变、谁更长**：

![State-first 与 Schema-first 对比图](/assets/notes/decision-models/fig1_state_vs_schema_first.png)

- **State-first（状态在前）**：适合「**一份长状态 × 同时问 $N$ 个不同问题**」。例如一张 640×480 的图像（约 300 个视觉 Token）或一份 16K 的长文档，要同时问 7 个问题。把 `[System | State S]` 放前面只编码一次并缓存，`Mammoth-1` 让每题作为独立后缀复用前缀缓存，`Valen-1.5` 则把 $Q_1 \dots Q_N$ 打包进同一条后缀一次跑完。长状态只算一遍，省去 $(N-1)|S|$ 个 Token 的预填充开销。
- **Schema-first（Schema 在前）**：适合「**同一套固定规则 × 批处理 $M$ 条不同短状态**」。比如电商客服上线了一个包含 50 条路由规则和 20 个意图定义的分类器（光 Schema 就有 2,000 个 Token），每天要跑 100 万条只有 30 字的短工单。如果把工单放前面，每条请求开头都变，前缀缓存完全命中不了，2,000 个 Token 的规则每条都要重算。`this-that-model-1.0` 把顺序倒过来：

$$
\underbrace{\big[\,q_1, A_1, \dots, q_N, A_N\,\big]}_{\text{固定前缀 } P\text{（字节完全一致）}} \;\Big\|\; \underbrace{\big[\,S_i\,\big]}_{\text{第 } i \text{ 条新工单}} \;\Big\|\; \underbrace{\big[\,\text{slot}_1, \dots, \text{slot}_N\,\big]}_{\text{答案读取槽}}
$$

这样前缀 $P$ 的 KV Cache 和循环状态全量请求只算一次，总计算量从 $M(|P|+|S|+N)$ 降到 $|P|+M(|S|+N)$，省下 $(M-1)|P|$。规则越复杂、选项越多，收益越大。训练时把两种排布混用，同一套权重就能同时支持两种流量形态。

---

## 3. Attention Mask 演进与 Prefix Trie 隔离

标准大语言模型在 Full Attention 层使用严格的下三角 **Causal Mask**，这是为从左到右逐字生成服务的。决策模型不生成文本，继续沿用 Causal Mask 会带来三个明显限制：长状态前半段看不到后半段（例如视频第 1 帧看不到第 4 帧的动作结果）；模型读到问题指令 `Q1` 时还没看见后面的候选选项，不知道该聚焦状态的哪一维；排在后面的问题 `Q2` 会顺带看到前面 `Q1` 的文本。

下图把四篇报告里出现的四种 Full-Attention Mask 放在统一的 9-Token 玩具序列上做对照（图 a–c 为 `S1..S3` 状态前缀 + 3 组问答 `Q1,R1 / Q2,R2 / Q3,R3`；图 d 为 `S1..S3` + `Q1` 分叉出的两个选项 `A1,A2` 和 `B1,B2` + `Q2`；其中 `A1, A2` 是选项 A 切出的 2 个 Token，例如 `"事实"` 和 `"错误"`，画成 2 个 Token 是为了同时展示选项内部的因果可见与兄弟分支对齐的位置编码 `(4),(5)`）：

- **横纵坐标**：纵轴是 **Query**（当前计算的 Token），横轴是 **Key**（被读取的 Token）。
- **颜色**：**蓝色 = `1`（允许关注）**，**浅灰 = `0`（屏蔽，`Mask = -∞`）**；虚线分隔线划分状态前缀 `S` 与后缀。

![决策模型的四种 Attention Mask 对比图](/assets/notes/decision-models/fig2_attention_masks.png)

### 从 Causal 到 Block-Bidirectional，再到 Question-Blocks

三种掩码的演进是一条清晰的“遇到问题 → 改 Mask → 发现新问题 → 再改 Mask”的路线：

1. **第一阶段：Causal Mask（传统下三角，图 a）**
   - **规则**：$M_{ij} = \mathbf{1}[j \le i]$，每个位置只能看自己和左边。
   - **看图上的三个短板**：① 左上角 `S1..S3` 只有下三角，`S1` 看不到 `S3`（视频首帧看不到后续动作，长文本开头看不到后文）；② 读到 `Q1` 时还没看见后面的候选选项，模型不知道该聚焦状态的哪一维；③ 排在后面的 `Q2, R2` 能看见左边 `Q1, R1` 的全部文本，导致后一题的打分会受前一题措辞干扰。

2. **第二阶段：Block-Bidirectional（两块双向掩码，Base Labs `Mammoth-1 / Elephant-1`，图 b）**
   - **规则**：保留 3/4 的 GDN 层为因果，**只改 1/4 的 Full Attention 层**。给前缀 `S1..S3` 标块号 $b=0$，给后缀 `Q1..R3` 标块号 $b=1$，允许关注当且仅当 $b(j) \le b(i)$。
   - **为什么 GDN 层要保留为因果，不能跟着改成双向？** Full Attention 会显式计算 $L \times L$ 的注意力矩阵，改成双向只需要换一个 0/1 Mask，零新增参数；而 GDN 本质上是单向从左向右滚的循环状态机（宽度 4 的向左卷积 + 递推状态 $h_t$），根本没有 $L \times L$ 矩阵可以套 Mask，强改双向必须像 Bi-LSTM 那样额外加一整套反向权重。反过来，保持 GDN 因果刚好让状态前缀的终态 $h_S$ 天然不受后续问题影响、可以直接缓存复用，而占 1/4 的 Full Attention 层已经足够把后面的上下文信息回传给前面。
   - **为什么是“两块双向”，而不是像 BERT 那样整张矩阵全涂蓝？**
     - 左上 `S1..S3` 填满：状态内部全双向可见，解决了视频首帧看不到尾帧、长文档上下文割裂的问题；
     - **右上角整块纯灰（红框“State 绝不看后缀”）**：这是最关键的一刀。如果做成 BERT 式全双向，状态 Token 的表示就会依赖后面的问题文本——每换一道题，整段 16K 状态都得重算，Prefix Cache 彻底作废。把右上角锁死为 0，保证了状态表示与后续问题无关、KV Cache 零漂移可复用；
     - 右下整块填满：问题与全部候选选项互相双向可见，让模型读题干时直接带着候选集合去审视状态。Base Labs 固定数据消融证实，单把 Causal 换成 Block-Bidirectional，Jev Decision Index 就从 **44.8 涨到了 48.6**；`Valen-1.5` 在 0.8B 消融中也在 DecisionBench 涨了 **+4.10**、16 帧视频涨了 **+1.32**，训练只慢 2.3%。
   - **新隐患**：Base Labs 原版是一道题一个独立 Suffix，右下块里只有 1 题，没有问题。但 `Valen-1.5` 为了一次前向算完多题，把 `Q1..Qn` 全打包进了同一个 Suffix 块——训练时每条状态最多打包 5–8 题还好，评测集 ACOS 却往一条状态里塞了 **~58 道题**！每道题的 Readout 突然同时看见另外 57 道题的文本，注意力被稀释串扰，0.8B 模型在 ACOS 上精度直接暴跌 **19.21 个百分点**。

3. **第三阶段：Question-Blocks / `bbox_blocks`（块隔离掩码，`Valen-1.5`，图 c）**
   - **规则**：把后缀进一步按题号拆成独立块——前缀 `S` 记为 $\sigma = -1$，第 $i$ 题的 `Qi` 与 `Ri` 同属块 $i$（共享分隔符记为 $0$，padding 记为 $-2$ 永久屏蔽）：

$$
M_{ij} = \begin{cases}
\mathbf{1}[\sigma_j = -1] & \sigma_i = -1 \text{（State 只看 State）} \\
1 & \sigma_i \ge 0,\ \sigma_j = -1 \text{（所有问题均可看共享 State）} \\
\mathbf{1}[b_j \in \{0, b_i\}] & \sigma_i \ge 0,\ \sigma_j \ge 0 \text{（问题只看分隔符和自己块）}
\end{cases}
$$

   - **看图上的变化**：左上（State 双向）和左下（所有题共享 State）完整保留；右下角不再是一整块蓝色，而是沿对角线裂成一个个独立的 2×2 小方块（`Q1,R1`、`Q2,R2`、`Q3,R3`），方块之外全是灰色屏蔽——**不同问题在 Full-Attention 层彻底互相看不见**。
   - **实际落地的 `bbox_blocks` 变体**：`Valen-1.5` 开源权重采用的是折中版 `bbox_blocks`——非定位题（数量 $\le 8$ 时）共享块 1，第 2 个及之后的 `bbox` 视觉定位题各自独立成块，防止多个定位目标互抢空间注意力；线上若超过 8 题，则建议拆成多个小块复用 Prefix Cache。

> **补充：为什么合批（Batching / Padding）或共享前缀打包，有时会造成微小的数值偏差？**
> 哪怕 Attention Mask 和 Position IDs 写得完全正确，在 GPU 的 `bf16` 下，单条推理与合批推理、或者把同一段内容打包在不同位置时，输出概率有时仍会出现 $10^{-3}$ 量级的抖动。根因在于**浮点数加法不满足结合律**：$(a+b)+c \neq a+(b+c)$。
>
> 用一个直白例子就能看懂：假设你要算 `S1 + S2 + B1 + B2`，但 GPU 硬件内核规定**每 2 个数切一页（Block Size = 2）**，每页算完先四舍五入一次再合并：
> - 当 `B` 紧跟在 `S` 后面时，数组是 `[S1, S2 | B1, B2]`，结果是 `round(S1+S2) + round(B1+B2)`；
> - 当 `B` 前面多插了 3 个被 Mask 屏蔽掉的 `A`（或 padding）时，数组变成 `[S1, S2 | A1, A2 | A3, B1 | B2, ...]`。尽管 `A` 被屏蔽成 0，但它占了物理下标，把 `B1` 和 `B2` 活生生**切到了两个不同的页里**！结果变成了 `round(round(S1+S2) + B1) + B2`。
>
> 真实 GPU 上也是完全一样的道理：cuBLAS / FlashAttention 会随 batch size 换归约顺序（batch-invariance 问题），`FlexAttention` 按 **128-token** 切页，`GDN` 按 **64-token** 切 chunk。只要物理偏移跨过了切分边界，`bf16` 尾数就会漂一点点——平时看不出，但在两个选项概率接近 50/50 时就会导致答案翻盘。这也是下面 `Rev` 要做 Canonical Packing（固定排布顺序）并在 64-token 边界重放前导 Token 的原因。

### Prefix Trie：根治位置偏置，以及混合架构的「隐状态泄漏」

Question-Blocks 隔开了不同问题，但同一道选择题里的多个选项（A / B / C）仍然按顺序排在一起，这就带来了**位置偏置（Position Bias）**。

UPenn 的 `Rev` 论文在 `typed-decisions` 测试集的 600 道单选题上，只对选项做循环移位（Cyclic Shift），测了 5 个线上部署模型，其中 4 个改变了 **10% 到 41%** 的答案（某商用 API 翻盘率达 41.2%，正确答案排第 1 位答对 69%，排最后一位跌到 47%）。即便像开源模型 `Kev` 那样训练时每条样本都随机打乱选项，测完所有排列后依然有约 **27%** 的题会随顺序变答案。

拿一条真实工单走一遍，就能秒懂 **Prefix Trie（压缩前缀树）** 在干什么。假设状态 `S` 是 `"我的包裹三天没动静了"`，问题 `Q1` 是 `"请问属于哪一类？"`，选项是 `物流 / 退款 / 账单`：

1. **最彻底但最费算力的办法（拆成 3 次独立请求）**：别做三选一，直接拆成 3 条互不相干的 Yes/No 打分请求，最后把 3 个分数一起过 Softmax——算「退款」时输入里连「物流」两个字都没出现过，天然 0 位置偏置：

```text
请求 1：[我的包裹三天没动静了] [请问属于哪一类？] [物流]  → 打分 +4.2
请求 2：[我的包裹三天没动静了] [请问属于哪一类？] [退款]  → 打分 -1.5
请求 3：[我的包裹三天没动静了] [请问属于哪一类？] [账单]  → 打分 -2.1
```

2. **合并公共开头就是 Prefix Trie（省 ~7× 算力）**：上面 3 条请求的开头完全一样，把公共 Token 前缀合并成只存一份的字典树，只在选项处分叉：

```text
                                      ┌──→ [物流] (读 z_A)
[我的包裹三天没动静了] ──→ [请问属于哪一类？] ──┼──→ [退款] (读 z_B)
   (共享树根, 只算1次)       (共享节点, 只算1次)  └──→ [账单] (读 z_C)
```

3. **拍扁进 GPU，打上三道隔离补丁**：GPU 只能吃连续的一维数组，必须把树按深度优先（DFS）拍扁成一行 `[State S] [Q1] [物流] [退款] [账单]`。为了让三个兄弟选项“假装自己仍在跑独立请求”，需要三道补丁：
   - **补丁 1（对齐位置编码）**：强制给 `[物流]`、`[退款]`、`[账单]` 赋予相同的起始 Position ID（图二 d 中 `A1,A2` 与 `B1,B2` 均为 `(4),(5)`）；
   - **补丁 2（Full Attention 加 Tree Mask）**：用图二 (d) 的树状掩码规定每个选项只看公共祖先前缀 `S + Q1` 和自己，屏蔽兄弟分支；
   - **补丁 3（GDN 层改用 Path-GDN 防漏水）**：在 **Qwen3.5 混合架构**上，前两道补丁完全不够！因为 **3/4 的 GDN 循环层压根不读 Attention Mask**，宽度为 4 的因果卷积和矩阵循环状态 $h_t$ 会顺着拍扁序列滚过去，把 `Opt A` 末尾的卷积窗口和循环状态 $h_A$ 直接带进后面的 `Opt B / C`（图三左下角）。`Rev` 关闭 GDN 隔离实测发现，400 道单选题里 4B 模型瞬间翻盘 **189 题**、27B 翻盘 **126 题**，且强烈偏向排在最前面、唯一没被污染的选项 A。

![Prefix Trie 与混合架构 GDN 泄漏及 Path-GDN 解法图解](/assets/notes/decision-models/fig3_prefix_trie_gdn_leak.png)

因此 `Rev` 采用了 **Trie Attention + Path-GDN**（图三右下角）：Attention 和 FFN 仍在拍扁的压缩 Trie 上算一次，吃满前缀共享；唯独进到 GDN 层时，临时把每条「根→叶」路径 gather 出来按长度分桶补零，各自从零状态 $h_0$ 并行跑完 GDN 再 scatter 回 Trie。虽然 GDN 层重复算了前缀，但相比「按树深逐层分叉状态」，CUDA kernel 启动次数少了 **17.9 倍**、异步内存拷贝少了 **205 倍**，训练吞吐反而高出 **10.4 倍**。最后补上 **Canonical Packing**（建 Trie 前按选项 key 排序，固定 FlexAttention 128-token 分块累加顺序）并把 B200 上偶发非确定性的 FLA Triton 输出核换成 **FP32 cuBLAS**，4B 和 27B 在 600 题全部 $K!$ 排列（共 20,000 次请求）上达到了 **0 翻盘、概率逐比特一致**。

> **2D Attention Mask 对 GDN 无效，影响远不止 Prefix Trie**：
> 只要底层是 Qwen3.5 / Mamba 这类混合循环架构，任何指望靠 2D Attention Mask 实现「左侧 Token 不影响右侧 Token」的操作都会通过 GDN 隐状态穿帮——包括前面提到的 `Question-Blocks`（`Valen-1.5` 明确指出 GDN 循环仍会把 `Q1` 的信息带进 `Q2`，因此只靠 Mask 无法保证题目顺序不变）、训练时的 Sequence Packing（必须在 GDN 算子传入 `cu_seqlens` 在样本边界清零隐状态）、RL/GRPO 的共享前缀轨迹树（如 `verl` 相关 issue 与 Tree Training / HARTS）、推理合批的 Left Padding（进卷积/循环前须显式屏蔽 padding 位更新），以及投机采样的草稿树验证（STree / Twig / TreeWY / LumoTree）。
> 唯一天然安全的方向是**从右到左**——因为 GDN 严格单向向右，右侧后缀绝不会漏回左侧，所以把 State 放最左侧做 Prefix Cache 始终是零漂移的。

> 顺带一提，`Rev` 论文测出谷歌的 `gemini-decision-1` 在循环移位下也 0 翻盘，是因为它的 API 服务端在送进模型前直接按 option key 排了序；固定 key 名只调换选项内容时，底层模型本身仍有顺序效应。

---

## 4. 不生成 Token，答案从哪读出来？（四大 Readout Head）

要看懂决策模型的输出头，先看清它和普通 LLM 在前向传播最后一步的差别。一串 Token 穿过所有网络层后，**每个位置 $t$ 都会吐出一个隐藏向量 $h_t$**（例如 2560 维）：

- **普通 LLM**：拿最后一个位置的 $h_{\text{last}}$ 去乘 15 万行的词表投影矩阵（LM Head），算出 15 万个词的概率，采样出 1 个词（比如 `"{"`）拼回输入，再重跑整遍模型吐下一个词，如此循环几十次；
- **决策模型**：**完全不循环**。只跑这唯一一遍前向，拿到隐藏向量 $h_t$ 后，直接用下面四种方法之一，把 $h_t$ 变成候选选项上的概率分布。

### 1. Unembedding 字母切片（Mammoth-1 / Elephant-1、`this-that-model-1.0`）

把普通 LLM 的「15 万选 1」硬截断成只看 `A / B / C` 这几个字母：

- 拼输入时给每个选项挂一个单 Token 标签（如 `A: 物流`、`B: 退款`、`C: 账单`），末尾留一个固定答案槽位置 $t^*$（如 `"答案："` 的最后一个 Token）；
- 拿到答案槽向量 $h_{t^*}$ 后，**不乘完整的 15 万行词表矩阵**，只把词表里 `A / B / C` 对应的那 3 行向量（$w_A, w_B, w_C$）抽出来做内积再 Softmax：

$$
z_A = w_A^\top h_{t^*}, \quad z_B = w_B^\top h_{t^*}, \quad z_C = w_C^\top h_{t^*}, \qquad p = \operatorname{softmax}(z_A, z_B, z_C)
$$

如果选项超过 10 个，就使用预先准备好的 255 个「单 Token 大写字符串」映射表，最多支持 255 选 1。这种做法**零新增参数**，直接复用预训练权重，且数学上不可能输出声明集合之外的非法字符。

### 2. Yes / No Log-odds 逐项打分（`Rev`、`Prism-1`）

在 `Rev` 的 Prefix Trie 里，每个选项是独立一条路径，输入里根本没有 `A / B / C` 字母。每条路径结尾都在回答一道判断题（“该选项是否符合要求？请答 Yes/No”），各自吐出路径末尾的隐藏向量 $h_k$。

从词表嵌入矩阵里只抽两行——`YES` 的向量 $E_{\text{YES}}$ 和 `NO` 的向量 $E_{\text{NO}}$——给每条选项路径算一个「Yes 减 No 净胜分」（Log-odds）：

$$
z_k = E_{\text{YES}}^\top h_k - E_{\text{NO}}^\top h_k = \left(E_{\text{YES}} - E_{\text{NO}}\right)^\top h_k
$$

例如 3 条路径算出来是 `[+4.2, -1.5, -2.1]`，最后跨选项统一过一次 Softmax 得到 `[0.995, 0.003, 0.002]`。它同样**零新增参数**（微调时顺带更新这两行嵌入向量），且天生适配 Prefix Trie 选项隔离。

### 3. 专用决策头：Pointer Head（`Kev`）与 MLP-Mixer Head（`Valen-1.5`）

前两种流派都借用了词表里的特定字（`A/B/C` 或 `YES/NO`）；这一派选择**外挂一个专门的小型打分头**，彻底摆脱对字母标签的依赖：

- **Pointer Head（`Kev`，类似向量检索）**：取出每个选项结束分隔符处的隐藏向量 $c_1, c_2, c_3$ 和题目末尾答案槽的向量 $d$，分别过线性投影后算缩放点积 $z_k = (W_q d)^\top (W_k c_k)/\sqrt{d'}$——谁的方向和答案槽最对齐，谁得分最高，再过 Softmax。
- **MLP-Mixer Head（`Valen-1.5`，四路特征汇总）**：不只盯末尾单个 Token，而是给每个候选选项 $c$ 凑齐 **4 份向量**：① 状态 `S` 所有 Token 的均值 $\bar{h}_{\text{ctx}}$（整件事讲什么）；② 问题指令的均值 $\bar{h}_{x_q}$（在问什么）；③ 候选 $c$ 自身 Token 的均值 $\bar{h}_c$（这个选项是什么）；④ 答案槽向量 $h_{r_q}$（全局汇总）。把这 4 个向量投影成 $4 \times 256$ 的小矩阵，喂进 2 层 FP32 **MLP-Mixer**（先跨角色混合、再跨通道混合），输出标量分 $z_c$。每个选项共享权重独立算分，最后统一 Softmax。代价是引入了随机初始化的新参数，训练初期必须先冻结主干网络热身 1 个 Epoch。

### 4. Anchor-Free 视觉定位头（`Valen-1.5` 独有）

普通视觉大模型画框，是像写作文一样逐字吐出坐标文本 `"120, 340, 480, 790"`，依然绕不开解码循环。`Valen-1.5` 借鉴经典目标检测器 **FCOS**，在单次前向里直接出框：

- 图片被视觉编码器切成网格（如 $20 \times 15 = 300$ 个视觉 Token），每个格子 $n$ 有中心坐标 $(x_n, y_n)$ 和特征向量 $h_{v_n}$；
- 双层 MLP 把定位问题的答案槽向量 $h_{r_q}$ 分别与 300 个视觉格子配对，同时预测两项：① **目标中心落在该格子的概率 $\pi_n$**（300 个格子过 Softmax）；② **从该中心往左/上/右/下四条边延伸的距离 $\delta_n = (l, t, r, b)$**；
- **取框与算置信度**：挑 $\pi_n$ 最高的格子 $n^*$，用其四边距离拼出边界框 $(x_{n^*}-l,\, y_{n^*}-t,\, x_{n^*}+r,\, y_{n^*}+b)$；再把**落在这个框内部的所有格子的概率 $\pi_n$ 全加起来**作为置信度（这样大物体即使概率铺在几十个格子里，总和也接近 1）。27B 模型跑 1 张图上的 6–7 道混合题（含定位）仅需约 142ms。

---

## 5. 训练方法：概率校准损失与 1-Epoch 配方

决策模型输出的概率经常直接拿来卡阈值（例如 $> 0.95$ 自动放行，否则转人工或大模型），所以**概率准不准**和**答得对不对**同等重要。

### 损失函数：严格正常评分规则（Proper Scoring Rules）

从理论上讲，Cross-Entropy（负对数似然 NLL）和 Brier Score **都是严格正常评分规则**——在无限样本、无过拟合的理想条件下，两者都会唯一收敛到真实后验概率 $q(y\mid x)$。

但在**有限样本 + 过参数化深度网络 + one-hot 硬标签**的现实微调里，只用 Cross-Entropy 往往会出现严重的过度自信（Guo et al., 2017）：即使训练集分类已经全对，只要模型继续放大 logits 模长把 $p_y$ 从 0.8 推到 0.9999，训练 NLL 依然在下降；结果测试时遇到模棱两可的样本，也会因为 logit 模长被撑大而吐出极端的假高置信。此外，CE 的 $-\log p_y$ 只看正确类别那一项且在 $p_y \to 0$ 时惩罚无界，对训练集里的噪声标签和真歧义样本非常敏感。

因此 `Mammoth-1 / Elephant-1`、`Valen-1.5` 和 `this-that-model-1.0` 一致采用 **Cross-Entropy + Brier Score 联合损失**：

$$
\mathcal{L}_{\text{dec}} = -\sum_{k=1}^{K} y_k \log p_k \;+\; \lambda \sum_{k=1}^{K} (p_k - y_k)^2
$$

- **为什么两者合用（Base Labs 取 $\lambda=1$）**：CE 与 Brier 在梯度特性上正好互补——当模型错得很离谱（$p_y \approx 0$）时，纯 Brier 会因 Softmax 导数项 $p_y(1-p_y) \to 0$ 而梯度消失，靠 CE 的强梯度迅速拉回正轨；而当 $p_y$ 已经较高时，Brier 既通过 $\sum_{k\neq y} p_k^2$ 显式惩罚错误选项上的绝对概率质量、抑制 logit 模长无节制放大，又以有界平方损失直接对齐下游按概率值卡阈值的真实消费方式。
- **有序评分题加 RPS**：`Valen-1.5` 给 `score` 题额外加入 **Ranked Probability Score（RPS）**，惩罚累积分布之差的平方，让“0 分判成 4 分”的代价远高于“判成 1 分”。
- **视觉定位损失**：`Valen-1.5` 在真值框内以中心点构造截断高斯权重 $y_n^{\text{tok}}$，联合优化 `Token CE + 5·L1 + 2·(1 - GIoU)`。
- **单次随机结果下的无偏估计**：针对线上反馈场景（环境只反馈一次成败 $y \sim \text{Bern}(q)$，拿不到真实概率 $q$），`this-that-model-1.0` 用 $M=32$ 次采样构造 U-statistic 无偏估计 Brier 奖励中的 $\|p\|^2$ 项，并配合配对控制变量降方差，实测在随机执行器任务上把准确率推到 0.745（理论上限 0.746）。

### 训练配方：1 个 Epoch + 极低学习率

把强预训练 LLM 改造成决策模型，并不需要多轮漫长训练：

- **Mammoth-1 (27B) / Elephant-1 (9B)**：在 6.21M 样本上**全参微调仅 1 Epoch**（冻结视觉编码器），AdamW（$\beta=(0.9,0.95)$，weight decay = 0），峰值学习率很保守——9B 用 **$3.5\times 10^{-6}$**，27B 用 **$2.7\times 10^{-6}$**（3% 线性 warmup + cosine decay，grad clip 1.0，bf16 + FSDP）。9B 在 128×H100 上跑 5,546 步，27B 在 72×GB300 上跑 9,859 步，一周内冲上 Jev Decision Index 第一。
- **Valen-1.5**：因引入了随机初始化的 MLP-Mixer 与 FCOS 头，采用**两阶段训练**——先冻结 Backbone 训 1 Epoch Head Warm-up，再全参联合微调。
- **this-that-model-1.0**：通过 8-bit Adam、gradient checkpointing 和 token-bucketed batching（把 $(B,T)$ 形状固定在约 24 种，防止反复重编译 kernel），在**单张 16GB 笔记本显卡**上完成了 1.88B 模型的全参微调；上线时用权重差值插值 $\theta(\lambda)=\theta_0+\lambda(\theta_\star-\theta_0)$，调一个标量 $\lambda$ 即可实现逐比特精确回滚。

---

## 6. 数据构造：配比、质检闭环与拒答机制

Base Labs 在报告开头总结：“Training a frontier decision model is about data, data, data.” 他们在 9B 模型上的 8 轮数据迭代曲线很直观：从 Mix 1（254K）扩量 16 倍到 Mix 4（4.19M），Jev Decision Index 从 **45.5 涨到 66.0**；而 Mix 4 到 Mix 7（5.98M）增量小得多，主要靠**加入拒答训练、审计修错标和删捷径题**，又涨了 **7.9 分**（其中 Mix 5 只多 4% 样本就涨了 5.5 分），最终 Mix 8 达到 **74.0**。

### 数据构成（以 Base Labs 6.21M Mix 8 为蓝本）

- **核心决策技能合成数据（3.62M / 58.3%）**：按知识推理、语言、工具自动化、检索分类、审美五大维度拆解难题，由强模型（如 DeepSeek V4-Pro、GLM-5.3）定向生成。
- **安全与拒答（1.00M / 16.1%）**：有害内容判定、无匹配工具时的拒调、知识盲区拒答。
- **裁判与专业领域（1.00M / 16.1%）**：Rubric 打分、成对回答比较、可验证数学评判，以及法律、金融、医疗专业判断。
- **公开集改写 + 程序精确题（0.59M / 9.5%）**：61 个商用许可公开集的 93 个任务与 25 个社区决策集（其中 **1/3 保留人类投票软标签**，对概率校准帮助很大），加上由程序精确算出答案的合成题（如给定先验与条件概率算贝叶斯后验）。

多模态方面，`Valen-1.5` 把 RefCOCO/COCO 框和 Mind2Web / OS-Atlas / ShowUI 屏幕截图与 `choice`、`predicate` 混装在同一多题请求里（单条上限 8,000 tokens 且每块最多 8 题），清洗后保留 1.70M 记录（2.80M 题）。

### 质量控制与去污染

- **Base Labs 五步流水线**：① **Label**（能程序算就程序算，否则 5 个裁判模型打乱选项投票，至少 4/5 一致才保留）；② **Clean**（剔除歧义或多选题）；③ **Decontaminate**（榜单去污染）；④ **Review**（派独立 Agent 反推答案，专门抓不看 State、光看选项措辞就能蒙对的捷径题 giveaways）；⑤ **Pilot**（任何新数据源合入前，先拿上一代模型混训 **240 步**验证涨点再入库）。
- **多模态防泄漏**（`Valen-1.5`）：组合文本规范化哈希、图像字节 SHA-256、**64-bit 感知哈希（pHash，抓缩放和重编码图）**、COCO Image ID 与 ScreenSpot 哈希，合计剔除 14.1% 记录（34.3% 问题）。
- **抗格式过拟合**（`this-that-model-1.0`）：同一模拟器状态随机渲染为 **ASCII、JSON、自然语言**三种格式，把模型在 JSON 格式上的准确率从 0.373 提升到 **0.936**。

### 闭集外拒答：为什么光加一个 `I don't know` 还不够？

因为 `choice` 题的 Softmax 强制在候选集内归一，如果候选列表根本没覆盖用户意图，模型依然会给最接近的错误项打出极高分数。`Valen-1.5` 论文记录了一个典型例子：客户要求「改收货地址」，但队列只有「物流 / 退款 / 账单」三项，0.8B 模型以 **99.1%** 的概率把它分进了「物流」。

要解决这个问题，单靠推理时硬加一个 `"none"` 选项远远不够，需要训练侧和推理侧一起做：

1. **训练侧专项拒答数据**：没见过拒答训练的模型即使看到 `"I don't know"` 也几乎不选。Base Labs 发现基模型最靠谱的不确定性信号是最大候选概率 $< \tau$（略小于 0.5），于是构造数据时随机插入 `"I don't know"` 并随机删除正确答案——**只要正确答案被删，或者虽保留但基模型预测 $P(\text{correct}) < \tau$，就把目标设为 100% 选 `"I don't know"`**，否则拒答目标为 0%。`this-that-model-1.0` 则严格只在拒答为真时移除原答案，避免模型偷学“只要看到以上都不是就选它”。
2. **推理侧拆成 `choice + 独立 predicate` 双重判断**：`Valen-1.5` 进一步实测发现，哪怕配了显式的 `none` 选项，它依然很脆弱——给一个「换尺码」工单加上 `none`，0.8B 原本正确选了 `none`，但只要在用户消息里加一句礼貌客套 **`"Hello support."`** 或 **`"Thank you for your help."`**，答案就立刻翻车变成了 **`refunds`（退款）**。
   因此论文提出，生产路由应该利用单次前向共享前缀的低成本，把一道题拆成两个判断同步问：**① 现有队列到底能不能覆盖这条请求（用独立的 `predicate` 做覆盖检查或排除项核验，高风险动作前二次确认）；② 如果能，哪一个最合适（带详细描述的 `choice`）**。同时，拟合校准温度和自动放行阈值时，验证集里必须故意混入真实寒暄语和闭集外（OOD）工单，不能只用干净测试集调参。

---

## 7. 能力边界与选型参考

读完这几篇报告，一个自然的问题是：**小参数生成式模型（如 Flash / Lite）开启 Structured Output（受限解码）也能保证 JSON 合法，还能思考几步，决策模型到底适合用在什么地方？**

几篇报告对单次前向的局限性写得很坦白：

- **无法做多步图搜索与复杂算术**：`this-that-model-1.0` 在 300 张迷宫上做过对照实验——同一张图，问最短路径属于哪个区间（训练过），模型答得很准；换问同一个路径长度是奇数还是偶数（没见过），正确率直接掉到 **51.3%**（与抛硬币无异）。这说明单次前向是在做直觉模式匹配，并没有在内部执行搜索算法。`Valen-1.5` 也测出 0.8B–4B 在多步算术上仅 66%–81%，尽管查长规则表高达 99%–100%。
- **视觉框置信度不等于指代正确**：`Valen-1.5` 的 27B 在一张有两只猫的图里把两个描述互换了框，却分别给出了 0.84 和 0.94 的高置信度——因为框置信度衡量的是框内网格的概率集中度，不保证没认错目标。

但在另两个指标上，生成式小模型也替代不了决策模型：
- **热路径延迟与吞吐**：放进每条请求必经的路由、重试循环或实时审核里，30–150ms、0 输出 Token 支持全量评估；几百到几千毫秒的生成循环往往只能抽样。
- **可卡阈值的校准概率**：`this-that-model-1.0` 实测的 9 个托管大模型里，多数不暴露概率，少数暴露了的在解析概率评测上也弱于常数基线。而经过 Brier 校准的决策模型，像 `Valen-1.5` 4B 在 BANKING77 上那样，卡一个固定验证阈值就能自动放行 76.1% 的工单且把错误率压在 1.85%，其余 23.9% 再转人工或慢思考大模型。

实际选型可以按一条简单的线来划：**语义分类、意图路由、规则初筛、内容审核、工具触发门控**这类高频封闭判断交给决策模型；**多步算术、图搜索、汇总统计**留在确定性代码里；**低置信度、拒答样本和开放推理**再升级给慢思考大模型。

---

## 参考资料

- **Google DeepMind 官方博客**：*Gemini Decisions API: Fast, calibrated multimodal decisions*（2026.11）& *Gemini Decision 2: A frontier decision model*（2026.12）
- **Base Labs Technical Report 005**：M. Kirkby et al., [Mammoth-1 and Elephant-1: frontier decision models](https://labs.baseten.co/005)（2026.10）
- **Valen Team (SJTU & Fudan)**：[Valen-Decision-1.5 Technical Report](https://arxiv.org/abs/2612.19976)（`arXiv:2612.19976`，2026.12）
- **Delip Rao & Chris Callison-Burch (UPenn)**：[Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970)（`arXiv:2612.17970`，2026.12）
- **Zehua Cheng, Wei Dai, Jiahao Sun (Oxford & FLock.io)**：[this-that-model-1.0: A typed decision model that decides in 30 ms, for a millionth of a cent](https://arxiv.org/abs/2609.23886)（`arXiv:2609.23886`，2026.09）
- **相关评测论文**：[Can Decision Models Replace LLMs in Real-World Contact Center Classification and Judging Tasks?](https://arxiv.org/abs/2611.22949)（`arXiv:2611.22949`）；[Decision Models: An Introduction and Capability Evaluation](https://arxiv.org/abs/2611.32368)（`arXiv:2611.32368`）
