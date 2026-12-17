---
title: "决策模型（Decision Model）拆解：砍掉解码循环之后，真正的工程难题是什么？"
description: "基于 Mammoth-1、Valen-Decision-1.5、Rev 与 this-that-model-1.0 四篇技术报告，拆解零输出 Token 决策模型在前缀复用、Attention Mask、混合架构隐状态隔离与拒答校准上的核心取舍。"
pubDate: 2026-12-17
category: "架构与调研"
tags: ["decision models", "llm", "attention mask", "prefix trie", "architecture"]
---

一个客户发来消息，想改一下收货地址。系统把这条消息交给一个 0.8B 的决策模型，让它在「物流、退款、账单」三个队列里选一个。模型只花了几十毫秒，给出了 **99.1%** 的置信度——路由到「物流」。如果你的线上规则写的是“超过 99% 自动放行”，这单就直接分错了。

这个例子来自 `Valen-Decision-1.5` 的技术报告。它顺手戳破了大家对决策模型（System One Decision Model）最常见的一个误解：很多人以为，只要把大模型的自回归解码循环砍掉，只跑一次前向传播（Prefill）直接读 logits，就能低成本做出一个「智能 if 语句」。

**核心判断：砍掉解码循环只是最容易的一步。要把大模型改造成能上生产的零输出 Token 决策组件，真正卡脖子的是单次前向里相互拉扯的三件事——怎么排布前缀才能命中缓存、混合架构下怎么防止选项互相串扰，以及怎么逼模型在闭集之外老实说“不知道”。**

2026 年下半年，TypeSafe 的 `Jev`、Base Labs 的 `Mammoth-1 / Elephant-1`，以及谷歌在 11–12 月连发的 `Gemini Decision 1 / 2`（延迟压到 120–170ms，输入 $0.10 / 1M tokens，输出免费）把这条路线推上了台面。谷歌目前只发了官方博客和 API 文档，没有放出完整技术报告，所以本文把视角放在同期细节最透明的四篇公开报告上：Base Labs 的 *Mammoth-1 / Elephant-1*（TR005）、上交与复旦团队的 *Valen-Decision-1.5*（`arXiv:2612.19976`）、UPenn 的 *Rev*（`arXiv:2612.17970`），以及 FLock.io 与牛津团队的 *this-that-model-1.0*（`arXiv:2609.23886`）。

![现代决策模型全景技术栈](/assets/notes/decision-models/fig4_decision_model_pipeline.png)

---

## 1. 先把前缀排对：State-first 与 Schema-first

一次决策请求总是由两块拼成：等待判断的对象叫做 **State（状态 $S$）**，比如一条工单、一份长 JSON 日志、一张图或 16 帧视频；你要问的问题和候选选项定义叫做 **Schema（$P$）**。

推理引擎（如 vLLM、SGLang）里的 Prefix Caching 只认一件事：**多个请求的开头必须字节完全一致**，才能复用前面的 KV Cache 和循环状态。所以谁该排在前面，完全取决于你的业务里谁更长、谁保持不变。

![State-first 与 Schema-first 对比图](/assets/notes/decision-models/fig1_state_vs_schema_first.png)

### State-first：一份长状态，同时问 N 个问题

如果你的业务是拿一张 640×480 的图片（约 300 个视觉 Token）或一份 16K 的长日志，同时问 7 个问题——什么运动、有没有人在踢球、激烈程度几分、踢球的人在画面哪儿——就该把 `[System | State S]` 放在最前面缓存起来。`Mammoth-1` 让每道题作为独立后缀去复用这份前缀缓存；`Valen-1.5` 更进一步，把 $Q_1 \dots Q_N$ 打包进同一条后缀一次跑完。不管哪种写法，长状态 $S$ 都只编码一遍，直接省下 $(N - 1) \times |S|$ 个 Token。

### Schema-first：一套固定规则，批处理 M 条短工单

换个场景，State-first 就会立刻失效。比如电商客服上线了一个固定分类器，光路由规则和 20 个意图选项的定义（Schema）就占了 2,000 个 Token，每天要扫 100 万条只有 30 个字的短工单。如果还把工单放开头，每来一条新工单前缀就变一次，Prefix Cache 一次都命不中，2,000 个 Token 的规则要重复算 100 万遍。

`this-that-model-1.0` 的做法是直接把顺序倒过来，把固定 Schema 放到最前面：

$$
\underbrace{\big[\,q_1, A_1, \dots, q_N, A_N\,\big]}_{\text{固定前缀 } P\text{（字节完全一致）}} \;\Big\|\; \underbrace{\big[\,S_i\,\big]}_{\text{第 } i \text{ 条新工单}} \;\Big\|\; \underbrace{\big[\,\text{slot}_1, \dots, \text{slot}_N\,\big]}_{\text{答案读取槽}}
$$

这样一来，Schema 前缀 $P$ 的 KV Cache 和循环状态在全量请求里只算一次并常驻显存。处理 $M$ 条工单的总预填充量从 $M(|P|+|S|+N)$ 降到 $|P| + M(|S|+N)$，省掉 $(M-1)|P|$。规则越长、选项越多，这笔账越划算。训练时把两种排布混在一起，同一个模型权重就能同时承接两类流量。

不过，光是排对前缀还解决不了长状态的算力账。面对 16K–32K 的日志或多页 PDF，纯注意力 Transformer 的 $O(L^2)$ 开销依然太重，所以这四篇报告无一例外选了 **Qwen3.5（0.8B–27B）或 Qwen3.8（27B）** 作基座——每 4 层里有 3 层是 $O(L)$ 复杂度的因果线性循环层 **Gated DeltaNet（GDN）**，只留第 4 层做 Full Attention：

$$
S_t = S_{t-1}\,\alpha_t\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t
$$

这个选型帮决策模型吃下了长状态，但也给后面的 Mask 改造埋下了一个很深的坑。

---

## 2. 改 Attention Mask：双向可见很香，但题打包多了会崩

标准语言模型在 Full Attention 层用下三角 Causal Mask，是因为它必须从左到右逐字生成。决策模型不生成文本，继续用 Causal Mask 反而会白白吃亏：视频第一帧看不到后面发生了什么动作；模型读到问题指令 `q1` 时还没看见后面的候选选项，不知道该重点看状态的哪一维；排在后面的 `q2` 还会顺带看见前面 `q1` 的文本。

下图把四篇报告里出现的四种 Full-Attention Mask 放在同一个 11-Token 玩具序列上对照（横轴 Key，纵轴 Query，深色允许关注，浅灰屏蔽）：

![决策模型的四种 Attention Mask 对比图](/assets/notes/decision-models/fig2_attention_masks.png)

Base Labs 在 `Mammoth-1 / Elephant-1` 里迈出了第一步：保留 3/4 的 GDN 层为因果，**只把 1/4 的 Full Attention 层改成两块双向掩码（Block-Bidirectional，图 b）**。状态块（Prefix）内部双向可见，但右上角全空——Prefix 绝不能看后面的 Suffix，否则换一个问题就得重算整段状态，Prefix Cache 就废了。Suffix 块内部同样双向可见，问题一进来就能同时看见所有选项。Base Labs 固定训练数据做过消融，单把 Causal 换成 Block-Bidirectional，Jev Decision Index 就从 **44.8 涨到了 48.6**；`Valen-1.5` 的 0.8B 消融也在 DecisionBench 涨了 **+4.10**、16 帧视频涨了 **+1.32**，训练耗时只多出 2.3%。

但 `Valen-1.5` 很快撞上了 Block-Bidirectional 的天花板。他们把多道题打包进同一个 Suffix 块，训练时每条状态最多只打包 5 到 8 题；结果一测 ACOS（一条状态塞了约 **58 道题**），0.8B 模型的准确率直接暴跌 **19.21 个百分点**——因为双向掩码让 58 道题在后缀块里互相干扰，超出了训练时的分布。

为了堵住题间串扰，`Valen-1.5` 引入了 **Question-Blocks 块隔离（图 c）**：每个问题块都能看共享前缀和分隔符，但彼此互不可见（开源权重采用 `bbox_blocks` 变体，让后续视觉定位题各自独立成块，并建议线上每块不超过 8 题，超出的拆批复用前缀缓存）。

可问题只解决了一半。Question-Blocks 隔开了“不同问题”，但**同一道单选题的 A、B、C 几个选项依然排在同一段文本里**。只要选项有先后顺序，位置偏置就会钻进来。

---

## 3. Prefix Trie 与 Qwen3.5 的「漏水」陷阱

位置偏置在决策模型里有多严重？UPenn 的 `Rev` 论文把 `typed-decisions` 测试集里 600 道单选题的选项做了循环移位，测了 5 个线上部署的模型，有 4 个改变了 **10% 到 41%** 的答案。其中一个商用 API 翻盘率高达 41.2%：正确答案排第一位时答对 69%，移到最后一位掉到 47%。哪怕像开源模型 `Kev` 那样在训练时把每条数据的选项顺序都随机打乱，测完所有排列后，仍有约 **27%** 的题会随顺序变答案。

想从结构上根治这件事，逻辑上只有一条路：**别把 A、B、C 放进同一个 Prompt，把每个选项拆成一条独立输入，各自单独打一个匹配分，最后把几个分数一起过 Softmax。** 算选项 B 时模型压根看不到 A 和 C，任意打乱顺序，在精确算术下结果绝对不变。

代价是算力翻倍。如果状态加题干有 72 个 Token、每个选项 9 个 Token，3 个选项独立算 3 遍要跑 243 个 Token；多题复杂请求动辄重复算 8 到 10 遍状态。解法就是数据结构里的字典树——**Prefix Trie（压缩前缀树）**：先给每个选项拼出完整输入并各自 tokenize，再把开头相同的公共前缀合并成共享节点，只到选项文本处才分叉，并且让所有兄弟叶子的位置编码从父节点末尾重新对齐（图三上半部分）。刚才 243 个 Token 的例子合并完只剩 99 个，在 `Rev` 的多题测试集上能省约 **7 倍** 前向 FLOPs。

![Prefix Trie 与混合架构 GDN 泄漏及 Path-GDN 解法图解](/assets/notes/decision-models/fig3_prefix_trie_gdn_leak.png)

如果底层是纯 Attention Transformer，事情到这里就结束了：把树按深度优先（DFS）展平成 1D 序列，加上图二 (d) 的 Tree Attention Mask（每个 Token 只看树上的祖先和自己），兄弟选项就彻底隔离了。

但 **Qwen3.5 是混合架构**。展平序列送进 GPU 后，1/4 的 Full Attention 层确实听从 Tree Mask 拦住了 `Opt A → Opt B`，**剩下的 3/4 GDN 层压根不读 Attention Mask**。GDN 里的宽度 4 因果卷积和矩阵循环状态 $S_t$ 会顺着展平序列一路滚过去，把 `Opt A` 末尾 3 个 Token 的卷积窗口和最终循环状态 $S_A$ 直接灌进紧挨着的 `Opt B` 和 `Opt C`。

`Rev` 拿已经训好的权重关掉 GDN 隔离测了一遍，结果非常直观：400 道前面没有其他单选题的题目里，4B 模型瞬间有 **189 题翻盘**，27B 有 **126 题翻盘**，而且强烈偏向排在最前面、唯一没被兄弟污染的选项 A。

`Rev` 的修法很干脆（图三右下角）：Attention 和 FFN 仍在压缩 Trie 上只跑一次，吃满前缀共享；到 GDN 层时，把每条「根→叶」路径 gather 出来，按长度分桶补零，**每条路径独立从零状态 $S_0$ 并行跑完 GDN 再 scatter 回 Trie（Path-GDN）**。论文对比过更直观的「按树深逐层分叉状态（Level-by-level state forking）」，虽然 Path-GDN 在 GDN 层重复算了前缀，但 CUDA kernel 启动次数少了 **17.9 倍**、异步内存拷贝少了 **205 倍**，训练吞吐反而快了 **10.4 倍**。

即便做到这一步，bf16 下的并行浮点求和顺序依然会让极少数近乎平局的题翻盘（4B 翻 1 题，27B 翻 3 题）。`Rev` 补上两刀：建 Trie 前按选项 key 排序固定内存排布（Canonical Packing），再把 B200 上偶发非确定性的 FLA Triton 输出核换成 FP32 cuBLAS。最终 4B 和 27B 在 600 道题的全部 $K!$ 排列（共 20,000 次请求）上做到了 **0 翻盘、概率逐比特一致**。

顺带一提，`Rev` 论文实测谷歌的 `gemini-decision-1` 在循环移位下也 0 翻盘，原因是它的 API 服务端在送进模型前直接按 option key 排了序——这挡住了请求顺序变化，但如果固定 key 名只调换选项内容，底层模型本身依然有顺序效应。

---

## 4. 0 输出 Token 怎么读答案，怎么训出可卡阈值的概率

前向传播跑完，隐藏态 $h_t$ 已经算出来了。不同团队从 $h_t$ 里取出概率分布的方式分成了四派：

| 流派 | 代表模型 | 做法 | 取舍 |
| :--- | :--- | :--- | :--- |
| **Unembedding 字母切片** | Mammoth-1 / Elephant-1、this-that-model-1.0 | 选项映射为单 Token 标签（$\le 10$ 用 `A..J`，最多 255 个单 Token 字符串），在答案槽 $h_{t^*}$ 取 LM Head 对应行内积后 Softmax | 零新增参数；输出严格落在声明集合内，非法格式在数学上不可表示 |
| **Yes/No Log-odds** | Rev、Prism-1 | 每个选项走独立路径，末尾算 $z_{jk}=(E_{\text{YES}}-E_{\text{NO}})^\top h_{jk}$，跨选项做 Softmax | 零新增参数（复用词表 `YES/NO` 嵌入行联合微调）；天然匹配 Prefix Trie 隔离 |
| **Pointer / MLP-Mixer 头** | Kev、Valen-1.5 | Valen-1.5 把 `[状态均值, 指令均值, 候选均值, readout]` 四路向量投影至 $\mathbb{R}^{4\times 256}$，过 2 层 FP32 MLP-Mixer 独立打分 | 不依赖选项字母 Token；需新增少量参数，训练初期要先冻结主干热身 |
| **Anchor-Free 视觉定位头** | Valen-1.5 | 借鉴 FCOS，双层 MLP 给每个视觉网格打分布 $\pi_n$ 并回归四边距离 $(l,t,r,b)$；取最高概率网格的框，框内网格概率之和为置信度 | 一次前向同时出决策和 `bbox`（27B 跑 1 图 6–7 题约 142ms） |

拿到了概率分布，下一个问题是**怎么让这个数字真的敢用来卡阈值**。如果你只用 Cross-Entropy 训分类，模型往往为了压低损失把概率推向 0.9999——答对时很爽，一旦答错就高置信放行。所以 `Mammoth-1 / Elephant-1`、`Valen-1.5`、`this-that-model-1.0` 都采用了 **Cross-Entropy + Brier Score 联合损失**：

$$
\mathcal{L}_{\text{dec}} = -\sum_{k=1}^{K} y_k \log p_k \;+\; \lambda \sum_{k=1}^{K} (p_k - y_k)^2
$$

Base Labs 直接取 $\lambda = 1$。Brier Score 在概率空间直接罚 L2 平方误差，迫使模型拿不准时给平滑分布，只有输出真实后验概率时损失才唯一最小。在此基础上，`Valen-1.5` 给有序量规题（`score`）加上 **Ranked Probability Score（RPS）** 惩罚累积分布误差，让“0 分判成 4 分”比“判成 1 分”罚得重；给视觉定位框在中心建截断高斯权重，联合优化 `Token CE + 5·L1 + 2·(1 - GIoU)`。而 `this-that-model-1.0` 针对“环境只反馈单次成败 $y \sim \text{Bern}(q)$、看不到真实概率 $q$”的反馈场景，用 $M=32$ 次采样和配对控制变量构造了无偏 Brier 梯度估计器，实测在随机执行器任务上把准确率逼到了 0.745（理论上限 0.746）。

训练节奏上，这些报告共同验证了一件挺反直觉的事：**把现成的强 LLM 改造成决策模型，全参微调只要 1 个 Epoch 就够了，关键是学习率必须压得很低。** Base Labs 用 6.21M 样本微调 Qwen3.5-9B 和 27B（冻结视觉编码器），只训 1 Epoch，AdamW 的 weight decay 设为 0，峰值学习率分别是 **$3.5\times 10^{-6}$** 和 **$2.7\times 10^{-6}$**（3% 线性 warmup + cosine decay，bf16 + FSDP），一周内冲上 Jev Decision Index 榜首。`Valen-1.5` 因为加了随机初始化的新头，先冻结主干做 1 Epoch Head Warm-up 再联合微调。`this-that-model-1.0` 则靠 8-bit Adam、gradient checkpointing 和 token-bucketed batching（把 $(B,T)$ 形状锁在约 24 种防重编译），把 1.88B 模型塞进单张 16GB 笔记本显卡跑完了全参微调，上线时用 $\theta(\lambda)=\theta_0+\lambda(\theta_\star-\theta_0)$ 做单标量无损回滚。

---

## 5. 真正拉开 28 分差距的，是数据管线和拒答构造

Base Labs 在报告开头就下了结论：“Training a frontier decision model is about data, data, data.” 他们贴出的 9B 模型 8 轮迭代记录很有说服力：从 Mix 1（254K）扩量 16 倍到 Mix 4（4.19M），Jev Decision Index 从 **45.5 涨到 66.0**；而从 Mix 4 到 Mix 7（5.98M），体量增幅远小于前期，**光靠加入拒答训练、清错标和删捷径题，分数又涨了 7.9 分**（其中 Mix 5 只多 4% 样本就飙升 5.5 分），最终 Mix 8 收在 **74.0**。

拆开 Base Labs 最终的 6.21M Mix 8，四块配比很清楚：
- **核心决策技能合成数据（3.62M / 58.3%）**：围绕知识推理、语言、工具自动化、检索分类、审美五大类，用强模型（如 DeepSeek V4-Pro、GLM-5.3）定向生成；
- **安全与拒答（1.00M / 16.1%）**：有害检测、无匹配工具拒调、知识盲区拒答；
- **裁判与垂直领域（1.00M / 16.1%）**：Rubric 评分、成对盲测、可验证数学评判，以及法律、金融、医疗决策；
- **公开集改写 + 程序精确算题（0.59M / 9.5%）**：61 个商用许可公开集的 93 个任务与 25 个社区集（其中 **1/3 保留人类投票软标签**，对概率校准帮助很大），外加由程序算出精确概率或结果的合成题（如给定先验和条件概率算贝叶斯后验）。

真正值钱的是背后的质检闭环。Base Labs 给每一批合成数据设了五道闸：能程序求解就程序求，否则由 **5 个裁判模型打乱选项独立投票，至少 4/5 一致**才保留；剔除歧义题；对榜单严格去污染；派独立 Agent 反推标签，专门揪出**不看 State、光看选项措辞就能蒙对的捷径题（giveaways）**；最后新数据源进主池前，先拿上一代权重混训 **240 步小试（Pilot）**，确认涨点再放行。

另外两篇报告在数据防泄漏和抗过拟合上各有狠招：`Valen-1.5` 做多模态去污染时除了文本哈希和字节 SHA-256，专门上了 **64-bit 感知哈希（pHash）** 抓缩放和重编码的评测图，合计筛掉 14.1% 记录（34.3% 问题）；`this-that-model-1.0` 把模拟器生成的同一份状态随机渲染成 **ASCII、JSON、自然语言** 三种格式，把模型在 JSON 格式上的准确率从瞎猜（0.373）拉到了 **0.936**。

至于开头那个“把改收货地址以 99.1% 概率塞进物流”的顽疾，两篇报告都靠**专项拒答数据**来治：
- **Base Labs** 消融发现，基模型最靠谱的不确定性信号就是最大选项概率小于阈值 $\tau$（略小于 0.5）。构造数据时随机塞入 `"I don't know"` 并随机删掉正确答案——**只要正确答案被删，或者虽保留但基模型预测 $P(\text{correct}) < \tau$，就把监督目标设为 100% 选 `"I don't know"`**，否则保留原分布且拒答目标为 0%。
- **this-that-model-1.0** 则按比例插入 `"none of the above"`，且**严格只在拒答为真时移除原正确答案**，防止模型偷学“只要看到以上都不是就选它”。

---

## 6. 最强反方与能力边界：受限解码的小模型不能替代它吗？

读完这些工程复杂度，一个很自然的反驳会冒出来：**“现在小参数快速模型（比如 Flash / Lite）开启 Structured Output（受限解码）也能保证 JSON 100% 合法，还能多思考几步。为了省那几十毫秒，真值得单独训练和维护一套连加减法都算不明白的决策模型吗？”**

这个反驳站得住脚，而且几篇报告非常诚实地摊开了单次前向的硬伤：

1. **它干不了多步搜索和算术。** `this-that-model-1.0` 在 300 张迷宫上做过一个直接的对照：同一张图，问最短路径落在哪个区间（训练过），模型答得很准；换问同一个路径长度是奇数还是偶数（没见过），正确率直接跌到 **51.3%**，跟抛硬币一样。这说明单次前向是在做直觉模式匹配，并没有在内部真跑最短路算法。`Valen-1.5` 也测出 0.8B–4B 模型在多步算术上只有 66%–81%，尽管查长规则表能到 99%–100%。
2. **指代混淆时置信度也会骗人。** `Valen-1.5` 的 27B 模型在一张有两只猫的图里，把两个描述分别框到了对方身上，却给出了 0.84 和 0.94 的高置信度——因为它的框置信度只衡量框内网格的概率集中度，不等于“一定没认错猫”。

但反过来，受限解码的生成式小模型在两个硬指标上也替代不了决策模型：
- **延迟和输出账单差出一个量级。** 放进每条请求必经的热路径、重试循环或校验器里，30–150ms、0 输出 Token 让全量评估成为可能；换作几百到几千毫秒的生成循环，业务往往只能退回抽样，或者干脆写死规则。
- **概率能不能直接拿来卡阈值。** `this-that-model-1.0` 实测的 9 个托管大模型里，大多数根本不暴露概率；少数暴露了概率的，在真实解析概率评测上甚至不如一个常数预测器。而经过 Brier 校准的决策模型，能让你像 `Valen-1.5` 在 BANKING77 上那样，用 4B 模型卡一个固定验证阈值，自动放行 76.1% 的工单且把错误率压在 1.85%，剩下的 23.9% 再交给人工或慢思考大模型。

所以边界其实划得很清楚：**多步算术、图搜索、开放生成，老实留给代码或慢思考大模型；高并发的语义路由、策略核查、规则初筛，才值得上决策模型。**

回到开头那条被 99.1% 错分进「物流」的改地址工单。砍掉解码循环确实能把延迟从几秒打到几十毫秒，但如果你没有给它配拒答训练，也没在高风险动作前补一个独立的 `predicate` 校验，那省下来的几百毫秒，换来的不过是更快地把用户工单送进错队列。

---

## 参考资料

- **Google DeepMind 官方博客**：*Gemini Decisions API: Fast, calibrated multimodal decisions*（2026.11）& *Gemini Decision 2: A frontier decision model*（2026.12）
- **Base Labs Technical Report 005**：M. Kirkby et al., [Mammoth-1 and Elephant-1: frontier decision models](https://labs.baseten.co/005)（2026.10）
- **Valen Team (SJTU & Fudan)**：[Valen-Decision-1.5 Technical Report](https://arxiv.org/abs/2612.19976)（`arXiv:2612.19976`，2026.12）
- **Delip Rao & Chris Callison-Burch (UPenn)**：[Removing Position Bias in Decision Models](https://arxiv.org/abs/2612.17970)（`arXiv:2612.17970`，2026.12）
- **Zehua Cheng, Wei Dai, Jiahao Sun (Oxford & FLock.io)**：[this-that-model-1.0: A typed decision model that decides in 30 ms, for a millionth of a cent](https://arxiv.org/abs/2609.23886)（`arXiv:2609.23886`，2026.09）
- **相关评测论文**：[Can Decision Models Replace LLMs in Real-World Contact Center Classification and Judging Tasks?](https://arxiv.org/abs/2611.22949)（`arXiv:2611.22949`）；[Decision Models: An Introduction and Capability Evaluation](https://arxiv.org/abs/2611.32368)（`arXiv:2611.32368`）
