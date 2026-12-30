---
title: "GRPO 加上长度奖励后，为什么还要检查 Dynamic Sampling？"
description: "同一道题的四条正确推理本可以提供长度优化信号，却可能在计算 advantage 前被筛掉。以 DAPO 和 verl 的源码为例，附离线对照。"
pubDate: 2026-12-30
tags: ["GRPO", "RL", "DAPO", "reasoning"]
---

假设一道数学题，模型采样了四条推理路径，全部答对，分别花了 1k、2k、3k 和 4k token。希望训练后的模型在保证准确率的前提下尽量少思考，一个自然的做法是让第一条获得更高奖励。

但还有一个问题：**这四条轨迹是否真的进入了 optimizer？**

在使用动态采样的 RL 训练中，奖励函数和采样器可能依据不同的指标工作。如果只是修改 reward，而没有检查筛选条件，恰好这一组最直接的长短对照就可能被整组删除。

## 1. 全对不代表没有训练信号

在常见的 GRPO outcome reward 中，同一个 prompt 的多条 rollout 组成一个组。设每条轨迹的标量奖励为 R，简化的组内 advantage 是奖励减组均值，再除以组标准差。如果所有轨迹获得相同奖励，中心化后的 advantage 全为零；即使不做标准差归一化也是如此。

[DAPO §3.2、式（11）](https://arxiv.org/html/2503.14476v2#S3.SS2) 利用这一点：先生成候选组，只保留组内准确率严格介于 0 和 1 的组，继续采样直到凑足训练 batch。在二元正确性奖励的情形，这可避免把所有回答都正确或者都错误的同奖励组送入训练。这里说的是该筛选规则的动机，不是说整个损失中其他项一定为零。

现在把奖励改成一个**仅在正确时生效**的效率奖励。以下仅为说明机制的例子：正确给 1 分，并按长度在最多 0.4 分的范围内给额外奖励；长度达到 4k 开始不再奖励，错误固定为 0。

| 轨迹 | 正确性 | 长度 | 总奖励 |
| --- | --- | --- | --- |
| A | 1 | 1k | 1.30 |
| B | 1 | 2k | 1.20 |
| C | 1 | 3k | 1.10 |
| D | 1 | 4k | 1.00 |

均值为 1.15。若用总体标准差归一化，并忽略数值稳定项，四项相对优势约为 +1.342、+0.447、−0.447、−1.342。最长的正确答案获得负优势，不代表它被认为答错；只是组内相对比较更偏好短的正确轨迹。优势系数也不等于最终序列概率变化，实际更新还受 clipping、token loss 聚合和其他项影响。

若以二元准确率做动态采样筛选，这组的指标为 [1,1,1,1]，整组被丢弃。若以总奖励做筛选，则四条轨迹都被保留。两种方式使用了**完全相同的奖励函数**，但优化器接收到的样本并不相同。

## 2. verl：筛选依据不是写死的 accuracy

以 [verl-recipe 的固定提交 fcb7fe4](https://github.com/verl-project/verl-recipe/commit/fcb7fe44cad64512053cf31980b6ca3b8b41b837) 为例，这个 DAPO 实现把筛选指标暴露在配置中。[README 的 Dynamic Sampling 示例](https://github.com/verl-project/verl-recipe/blob/fcb7fe44cad64512053cf31980b6ca3b8b41b837/dapo/README.md#L83-L93) 使用 `acc`，也列出了其他选项。

[训练器源码](https://github.com/verl-project/verl-recipe/blob/fcb7fe44cad64512053cf31980b6ca3b8b41b837/dapo/dapo_ray_trainer.py#L235-L274) 表明：先得到奖励，然后按 prompt UID 分组，计算指定 metric 的标准差。多条轨迹的组在该指标存在差异时才保留；源码另有单轨迹组的例外。之后才进行后续 batch 更新及 [advantage 计算](https://github.com/verl-project/verl-recipe/blob/fcb7fe44cad64512053cf31980b6ca3b8b41b837/dapo/dapo_ray_trainer.py#L331-L346)。

尤其要注意两个容易混淆的字段：

- `seq_reward`：对原始 token-level scores 求和，即尚未施加 reward-side KL 调整的值。
- `seq_final_reward`：对 token-level rewards 求和；若启用了 KL-in-reward，则是该处理之后的量。

其他 metric 依赖实际 reward pipeline 提供的字段。仅改自定义 reward 的实现，不保证 `acc` 或 `score` 也变了。反过来，以总奖励的任何非零方差为保留条件，也可能将格式差异、KL 差异或评估噪声当作有效信号，不会自动保证正确性与效率的目标达到平衡。

这不是 DAPO 的 bug。对 binary reward 而言，它的筛选规则有明确理由。但在换了优化目标之后，原本「无信号」的定义不一定还成立。

## 3. 不上 GPU，先检查信号有没有被丢掉

下面四组合成轨迹已经用 JavaScript 执行过。长度单位是 1,000 token，奖励用整数分表示（100 等于上面例子的 1 分），以避免浮点比较干扰。这里的 reward 仅定义在例子所覆盖的 1–4k 长度区间。用两种准入规则对照同一批 rollout；对多轨迹组，用是否存在不同值模拟非零标准差条件。

```js
const groups = [
  {id: "correct-different", ok: [1,1,1,1], k: [1,2,3,4]},
  {id: "correct-same",      ok: [1,1,1,1], k: [2,2,2,2]},
  {id: "wrong",             ok: [0,0,0,0], k: [1,2,3,4]},
  {id: "mixed",             ok: [1,0,1,0], k: [2,1,4,3]},
];
const reward = g => g.ok.map((c,i) => c ? 140 - 10*g.k[i] : 0);
const keep = values => new Set(values).size > 1;
const selected = key => groups.filter(g => keep(key(g)));
const count = gs => gs.reduce((s,g) => s+g.k.reduce((a,b)=>a+b,0),0);
const accuracy = selected(g => g.ok);
const joint = selected(reward);
const check = (b,msg) => { if(!b) throw Error(msg); };
check(accuracy.map(g=>g.id).join() === "mixed", "accuracy gate");
check(joint.map(g=>g.id).join() === "correct-different,mixed", "reward gate");
check(count(groups)===38 && count(accuracy)===10 && count(joint)===20,"cost");
const a = reward(groups[0]);
const m = a.reduce((x,y)=>x+y,0)/a.length;
const sd = Math.sqrt(a.reduce((x,y)=>x+(y-m)**2,0)/a.length);
const adv = a.map(x=>+( (x-m)/sd ).toFixed(3));
check(adv.join() === "1.342,0.447,-0.447,-1.342","advantage");
console.log({draw:count(groups), binary:count(accuracy), joint:count(joint), adv});
```

输出为：draw 38、binary 10、joint 20（单位都是千 token），adv 为上面四个相对优势。三类检查独立成立：保留的组 ID、token 计数、组内相对优势。这里没有调用模型或真实 trainer，也没有比较两个训练出来的 checkpoint。

| 组 | 准确率筛选 | 总奖励筛选 |
| --- | --- | --- |
| 全对、长度不同 | 删除 | 保留 |
| 全对、长度相同 | 删除 | 删除 |
| 全错、错误奖励固定 | 删除 | 删除 |
| 有对有错 | 保留 | 保留 |

这段代码可以作为 reward 与采样器联调的第一层单元测试。真实实现还需要测试：reward tensor 是否和 UID/response mask 对齐；截断、无效格式、padding 等是否意外改变长度；筛选 metric 是否对应最终训练使用的奖励。

## 4. 为什么这个问题在能力提高以后更值得看

做一个纯概率示例。假设单条 rollout 独立答对的概率为 p，每组生成 8 条。二元准确率筛选的保留概率为 1 − p⁸ − (1 − p)⁸，因为全对和全错的组都会被删。

| p | 组保留概率 |
| ---: | ---: |
| 50% | 99.2% |
| 95% | 33.7% |
| 99% | 7.7% |

这不是对任何训练集的保留率预测；同一 prompt 的 rollout 可能高度相关，每道题的 p 也不同。它说明为什么应该**按正确性状态和难度记录筛选前后的数据**，而不只看 accepted batch 的大小。模型已经会做的题，可能恰恰适合学习如何省掉多余步骤。只允许有对有错的组进入训练，不等于完全丢失效率信号，但会排除全对组中的直接比较。

## 5. 如果真要训练，怎么验证？

我会把验证分两层：

1. **冻结已采样的 rollout。** 固定 reward 公式、正确性判定、长度计算和轨迹 ID。分别模拟准确率筛选和实际总奖励筛选，对照组保留率、全对异长组的覆盖、正负优势与无效轨迹数。如果还有 KL 或其他 reward 项，进一步对照加入这些项前后的准入差异。
2. **再做在线训练对照。** 在相同初始 checkpoint、题目分布、生成配置及优化设置下比较两种筛选规则。主要报告按总生成 token 或计算预算匹配后的 held-out 准确率、多次推理的长度分布和延迟，另报告固定更新步数的敏感性分析。被拒绝的 rollout 同样消耗计算，不能只按进入训练 batch 的 token 记账。先设定可接受的准确率下降范围，再看效率是否改善。

如果希望正确性优先的规则更加明确，可以额外考虑只在正确轨迹内部构造效率比较的分支，但这会改变训练目标和优势计算，需要独立对照，而不是把它当作与总奖励筛选等价的改动。

长度奖励本身并不能保证模型变得更会思考。它可能只学会更早结束，或者把不可见的成本转移到工具、重试和更长的答案里。**先检查新奖励中有意义的差异能否经过采样器到达优化器，再用独立任务衡量是否真的在保持能力的同时少花了计算。**

