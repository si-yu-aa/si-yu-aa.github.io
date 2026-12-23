---
title: "语音 Agent 听到「停」之后，究竟停了什么？"
description: "拆开语音打断、播放队列和工具副作用：以 Freefall 与 LiquidLilly 的固定版本源码为例，附一个不联网的回归测试。"
pubDate: 2026-12-23
tags: ["voice agents", "full duplex", "testing"]
---

假设你让一个语音助手在草稿里加两行字。它已经加了第一行，正一边说话、一边准备加第二行。你说「停」，声音没了。此时你知道的只有一件事：你不再听到它。第二行可能还没执行，也可能已经写进草稿；第一行也不会因为声音停了就消失。

**听见插话、停止播放、阻止下一次写入，是三个独立的结果。** 全双工模型能在说话时继续接收输入，但它不能替应用保证后两个结果。

## 1. Freefall：普通插话和明确停止走两条路

在 [Freefall v0.3.0 的 Gemini Duplex 适配器](https://github.com/walidboulanouar/freefall/blob/v0.3.0/src/freefall/live/interactions.py#L371-L398) 中，用户的转写**开始**就会产生一个活动事件，不用等一句话识别完。收到这个事件时，[LiveAgent 的普通打断路径](https://github.com/walidboulanouar/freefall/blob/v0.3.0/src/freefall/live/agent.py#L488-L557) 取消仍在跑的 Live 工具任务；如果助手语音仍在播放，它还通知客户端丢掉旧音频。这是 Freefall 自己做的，不是 Gemini 自动撤销工具。反过来，只要后端把一声「嗯」报成用户开始说话，应用就可能执行这条路径，不能只拿模型的听话能力来预测产品行为。

完整转写回来后还有第二条路：[停止词匹配器](https://github.com/walidboulanouar/freefall/blob/v0.3.0/src/freefall/audio/utterance.py) 要求归一化后的**整句**命中停机词，比如「停」「取消」。这会走更强的停止分支，包括委派中的工作，并在新的用户说话活动到来前拒绝迟到的音频和工具调用。「等等」和「先停一下」不在这个固定分支里，不能把它们当成等价的停止命令。这里说的是源码条件，不是中文识别成功率。

[仓库的假客户端测试](https://github.com/walidboulanouar/freefall/blob/v0.3.0/tests/test_live_duplex.py#L481-L598) 验证了正在执行的两步工具会在后续一步前中断，也另测了完整的停止指令和迟到事件。它不是对真实桌面的回滚证明。一个动作如果已经交给操作系统或外部服务，取消本地协程不等于撤销那个动作；结果未知时，要读回实际状态。

## 2. LiquidLilly：计数显示「播了 7 包」，扬声器可以一声没播

为什么不能用播放器的计数来补这个证据？看另一个独立项目。[LiquidLilly 的浏览器 worklet](https://github.com/mahiatlinux/LiquidLilly-stack/blob/15d5376b6cfed5b052c5966864ac3d741e02a299/web/audio.js#L18-L28) 在取消时会返还丢弃包的队列额度，计数恰好叫 `played`。[上游测试](https://github.com/mahiatlinux/LiquidLilly-stack/blob/15d5376b6cfed5b052c5966864ac3d741e02a299/tests/audio.cjs#L91-L137) 把七包音频排进队列，在尚未输出时取消，计数就从 0 变成 7。这里七包不是「已经听见」，而是「不再占用队列」。

同一实现还有另一条证据：worklet 回传的是渲染出来的样本，包括取消时的淡出；[传输层](https://github.com/mahiatlinux/LiquidLilly-stack/blob/15d5376b6cfed5b052c5966864ac3d741e02a299/web/transport.js#L87-L107) 又单独清掉排队的字幕。渲染样本足以验证浏览器渲染边界，但仍不等于实体扬声器的输出。LiquidLilly 不是 Freefall 的播放器；这个例子说明的是，**读指标时要先问这个字段在为哪一层记账。**

## 3. 不接真实桌面，也能先测「迟到的东西进不去」

用两次无害的模拟草稿写入就够：旧任务 A 的第一步已经写入，第二步和一段旧音频还在路上。停止后，新任务 B 正常启动。下面的离线 JavaScript 直接比较「只记了停止」和「在最终接收边界核对任务代次」。四个用例都已运行通过。时间和事件都是合成的，不是上述项目的实测延迟。

```js
const events = [
  [20, "commit", 0, "A1"],
  [60, "stop", 0, ""],
  [80, "audio", 0, "A-old"],
  [90, "commit", 0, "A2"],
  [110, "activate", 1, ""],
  [120, "audio", 1, "B-new"],
  [130, "commit", 1, "B1"],
];

function replay(fence, stopAt) {
  let generation = 0, accepting = true;
  const heard = [], applied = [];
  const timeline = events
    .filter(([, kind]) => kind !== "stop")
    .concat(stopAt == null ? [] : [[stopAt, "stop", 0, ""]])
    .sort((a, b) => a[0] - b[0]);

  for (const [, kind, owner, value] of timeline) {
    if (kind === "stop") {
      generation++;
      accepting = false;
      continue;
    }
    if (kind === "activate") {
      generation = owner;
      accepting = true;
      continue;
    }
    if (fence && (!accepting || owner !== generation)) continue;
    (kind === "audio" ? heard : applied).push(value);
  }
  return [heard.join(","), applied.join(",")];
}

const checks = [
  [false, 60, ["A-old,B-new", "A1,A2,B1"]],
  [true, 60, ["B-new", "A1,B1"]],
  [true, 100, ["A-old,B-new", "A1,A2,B1"]],
  [true, null, ["A-old,B-new", "A1,A2,B1"]],
];
for (const [fence, stopAt, expected] of checks) {
  const actual = replay(fence, stopAt);
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    throw new Error(JSON.stringify({ fence, stopAt, actual, expected }));
  }
}
```

这个模拟要抓住三件事：旧写入已经提交的部分保留；停止后迟到的旧音频和旧写入被拒绝；新任务仍能发声和写入。把停止挪到旧音频已送达、旧写入已提交之后，两者就都不能被这个门收回。实际系统的提交边界未必在本进程：如果工具已向外部服务发出请求，需要服务端的取消或幂等约定加状态回读，不能把这里的内存判断当成远程事务。

做真实验收时，我会记录四个时间点：**用户开始说话、应用判定停止、最后一段旧音频实际输出、最后一次旧动作提交**。最好再留一组不插话的对照，以及一组只说「嗯」的对照。这样才知道要修的是识别、播放、任务取消，还是对已经发生的结果缺少确认。本文没有运行语音模型，也没有在真实桌面测试上述两款应用。
