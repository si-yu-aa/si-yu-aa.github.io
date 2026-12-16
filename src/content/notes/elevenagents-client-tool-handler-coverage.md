---
title: "ElevenAgents：为什么严格的工具检查通过了，前端还是缺 handler？"
description: "从固定版本的 Python SDK 源码出发，区分参数一致性与前端 handler 覆盖率，并给出一套按发布版本核验的办法。"
pubDate: 2026-12-16
tags: ["agents", "voice agents", "workflow", "testing"]
---

假设一个语音 Agent 配了两个客户端工具：`echo` 和 `marker`。前端只注册了 `echo`，而且它的参数和服务端定义完全一致。CI 跑 `check_client_tools(strict=True)`，结果没有异常。等会话真的调用 `marker`，前端才发现没有对应的 handler。为什么严格模式没拦住？

**因为 SDK 从传入的本地函数出发找服务端定义，没从 Agent 需要的工具出发检查前端覆盖。** “我提供的函数都匹配”和“Agent 可能发来的调用我都接得住”，是两项不同的检查。

## 1. 严格模式把已发现的差异变成错误

[Python SDK 的同步与异步入口](https://github.com/elevenlabs/elevenlabs-python/blob/d1d6d64d6916071f290941f6f60c6e8050ca5aa5/src/elevenlabs/conversational_ai_custom.py#L45-L106) 都用 `used_by_agent_id` 拉取工具，方法本身没有 `version_id` 或 `branch_id` 参数。不能据此推断服务端列表究竟包含哪些版本的工具。下面只讨论列表已经返回 `echo` 和 `marker` 时会发生什么。

[比较器](https://github.com/elevenlabs/elevenlabs-python/blob/d1d6d64d6916071f290941f6f60c6e8050ca5aa5/src/elevenlabs/agent_tools/drift.py#L38-L69) 先为服务端客户端工具建名字索引，再遍历传入的本地函数。它能发现「本地有、服务端没有」，也会比较同名工具的参数名、类型、枚举值和必填状态。但没有反向检查「服务端有、本地没有」，也没有比较 `expects_response`。严格模式只会把已经发现的差异变成异常；它不会扩大比较范围。

下面这个不联网的 JavaScript 例子只演示两个检查方向，省略 SDK 实际做的参数比较。复制到 Node.js 或浏览器控制台即可运行：

```js
// 离线示例：只模拟工具集合的遍历方向，省略参数比较。
const tools = new Map([["t_echo", "echo"], ["t_marker", "marker"]]);
const remoteNames = new Set(tools.values());
const local = new Set(["echo"]);
const localWithoutRemote = [...local].filter(name => !remoteNames.has(name));
const requiredIds = ["t_echo", "t_marker"]; // 从固定 Agent 版本提取
const releaseErrors = requiredIds.flatMap(id => {
  const name = tools.get(id);
  if (name === undefined) return ["unknown tool ID: " + id];
  return local.has(name) ? [] : ["missing handler: " + name];
});
console.log(JSON.stringify({ localWithoutRemote, releaseErrors }));
```

输出：`{"localWithoutRemote":[],"releaseErrors":["missing handler: marker"]}`。两种结果可以同时成立。这是简化示例的输出；SDK 的结论来自上述固定提交的源码，没有用生产会话做验证。

## 2. 发布检查要对准真正会上线的组合

[官方发布指南](https://elevenlabs.io/docs/eleven-agents/customization/agents-as-code/client-tool-releases) 把客户端工具拆成两半：服务端保存定义，前端发版时交付 handler。Agent 版本固定的是工具引用，不是工具定义。如果多个版本引用同一个工具 ID，原地修改定义会影响这些版本；只回滚 Agent 不会把工具定义一并回滚。

一套独立的发布检查可以按以下顺序做：

1. **先确定是哪一版。** 从前端构建产物取 `version_id`，用 [Get Agent](https://elevenlabs.io/docs/api-reference/agents/get) 读取对应快照。不要拿当前主分支替代已发布的版本。
2. **再确定这一版可能用到哪些工具。** 收集该 Agent 中声明的工具引用，包括纳入检查范围的 Workflow 节点。按引用的 ID 逐个调用 [Get Tool](https://elevenlabs.io/docs/api-reference/tools/get) 解析当前定义，再得到供前端分派的名字。找不到 ID、多个 ID 对应同一个分派名，或图无法完整解析，都单独报出来，不默认为通过。这里检查的是配置里可能走到的路径，不预测模型会不会真的调用。
3. **用构建时实际注册的 handler 验收。** 每个需要的客户端工具都必须找得到对应 handler，再查输入和返回约定，例如 `expects_response`。源码里写了函数、或者清单上有名字，并不能证明这次打包真的注册了它。对外部 Agent 的转接另设检查范围；不要把它算进当前版本已验收的路径。

如果只加一个回归用例，就用 `echo` 和 `marker`：先验证原有参数检查仍能发现 `echo` 的必填参数变化，再删掉前端 `marker` 的注册，验证新增的覆盖检查会失败。恢复注册后，两项才都应通过。上线后可用指南里的 `onUnhandledClientToolCall` 记录遗漏；它是运行时兜底，不替代发布前检查。

相关阅读：[ElevenAgents 架构拆解](/notes/elevenagents-architecture/)（其中的 Routine 是另一条后台执行链路）。
