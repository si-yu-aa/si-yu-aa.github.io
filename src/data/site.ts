export interface ProjectRelatedLink {
  label: string;
  href: string;
}

export interface Project {
  name: string;
  repo: string;
  url: string;
  demo?: string;
  summary: string;
  tags: string[];
  year: string;
  relatedLinks?: ProjectRelatedLink[];
}

export interface SeriesMeta {
  slug: string;
  name: string;
  description: string;
  sourceRepo?: string;
  sourceUrl?: string;
}

export const SITE = {
  title: 'siyu',
  author: 'siyu',
  description: '写代码，读论文，记一些值得留下的笔记。',
  url: 'https://si-yu-aa.github.io',
  email: '306100799@qq.com',
  github: 'https://github.com/si-yu-aa',
  githubHandle: 'si-yu-aa',
};

export const SERIES_META: SeriesMeta[] = [
  {
    slug: 'live-models-deep-dives',
    name: 'Live Models 深度拆解',
    description:
      '对 2024–2026 年六大实时多模态交互模型流派做论文与源码级拆解：时钟切片、全双工话权、工具调用与异步思考。',
    sourceRepo: 'si-yu-aa/nano-live',
    sourceUrl: 'https://github.com/si-yu-aa/nano-live/tree/main/docs/deep_dives',
  },
  {
    slug: 'build-live-model',
    name: '从零实现 Live Model',
    description:
      '手把手用最小 PyTorch 代码搭出实时全双工模型：声音编解码、RVQ 延迟错位、异步思考与真实语音训练。',
    sourceRepo: 'si-yu-aa/nano-live',
    sourceUrl: 'https://github.com/si-yu-aa/nano-live/tree/main/docs',
  },
];

export function getSeriesSlug(seriesName: string): string {
  const found = SERIES_META.find((s) => s.name === seriesName);
  if (found) return found.slug;
  return encodeURIComponent(seriesName.toLowerCase().replace(/\s+/g, '-'));
}

export const FEATURED_PROJECTS: Project[] = [
  {
    name: 'nano-live',
    repo: 'si-yu-aa/nano-live',
    url: 'https://github.com/si-yu-aa/nano-live',
    summary:
      '从零实现的极简 PyTorch Live 实时多模态模型，包含 RVQ delay pattern、异步后台思考、非阻塞工具调用与语音打断。',
    tags: ['PyTorch', 'Live Model', 'RVQ'],
    year: '2026',
    relatedLinks: [
      { label: 'Live Models 深度拆解 (6)', href: '/series/live-models-deep-dives/' },
      { label: '从零实现 Live Model (4)', href: '/series/build-live-model/' },
    ],
  },
  {
    name: 'aihot-review',
    repo: 'si-yu-aa/aihot-review',
    url: 'https://github.com/si-yu-aa/aihot-review',
    demo: 'https://aihot.virxact.com',
    summary:
      '本地优先、零外部依赖的 AI 热点信号审阅工作台，用于高频追踪与筛选前沿动态。',
    tags: ['Python', 'Local-first', 'Web'],
    year: '2026',
  },
  {
    name: 'codex-channel-gateway',
    repo: 'si-yu-aa/codex-channel-gateway',
    url: 'https://github.com/si-yu-aa/codex-channel-gateway',
    summary:
      '将个人常用消息通道桥接到持久化本地 Codex 会话的轻量网关，支持跨终端连续协同。',
    tags: ['Python', 'Gateway', 'Codex'],
    year: '2026',
  },
  {
    name: 'qwen36-b200-deploy',
    repo: 'si-yu-aa/qwen36-b200-deploy',
    url: 'https://github.com/si-yu-aa/qwen36-b200-deploy',
    summary:
      '面向 Vast.ai B200 的 Qwen3.6-35B-A3B NVFP4 + DFlash 可复现高性能推理部署配置。',
    tags: ['NVFP4', 'DFlash', 'B200'],
    year: '2026',
  },
];
