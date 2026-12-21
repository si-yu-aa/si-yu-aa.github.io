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
    slug: 'full-duplex-models',
    name: '全双工模型专题',
    description:
      '对 2024–2026 年全双工与实时多模态大模型全景及六大代表流派做论文与源码级深度拆解：时钟切片、话权控制、快慢双脑、工具调用与异步思考。',
    sourceRepo: 'si-yu-aa/full-duplex-models',
    sourceUrl: 'https://github.com/si-yu-aa/full-duplex-models',
  },
];

export function getSeriesSlug(seriesName: string): string {
  const found = SERIES_META.find((s) => s.name === seriesName);
  if (found) return found.slug;
  return encodeURIComponent(seriesName.toLowerCase().replace(/\s+/g, '-'));
}

export const FEATURED_PROJECTS: Project[] = [
  {
    name: 'full-duplex-models',
    repo: 'si-yu-aa/full-duplex-models',
    url: 'https://github.com/si-yu-aa/full-duplex-models',
    summary:
      '全双工与实时多模态大模型专题（2024–2026）：全景综述 + 六大技术流派源码与论文级拆解，配备 21 组双主题高精度架构图。',
    tags: ['Full-Duplex', 'Live Models', 'Deep Dive'],
    year: '2026',
    relatedLinks: [
      { label: '全双工模型专题 (7)', href: '/series/full-duplex-models/' },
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
