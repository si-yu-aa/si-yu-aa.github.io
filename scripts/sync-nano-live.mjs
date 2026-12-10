import fs from 'node:fs';
import path from 'node:path';

const REPO_OWNER = 'si-yu-aa';
const REPO_NAME = 'nano-live';
const BRANCH = 'main';
const RAW_BASE = `https://raw.githubusercontent.com/${REPO_OWNER}/${REPO_NAME}/${BRANCH}`;
const BLOB_BASE = `https://github.com/${REPO_OWNER}/${REPO_NAME}/blob/${BRANCH}`;

const OUT_DIR = path.resolve(process.cwd(), 'src/content/synced');

// Fixed original pubDate (first-created date) per doc so minor edits never reshuffle chronological order.
// If the upstream Markdown file itself defines YAML frontmatter `pubDate`, that value takes precedence.
const DOCS = [
  {
    path: 'docs/deep_dives/01_moshi_and_personaplex.md',
    slug: 'nano-live-moshi-personaplex',
    series: 'Live Models 深度拆解',
    seriesOrder: 1,
    pubDate: '2026-12-03',
    tags: ['live-models', 'full-duplex', 'moshi', 'personaplex'],
  },
  {
    path: 'docs/deep_dives/02_minicpm_o_and_lws.md',
    slug: 'nano-live-minicpm-o-lws',
    series: 'Live Models 深度拆解',
    seriesOrder: 2,
    pubDate: '2026-12-03',
    tags: ['live-models', 'minicpm-o', 'full-duplex'],
  },
  {
    path: 'docs/deep_dives/03_thinking_machines.md',
    slug: 'nano-live-thinking-machines',
    series: 'Live Models 深度拆解',
    seriesOrder: 3,
    pubDate: '2026-12-03',
    tags: ['live-models', 'thinking-machines', 'micro-turns'],
  },
  {
    path: 'docs/deep_dives/04_nvidia_duplex_tools.md',
    slug: 'nano-live-nvidia-duplex-tools',
    series: 'Live Models 深度拆解',
    seriesOrder: 4,
    pubDate: '2026-12-03',
    tags: ['live-models', 'tool-calling', 'full-duplex'],
  },
  {
    path: 'docs/deep_dives/05_qwen_omni_and_duplexomni.md',
    slug: 'nano-live-qwen-omni-duplexomni',
    series: 'Live Models 深度拆解',
    seriesOrder: 5,
    pubDate: '2026-12-03',
    tags: ['live-models', 'qwen-omni', 'duplexomni'],
  },
  {
    path: 'docs/deep_dives/06_async_thinking_and_rag.md',
    slug: 'nano-live-async-thinking-rag',
    series: 'Live Models 深度拆解',
    seriesOrder: 6,
    pubDate: '2026-12-03',
    tags: ['live-models', 'async-thinking', 'rag'],
  },
  {
    path: 'docs/01_audio_and_codec.md',
    slug: 'nano-live-01-audio-codec',
    series: '从零实现 Live Model',
    seriesOrder: 1,
    pubDate: '2026-12-03',
    tags: ['nano-live', 'audio-codec', 'rvq'],
  },
  {
    path: 'docs/02_model_and_timing.md',
    slug: 'nano-live-02-model-timing',
    series: '从零实现 Live Model',
    seriesOrder: 2,
    pubDate: '2026-12-03',
    tags: ['nano-live', 'delay-pattern', 'architecture'],
  },
  {
    path: 'docs/03_async_live_and_training.md',
    slug: 'nano-live-03-async-training',
    series: '从零实现 Live Model',
    seriesOrder: 3,
    pubDate: '2026-12-03',
    tags: ['nano-live', 'async-thinking', 'training'],
  },
  {
    path: 'docs/04_stage2_real_speech.md',
    slug: 'nano-live-04-stage2-speech',
    series: '从零实现 Live Model',
    seriesOrder: 4,
    pubDate: '2026-12-03',
    tags: ['nano-live', 'speech', 'training'],
  },
];

const pathToSlug = new Map(DOCS.map((d) => [d.path, d.slug]));

function resolveRepoRelativePath(fromDocPath, relTarget) {
  const cleanTarget = relTarget.split('#')[0];
  const hash = relTarget.includes('#') ? '#' + relTarget.split('#')[1] : '';
  const dir = path.posix.dirname(fromDocPath);
  const resolved = path.posix.normalize(path.posix.join(dir, cleanTarget));
  return { resolved, hash };
}

function rewriteLinks(body, docPath) {
  let out = body.replace(/(\[[^\]]*\]\()([^)\s]+)(\))/g, (match, prefix, href, suffix) => {
    if (
      href.startsWith('http://') ||
      href.startsWith('https://') ||
      href.startsWith('#') ||
      href.startsWith('mailto:') ||
      href.startsWith('/')
    ) {
      return match;
    }

    const { resolved, hash } = resolveRepoRelativePath(docPath, href);
    if (pathToSlug.has(resolved)) {
      return `${prefix}/notes/${pathToSlug.get(resolved)}/${hash}${suffix}`;
    }
    if (resolved === 'docs/deep_dives/README.md') {
      return `${prefix}/notes/${suffix}`;
    }
    if (resolved.startsWith('assets/')) {
      return `${prefix}${RAW_BASE}/${resolved}${suffix}`;
    }
    return `${prefix}${BLOB_BASE}/${resolved}${hash}${suffix}`;
  });

  out = out.replace(/(src|srcset)="([^"]+)"/g, (match, attr, val) => {
    if (
      val.startsWith('http://') ||
      val.startsWith('https://') ||
      val.startsWith('/') ||
      val.startsWith('data:')
    ) {
      return match;
    }
    const { resolved } = resolveRepoRelativePath(docPath, val);
    return `${attr}="${RAW_BASE}/${resolved}"`;
  });

  return out;
}

function extractFrontmatterAndBody(raw) {
  const normalized = raw.replace(/\r\n/g, '\n');
  let explicitPubDate = '';
  let content = normalized;

  const fmMatch = normalized.match(/^---\n([\s\S]*?)\n---\n?([\s\S]*)$/);
  if (fmMatch) {
    const pubMatch = fmMatch[1].match(/^pubDate:\s*["']?(\d{4}-\d{2}-\d{2})["']?\s*$/m);
    if (pubMatch) explicitPubDate = pubMatch[1];
    content = fmMatch[2];
  }

  const lines = content.split('\n');
  let title = '';
  let idx = 0;

  while (idx < lines.length && lines[idx].trim() === '') idx++;
  if (idx < lines.length && lines[idx].startsWith('# ')) {
    title = lines[idx].slice(2).replace(/`([^`]+)`/g, '$1').trim();
    idx++;
  }

  while (idx < lines.length && lines[idx].trim() === '') idx++;
  if (
    idx < lines.length &&
    /^\[.*\]\(.*\.md\)/.test(lines[idx].trim()) &&
    lines[idx].includes('·')
  ) {
    idx++;
  }
  while (idx < lines.length && lines[idx].trim() === '') idx++;

  const body = lines.slice(idx).join('\n').trim();

  let description = '';
  const quoteLines = [];
  for (const line of body.split('\n')) {
    const t = line.trim();
    if (t.startsWith('>')) {
      const cleaned = t
        .replace(/^>\s*/, '')
        .replace(/\*\*([^*]+)\*\*/g, '$1')
        .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
        .replace(/`([^`]+)`/g, '$1')
        .trim();
      if (
        cleaned &&
        !/^30\s*秒/.test(cleaned) &&
        !cleaned.startsWith('对应源码') &&
        !cleaned.startsWith('一句话')
      ) {
        quoteLines.push(cleaned.replace(/^本课要解决的问题[：:]\s*/, ''));
      }
    } else if (quoteLines.length > 0) {
      break;
    }
  }
  if (quoteLines.length > 0) {
    description = quoteLines[0].slice(0, 140);
    if (quoteLines[0].length > 140) description += '…';
  }

  return { explicitPubDate, title, description, body };
}

async function fetchLatestUpdateDate(docPath) {
  try {
    const headers = { 'User-Agent': 'si-yu-aa-blog-sync' };
    if (process.env.GITHUB_TOKEN) {
      headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
    }
    const url = `https://api.github.com/repos/${REPO_OWNER}/${REPO_NAME}/commits?path=${encodeURIComponent(docPath)}&per_page=1`;
    const res = await fetch(url, { headers });
    if (!res.ok) return '';
    const data = await res.json();
    const iso = data?.[0]?.commit?.committer?.date || data?.[0]?.commit?.author?.date;
    if (iso && /^\d{4}-\d{2}-\d{2}/.test(iso)) {
      return iso.slice(0, 10);
    }
  } catch {
    // Ignore rate limit / offline
  }
  return '';
}

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  let syncedCount = 0;

  for (const doc of DOCS) {
    const rawUrl = `${RAW_BASE}/${doc.path}`;
    let rawText;
    try {
      const res = await fetch(rawUrl);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      rawText = await res.text();
    } catch (err) {
      const existing = path.join(OUT_DIR, `${doc.slug}.md`);
      if (fs.existsSync(existing)) {
        console.warn(`[sync-nano-live] Offline/error for ${doc.path}, keeping cached ${doc.slug}.md`);
        continue;
      }
      throw new Error(`Failed to fetch ${rawUrl}: ${err.message}`);
    }

    const { explicitPubDate, title, description, body } = extractFrontmatterAndBody(rawText);
    const rewrittenBody = rewriteLinks(body, doc.path);
    const pubDate = explicitPubDate || doc.pubDate;
    const latestUpdate = await fetchLatestUpdateDate(doc.path);
    const updatedDate = latestUpdate && latestUpdate > pubDate ? latestUpdate : '';

    const yamlTags = doc.tags.map((t) => JSON.stringify(t)).join(', ');
    const fmLines = [
      '---',
      `title: ${JSON.stringify(title || doc.slug)}`,
      `description: ${JSON.stringify(description)}`,
      `pubDate: ${pubDate}`,
    ];
    if (updatedDate) {
      fmLines.push(`updatedDate: ${updatedDate}`);
    }
    fmLines.push(
      `category: "Live Models"`,
      `series: ${JSON.stringify(doc.series)}`,
      `seriesOrder: ${doc.seriesOrder}`,
      `sourceRepo: "${REPO_OWNER}/${REPO_NAME}"`,
      `sourceUrl: "${BLOB_BASE}/${doc.path}"`,
      `tags: [${yamlTags}]`,
      '---',
      '',
      rewrittenBody,
      ''
    );

    fs.writeFileSync(path.join(OUT_DIR, `${doc.slug}.md`), fmLines.join('\n'), 'utf8');
    syncedCount++;
  }

  console.log(`[sync-nano-live] Synced ${syncedCount}/${DOCS.length} docs from ${REPO_OWNER}/${REPO_NAME}.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
