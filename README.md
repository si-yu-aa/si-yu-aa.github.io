# si-yu-aa.github.io

Personal notes, series, and project showcase built with **Astro**, **KaTeX**, **Shiki**, and **Pagefind** (`⌘K` full-text search).

## Commands

```bash
pnpm install
pnpm sync     # Sync external docs from si-yu-aa/nano-live into src/content/synced/
pnpm dev      # Local dev server (http://localhost:4321)
pnpm build    # Sync + static build + Pagefind search index into dist/
pnpm preview  # Preview built production site with search
```

## Content & Single Source of Truth

- **Local notes**: add Markdown files under `src/content/notes/<slug>.md`.
- **Series (专题)**: set `series: "专题名"` and `seriesOrder: 1` in frontmatter — independent of projects, automatically aggregated at `/series/`.
- **Synced repo docs**: `scripts/sync-nano-live.mjs` pulls `docs/` and `docs/deep_dives/` directly from `si-yu-aa/nano-live` at build time (and GitHub Actions runs daily + on every push). `src/content/synced/` is gitignored so `nano-live` remains the single source of truth.
