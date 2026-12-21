# si-yu-aa.github.io

Personal notes, series, and project showcase built with **Astro**, **KaTeX**, **Shiki**, and **Pagefind** (`⌘K` full-text search).

## Commands

```bash
pnpm install
pnpm sync     # Sync external docs from si-yu-aa/full-duplex-models into src/content/synced/
pnpm dev      # Local dev server (http://localhost:4321)
pnpm build    # Sync + static build + Pagefind search index into dist/
pnpm preview  # Preview built production site with search
```

## Content & Single Source of Truth

- **Local notes**: add Markdown files under `src/content/notes/<slug>.md`.
- **Series (专题)**: set `series: "专题名"` and `seriesOrder: 1` in frontmatter — independent of projects, automatically aggregated at `/series/`.
- **Synced repo docs**: `scripts/sync-full-duplex.mjs` pulls `docs/` directly from `si-yu-aa/full-duplex-models` at build time (and GitHub Actions runs daily + on every push). `src/content/synced/` is gitignored so `full-duplex-models` remains the single source of truth.
