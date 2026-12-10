import { getCollection, type CollectionEntry } from 'astro:content';
import rawArchivedNotes from '../data/notes.json';
import { computeReadingStats, formatDateISO } from './readingTime';
import { SERIES_META, getSeriesSlug } from '../data/site';

export type UnifiedNoteKind = 'md' | 'html';

export interface UnifiedNote {
  id: string;
  kind: UnifiedNoteKind;
  title: string;
  description: string;
  date: string; // pubDate (YYYY-MM-DD) — primary sort & RSS date
  updatedDate?: string; // optional last-modified date (display only)
  category: string;
  series?: string;
  seriesSlug?: string;
  seriesOrder?: number;
  sourceRepo?: string;
  sourceUrl?: string;
  tags: string[];
  words: number;
  minutes: number;
  readingLabel: string;
  hiddenFromIndex?: boolean;
  mdEntry?: CollectionEntry<'notes'> | CollectionEntry<'synced'>;
  htmlBody?: string;
  htmlHeadings?: { depth: number; slug: string; text: string }[];
}

export interface SeriesGroup {
  slug: string;
  name: string;
  description: string;
  sourceRepo?: string;
  sourceUrl?: string;
  notes: UnifiedNote[];
  totalMinutes: number;
  latestDate: string;
}

// Archived note ID superseded by src/content/notes/vla.md (keep route alive, hide duplicate from index)
const HIDDEN_DUPLICATE_IDS = new Set(['ylswpwpufoay7u55']);

export async function getAllNotes(): Promise<UnifiedNote[]> {
  const [localNotes, syncedNotes] = await Promise.all([
    getCollection('notes'),
    getCollection('synced'),
  ]);

  const items: UnifiedNote[] = [];

  for (const entry of [...localNotes, ...syncedNotes]) {
    if (entry.data.draft) continue;
    const stats = computeReadingStats(entry.body || '');
    items.push({
      id: entry.id,
      kind: 'md',
      title: entry.data.title,
      description: entry.data.description || '',
      date: formatDateISO(entry.data.pubDate),
      updatedDate: entry.data.updatedDate ? formatDateISO(entry.data.updatedDate) : undefined,
      category: entry.data.category || '架构与调研',
      series: entry.data.series,
      seriesSlug: entry.data.series ? getSeriesSlug(entry.data.series) : undefined,
      seriesOrder: entry.data.seriesOrder,
      sourceRepo: entry.data.sourceRepo,
      sourceUrl: entry.data.sourceUrl,
      tags: entry.data.tags || [],
      words: stats.words,
      minutes: stats.minutes,
      readingLabel: stats.label,
      mdEntry: entry,
    });
  }

  for (const n of rawArchivedNotes) {
    if (n.isEmpty) continue;
    const normalizedCat = n.category === '专题调研' ? '架构与调研' : n.category;
    items.push({
      id: n.id,
      kind: 'html',
      title: n.title,
      description: n.excerpt || '',
      date: n.date || '',
      category: normalizedCat,
      tags: [],
      words: n.words,
      minutes: n.minutes,
      readingLabel: `${n.minutes} 分钟`,
      hiddenFromIndex: HIDDEN_DUPLICATE_IDS.has(n.id),
      htmlBody: n.html,
      htmlHeadings: n.headings,
    });
  }

  items.sort((a, b) => {
    const dateDiff = (b.date || '').localeCompare(a.date || '');
    if (dateDiff !== 0) return dateDiff;
    if (a.series && b.series) {
      if (a.series === b.series) {
        return (a.seriesOrder ?? 999) - (b.seriesOrder ?? 999);
      }
      const ia = SERIES_META.findIndex((m) => m.name === a.series);
      const ib = SERIES_META.findIndex((m) => m.name === b.series);
      if (ia !== ib) return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    }
    return a.title.localeCompare(b.title);
  });

  return items;
}

export async function getVisibleNotes(): Promise<UnifiedNote[]> {
  const all = await getAllNotes();
  return all.filter((n) => !n.hiddenFromIndex);
}

export async function getAllSeries(): Promise<SeriesGroup[]> {
  const notes = await getVisibleNotes();
  const map = new Map<string, UnifiedNote[]>();

  for (const n of notes) {
    if (!n.series) continue;
    if (!map.has(n.series)) map.set(n.series, []);
    map.get(n.series)!.push(n);
  }

  const groups: SeriesGroup[] = [];
  for (const [name, list] of map.entries()) {
    const ordered = [...list].sort(
      (a, b) => (a.seriesOrder ?? 999) - (b.seriesOrder ?? 999) || a.date.localeCompare(b.date)
    );
    const meta = SERIES_META.find((m) => m.name === name);
    const totalMinutes = ordered.reduce((acc, item) => acc + item.minutes, 0);
    const latestDate = ordered.reduce((acc, item) => (item.date > acc ? item.date : acc), '');

    groups.push({
      slug: meta?.slug || getSeriesSlug(name),
      name,
      description: meta?.description || `收录「${name}」专题下的 ${ordered.length} 篇系列笔记。`,
      sourceRepo: meta?.sourceRepo || ordered[0]?.sourceRepo,
      sourceUrl: meta?.sourceUrl,
      notes: ordered,
      totalMinutes,
      latestDate,
    });
  }

  // Keep order defined in SERIES_META first, then newest
  groups.sort((a, b) => {
    const ia = SERIES_META.findIndex((m) => m.name === a.name);
    const ib = SERIES_META.findIndex((m) => m.name === b.name);
    if (ia !== -1 || ib !== -1) {
      return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    }
    return b.latestDate.localeCompare(a.latestDate);
  });

  return groups;
}
