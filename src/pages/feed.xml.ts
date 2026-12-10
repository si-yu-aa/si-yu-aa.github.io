import rss from '@astrojs/rss';
import type { APIContext } from 'astro';
import { SITE } from '../data/site';
import { getVisibleNotes } from '../utils/allNotes';

export async function GET(context: APIContext) {
  const notes = await getVisibleNotes();
  const datedNotes = notes.filter((n) => /^\d{4}-\d{2}-\d{2}$/.test(n.date)).slice(0, 30);

  return rss({
    title: SITE.title,
    description: SITE.description,
    site: context.site ?? SITE.url,
    items: datedNotes.map((note) => ({
      title: note.title,
      pubDate: new Date(`${note.date}T00:00:00Z`),
      description: note.description,
      link: `/notes/${note.id}/`,
    })),
  });
}
