import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const noteSchema = z.object({
  title: z.string(),
  description: z.string().optional().default(''),
  pubDate: z.coerce.date(),
  updatedDate: z.coerce.date().optional(),
  category: z.string().optional().default('架构与调研'),
  series: z.string().optional(),
  seriesOrder: z.number().optional(),
  sourceRepo: z.string().optional(),
  sourceUrl: z.string().optional(),
  tags: z.array(z.string()).optional().default([]),
  legacyUrl: z.string().optional(),
  draft: z.boolean().optional().default(false),
});

const notes = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/notes' }),
  schema: noteSchema,
});

const synced = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/synced' }),
  schema: noteSchema,
});

export const collections = { notes, synced };
