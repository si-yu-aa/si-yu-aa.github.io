export interface ReadingStats {
  words: number;
  minutes: number;
  label: string;
}

/**
 * Accurate reading-time estimation for mixed CJK + English technical writing.
 * CJK speed ~350 chars/min; English speed ~220 words/min.
 */
export function computeReadingStats(rawText: string): ReadingStats {
  const cleaned = rawText
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/https?:\/\/\S+/g, ' ');

  const cjkMatches = cleaned.match(/[\u4e00-\u9fff\u3400-\u4dbf]/g) ?? [];
  const cjkCount = cjkMatches.length;

  const nonCjk = cleaned.replace(/[\u4e00-\u9fff\u3400-\u4dbf]/g, ' ');
  const latinMatches = nonCjk.match(/[A-Za-z0-9_]+/g) ?? [];
  const latinCount = latinMatches.length;

  const totalUnits = cjkCount + latinCount;
  const minutes = Math.max(1, Math.round(cjkCount / 350 + latinCount / 220));

  return {
    words: totalUnits,
    minutes,
    label: `${minutes} 分钟`,
  };
}

export function formatDateISO(date: Date): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

export function formatShortDate(date: Date): string {
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${m}-${d}`;
}
