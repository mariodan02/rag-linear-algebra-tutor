/**
 * A course exercise as a person names it. The ids are `gal-p<problem>-<part>`,
 * in the book's order: `gal-p001-a` is exercise 1, part a). An id of any other
 * shape is shown as it is, never guessed into a number.
 */
export function exerciseParts(itemId: string): { n: number; part: string } | null {
  const match = /^gal-p(\d+)-([a-z])$/.exec(itemId);
  return match ? { n: Number(match[1]), part: match[2] } : null;
}

export function exerciseName(itemId: string, label: (n: number, part: string) => string): string {
  const parts = exerciseParts(itemId);
  return parts ? label(parts.n, parts.part) : itemId;
}
