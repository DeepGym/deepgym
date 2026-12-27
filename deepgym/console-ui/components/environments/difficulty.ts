/** The tip at a column of difficulties: each is a word that somebody wrote into the gym's metadata. */
export const DIFFICULTY_TIP =
  "What the gym's metadata.json says: a guess, unless deepgym screen measured it. For a gym that " +
  'grades one answer, that needs an API key.';

/** A gym's difficulty in a line of facts, where no tip says whose word it is. */
export const difficultyFact = (word: string): string =>
  word === 'unmeasured' ? 'difficulty unmeasured' : `said to be ${word}`;
