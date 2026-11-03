/**
 * Examples for "write your own", so the box never starts empty.
 *
 * Hand-written for the page, one or more per topic of the course book, in the
 * plain notation the solver reads (matrices as [[...], [...]]). They are not the
 * book's exercises --- those are one click away under "from the course book" ---
 * and nobody curated them, so like anything a student types they carry no
 * stratum. They state problems, never answers.
 */
import type { Lang } from "./i18n";

export interface Example {
  id: string;
  /** A topic slug of the course book, so the page can follow the chosen topic. */
  topic: string;
  text: Record<Lang, string>;
}

export const EXAMPLES: Example[] = [
  {
    id: "det-invertible",
    topic: "matrici_e_sistemi_lineari",
    text: {
      it: "Sia A = [[2, 1, 0], [1, 3, 1], [0, 1, 2]]. Calcolare il determinante di A e dire se A è invertibile.",
      en: "Let A = [[2, 1, 0], [1, 3, 1], [0, 1, 2]]. Compute the determinant of A and say whether A is invertible.",
    },
  },
  {
    id: "linear-system",
    topic: "matrici_e_sistemi_lineari",
    text: {
      it: "Risolvere il sistema lineare\nx + 2y - z = 3\n2x - y + z = 1\nx + y + z = 4",
      en: "Solve the linear system\nx + 2y - z = 3\n2x - y + z = 1\nx + y + z = 4",
    },
  },
  {
    id: "rank-parameter",
    topic: "matrici_e_sistemi_lineari",
    text: {
      it: "Al variare del parametro reale k, calcolare il rango della matrice A = [[1, k, 1], [k, 1, 1], [1, 1, k]].",
      en: "For every real value of the parameter k, find the rank of the matrix A = [[1, k, 1], [k, 1, 1], [1, 1, k]].",
    },
  },
  {
    id: "inverse",
    topic: "matrici_e_sistemi_lineari",
    text: {
      it: "Calcolare l'inversa della matrice A = [[1, 2], [3, 5]].",
      en: "Find the inverse of the matrix A = [[1, 2], [3, 5]].",
    },
  },
  {
    id: "independence",
    topic: "spazi_vettoriali_ed_euclidei",
    text: {
      it: "Dire se i vettori v1 = (1, 2, 0), v2 = (0, 1, 1), v3 = (1, 3, 1) di R^3 sono linearmente indipendenti.",
      en: "Say whether the vectors v1 = (1, 2, 0), v2 = (0, 1, 1), v3 = (1, 3, 1) of R^3 are linearly independent.",
    },
  },
  {
    id: "basis-dimension",
    topic: "spazi_vettoriali_ed_euclidei",
    text: {
      it: "Determinare una base e la dimensione del sottospazio W = {(x, y, z, t) in R^4 : x + y - z = 0, y + t = 0}.",
      en: "Find a basis and the dimension of the subspace W = {(x, y, z, t) in R^4 : x + y - z = 0, y + t = 0}.",
    },
  },
  {
    id: "eigen",
    topic: "omomorfismi_e_diagonalizzazione",
    text: {
      it: "Calcolare gli autovalori e gli autovettori della matrice A = [[2, 1], [1, 2]].",
      en: "Find the eigenvalues and eigenvectors of the matrix A = [[2, 1], [1, 2]].",
    },
  },
  {
    id: "diagonalisable",
    topic: "omomorfismi_e_diagonalizzazione",
    text: {
      it: "Dire se la matrice A = [[1, 1, 0], [0, 1, 0], [0, 0, 2]] è diagonalizzabile.",
      en: "Say whether the matrix A = [[1, 1, 0], [0, 1, 0], [0, 0, 2]] is diagonalisable.",
    },
  },
  {
    id: "kernel-image",
    topic: "omomorfismi_e_diagonalizzazione",
    text: {
      it: "Sia f: R^3 -> R^3 l'applicazione lineare f(x, y, z) = (x + y, y + z, x + 2y + z). Determinare nucleo e immagine di f.",
      en: "Let f: R^3 -> R^3 be the linear map f(x, y, z) = (x + y, y + z, x + 2y + z). Find the kernel and the image of f.",
    },
  },
  {
    id: "line-two-points",
    topic: "il_piano_cartesiano_rette_e_coniche",
    text: {
      it: "Scrivere l'equazione della retta del piano passante per i punti P = (1, 2) e Q = (3, -1).",
      en: "Write the equation of the line in the plane through the points P = (1, 2) and Q = (3, -1).",
    },
  },
  {
    id: "conic",
    topic: "il_piano_cartesiano_rette_e_coniche",
    text: {
      it: "Riconoscere la conica di equazione x^2 + 4y^2 - 2x - 3 = 0.",
      en: "Classify the conic with equation x^2 + 4y^2 - 2x - 3 = 0.",
    },
  },
  {
    id: "plane-normal",
    topic: "lo_spazio_cartesiano_rette_e_piani",
    text: {
      it: "Determinare l'equazione del piano passante per il punto P = (1, 0, 2) e ortogonale al vettore n = (2, -1, 3).",
      en: "Find the equation of the plane through the point P = (1, 0, 2) orthogonal to the vector n = (2, -1, 3).",
    },
  },
  {
    id: "two-lines",
    topic: "lo_spazio_cartesiano_rette_e_piani",
    text: {
      it: "Dire se le rette r: (x, y, z) = (1, 0, 0) + t(1, 1, 0) e s: (x, y, z) = (0, 1, 1) + u(1, -1, 1) sono incidenti, parallele o sghembe.",
      en: "Say whether the lines r: (x, y, z) = (1, 0, 0) + t(1, 1, 0) and s: (x, y, z) = (0, 1, 1) + u(1, -1, 1) intersect, are parallel or are skew.",
    },
  },
];

/**
 * The next example after `current`, from the chosen topic when it has any.
 * Cycles in order rather than at random, so "another example" never repeats
 * the one on screen and a test can predict it.
 */
export function nextExample(topic: string, current: string | null): Example {
  const pool = EXAMPLES.filter((e) => e.topic === topic);
  const from = pool.length > 0 ? pool : EXAMPLES;
  const at = from.findIndex((e) => e.id === current);
  return from[(at + 1) % from.length];
}

/**
 * Examples for "check": an exercise and a student's solution, one step per
 * line, with ONE deliberate error. Each error was checked with SymPy before it
 * was written (the true value is in the comment), and so was every other step.
 * Where the error carries into the next step, that step is listed too.
 *
 * The page never says which step is wrong: finding it is the point, and what
 * SymPy and the judge say about it is the demonstration.
 */
export interface CheckExample {
  id: string;
  topic: string;
  problem: Record<Lang, string>;
  solution: Record<Lang, string[]>;
  /** Steps, from 1, that are false: the deliberate error first, then what inherits it. */
  wrong: number[];
}

export const CHECK_EXAMPLES: CheckExample[] = [
  {
    // det = 1, not 11: a sum where the formula has a difference.
    id: "check-det",
    topic: "matrici_e_sistemi_lineari",
    problem: {
      it: "Sia A = [[2, 1], [5, 3]]. Calcolare il determinante di A e dire se A è invertibile.",
      en: "Let A = [[2, 1], [5, 3]]. Compute the determinant of A and say whether A is invertible.",
    },
    solution: {
      it: ["Il determinante di A si calcola come 2*3 - 1*5.", "Quindi det(A) = 11.", "Poiché det(A) è diverso da 0, A è invertibile."],
      en: ["The determinant of A is 2*3 - 1*5.", "So det(A) = 11.", "Since det(A) is not 0, A is invertible."],
    },
    wrong: [2],
  },
  {
    // rank 2: the second row is twice the first.
    id: "check-rank",
    topic: "matrici_e_sistemi_lineari",
    problem: {
      it: "Calcolare il rango della matrice A = [[1, 2, 3], [2, 4, 6], [1, 0, 1]].",
      en: "Find the rank of the matrix A = [[1, 2, 3], [2, 4, 6], [1, 0, 1]].",
    },
    solution: {
      it: ["La seconda riga di A è il doppio della prima.", "La terza riga meno la prima dà (0, -2, -2).", "Quindi rank(A) = 3."],
      en: ["The second row of A is twice the first.", "The third row minus the first gives (0, -2, -2).", "So rank(A) = 3."],
    },
    wrong: [3],
  },
  {
    // p(λ) = λ^2 - 7λ + 10, eigenvalues 2 and 5; the error is det(A) = 12 - 2 read as 12.
    id: "check-eigen",
    topic: "omomorfismi_e_diagonalizzazione",
    problem: {
      it: "Calcolare gli autovalori della matrice A = [[4, 1], [2, 3]].",
      en: "Find the eigenvalues of the matrix A = [[4, 1], [2, 3]].",
    },
    solution: {
      it: ["Il polinomio caratteristico di A è λ^2 - 7λ + 12.", "Gli autovalori di A sono quindi λ = 3 e λ = 4."],
      en: ["The characteristic polynomial of A is λ^2 - 7λ + 12.", "So the eigenvalues of A are λ = 3 and λ = 4."],
    },
    wrong: [1, 2],
  },
  {
    // A^-1 = [[-5, 2], [3, -1]]: the adjugate was not divided by det(A) = -1.
    id: "check-inverse",
    topic: "matrici_e_sistemi_lineari",
    problem: {
      it: "Calcolare l'inversa della matrice A = [[1, 2], [3, 5]].",
      en: "Find the inverse of the matrix A = [[1, 2], [3, 5]].",
    },
    solution: {
      it: ["det(A) = 1*5 - 2*3 = -1.", "L'inversa di A è [[5, -2], [-3, 1]]."],
      en: ["det(A) = 1*5 - 2*3 = -1.", "The inverse of A is [[5, -2], [-3, 1]]."],
    },
    wrong: [2],
  },
  {
    // x = 2, y = 1: the second equation gives y = x - 1, not x + 1.
    id: "check-system",
    topic: "matrici_e_sistemi_lineari",
    problem: {
      it: "Risolvere il sistema lineare\nx + y = 3\nx - y = 1",
      en: "Solve the linear system\nx + y = 3\nx - y = 1",
    },
    solution: {
      it: ["Sommando le due equazioni si ottiene 2x = 4, quindi x = 2.", "Dalla seconda equazione, y = x + 1 = 3.", "La soluzione è (x, y) = (2, 3)."],
      en: ["Adding the two equations gives 2x = 4, so x = 2.", "From the second equation, y = x + 1 = 3.", "The solution is (x, y) = (2, 3)."],
    },
    wrong: [2, 3],
  },
  {
    // det = 0, so the vectors are dependent (v2 = 2 v1): the conclusion is reversed.
    id: "check-independence",
    topic: "spazi_vettoriali_ed_euclidei",
    problem: {
      it: "Dire se i vettori v1 = (1, 2) e v2 = (2, 4) di R^2 sono linearmente indipendenti.",
      en: "Say whether the vectors v1 = (1, 2) and v2 = (2, 4) of R^2 are linearly independent.",
    },
    solution: {
      it: ["Il determinante della matrice [[1, 2], [2, 4]] vale 1*4 - 2*2 = 0.", "Quindi v1 e v2 sono linearmente indipendenti."],
      en: ["The determinant of the matrix [[1, 2], [2, 4]] is 1*4 - 2*2 = 0.", "So v1 and v2 are linearly independent."],
    },
    wrong: [2],
  },
];

/** The next check example after `current`, from the chosen topic when it has any. */
export function nextCheckExample(topic: string, current: string | null): CheckExample {
  const pool = CHECK_EXAMPLES.filter((e) => e.topic === topic);
  const from = pool.length > 0 ? pool : CHECK_EXAMPLES;
  const at = from.findIndex((e) => e.id === current);
  return from[(at + 1) % from.length];
}
