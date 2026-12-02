// Nonogram solver v2: exact boolean-DP propagation + full probing + DFS for the
// small/mid puzzles, and a perturb-and-MAP line-move search for the large ones.
//
// Exact part: every line is solved with a boolean forward/backward DP
// (solveLineBool); propagation runs it to a fixed point; probing tries every
// unknown cell both ways and keeps what both trials agree on (plus the
// contradiction rule); the search branches on the first unknown cell of the
// line with the fewest unknowns, trying the value the counting DP
// (lineAnalyze) says is more likely first.
//
// Stochastic part (large puzzles, where propagation settles almost nothing):
// perturb-and-MAP line moves. Each move resamples one violated line: Gumbel(T)
// noise is added to every cell's unary cost and the min-cost valid completion
// under the perturbed costs is taken (a Gibbs-style sample at temperature T).
// Temperature anneals from high to low; the best grid seen is kept. All
// budgets are counted in work units, never by the wall clock, so two runs
// print the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;
const CAP = 1e12;

const addCap = (a: number, b: number): number => {
  const s = a + b;
  return s >= CAP ? CAP : s;
};

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---- counting line DP (for branch value ordering) -------------------------
const MAXN = 128;
const MAXK = 64;
const A = new Float64Array((MAXN + 1) * (MAXK + 1));
const B = new Float64Array((MAXN + 1) * (MAXK + 1));
const Ap = new Float64Array((MAXN + 1) * (MAXK + 1));
const Bp = new Float64Array((MAXN + 1) * (MAXK + 1));
const fillC = new Float64Array(MAXN);
const emptyC = new Float64Array(MAXN);
const lineCells = new Uint8Array(MAXN);

function lineAnalyze(n: number, clue: number[], cells: Uint8Array): number {
  const k = clue.length;
  const W = k + 1;
  const size = (n + 1) * W;
  A.fill(0, 0, size);
  B.fill(0, 0, size);
  Ap.fill(0, 0, size);
  Bp.fill(0, 0, size);
  A[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const a = A[i * W + j];
      if (a > 0) {
        if (i < n && cells[i] !== FILLED) {
          A[(i + 1) * W + j] = addCap(A[(i + 1) * W + j], a);
        }
        if (j < k) {
          const len = clue[j]!;
          const e = i + len;
          if (e <= n) {
            let ok = true;
            for (let t = i; t < e; t++) {
              if (cells[t] === EMPTY) {
                ok = false;
                break;
              }
            }
            if (ok) B[e * W + j + 1] = addCap(B[e * W + j + 1], a);
          }
        }
      }
      const b = B[i * W + j];
      if (b > 0 && i < n && cells[i] !== FILLED) {
        A[(i + 1) * W + j] = addCap(A[(i + 1) * W + j], b);
      }
    }
  }
  Ap[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n) {
        Bp[i * W + j] = j === k ? 1 : 0;
        continue;
      }
      const emptyOk = cells[i] !== FILLED;
      let ap = emptyOk ? Ap[(i + 1) * W + j] : 0;
      if (j < k) {
        const len = clue[j]!;
        const e = i + len;
        if (e <= n) {
          let ok = true;
          for (let t = i; t < e; t++) {
            if (cells[t] === EMPTY) {
              ok = false;
              break;
            }
          }
          if (ok) {
            ap = addCap(ap, e === n ? (j + 1 === k ? 1 : 0) : Bp[e * W + j + 1]);
          }
        }
      }
      Ap[i * W + j] = ap;
      Bp[i * W + j] = emptyOk ? Ap[(i + 1) * W + j] : 0;
    }
  }
  const total = addCap(A[n * W + k], B[n * W + k]);
  const pref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (cells[i] === EMPTY ? 1 : 0);
  for (let p = 0; p < n; p++) {
    let ec = 0;
    if (cells[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        const pre = addCap(A[p * W + j], B[p * W + j]);
        if (pre > 0 && Ap[(p + 1) * W + j] > 0) {
          ec = addCap(ec, Math.min(CAP, pre * Ap[(p + 1) * W + j]));
        }
      }
    }
    emptyC[p] = ec;
    let fc = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const s0 = Math.max(0, p - len + 1);
      const s1 = Math.min(p, n - len);
      for (let s = s0; s <= s1; s++) {
        if (pref[s + len] - pref[s] !== 0) continue;
        const pre = A[s * W + j];
        if (pre === 0) continue;
        const e = s + len;
        const suf = e === n ? (j + 1 === k ? 1 : 0) : Bp[e * W + j + 1];
        if (suf > 0) fc = addCap(fc, Math.min(CAP, pre * suf));
      }
    }
    fillC[p] = fc;
  }
  return total;
}

// ---- boolean line DP (for propagation and probing) ------------------------
// Same A/B/Ap/Bp structure as the counting DP, but boolean reachability.
// After a call, bFill[p]/bEmpty[p] say whether cell p may be filled / empty.
const bA = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bB = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bAp = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bBp = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bFill = new Uint8Array(MAXN);
const bEmpty = new Uint8Array(MAXN);

function solveLineBool(n: number, clue: number[], cells: Uint8Array): boolean {
  const k = clue.length;
  const W = k + 1;
  const size = (n + 1) * W;
  bA.fill(0, 0, size);
  bB.fill(0, 0, size);
  bAp.fill(0, 0, size);
  bBp.fill(0, 0, size);
  bA[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      if (bA[i * W + j]) {
        if (i < n && cells[i] !== FILLED) bA[(i + 1) * W + j] = 1;
        if (j < k) {
          const len = clue[j]!;
          const e = i + len;
          if (e <= n) {
            let ok = true;
            for (let t = i; t < e; t++) {
              if (cells[t] === EMPTY) {
                ok = false;
                break;
              }
            }
            if (ok) bB[e * W + j + 1] = 1;
          }
        }
      }
      if (bB[i * W + j] && i < n && cells[i] !== FILLED) {
        bA[(i + 1) * W + j] = 1;
      }
    }
  }
  bAp[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      if (i === n) {
        bBp[i * W + j] = j === k ? 1 : 0;
        continue;
      }
      const emptyOk = cells[i] !== FILLED;
      let ap = emptyOk ? bAp[(i + 1) * W + j] : 0;
      if (j < k) {
        const len = clue[j]!;
        const e = i + len;
        if (e <= n) {
          let ok = true;
          for (let t = i; t < e; t++) {
            if (cells[t] === EMPTY) {
              ok = false;
              break;
            }
          }
          if (ok) ap = ap || (e === n ? (j + 1 === k ? 1 : 0) : bBp[e * W + j + 1]);
        }
      }
      bAp[i * W + j] = ap;
      bBp[i * W + j] = emptyOk ? bAp[(i + 1) * W + j] : 0;
    }
  }
  if (!bA[n * W + k] && !bB[n * W + k]) return false;
  for (let p = 0; p < n; p++) {
    let ce = 0;
    if (cells[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if ((bA[p * W + j] || bB[p * W + j]) && bAp[(p + 1) * W + j]) {
          ce = 1;
          break;
        }
      }
    }
    bEmpty[p] = ce;
    let cf = 0;
    if (cells[p] !== EMPTY) {
      for (let j = 0; j < k && !cf; j++) {
        const len = clue[j]!;
        const s0 = Math.max(0, p - len + 1);
        const s1 = Math.min(p, n - len);
        for (let s = s0; s <= s1; s++) {
          if (!bA[s * W + j]) continue;
          let ok = true;
          for (let t = s; t < s + len; t++) {
            if (cells[t] === EMPTY) {
              ok = false;
              break;
            }
          }
          if (!ok) continue;
          const e = s + len;
          const suf = e === n ? (j + 1 === k ? 1 : 0) : bBp[e * W + j + 1];
          if (suf) {
            cf = 1;
            break;
          }
        }
      }
    }
    bFill[p] = cf;
    if (!ce && !cf) return false;
  }
  return true;
}

// ---- exact solver ----------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface WorkBudget {
  used: number;
  limit: number;
}

class ExactSolver {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
  grid: Uint8Array;
  budget: WorkBudget;
  nodes = 0;

  constructor(p: Puzzle, budget: WorkBudget) {
    this.w = p.width;
    this.h = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Uint8Array(p.width * p.height);
    this.budget = budget;
  }

  lineCount(): number {
    return this.w + this.h;
  }

  clueOf(id: number): number[] {
    return id < this.h ? this.rows[id]! : this.cols[id - this.h]!;
  }

  readLine(id: number): number {
    if (id < this.h) {
      const base = id * this.w;
      for (let x = 0; x < this.w; x++) lineCells[x] = this.grid[base + x];
      return this.w;
    }
    const x = id - this.h;
    for (let y = 0; y < this.h; y++) lineCells[y] = this.grid[y * this.w + x];
    return this.h;
  }

  // Process one line with the boolean DP. Returns 'contradiction' when the
  // line has no completion, 'budget' when the work budget ran out, else the
  // number of cells newly determined (also enqueues crossed lines).
  processLine(
    id: number,
    queue: number[],
    inQueue: Uint8Array,
  ): number | 'contradiction' | 'budget' {
    const n = this.readLine(id);
    const clue = this.clueOf(id);
    if (++this.budget.used > this.budget.limit) return 'budget';
    if (!solveLineBool(n, clue, lineCells)) return 'contradiction';
    let newly = 0;
    for (let p = 0; p < n; p++) {
      if (lineCells[p] !== UNKNOWN) continue;
      if (!bFill[p] && !bEmpty[p]) return 'contradiction';
      let v = UNKNOWN;
      if (bFill[p] && !bEmpty[p]) v = FILLED;
      else if (bEmpty[p] && !bFill[p]) v = EMPTY;
      if (v === UNKNOWN) continue;
      let idx: number;
      let perp: number;
      if (id < this.h) {
        idx = id * this.w + p;
        perp = this.h + p;
      } else {
        idx = p * this.w + (id - this.h);
        perp = p;
      }
      this.grid[idx] = v;
      if (!inQueue[perp]) {
        inQueue[perp] = 1;
        queue.push(perp);
      }
      newly++;
    }
    return newly;
  }

  propagate(seeds: number[] | null): PropStatus {
    const queue: number[] = [];
    const inQueue = new Uint8Array(this.lineCount());
    const push = (id: number): void => {
      if (!inQueue[id]) {
        inQueue[id] = 1;
        queue.push(id);
      }
    };
    if (seeds === null) {
      for (let id = 0; id < this.lineCount(); id++) push(id);
    } else {
      for (const id of seeds) push(id);
    }
    while (queue.length > 0) {
      const id = queue.pop()!;
      inQueue[id] = 0;
      const r = this.processLine(id, queue, inQueue);
      if (r === 'contradiction') return 'contradiction';
      if (r === 'budget') return 'budget';
    }
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return 'stuck';
    }
    return 'solved';
  }

  countKnown(): number {
    let k = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] !== UNKNOWN) k++;
    return k;
  }

  // One trial: set cell to value on a copy and propagate from its two lines.
  trial(cell: number, value: number): { grid: Uint8Array; status: PropStatus } {
    const s = new ExactSolver(
      { width: this.w, height: this.h, rows: this.rows, cols: this.cols },
      this.budget,
    );
    s.grid.set(this.grid);
    s.grid[cell] = value;
    const y = (cell / this.w) | 0;
    const x = cell % this.w;
    const status = s.propagate([y, this.h + x]);
    return { grid: s.grid, status };
  }

  // Full probing: every unknown cell tried both ways; a value that
  // contradicts is ruled out; cells both trials agree on are set. Repeats
  // until a full pass moves nothing.
  probe(): PropStatus {
    const first = this.propagate(null);
    if (first !== 'stuck') return first;
    for (let moved = true; moved; ) {
      moved = false;
      for (let cell = 0; cell < this.grid.length; cell++) {
        if (this.grid[cell] !== UNKNOWN) continue;
        if (this.budget.used > this.budget.limit) return 'budget';
        const a = this.trial(cell, FILLED);
        if (a.status === 'solved') {
          this.grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(cell, EMPTY);
        if (b.status === 'solved') {
          this.grid.set(b.grid);
          return 'solved';
        }
        if (this.budget.used > this.budget.limit) return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') {
          return 'contradiction';
        }
        let changed = false;
        if (a.status === 'contradiction') {
          this.grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          this.grid.set(a.grid);
          changed = true;
        } else {
          for (let i = 0; i < this.grid.length; i++) {
            if (
              this.grid[i] === UNKNOWN &&
              a.grid[i] !== UNKNOWN &&
              a.grid[i] === b.grid[i]
            ) {
              this.grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(null);
            if (st !== 'stuck') return st;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  branchCell(): number {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < this.h; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < this.w; x++) {
        if (this.grid[y * this.w + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * this.w + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < this.w; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < this.h; y++) {
        if (this.grid[y * this.w + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * this.w + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  // Value order for a cell from the counting DP on its row.
  valueOrder(cell: number): number[] {
    const y = (cell / this.w) | 0;
    const x = cell % this.w;
    for (let xx = 0; xx < this.w; xx++) lineCells[xx] = this.grid[y * this.w + xx];
    if (++this.budget.used > this.budget.limit) return [FILLED, EMPTY];
    lineAnalyze(this.w, this.rows[y]!, lineCells);
    return fillC[x]! >= emptyC[x]! ? [FILLED, EMPTY] : [EMPTY, FILLED];
  }

  search(depth: number, maxNodes: number): boolean {
    this.nodes++;
    if (this.nodes > maxNodes) return false;
    if (depth === 0) {
      const st = this.probe();
      if (st === 'solved') return true;
      if (st !== 'stuck') return false;
    } else {
      const st = this.propagate(this.lastSeeds);
      if (st === 'solved') return true;
      if (st !== 'stuck') return false;
    }
    const cell = this.branchCell();
    if (cell < 0) return false;
    const y = (cell / this.w) | 0;
    const x = cell % this.w;
    const saved = this.grid.slice();
    for (const v of this.valueOrder(cell)) {
      this.grid.set(saved);
      this.grid[cell] = v;
      this.lastSeeds = [y, this.h + x];
      if (this.search(depth + 1, maxNodes)) return true;
      if (this.nodes > maxNodes) return false;
    }
    this.grid.set(saved);
    return false;
  }

  lastSeeds: number[] | null = null;

  solve(maxNodes: number): boolean {
    this.lastSeeds = null;
    return this.search(0, maxNodes);
  }

  text(): string {
    const lines: string[] = [];
    for (let y = 0; y < this.h; y++) {
      let row = '';
      for (let x = 0; x < this.w; x++) {
        row += this.grid[y * this.w + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    return lines.join('\n') + '\n';
  }
}

// ---- perturb-and-MAP line-move search (large puzzles) -----------------------
const SA_INF = 1e9;
const saF = new Int32Array(129 * 65);
const saPref = new Int32Array(129);

function rng32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Minimum Hamming distance from `cells` (0/1) to any valid completion of clue.
function lineDist(n: number, clue: number[], cells: Uint8Array): number {
  const k = clue.length;
  const W = k + 1;
  const F = saF.subarray(0, (n + 1) * W);
  F.fill(SA_INF);
  F[0] = 0;
  saPref[0] = 0;
  for (let i = 0; i < n; i++) saPref[i + 1] = saPref[i] + cells[i]!;
  for (let i = 0; i <= n; i++) {
    const base = i * W;
    for (let j = 0; j <= k; j++) {
      const f = F[base + j]!;
      if (f >= SA_INF) continue;
      if (i < n) {
        const v = f + cells[i]!;
        if (v < F[base + W + j]!) F[base + W + j] = v;
      }
      if (j < k) {
        const len = clue[j]!;
        const e = i + len;
        if (e <= n) {
          const c = f + (len - (saPref[e]! - saPref[i]!));
          if (e === n) {
            if (c < F[e * W + j + 1]!) F[e * W + j + 1] = c;
          } else {
            const v = c + cells[e]!;
            if (v < F[(e + 1) * W + j + 1]!) F[(e + 1) * W + j + 1] = v;
          }
        }
      }
    }
  }
  return F[n * W + k]!;
}

// Min-cost valid completion of a line under per-cell perturbed unary costs.
// cost of setting cell i to filled = (cur[i] === 0 ? 1 : 0) + noiseF[i];
// cost of empty = (cur[i] === 1 ? 1 : 0) + noiseE[i]. Returns null when the
// line has no completion.
const pmF = new Float64Array((129 + 1) * (65 + 1));
const pmCh = new Int8Array((129 + 1) * (65 + 1));
const pmSrc = new Int16Array((129 + 1) * (65 + 1));
const pmPref = new Float64Array(129 + 1);

function mapCompletion(
  n: number,
  clue: number[],
  cur: Uint8Array,
  noiseF: Float64Array,
  noiseE: Float64Array,
): Uint8Array | null {
  const k = clue.length;
  const W = k + 1;
  const size = (n + 1) * W;
  pmF.fill(Infinity, 0, size);
  pmCh.fill(-1, 0, size);
  pmSrc.fill(-1, 0, size);
  pmPref[0] = 0;
  for (let i = 0; i < n; i++) {
    pmPref[i + 1] = pmPref[i] + (cur[i] === 0 ? 1 : 0) + noiseF[i]!;
  }
  pmF[0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      const f = pmF[i * W + j]!;
      if (!Number.isFinite(f)) continue;
      if (i < n) {
        const v = f + (cur[i] === 1 ? 1 : 0) + noiseE[i]!;
        if (v < pmF[(i + 1) * W + j]!) {
          pmF[(i + 1) * W + j] = v;
          pmCh[(i + 1) * W + j] = 0;
          pmSrc[(i + 1) * W + j] = i;
        }
      }
      if (j < k) {
        const len = clue[j]!;
        const e = i + len;
        if (e <= n) {
          let c = f + (pmPref[e]! - pmPref[i]!);
          let ni = e;
          if (e < n) {
            c += (cur[e] === 1 ? 1 : 0) + noiseE[e]!;
            ni = e + 1;
          }
          if (c < pmF[ni * W + j + 1]!) {
            pmF[ni * W + j + 1] = c;
            pmCh[ni * W + j + 1] = 1;
            pmSrc[ni * W + j + 1] = i;
          }
        }
      }
    }
  }
  if (!Number.isFinite(pmF[n * W + k]!)) return null;
  const out = new Uint8Array(n);
  let i = n;
  let j = k;
  while (i > 0 || j > 0) {
    const c = pmCh[i * W + j]!;
    const s = pmSrc[i * W + j]!;
    if (c === 0) {
      out[i - 1] = 0;
      i = s;
    } else if (c === 1) {
      const len = clue[j - 1]!;
      for (let t = s; t < s + len; t++) out[t] = 1;
      if (s + len < n) out[s + len] = 0;
      i = s;
      j--;
    } else {
      return null;
    }
  }
  return out;
}

const gumbel = (rand: () => number, T: number): number =>
  -T * Math.log(-Math.log(1 - rand() * (1 - 1e-12)));

interface PmResult {
  solved: boolean;
  grid: Uint8Array; // 0/1
  bestEnergy: number;
  moves: number;
}

function solvePM(
  p: Puzzle,
  maxMoves: number,
  seed: number,
  T0: number,
  T1: number,
  startGrid?: Uint8Array,
): PmResult {
  const w = p.width;
  const h = p.height;
  const rand = rng32(seed);
  const grid = new Uint8Array(w * h);
  if (startGrid) {
    grid.set(startGrid);
  } else {
    for (let i = 0; i < grid.length; i++) grid[i] = rand() < 0.5 ? 1 : 0;
  }
  const rowDist = new Float64Array(h);
  const colDist = new Float64Array(w);
  const buf = new Uint8Array(Math.max(w, h));
  const distRow = (y: number): number => {
    for (let x = 0; x < w; x++) buf[x] = grid[y * w + x]!;
    return lineDist(w, p.rows[y]!, buf);
  };
  const distCol = (x: number): number => {
    for (let y = 0; y < h; y++) buf[y] = grid[y * w + x]!;
    return lineDist(h, p.cols[x]!, buf);
  };
  let energy = 0;
  for (let y = 0; y < h; y++) {
    rowDist[y] = distRow(y);
    energy += rowDist[y]!;
  }
  for (let x = 0; x < w; x++) {
    colDist[x] = distCol(x);
    energy += colDist[x]!;
  }
  let best = energy;
  let bestGrid = grid.slice();
  const noiseF = new Float64Array(Math.max(w, h));
  const noiseE = new Float64Array(Math.max(w, h));
  const cur = new Uint8Array(Math.max(w, h));
  const badList = new Int32Array(Math.max(w, h));
  for (let mv = 0; mv < maxMoves; mv++) {
    if (energy === 0) return { solved: true, grid, bestEnergy: 0, moves: mv };
    const T = T0 * Math.pow(T1 / T0, mv / maxMoves);
    let nR = 0;
    let nC = 0;
    for (let y = 0; y < h; y++) if (rowDist[y]! > 0) nR++;
    for (let x = 0; x < w; x++) if (colDist[x]! > 0) nC++;
    if (nR === 0 && nC === 0) return { solved: true, grid, bestEnergy: 0, moves: mv };
    const pickRow = nR > 0 && (nC === 0 || rand() < nR / (nR + nC));
    if (pickRow) {
      let y = -1;
      let r = Math.floor(rand() * nR);
      for (let yy = 0; yy < h; yy++) {
        if (rowDist[yy]! > 0 && r-- === 0) {
          y = yy;
          break;
        }
      }
      for (let x = 0; x < w; x++) {
        cur[x] = grid[y * w + x]!;
        noiseF[x] = gumbel(rand, T);
        noiseE[x] = gumbel(rand, T);
      }
      const comp = mapCompletion(w, p.rows[y]!, cur, noiseF, noiseE);
      if (comp) {
        // Only columns whose cell changed need their distance recomputed.
        let nBad = 0;
        for (let x = 0; x < w; x++) {
          if (comp[x]! !== grid[y * w + x]) badList[nBad++] = x;
        }
        for (let x = 0; x < w; x++) grid[y * w + x] = comp[x]!;
        energy -= rowDist[y]!;
        rowDist[y] = 0;
        for (let t = 0; t < nBad; t++) {
          const x = badList[t]!;
          energy -= colDist[x]!;
          colDist[x] = distCol(x);
          energy += colDist[x]!;
        }
        if (energy < best) {
          best = energy;
          bestGrid = grid.slice();
        }
      }
    } else {
      let x = -1;
      let r = Math.floor(rand() * nC);
      for (let xx = 0; xx < w; xx++) {
        if (colDist[xx]! > 0 && r-- === 0) {
          x = xx;
          break;
        }
      }
      for (let y = 0; y < h; y++) {
        cur[y] = grid[y * w + x]!;
        noiseF[y] = gumbel(rand, T);
        noiseE[y] = gumbel(rand, T);
      }
      const comp = mapCompletion(h, p.cols[x]!, cur, noiseF, noiseE);
      if (comp) {
        let nBad = 0;
        for (let y = 0; y < h; y++) {
          if (comp[y]! !== grid[y * w + x]) badList[nBad++] = y;
        }
        for (let y = 0; y < h; y++) grid[y * w + x] = comp[y]!;
        energy -= colDist[x]!;
        colDist[x] = 0;
        for (let t = 0; t < nBad; t++) {
          const y = badList[t]!;
          energy -= rowDist[y]!;
          rowDist[y] = distRow(y);
          energy += rowDist[y]!;
        }
        if (energy < best) {
          best = energy;
          bestGrid = grid.slice();
        }
      }
    }
  }
  return { solved: false, grid: bestGrid, bestEnergy: best, moves: maxMoves };
}

// ---- helpers ----------------------------------------------------------------
function fnv1a(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

function gridText01(grid: Uint8Array, w: number, h: number): string {
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x]! === 1 ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function emptyText(w: number, h: number): string {
  return Array.from({ length: h }, () => '.'.repeat(w)).join('\n') + '\n';
}

// ---- driver ----------------------------------------------------------------
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets, counted in work units, never by the wall clock.
// Exact solver: line-DP evaluations (propagation + probing + branch ordering).
// PM sampler: moves (one violated line resampled per move).
const EXACT_BUDGET_SMALL = 200000;
const EXACT_NODES_SMALL = 20000;
const EXACT_BUDGET_MID = 400000;
const EXACT_NODES_MID = 20000;
const PM_MOVES_BIG = 12000;

function main(): void {
  const ids = readdirSync(INPUT).sort();
  const puzzles: { id: string; p: Puzzle; text: string }[] = [];
  for (const id of ids) {
    const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
    puzzles.push({ id, p: parsePuzzle(text), text });
  }
  puzzles.sort(
    (a, b) =>
      Math.max(a.p.width, a.p.height) - Math.max(b.p.width, b.p.height) ||
      a.p.width * a.p.height - b.p.width * b.p.height,
  );
  const results = new Map<string, string>();
  for (const { id, p, text } of puzzles) {
    const maxSide = Math.max(p.width, p.height);
    const seed = (fnv1a(text) ^ 0x9e3779b9) >>> 0;
    if (maxSide <= 30) {
      const s = new ExactSolver(p, { used: 0, limit: EXACT_BUDGET_SMALL });
      results.set(id, s.solve(EXACT_NODES_SMALL) ? s.text() : emptyText(p.width, p.height));
    } else if (maxSide <= 55) {
      const s = new ExactSolver(p, { used: 0, limit: EXACT_BUDGET_MID });
      results.set(id, s.solve(EXACT_NODES_MID) ? s.text() : emptyText(p.width, p.height));
    } else {
      const pm = solvePM(p, PM_MOVES_BIG, seed, 2, 0.02);
      results.set(
        id,
        pm.solved ? gridText01(pm.grid, p.width, p.height) : gridText01(pm.grid, p.width, p.height),
      );
    }
  }
  for (const [id, text] of results) {
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), text);
  }
}

export { lineAnalyze, solveLineBool, ExactSolver, solvePM, lineDist, fnv1a, parsePuzzle, UNKNOWN, EMPTY, FILLED, fillC, emptyC, bFill, bEmpty };

const isMain =
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();
