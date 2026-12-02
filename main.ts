// Nonogram solver: exact line solving (DP over block placements) to a fixed
// point, probing, and depth-first search branching on a single cell of the
// most constrained undecided line; large puzzles that resist exact search
// fall back to deterministic simulated annealing over row placements.
// Fully deterministic: every budget is counted in line solves / iterations,
// never in wall-clock time; no randomness from Math.random, no clock reads,
// no network, stdlib only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (line solves) for the exact search phase.
const TOTAL_EXACT_WORK = 1200000;
const MAX_EXACT_PER_PUZZLE = 400000;
// Annealing iteration budget per unsolved large puzzle.
const ANNEAL_ITERS = 1000000;
// Large puzzles resist exact search (propagation settles almost nothing),
// so they get a small exact budget and fail fast to annealing.
const BIG_PUZZLE_CELLS = 2500;
const MAX_EXACT_BIG = 60000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): number[] => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// Deterministic PRNG (xorshift32), seeded per puzzle from its clues.
function makeRng(seed: number): () => number {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    s >>>= 0;
    return s / 4294967296;
  };
}

// Exact line solver. `line` holds UNKNOWN/FILLED/EMPTY; `out` receives the
// forced value of every cell (UNKNOWN where placements disagree). Returns
// false when no placement of the blocks fits the known cells.
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private canEmpty: Uint8Array;
  private fillMark: Int32Array;
  private emptyBefore: Int32Array;
  private filledBefore: Int32Array;

  constructor(maxLen: number, maxBlocks: number) {
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
  }

  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    // Buffers are reused across calls: cells the DP never writes (the far
    // edge of each row) must start at 0, or stale values leak in.
    this.fwd.fill(0);
    this.bwd.fill(0);
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i] + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
    const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
    const W1 = L + 1;
    const fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    const ce = this.canEmpty;
    ce.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          ce[c] = 1;
          break;
        }
      }
    }
    const fm = this.fillMark;
    fm.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const prevBase = j * W1;
      const nextBase = (j + 1) * W2;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prevBase + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[nextBase + e + 1] === 1;
        if (!right) continue;
        fm[s]++;
        fm[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c];
      const f = run > 0;
      const e = ce[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }
}

type Status = 'solved' | 'stuck' | 'contradiction';

function lineMatches(line: Int8Array, clue: number[]): boolean {
  const runs: number[] = [];
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      runs.push(run);
      run = 0;
    }
  }
  if (run > 0) runs.push(run);
  if (runs.length !== clue.length) return false;
  for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
  return true;
}

class Solver {
  private p: Puzzle;
  private ls: LineSolver;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private work = 0;
  private workLimit = 0;
  private outOfWork = false;

  constructor(p: Puzzle) {
    this.p = p;
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) maxBlocks = Math.max(maxBlocks, c.length);
    this.ls = new LineSolver(maxLen, maxBlocks);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  // Line solving to a fixed point on `grid` (in place). When `onlyRow` /
  // `onlyCol` are given, only that row and column start dirty (trial use).
  propagate(grid: Int8Array, onlyRow = -1, onlyCol = -1): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    if (onlyRow < 0) {
      rowDirty.fill(1);
      colDirty.fill(1);
    } else {
      rowDirty[onlyRow] = 1;
      colDirty[onlyCol] = 1;
    }
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) { this.outOfWork = true; return 'stuck'; }
        if (!this.ls.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.workLimit) { this.outOfWork = true; return 'stuck'; }
        if (!this.ls.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(grid.subarray(y * W, (y + 1) * W), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const col = new Int8Array(H);
      for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
      if (!lineMatches(col, cols[x]!)) return false;
    }
    return true;
  }

  private trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const { width: W } = this.p;
    const status = this.propagate(g, (cell / W) | 0, cell % W);
    return { grid: g, status };
  }

  // Probing on `grid` (in place): each unknown cell tried both ways; a value
  // that contradicts is ruled out, cells both trials agree on are set.
  // Returns 'solved' with the solved grid in `out`, or the status.
  probe(grid: Int8Array, out: { grid: Int8Array | null }): Status {
    const r = this.propagate(grid);
    if (r !== 'stuck' || this.outOfWork) return r;
    const N = grid.length;
    // On huge mostly-unknown grids probing every cell is futile; bound the
    // cells probed per pass so the search fails fast instead of burning work.
    // Smaller puzzles keep full probing (they need it: i005/i006 are ~99%
    // unknown after propagation yet probing cracks them).
    const probeLimit = N > 2500 ? 500 : N;
    const probeCells: number[] = [];
    for (let cell = 0; cell < N && probeCells.length < probeLimit; cell++) {
      if (grid[cell] === UNKNOWN) probeCells.push(cell);
    }
    for (let pass = 0; pass < 4; pass++) {
      let moved = false;
      for (const cell of probeCells) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.outOfWork) return 'stuck';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') { out.grid = a.grid; return 'solved'; }
        if (this.outOfWork) return 'stuck';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') { out.grid = b.grid; return 'solved'; }
        if (this.outOfWork) return 'stuck';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < N; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i];
              changed = true;
            }
          }
          if (changed) {
            const rr = this.propagate(grid);
            if (rr !== 'stuck') return rr;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // First unknown cell of the line with the fewest unknown cells.
  private branchCell(grid: Int8Array): number {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  search(grid: Int8Array): Int8Array | null {
    if (this.outOfWork) return null;
    const out: { grid: Int8Array | null } = { grid: null };
    const status = this.probe(grid, out);
    if (this.outOfWork) return null;
    if (status === 'contradiction') return null;
    if (status === 'solved') return out.grid ?? grid;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.search(g);
      if (r !== null) return r;
      if (this.outOfWork) return null;
    }
    return null;
  }

  run(workLimit: number): { grid: Int8Array; solved: boolean; work: number } {
    this.work = 0;
    this.workLimit = workLimit;
    this.outOfWork = false;
    const start = new Int8Array(this.p.width * this.p.height);
    const solvedGrid = this.search(start);
    if (solvedGrid !== null) return { grid: solvedGrid, solved: true, work: this.work };
    const g = new Int8Array(this.p.width * this.p.height);
    this.workLimit = this.work + 100000;
    this.outOfWork = false;
    this.propagate(g);
    for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) g[i] = EMPTY;
    return { grid: g, solved: false, work: this.work };
  }
}

// ---- Simulated annealing over row placements (fallback for big puzzles) ----
// Cost = sum over columns of the run-length mismatch with the column clue
// (0 exactly when the column is satisfied). Moves shift one block of one
// row by one cell, or jump a block to another legal position; both preserve
// the row clue, so a zero-cost grid is a solution.
class Annealer {
  private p: Puzzle;

  constructor(p: Puzzle) {
    this.p = p;
  }

  // 0 exactly when `col` satisfies `clue`; otherwise a mismatch penalty.
  private colCost(col: Uint8Array, clue: number[]): number {
    let cost = 0;
    let run = 0;
    let ri = 0;
    const n = col.length;
    for (let i = 0; i <= n; i++) {
      const filled = i < n ? col[i]! : 0;
      if (filled) run++;
      else if (run > 0) {
        if (ri < clue.length) cost += Math.abs(run - clue[ri]!);
        else cost += run + 3;
        ri++;
        run = 0;
      }
    }
    for (let j = ri; j < clue.length; j++) cost += clue[j]! + 3;
    return cost;
  }

  // Returns a solved grid (Uint8Array of 0/1) or null.
  run(iters: number, seed: number): Uint8Array | null {
    const { width: W, height: H, rows, cols } = this.p;
    const rnd = makeRng(seed);
    const grid = new Uint8Array(W * H); // row-major 0/1
    const colGrid = new Uint8Array(W * H); // column-major: colGrid[x*H+y]
    const starts: number[][] = [];
    for (let y = 0; y < H; y++) {
      const clue = rows[y]!;
      const k = clue.length;
      const st = new Array<number>(k);
      const filled = clue.reduce((a, b) => a + b, 0);
      const slack = W - filled - (k > 0 ? k - 1 : 0);
      const gaps = new Array<number>(k + 1).fill(0);
      for (let i = 0; i < slack; i++) gaps[Math.floor(rnd() * (k + 1))]!++;
      let x = gaps[0]!;
      for (let j = 0; j < k; j++) {
        st[j] = x;
        x += clue[j]! + 1 + gaps[j + 1]!;
      }
      starts.push(st);
      for (let j = 0; j < k; j++) {
        for (let t = 0; t < clue[j]!; t++) {
          grid[y * W + st[j]! + t] = 1;
          colGrid[(st[j]! + t) * H + y] = 1;
        }
      }
    }
    const colSlice = (x: number): Uint8Array => colGrid.subarray(x * H, (x + 1) * H);
    const cc = new Array<number>(W);
    let cost = 0;
    for (let x = 0; x < W; x++) {
      cc[x] = this.colCost(colSlice(x), cols[x]!);
      cost += cc[x];
    }
    if (cost === 0) return grid;
    const T0 = 2.0;
    const T1 = 0.005;
    const logRatio = Math.log(T1 / T0);
    for (let it = 0; it < iters; it++) {
      const T = T0 * Math.exp((logRatio * it) / iters);
      const y = Math.floor(rnd() * H);
      const clue = rows[y]!;
      const k = clue.length;
      if (k === 0) continue;
      const j = Math.floor(rnd() * k);
      const st = starts[y]!;
      const s = st[j]!;
      const len = clue[j]!;
      if (rnd() < 0.8) {
        // Shift the block by one cell.
        const dir = rnd() < 0.5 ? -1 : 1;
        let x1: number;
        let x2: number;
        let ns: number;
        if (dir === 1) {
          if (s + len >= W) continue;
          if (grid[y * W + s + len] !== 0) continue;
          x1 = s;
          x2 = s + len;
          ns = s + 1;
        } else {
          if (s <= 0) continue;
          if (grid[y * W + s - 1] !== 0) continue;
          x1 = s + len - 1;
          x2 = s - 1;
          ns = s - 1;
        }
        grid[y * W + x1] = 0;
        grid[y * W + x2] = 1;
        colGrid[x1 * H + y] = 0;
        colGrid[x2 * H + y] = 1;
        const c1 = this.colCost(colSlice(x1), cols[x1]!);
        const c2 = this.colCost(colSlice(x2), cols[x2]!);
        const nc = cost - cc[x1]! - cc[x2]! + c1 + c2;
        const d = nc - cost;
        if (d <= 0 || rnd() < Math.exp(-d / T)) {
          st[j] = ns;
          cc[x1] = c1;
          cc[x2] = c2;
          cost = nc;
          if (cost === 0) return grid;
        } else {
          grid[y * W + x1] = 1;
          grid[y * W + x2] = 0;
          colGrid[x1 * H + y] = 1;
          colGrid[x2 * H + y] = 0;
        }
      } else {
        // Jump the block to another legal position.
        const lo = j === 0 ? 0 : st[j - 1]! + clue[j - 1]! + 1;
        const hi = j === k - 1 ? W - len : st[j + 1]! - len - 1;
        if (hi <= lo) continue;
        const ns2 = lo + Math.floor(rnd() * (hi - lo + 1));
        if (ns2 === s) continue;
        const aff: number[] = [];
        for (let t = 0; t < len; t++) {
          const a = s + t;
          if (grid[y * W + a] === 1) { grid[y * W + a] = 0; colGrid[a * H + y] = 0; aff.push(a); }
        }
        for (let t = 0; t < len; t++) {
          const a = ns2 + t;
          if (grid[y * W + a] === 0) { grid[y * W + a] = 1; colGrid[a * H + y] = 1; aff.push(a); }
        }
        const uniq = [...new Set(aff)];
        const newCosts = new Map<number, number>();
        let nc = cost;
        for (const x of uniq) {
          const c = this.colCost(colSlice(x), cols[x]!);
          newCosts.set(x, c);
          nc = nc - cc[x]! + c;
        }
        const d = nc - cost;
        if (d <= 0 || rnd() < Math.exp(-d / T)) {
          st[j] = ns2;
          for (const x of uniq) cc[x] = newCosts.get(x)!;
          cost = nc;
          if (cost === 0) return grid;
        } else {
          for (let t = 0; t < len; t++) {
            const a = ns2 + t;
            if (grid[y * W + a] === 1) { grid[y * W + a] = 0; colGrid[a * H + y] = 0; }
          }
          for (let t = 0; t < len; t++) {
            const a = s + t;
            grid[y * W + a] = 1;
            colGrid[a * H + y] = 1;
          }
        }
      }
    }
    return null;
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles: { id: string; p: Puzzle }[] = [];
for (const id of ids) {
  puzzles.push({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) });
}
// Exact search first, smallest puzzles first (they are the cheap wins).
const order = puzzles.map((_, i) => i).sort((a, b) => {
  const sa = puzzles[a]!.p.width * puzzles[a]!.p.height;
  const sb = puzzles[b]!.p.width * puzzles[b]!.p.height;
  return sa - sb || (puzzles[a]!.id < puzzles[b]!.id ? -1 : 1);
});
const results = new Map<string, Int8Array>();
let remaining = TOTAL_EXACT_WORK;
for (let k = 0; k < order.length; k++) {
  const { id, p } = puzzles[order[k]!]!;
  const left = order.length - k;
  const totalSize = order.slice(k).reduce((s, i) => s + puzzles[i]!.p.width * puzzles[i]!.p.height, 0);
  const share = Math.max(1 / left, (p.width * p.height) / totalSize);
  let cap = Math.min(MAX_EXACT_PER_PUZZLE, Math.max(20000, Math.floor(remaining * share)));
  if (p.width * p.height > BIG_PUZZLE_CELLS) cap = Math.min(cap, MAX_EXACT_BIG);
  const solver = new Solver(p);
  const { grid, solved, work } = solver.run(cap);
  remaining -= work;
  if (remaining < 0) remaining = 0;
  if (solved) {
    results.set(id, grid);
    continue;
  }
  // Large unsolved puzzle: try annealing with a seed from the puzzle itself.
  let seed = 2166136261;
  for (const c of [...p.rows, ...p.cols]) for (const v of c) { seed ^= v + 0x9e3779b9; seed = Math.imul(seed, 16777619); }
  seed = (seed ^ (p.width * 1000003 + p.height * 9176)) >>> 0;
  const annealer = new Annealer(p);
  const solvedGrid = annealer.run(ANNEAL_ITERS, seed);
  if (solvedGrid !== null) {
    const g = new Int8Array(p.width * p.height);
    for (let i = 0; i < g.length; i++) g[i] = solvedGrid[i] === 1 ? FILLED : EMPTY;
    results.set(id, g);
  } else {
    results.set(id, grid);
  }
}
for (const { id, p } of puzzles) {
  const grid = results.get(id)!;
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
