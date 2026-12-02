// Nonogram solver: exact line solving (DP intersection of all consistent
// placements) to a fixed point, then deterministic depth-first search that
// branches on whole-line placements of the most constrained line.
// Plain JavaScript in a .ts file (erasable syntax only), Node built-ins only.
// Deterministic: every budget is counted in units of work (line solves and
// search nodes), never in wall-clock time; no Date, no Math.random.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (units of line solves). Kept as counts so two runs always
// write identical bytes. The global budget bounds the whole run's wall time
// (a work unit costs ~25us with overhead, so 500k units is ~12s locally,
// leaving a wide margin under the 60s wall on a possibly slower grader).
// The per-puzzle cap stops one hard puzzle from starving the rest.
const GLOBAL_WORK_LIMIT = 600000;
const LINE_SOLVES_PER_PUZZLE = 200000;
const NODES_PER_PUZZLE = 200000;
// No work cap inside a probe pass: the settling curve of a cascading pass
// stays flat for most of the pass and only explodes near its end, so any
// early abort would kill exactly the passes that solve puzzles. The
// global/per-puzzle work budgets are what bound the run's wall time.

// ---- puzzle parsing -------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---- scratch buffers (reused; every call below is strictly sequential) ----
const scratch = {
  emptyPref: new Int32Array(0),
  filledPref: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
  lineBuf: new Int8Array(0),
  outBuf: new Int8Array(0),
  fwdC: new Float64Array(0),
  bwdC: new Float64Array(0),
  fillC: new Float64Array(0),
};
function ensureScratch(L, K) {
  if (scratch.emptyPref.length < L + 1) {
    scratch.emptyPref = new Int32Array(L + 1);
    scratch.filledPref = new Int32Array(L + 1);
  }
  if (scratch.fwd.length < (K + 1) * (L + 1)) scratch.fwd = new Uint8Array((K + 1) * (L + 1));
  if (scratch.bwd.length < (K + 1) * (L + 2)) scratch.bwd = new Uint8Array((K + 1) * (L + 2));
  if (scratch.fwdC.length < (K + 1) * (L + 1)) scratch.fwdC = new Float64Array((K + 1) * (L + 1));
  if (scratch.bwdC.length < (K + 1) * (L + 2)) scratch.bwdC = new Float64Array((K + 1) * (L + 2));
  if (scratch.fillC.length < L) scratch.fillC = new Float64Array(L);
  if (scratch.canEmpty.length < L) scratch.canEmpty = new Uint8Array(L);
  if (scratch.fillMark.length < L + 1) scratch.fillMark = new Int32Array(L + 1);
  if (scratch.lineBuf.length < L) scratch.lineBuf = new Int8Array(L);
  if (scratch.outBuf.length < L) scratch.outBuf = new Int8Array(L);
}

// ---- one line solved exactly ----------------------------------------------
// line: Int8Array-like of 0/1/2, clue: block lengths. Writes the cells every
// consistent placement agrees on into out, returns false on contradiction.
// out keeps UNKNOWN where placements disagree.
function solveLine(line, clue, out) {
  const L = line.length;
  const K = clue.length;
  ensureScratch(L, K);
  const emptyPref = scratch.emptyPref;
  const filledPref = scratch.filledPref;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;

  // fwd[j * (L+1) + i]: blocks 0..j-1 fit inside [0, i).
  const W1 = L + 1;
  const fwd = scratch.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // fwd[j][0] is 0 for j >= 1 (no block fits in an empty prefix); the
  // scratch buffer is reused, so set it explicitly every call.
  for (let j = 1; j <= K; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= K; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[K * W1 + L] !== 1) return false;

  // bwd[j * (L+2) + i]: blocks j..K-1 fit inside [i, L).
  const W2 = L + 2;
  const bwd = scratch.bwd;
  for (let i = 0; i <= L; i++) bwd[K * W2 + i] = noFilled(i, L) ? 1 : 0;
  // bwd[j][L] is 0 for j < K (no block fits in an empty suffix); set it
  // explicitly every call, the scratch buffer is reused.
  for (let j = 0; j < K; j++) bwd[j * W2 + L] = 0;
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === K - 1) ok = bwd[K * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[c]: some placement leaves c empty (c itself not FILLED).
  const canEmpty = scratch.canEmpty;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= K; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // fillMark: difference array counting placements that fill each cell.
  const fillMark = scratch.fillMark;
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < K; j++) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === K - 1 ? bwd[K * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (line[c] === FILLED) {
      out[c] = FILLED;
      continue;
    }
    if (line[c] === EMPTY) {
      out[c] = EMPTY;
      continue;
    }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- placement counting (marginals) ----------------------------------------
// lineCounts mirrors solveLine's DP but counts placements (capped at INF so
// doubles stay exact enough for ordering): {total, fill} where fill[c] is
// the number of consistent placements that fill cell c. Used only to guide
// branching (which cell to try, and which value first); the search stays
// complete because both values are always tried.
const COUNT_INF = 1e15;
const capAdd = (a, b) => Math.min(COUNT_INF, a + b);
const capMul = (a, b) => Math.min(COUNT_INF, a * b);
function lineCounts(line, clue) {
  const L = line.length;
  const K = clue.length;
  ensureScratch(L, K);
  const emptyPref = scratch.emptyPref;
  const filledPref = scratch.filledPref;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = scratch.fwdC;
  const bwd = scratch.bwdC;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= K; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= K; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwd[j * W1 + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v = capAdd(v, fwd[s]);
        else if (s >= 1 && line[s - 1] !== FILLED) v = capAdd(v, fwd[(j - 1) * W1 + s - 1]);
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[K * W1 + L];
  for (let i = 0; i <= L; i++) bwd[K * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < K; j++) bwd[j * W2 + L] = 0;
  for (let j = K - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwd[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === K - 1) v = capAdd(v, bwd[K * W2 + e]);
        else if (e < L && line[e] !== FILLED) v = capAdd(v, bwd[(j + 1) * W2 + e + 1]);
      }
      bwd[j * W2 + i] = v;
    }
  }
  const fill = scratch.fillC;
  fill.fill(0, 0, L);
  for (let j = 0; j < K; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      const right = j === K - 1 ? bwd[K * W2 + e] : e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      const w = capMul(left, right);
      for (let c = s; c < e; c++) fill[c] = capAdd(fill[c], w);
    }
  }
  return { total, fill };
}

// ---- propagation to a fixed point -----------------------------------------
// Shared scratch: every call below is strictly sequential, so buffers are reused.
// seedRows/seedCols: index lists of the lines that changed ('all' = every line).
const prop = {
  rowDirty: new Uint8Array(0),
  colDirty: new Uint8Array(0),
  rowBuf: new Int8Array(0),
  rowOut: new Int8Array(0),
  colBuf: new Int8Array(0),
  colOut: new Int8Array(0),
};
function ensureProp(W, H) {
  if (prop.rowDirty.length < H) prop.rowDirty = new Uint8Array(H);
  if (prop.colDirty.length < W) prop.colDirty = new Uint8Array(W);
  if (prop.rowBuf.length < W) {
    prop.rowBuf = new Int8Array(W);
    prop.rowOut = new Int8Array(W);
  }
  if (prop.colBuf.length < H) {
    prop.colBuf = new Int8Array(H);
    prop.colOut = new Int8Array(H);
  }
}

// grid is changed in place. Returns 'solved' | 'stuck' | 'contradiction' |
// 'over' (work budget exhausted). work is a {n, limit} counter.
function lineSolve(puzzle, grid, work, seedRows = 'all', seedCols = 'all') {
  const W = puzzle.width;
  const H = puzzle.height;
  ensureProp(W, H);
  const rowDirty = prop.rowDirty;
  const colDirty = prop.colDirty;
  // Views of exactly the puzzle's width/height: the shared buffers may be
  // longer (grown by a larger earlier puzzle), and solveLine reads
  // line.length, so a stale tail would corrupt the solve.
  const rowBuf = prop.rowBuf.subarray(0, W);
  const rowOut = prop.rowOut.subarray(0, W);
  const colBuf = prop.colBuf.subarray(0, H);
  const colOut = prop.colOut.subarray(0, H);
  if (seedRows === 'all') rowDirty.fill(1);
  else {
    rowDirty.fill(0);
    for (const y of seedRows) rowDirty[y] = 1;
  }
  if (seedCols === 'all') colDirty.fill(1);
  else {
    colDirty.fill(0);
    for (const x of seedCols) colDirty[x] = 1;
  }
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > work.limit) return 'over';
      if (!solveLine(rowBuf, puzzle.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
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
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > work.limit) return 'over';
      if (!solveLine(colBuf, puzzle.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), puzzle.cols[x])) return false;
  }
  return true;
}

// ---- placement enumeration for one line -----------------------------------
// Returns the block-start arrays of every placement consistent with the
// line's known cells, up to cap entries (cap+1th entry omitted). Order is
// deterministic: starts ascending, depth-first.
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const K = clue.length;
  ensureScratch(L, K);
  const emptyPref = scratch.emptyPref;
  const filledPref = scratch.filledPref;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const suffixMin = new Int32Array(K + 1);
  for (let j = K - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + 1;
  const out = [];
  const starts = new Int32Array(K);
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === K) {
      // Cells after the last block, including its trailing separator cell,
      // must hold no FILLED cell. pos is one past the last block's end, so
      // the check starts at pos-1 (clamped: pos can be L+1 when the last
      // block ends exactly at the line's end).
      const from = K === 0 ? 0 : pos - 1;
      if (noFilled(from, L)) out.push(Array.from(starts));
      return;
    }
    // The separator cell just before this block must not be FILLED.
    if (j > 0 && line[pos - 1] === FILLED) return;
    const len = clue[j];
    const last = L - suffixMin[j] + 1;
    for (let s = pos; s <= last; s++) {
      if (!noFilled(pos, s)) break;
      if (!noEmpty(s, s + len)) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Apply a placement (block starts) to a line inside grid cells.
function applyPlacement(grid, isRow, idx, starts, clue, W, H) {
  const L = isRow ? W : H;
  const filled = new Uint8Array(L);
  for (let j = 0; j < clue.length; j++) {
    for (let t = 0; t < clue[j]; t++) filled[starts[j] + t] = 1;
  }
  for (let i = 0; i < L; i++) {
    grid[isRow ? idx * W + i : i * W + idx] = filled[i] ? FILLED : EMPTY;
  }
}

// ---- probing ---------------------------------------------------------------
// Try every unknown cell both ways (deterministic order): a value that
// contradicts is ruled out, and the cells both surviving trials agree on are
// set. A surviving trial's propagated grid is adopted when the other value
// contradicts. Runs to a fixed point (at most MAX_PROBE_PASSES passes).
// Returns {status, grid}: 'solved' | 'contradiction' | 'over' | 'stuck'.
const MAX_PROBE_PASSES = 3;
function probe(puzzle, grid, work) {
  const W = puzzle.width;
  let g = grid;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    let changed = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== UNKNOWN) continue;
      if (work.n > work.limit) return { status: 'over', grid: g };
      const y = (cell / W) | 0;
      const x = cell % W;
      const gF = g.slice();
      gF[cell] = FILLED;
      const sF = lineSolve(puzzle, gF, work, [y], [x]);
      if (sF === 'solved') return { status: 'solved', grid: gF };
      if (sF === 'over') return { status: 'over', grid: g };
      const gE = g.slice();
      gE[cell] = EMPTY;
      const sE = lineSolve(puzzle, gE, work, [y], [x]);
      if (sE === 'solved') return { status: 'solved', grid: gE };
      if (sE === 'over') return { status: 'over', grid: g };
      if (sF === 'contradiction' && sE === 'contradiction') return { status: 'contradiction', grid: g };
      if (sF === 'contradiction') {
        g = gE;
        changed = true;
      } else if (sE === 'contradiction') {
        g = gF;
        changed = true;
      } else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
            g[i] = gF[i];
            changed = true;
          }
        }
      }
    }
    if (!changed) return { status: 'stuck', grid: g };
  }
  return { status: 'stuck', grid: g };
}

// ---- marginal-guided branching ----------------------------------------------
// The unknown cell whose combined row/column marginal is most extreme
// (closest to certainly filled or certainly empty), by exact placement
// counts combined with naive Bayes. Branching there first tries the likely
// value, which is usually right, so the search reaches the cascading region
// with few wrong guesses. Scratch is reused; use is strictly sequential.
const margScratch = {
  pr: new Float64Array(0),
  pc: new Float64Array(0),
  rowBuf: new Int8Array(0),
  colBuf: new Int8Array(0),
};
function marginalCell(puzzle, grid) {
  const W = puzzle.width;
  const H = puzzle.height;
  const N = W * H;
  if (margScratch.pr.length < N) {
    margScratch.pr = new Float64Array(N);
    margScratch.pc = new Float64Array(N);
  }
  if (margScratch.rowBuf.length < Math.max(W, H)) {
    margScratch.rowBuf = new Int8Array(Math.max(W, H));
    margScratch.colBuf = new Int8Array(Math.max(W, H));
  }
  const pr = margScratch.pr;
  const pc = margScratch.pc;
  for (let y = 0; y < H; y++) {
    const line = margScratch.rowBuf.subarray(0, W);
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    const { total, fill } = lineCounts(line, puzzle.rows[y]);
    if (!(total > 0)) return { cell: -1, p: 0.5 };
    for (let x = 0; x < W; x++) pr[y * W + x] = fill[x] / total;
  }
  for (let x = 0; x < W; x++) {
    const line = margScratch.colBuf.subarray(0, H);
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    const { total, fill } = lineCounts(line, puzzle.cols[x]);
    if (!(total > 0)) return { cell: -1, p: 0.5 };
    for (let y = 0; y < H; y++) pc[y * W + x] = fill[y] / total;
  }
  let bestCell = -1;
  let bestP = 0.5;
  let bestScore = 0.5;
  for (let i = 0; i < N; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const a = pr[i];
    const b = pc[i];
    const num = a * b;
    const den = num + (1 - a) * (1 - b);
    const p = den > 0 ? num / den : 0.5;
    const score = Math.max(p, 1 - p);
    if (score > bestScore) {
      bestScore = score;
      bestCell = i;
      bestP = p;
    }
  }
  return { cell: bestCell, p: bestP };
}

// ---- depth-first search ----------------------------------------------------
function search(puzzle, work) {
  const W = puzzle.width;
  const H = puzzle.height;
  // Effective limit for this puzzle: the per-puzzle cap, or what is left of
  // the global budget, whichever is smaller.
  work.limit = Math.min(GLOBAL_WORK_LIMIT, work.n + LINE_SOLVES_PER_PUZZLE);
  const nodes = { n: 0 };
  let solution = null;

  const visit = (grid, depth) => {
    if (solution) return true;
    if (++nodes.n > NODES_PER_PUZZLE || work.n > work.limit) return false;
    let g = grid;
    let status = lineSolve(puzzle, g, work);
    if (status === 'solved') {
      solution = g;
      return true;
    }
    if (status !== 'stuck') return false;
    // Probe at every node: the pass cap makes it cheap where it does not
    // cascade, and it collapses the puzzle once enough cells are set.
    if (true) {
      const pr = probe(puzzle, g, work);
      if (pr.status === 'solved') {
        solution = pr.grid;
        return true;
      }
      if (pr.status !== 'stuck') return false;
      g = pr.grid;
      status = lineSolve(puzzle, g, work);
      if (status === 'solved') {
        solution = g;
        return true;
      }
      if (status !== 'stuck') return false;
    }

    // Branch on the line with the fewest placements: try the most
    // constrained few lines (by unknown count) and keep the smallest count.
    let best = null;
    const cands = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: true, idx: y, n });
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) n++;
      if (n > 0) cands.push({ isRow: false, idx: x, n });
    }
    cands.sort((a, b) => a.n - b.n || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    for (const c of cands.slice(0, 6)) {
      const L = c.isRow ? W : H;
      const line = new Int8Array(L);
      for (let i = 0; i < L; i++) line[i] = c.isRow ? g[c.idx * W + i] : g[i * W + c.idx];
      const clue = c.isRow ? puzzle.rows[c.idx] : puzzle.cols[c.idx];
      const placements = enumPlacements(line, clue, 64);
      if (placements.length === 0) return false;
      if (!best || placements.length < best.placements.length) {
        best = { ...c, clue, placements };
        if (placements.length <= 2) break;
      }
    }
    if (!best) return false;
    if (best.placements.length < 64) {
      for (const starts of best.placements) {
        const g2 = g.slice();
        applyPlacement(g2, best.isRow, best.idx, starts, best.clue, W, H);
        if (visit(g2, depth + 1)) return true;
        if (solution || nodes.n > NODES_PER_PUZZLE || work.n > work.limit) return false;
      }
      return false;
    }
    // Every candidate line has very many placements: branch on the single
    // cell whose combined marginal is most extreme, trying its likely value
    // first (see marginalCell).
    const marg = marginalCell(puzzle, g);
    if (marg.cell < 0) return false;
    for (const v of marg.p >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED]) {
      const g2 = g.slice();
      g2[marg.cell] = v;
      if (visit(g2, depth + 1)) return true;
      if (solution || nodes.n > NODES_PER_PUZZLE || work.n > work.limit) return false;
    }
    return false;
  };

  visit(new Int8Array(W * H), 0);
  return { grid: solution, work: work.n, nodes: nodes.n };
}

// ---- driver ----------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const sharedWork = { n: 0, limit: GLOBAL_WORK_LIMIT };

for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = search(puzzle, sharedWork);
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let line = '';
    for (let x = 0; x < puzzle.width; x++) {
      line += grid && grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    rows.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
