// vision/fenshot-src/tiles.ts
var BOARD_PX = 256;
var TILE_PX = 32;
var TILE_INPUT_SIZE = TILE_PX * TILE_PX;
function sampleClamped(img, x, y) {
  const cx = Math.min(img.width - 1, Math.max(0, x));
  const cy = Math.min(img.height - 1, Math.max(0, y));
  return img.data[cy * img.width + cx];
}
function extractBoardImage(img, corners) {
  const { x0, y0, x1, y1 } = corners;
  const cw = x1 - x0;
  const ch = y1 - y0;
  const out = new Float32Array(BOARD_PX * BOARD_PX);
  for (let ty = 0; ty < BOARD_PX; ty++) {
    const sy = y0 + (ty + 0.5) * ch / BOARD_PX - 0.5;
    const fy = Math.floor(sy);
    const wy = sy - fy;
    for (let tx = 0; tx < BOARD_PX; tx++) {
      const sx = x0 + (tx + 0.5) * cw / BOARD_PX - 0.5;
      const fx = Math.floor(sx);
      const wx = sx - fx;
      const v = sampleClamped(img, fx, fy) * (1 - wx) * (1 - wy) + sampleClamped(img, fx + 1, fy) * wx * (1 - wy) + sampleClamped(img, fx, fy + 1) * (1 - wx) * wy + sampleClamped(img, fx + 1, fy + 1) * wx * wy;
      out[ty * BOARD_PX + tx] = v / 255;
    }
  }
  return out;
}
function boardToTiles(board) {
  const out = new Float32Array(64 * TILE_INPUT_SIZE);
  for (let rank = 0; rank < 8; rank++) {
    for (let file = 0; file < 8; file++) {
      const tile = rank * 8 + file;
      const srcY0 = (7 - rank) * TILE_PX;
      const srcX0 = file * TILE_PX;
      for (let y = 0; y < TILE_PX; y++) {
        const srcRow = (srcY0 + y) * BOARD_PX + srcX0;
        const dstRow = tile * TILE_INPUT_SIZE + y * TILE_PX;
        for (let x = 0; x < TILE_PX; x++) {
          out[dstRow + x] = board[srcRow + x];
        }
      }
    }
  }
  return out;
}
function extractTiles(img, corners) {
  return boardToTiles(extractBoardImage(img, corners));
}

// vision/fenshot-src/fen.ts
var LABELS = "1KQRBNPkqrbnp";
function probsToPlacement(probs) {
  const names = [];
  const confidences = [];
  for (let i = 0; i < 64; i++) {
    let best = -1;
    let bestIdx = 0;
    for (let c = 0; c < 13; c++) {
      const p = probs[i * 13 + c];
      if (p > best) {
        best = p;
        bestIdx = c;
      }
    }
    names.push(LABELS[bestIdx]);
    confidences.push(best);
  }
  const ranks = [];
  for (let r = 7; r >= 0; r--) {
    ranks.push(names.slice(r * 8, r * 8 + 8).join(""));
  }
  const placement = ranks.join("/").replace(/1{2,}/g, (m) => String(m.length));
  return {
    placement,
    confidences,
    minConfidence: Math.min(...confidences),
    meanConfidence: confidences.reduce((a, b) => a + b, 0) / confidences.length
  };
}
function flipPlacement(placement) {
  return placement.split("/").reverse().map((rank) => rank.split("").reverse().join("")).join("/");
}
function meanPawnRanks(placement) {
  const ranks = placement.split("/");
  const white = [];
  const black = [];
  ranks.forEach((row, i) => {
    const rank = 8 - i;
    for (const ch of row) {
      if (ch === "P") white.push(rank);
      else if (ch === "p") black.push(rank);
    }
  });
  const mean = (xs) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
  return { white: mean(white), black: mean(black) };
}
function resolveOrientation(placement) {
  const naturalness = (p) => {
    const { white, black } = meanPawnRanks(p);
    if (white == null || black == null) return null;
    return black - white;
  };
  const asRead = naturalness(placement);
  const rotated = flipPlacement(placement);
  const asRotated = naturalness(rotated);
  if (asRead != null && asRotated != null && asRotated > asRead) {
    return { placement: rotated, orientation: "black" };
  }
  return { placement, orientation: "white" };
}

// vision/fenshot-src/detect.ts
var PEAK_KEEP_RATIO = 0.2;
var MIN_SEQ_LEN = 7;
var ERR_PX = 5;
function max(arr, from, to) {
  let m = -Infinity;
  for (let i = from; i < to; i++) if (arr[i] > m) m = arr[i];
  return m;
}
function gradientRows(img) {
  const { data, width, height } = img;
  const out = new Float32Array(width * height);
  for (let x = 0; x < width; x++) {
    out[x] = data[width + x] - data[x];
    const last = (height - 1) * width;
    out[last + x] = data[last + x] - data[last - width + x];
  }
  for (let y = 1; y < height - 1; y++) {
    for (let x = 0; x < width; x++) {
      out[y * width + x] = (data[(y + 1) * width + x] - data[(y - 1) * width + x]) / 2;
    }
  }
  return out;
}
function gradientCols(img) {
  const { data, width, height } = img;
  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    out[row] = data[row + 1] - data[row];
    out[row + width - 1] = data[row + width - 1] - data[row + width - 2];
    for (let x = 1; x < width - 1; x++) {
      out[row + x] = (data[row + x + 1] - data[row + x - 1]) / 2;
    }
  }
  return out;
}
function houghResponse(grad, width, height, axis) {
  const n = axis === "rows" ? height : width;
  const pos = new Float64Array(n);
  const neg = new Float64Array(n);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const g = grad[y * width + x];
      const i = axis === "rows" ? y : x;
      if (g > 0) pos[i] += g;
      else neg[i] -= g;
    }
  }
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = pos[i] * neg[i];
  return out;
}
function nonmaxSuppress(arr, winsize = 5) {
  const out = Float64Array.from(arr);
  const n = arr.length;
  for (let i = 0; i < n; i++) {
    const left = i === 0 ? 0 : max(arr, Math.max(0, i - winsize), i);
    const right = i >= n - 2 ? 0 : max(arr, i + 1, Math.min(n - 1, i + winsize));
    if (arr[i] < left || arr[i] <= right) out[i] = 0;
  }
  return out;
}
function getAllSequences(seq) {
  if (seq.length < MIN_SEQ_LEN) return [];
  const seqs = [];
  for (let i = 0; i < seq.length - 1; i++) {
    for (let j = i + 1; j < seq.length; j++) {
      let duplicate = false;
      for (const prev of seqs) {
        for (let k = 0; k < prev.length - 1; k++) {
          if (seq[i] === prev[k] && seq[j] === prev[k + 1]) duplicate = true;
        }
      }
      if (duplicate) continue;
      const d = seq[j] - seq[i];
      if (d < ERR_PX) continue;
      const s = [seq[i], seq[j]];
      let n = s[s.length - 1] + d;
      for (; ; ) {
        let bestIdx = 0;
        let bestDist = Infinity;
        for (let k = 0; k < seq.length; k++) {
          const dist = Math.abs(seq[k] - n);
          if (dist < bestDist) {
            bestDist = dist;
            bestIdx = k;
          }
        }
        if (bestDist >= ERR_PX) break;
        n = seq[bestIdx];
        s.push(n);
        n = s[s.length - 1] + d;
      }
      if (s.length >= MIN_SEQ_LEN) seqs.push(s);
    }
  }
  return seqs;
}
function trimSequence(seq, vals) {
  let s = seq.slice();
  let v = vals.slice();
  if (s.length > 9) {
    while (s.length > 7) {
      if (v[0] > v[v.length - 1]) {
        s = s.slice(0, -1);
        v = v.slice(0, -1);
      } else {
        s = s.slice(1);
        v = v.slice(1);
      }
    }
  }
  return { seq: s, vals: v };
}
function median(arr) {
  const s = arr.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
function checkerboardScore(img, x0, y0, x1, y1) {
  const w = x1 - x0;
  const h = y1 - y0;
  if (w <= 0 || h <= 0) return 0;
  let score = 0;
  for (let ty = 0; ty < 64; ty++) {
    const sy = y0 + Math.floor(ty * h / 64);
    for (let tx = 0; tx < 64; tx++) {
      const sx = x0 + Math.floor(tx * w / 64);
      let px = 0;
      if (sx >= 0 && sx < img.width && sy >= 0 && sy < img.height) {
        px = img.data[sy * img.width + sx];
      }
      const parity = (Math.floor(tx / 8) + Math.floor(ty / 8)) % 2 === 0 ? 1 : -1;
      score += parity * px / 64;
    }
  }
  return score;
}
var MAX_CANDIDATE_SEQS = 5;
function rankedPeakSequences(hough) {
  const suppressed = nonmaxSuppress(hough);
  const peak = max(suppressed, 0, suppressed.length);
  if (peak <= 0) return [];
  const positions = [];
  const values = [];
  for (let i = 0; i < suppressed.length; i++) {
    const v = suppressed[i] / peak;
    if (v >= PEAK_KEEP_RATIO) {
      positions.push(i);
      values.push(v);
    }
  }
  const seqs = getAllSequences(positions);
  if (seqs.length === 0) return [];
  const valueAt = new Map(positions.map((p, i) => [p, values[i]]));
  const scored = seqs.map((seq) => {
    const vals = seq.map((p) => valueAt.get(p) ?? 0);
    const trimmed = trimSequence(seq, vals);
    return {
      candidate: { trimmed: trimmed.seq, full: seq },
      score: trimmed.vals.reduce((a, b) => a + b, 0) / trimmed.vals.length
    };
  });
  scored.sort((a, b) => b.score - a.score);
  const unique = [];
  for (const { candidate } of scored) {
    if (!unique.some(
      (u) => u.full.length === candidate.full.length && u.full.every((v, i) => v === candidate.full[i])
    )) {
      unique.push(candidate);
    }
    if (unique.length >= MAX_CANDIDATE_SEQS) break;
  }
  return unique;
}
function snapCorners(img, box) {
  const tile = (box.x1 - box.x0) / 8;
  const radius = Math.max(2, Math.round(tile / 3));
  let bestDx = 0;
  let bestDy = 0;
  let bestScore = -Infinity;
  const evalAt = (dx, dy) => {
    const score = checkerboardScore(img, box.x0 + dx, box.y0 + dy, box.x1 + dx, box.y1 + dy);
    if (score > bestScore) {
      bestScore = score;
      bestDx = dx;
      bestDy = dy;
    }
  };
  for (let dy = -radius; dy <= radius; dy += 2) {
    for (let dx = -radius; dx <= radius; dx += 2) {
      evalAt(dx, dy);
    }
  }
  const cx = bestDx;
  const cy = bestDy;
  for (let dy = cy - 2; dy <= cy + 2; dy++) {
    for (let dx = cx - 2; dx <= cx + 2; dx++) {
      evalAt(dx, dy);
    }
  }
  return { x0: box.x0 + bestDx, y0: box.y0 + bestDy, x1: box.x1 + bestDx, y1: box.y1 + bestDy };
}
function reconstructSquareBoard(img, good, axis) {
  const tile = median(good.slice(1).map((v, i) => v - good[i]));
  if (!(tile > 0)) return null;
  const gA = Math.round(good[0]);
  const gB = Math.round(good[good.length - 1]);
  if (gB - gA <= 0) return null;
  const pad = Math.round(tile);
  const extents = [[gA, gB]];
  for (let k = 0; k + 7 <= good.length; k++) {
    const e = [Math.round(good[k]) - pad, Math.round(good[k + 6]) + pad];
    if (!extents.some(([a, b]) => Math.abs(a - e[0]) <= 2 && Math.abs(b - e[1]) <= 2)) {
      extents.push(e);
    }
  }
  const limit = axis === "x" ? img.height : img.width;
  let best = null;
  let bestScore = -Infinity;
  for (const [eA, eB] of extents) {
    const span = eB - eA;
    const step = Math.max(2, Math.round(tile / 8));
    for (let start = -span; start <= limit; start += step) {
      const wA = start;
      const wB = start + span;
      const box = axis === "x" ? { x0: eA, y0: wA, x1: eB, y1: wB } : { x0: wA, y0: eA, x1: wB, y1: eB };
      const score = checkerboardScore(img, box.x0, box.y0, box.x1, box.y1);
      if (score > bestScore) {
        bestScore = score;
        best = box;
      }
    }
  }
  return best ? { box: best, score: bestScore } : null;
}
function reconstructFromCandidates(img, candidates, axis) {
  let best = null;
  let bestScore = -Infinity;
  for (const { full } of candidates) {
    const r = reconstructSquareBoard(img, full, axis);
    if (r && r.score > bestScore) {
      bestScore = r.score;
      best = r.box;
    }
  }
  return best;
}
function repairParity(img, box) {
  const score = checkerboardScore(img, box.x0, box.y0, box.x1, box.y1);
  if (score >= 0) return box;
  const tile = Math.round((box.x1 - box.x0) / 8);
  let best = box;
  let bestScore = score;
  const shifts = [
    [tile, 0],
    [-tile, 0],
    [0, tile],
    [0, -tile]
  ];
  for (const [sx, sy] of shifts) {
    const c = { x0: box.x0 + sx, y0: box.y0 + sy, x1: box.x1 + sx, y1: box.y1 + sy };
    const s = checkerboardScore(img, c.x0, c.y0, c.x1, c.y1);
    if (s > bestScore) {
      bestScore = s;
      best = c;
    }
  }
  return best;
}
function boxBlur(img, radius) {
  const { width: w, height: h, data } = img;
  const span = 2 * radius + 1;
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = 0;
    for (let x = -radius; x <= radius; x++) acc += data[row + Math.min(w - 1, Math.max(0, x))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc / span;
      acc += data[row + Math.min(w - 1, x + radius + 1)] - data[row + Math.max(0, x - radius)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let y = -radius; y <= radius; y++) acc += tmp[Math.min(h - 1, Math.max(0, y)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / span;
      acc += tmp[Math.min(h - 1, y + radius + 1) * w + x] - tmp[Math.max(0, y - radius) * w + x];
    }
  }
  return { data: out, width: w, height: h };
}
var BACKGROUND_SAMPLES = [
  [0.16, 0.16],
  [0.84, 0.16],
  [0.16, 0.84],
  [0.84, 0.84]
];
function tileBackground(img, x, y, tw, th, patch) {
  const vals = [];
  for (const [fx, fy] of BACKGROUND_SAMPLES) {
    const cx = Math.round(x + fx * tw);
    const cy = Math.round(y + fy * th);
    let sum = 0;
    let n = 0;
    for (let py = Math.max(0, cy - patch); py <= Math.min(img.height - 1, cy + patch); py++) {
      for (let px = Math.max(0, cx - patch); px <= Math.min(img.width - 1, cx + patch); px++) {
        sum += img.data[py * img.width + px];
        n++;
      }
    }
    if (n) vals.push(sum / n);
  }
  return vals.length < 2 ? null : median(vals);
}
function boardness(img, box) {
  const tw = (box.x1 - box.x0) / 8;
  const th = (box.y1 - box.y0) / 8;
  if (tw < 6 || th < 6) return -1;
  const patch = Math.max(1, Math.round(tw / 10));
  const backgrounds = [];
  const colours = [];
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const bg = tileBackground(img, box.x0 + c * tw, box.y0 + r * th, tw, th, patch);
      if (bg === null) continue;
      backgrounds.push(bg);
      colours.push((r + c) % 2 === 0 ? 1 : -1);
    }
  }
  if (backgrounds.length < 48) return -1;
  const meanBg = backgrounds.reduce((a, b) => a + b, 0) / backgrounds.length;
  const meanCol = colours.reduce((a, b) => a + b, 0) / colours.length;
  let cov = 0;
  let varBg = 0;
  let varCol = 0;
  for (let i = 0; i < backgrounds.length; i++) {
    cov += (backgrounds[i] - meanBg) * (colours[i] - meanCol);
    varBg += (backgrounds[i] - meanBg) ** 2;
    varCol += (colours[i] - meanCol) ** 2;
  }
  return varBg > 0 && varCol > 0 ? cov / Math.sqrt(varBg * varCol) : 0;
}
var BLUR_RADII = [1, 2, 3, 4];
var HALF_RES_ABOVE = 1e3;
var HALF_RES_BLUR_RADII = [0, 1, 2];
var MAX_ASPECT_ERROR = 0.08;
var MIN_BOARDNESS = 0.5;
function sameBox(a, b) {
  return Math.abs(a.x0 - b.x0) <= 1 && Math.abs(a.y0 - b.y0) <= 1 && Math.abs(a.x1 - b.x1) <= 1 && Math.abs(a.y1 - b.y1) <= 1;
}
function halve(img) {
  const w = img.width >> 1;
  const h = img.height >> 1;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const top = 2 * y * img.width;
    const bottom = top + img.width;
    for (let x = 0; x < w; x++) {
      out[y * w + x] = (img.data[top + 2 * x] + img.data[top + 2 * x + 1] + img.data[bottom + 2 * x] + img.data[bottom + 2 * x + 1]) / 4;
    }
  }
  return { data: out, width: w, height: h };
}
function findBlurredBoardCandidates(img, known = []) {
  const found = [];
  const consider = (box) => {
    const w = box.x1 - box.x0;
    const h = box.y1 - box.y0;
    if (w <= 0 || Math.abs(w - h) / w > MAX_ASPECT_ERROR) return;
    if (known.some((k) => sameBox(k, box)) || found.some((f) => sameBox(f, box))) return;
    if (boardness(img, box) < MIN_BOARDNESS) return;
    found.push(box);
  };
  const half = Math.max(img.width, img.height) > HALF_RES_ABOVE;
  const base = half ? halve(img) : img;
  const scale = half ? 2 : 1;
  const up = (b) => ({ x0: b.x0 * scale, y0: b.y0 * scale, x1: b.x1 * scale, y1: b.y1 * scale });
  for (const radius of half ? HALF_RES_BLUR_RADII : BLUR_RADII) {
    const blurred = radius > 0 ? boxBlur(base, radius) : base;
    const box = findChessboardCorners(blurred);
    if (!box) continue;
    consider(up(box));
    consider(up(snapCorners(blurred, box)));
  }
  return found;
}
function findChessboardCorners(img) {
  const gradY = gradientRows(img);
  const gradX = gradientCols(img);
  const houghRows = houghResponse(gradY, img.width, img.height, "rows");
  const houghCols = houghResponse(gradX, img.width, img.height, "cols");
  const candidatesY = rankedPeakSequences(houghRows);
  const candidatesX = rankedPeakSequences(houghCols);
  const linesY = candidatesY[0]?.trimmed ?? null;
  const linesX = candidatesX[0]?.trimmed ?? null;
  if (linesX && !linesY) {
    const r = reconstructFromCandidates(img, candidatesX, "x");
    return r ? repairParity(img, r) : null;
  }
  if (linesY && !linesX) {
    const r = reconstructFromCandidates(img, candidatesY, "y");
    return r ? repairParity(img, r) : null;
  }
  if (!linesX || !linesY) return null;
  const dx = median(linesX.slice(1).map((v, i) => v - linesX[i]));
  const dy = median(linesY.slice(1).map((v, i) => v - linesY[i]));
  const subX = [];
  for (let k = 0; k + 7 <= linesX.length; k++) subX.push(linesX.slice(k, k + 7));
  const subY = [];
  for (let k = 0; k + 7 <= linesY.length; k++) subY.push(linesY.slice(k, k + 7));
  let best = null;
  let bestScore = -Infinity;
  for (const sx of subX) {
    for (const sy of subY) {
      const x0 = Math.round(sx[0] - dx);
      const x1 = Math.round(sx[6] + dx);
      const y0 = Math.round(sy[0] - dy);
      const y1 = Math.round(sy[6] + dy);
      const score = checkerboardScore(img, x0, y0, x1, y1);
      if (score > bestScore) {
        bestScore = score;
        best = { x0, y0, x1, y1 };
      }
    }
  }
  return best ? repairParity(img, best) : null;
}

// vision/fenshot-src/recognize.ts
var CONFIDENCE_FLOOR = 0.7;
var EMPTY_PLACEMENT = "8/8/8/8/8/8/8/8";
function isPlausiblePosition(placement) {
  let white = 0;
  let black = 0;
  for (const ch of placement) {
    if (ch === "K") white++;
    else if (ch === "k") black++;
  }
  return white === 1 && black === 1;
}
var MAX_SCAN_PASSES = 3;
var SETTLED_BOARDNESS = 0.8;
var CONTEST_MARGIN = 0.03;
async function readAll(boxes, classify) {
  const reads = [];
  for (const corners of boxes) reads.push({ result: await classify(corners), corners });
  return reads;
}
function mostConfident(reads) {
  let best = null;
  for (const r of reads) {
    if (!best || r.result.meanConfidence > best.result.meanConfidence) best = r;
  }
  return best;
}
function firstLookBoxes(gray) {
  const corners = findChessboardCorners(gray);
  if (!corners) return [];
  const snapped = snapCorners(gray, corners);
  const same = snapped.x0 === corners.x0 && snapped.y0 === corners.y0 && snapped.x1 === corners.x1 && snapped.y1 === corners.y1;
  return same ? [corners] : [corners, snapped];
}
function toScan(read, reliable) {
  return {
    ...read.result,
    corners: read.corners,
    reliable,
    plausible: isPlausiblePosition(read.result.placement)
  };
}
async function scanOnce(gray, classify) {
  const boxes = firstLookBoxes(gray);
  const reads = await readAll(boxes, classify);
  const first = mostConfident(reads);
  if (first && first.result.minConfidence >= CONFIDENCE_FLOOR && isPlausiblePosition(first.result.placement) && boardness(gray, first.corners) >= SETTLED_BOARDNESS) {
    return toScan(first, true);
  }
  reads.push(...await readAll(findBlurredBoardCandidates(gray, boxes), classify));
  const best = mostConfident(reads);
  if (!best) return null;
  const contested = reads.some(
    (r) => r.result.placement !== best.result.placement && r.result.meanConfidence >= best.result.meanConfidence - CONTEST_MARGIN
  );
  return toScan(best, best.result.minConfidence >= CONFIDENCE_FLOOR && !contested);
}
function maskRegion(gray, box) {
  const data = Float32Array.from(gray.data);
  const x0 = Math.max(0, Math.floor(box.x0));
  const y0 = Math.max(0, Math.floor(box.y0));
  const x1 = Math.min(gray.width, Math.ceil(box.x1));
  const y1 = Math.min(gray.height, Math.ceil(box.y1));
  for (let y = y0; y < y1; y++) {
    data.fill(128, y * gray.width + x0, y * gray.width + x1);
  }
  return { data, width: gray.width, height: gray.height };
}
async function recognizeGray(gray, classify) {
  let working = gray;
  let fallback = null;
  for (let pass = 0; pass < MAX_SCAN_PASSES; pass++) {
    const result = await scanOnce(working, classify);
    if (!result) break;
    if (result.plausible) return result;
    const fallbackIsEmpty = !fallback || fallback.placement === EMPTY_PLACEMENT;
    if (fallbackIsEmpty && (!fallback || result.placement !== EMPTY_PLACEMENT)) {
      fallback = result;
    }
    working = maskRegion(working, result.corners);
  }
  return fallback;
}
export {
  extractTiles,
  probsToPlacement,
  recognizeGray,
  resolveOrientation
};
