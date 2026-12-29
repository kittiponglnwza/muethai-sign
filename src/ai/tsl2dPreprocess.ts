/**
 * Independent Operation 2D Preprocessing Pipeline (Pure X, Y — ZERO Z coordinates).
 *
 * Exact 1:1 parity with `ml/scripts/dual_dataset_pipeline.py` (2D branch):
 *   Input:  rolling buffer of `FrameSnapshotLike`
 *   Output: Float32Array of shape [24, 86] (flattened length = 2064)
 *     - [0..41]  : Left Hand 21 landmarks * 2 (x_torso, y_torso_iso)
 *     - [42..83] : Right Hand 21 landmarks * 2 (x_torso, y_torso_iso)
 *     - [84..85] : [lh_present, rh_present] in {0, 1}
 */
import type { FrameSnapshotLike } from './tsl51Pipeline';

export const TSL2D_SEQ_LEN = 24;
export const TSL2D_FEAT_DIM = 86;

const REST_Y_THRESH = 1.02;
const REST_Y_RANGE = 0.15;
const COORD_CLIP = 4.0;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function build2DInputTensor(
  buffer: readonly FrameSnapshotLike[],
  targetOut?: Float32Array,
): Float32Array {
  const n = buffer.length;
  const out =
    targetOut && targetOut.length === TSL2D_SEQ_LEN * TSL2D_FEAT_DIM
      ? targetOut
      : new Float32Array(TSL2D_SEQ_LEN * TSL2D_FEAT_DIM);

  if (n === 0) {
    out.fill(0);
    return out;
  }

  const hw = buffer[n - 1].hw ?? 0.75;
  const oxList: number[] = [];
  const oyList: number[] = [];
  const widthList: number[] = [];

  for (let t = 0; t < n; t++) {
    const pts = buffer[t].pts;
    const lx = pts[0];
    const ly = pts[1];
    const rx = pts[3];
    const ry = pts[4];
    if (
      Number.isFinite(lx) &&
      Number.isFinite(ly) &&
      Number.isFinite(rx) &&
      Number.isFinite(ry)
    ) {
      oxList.push((lx + rx) / 2);
      oyList.push((ly + ry) / 2);
      widthList.push(Math.hypot(lx - rx, ly - ry));
    }
  }

  const ox = oxList.length > 0 ? median(oxList) : 0.5;
  const oy = oyList.length > 0 ? median(oyList) : 0.5 * hw;
  const scale = Math.max(widthList.length > 0 ? median(widthList) : 0.25, 0.10);

  const normFrames: Float32Array[] = new Array(n);
  const lhPres = new Uint8Array(n);
  const rhPres = new Uint8Array(n);

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    const src = snap.pts;
    const f = new Float32Array(TSL2D_FEAT_DIM);

    // Left Hand [0..41] — strictly X, Y only
    const lhBase = 6 * 3;
    if (snap.lhPresent > 0.5 && Number.isFinite(src[lhBase]) && Number.isFinite(src[lhBase + 1])) {
      lhPres[t] = 1;
      for (let i = 0; i < 21; i++) {
        const hx = src[lhBase + i * 3];
        const hy = src[lhBase + i * 3 + 1];
        const dst = i * 2;
        if (Number.isFinite(hx) && Number.isFinite(hy)) {
          f[dst] = clamp((hx - ox) / scale, -COORD_CLIP, COORD_CLIP);
          f[dst + 1] = clamp((hy - oy) / scale, -COORD_CLIP, COORD_CLIP);
        }
      }
    }

    // Right Hand [42..83] — strictly X, Y only
    const rhBase = 27 * 3;
    if (snap.rhPresent > 0.5 && Number.isFinite(src[rhBase]) && Number.isFinite(src[rhBase + 1])) {
      rhPres[t] = 1;
      for (let i = 0; i < 21; i++) {
        const hx = src[rhBase + i * 3];
        const hy = src[rhBase + i * 3 + 1];
        const dst = 42 + i * 2;
        if (Number.isFinite(hx) && Number.isFinite(hy)) {
          f[dst] = clamp((hx - ox) / scale, -COORD_CLIP, COORD_CLIP);
          f[dst + 1] = clamp((hy - oy) / scale, -COORD_CLIP, COORD_CLIP);
        }
      }
    }

    f[84] = lhPres[t];
    f[85] = rhPres[t];
    normFrames[t] = f;
  }

  // Suppress motionless lap-resting hands
  for (const side of [0, 1] as const) {
    const presArr = side === 0 ? lhPres : rhPres;
    const baseOffset = side === 0 ? 0 : 42;
    const presIdx = side === 0 ? 84 : 85;
    let minY = Infinity;
    let maxY = -Infinity;
    let count = 0;
    for (let t = 0; t < n; t++) {
      if (presArr[t] === 1) {
        const wy = normFrames[t][baseOffset + 1];
        if (wy < minY) minY = wy;
        if (wy > maxY) maxY = wy;
        count++;
      }
    }
    if (count > 0 && minY > REST_Y_THRESH && maxY - minY < REST_Y_RANGE) {
      for (let t = 0; t < n; t++) {
        presArr[t] = 0;
        normFrames[t][presIdx] = 0;
        normFrames[t].fill(0, baseOffset, baseOffset + 42);
      }
    }
  }

  // Active-sign temporal trimming
  let firstActive = -1;
  let lastActive = -1;
  let activeFrames = 0;
  for (let t = 0; t < n; t++) {
    const lhAct = lhPres[t] === 1 && normFrames[t][1] < REST_Y_THRESH;
    const rhAct = rhPres[t] === 1 && normFrames[t][43] < REST_Y_THRESH;
    if (lhAct || rhAct) {
      if (firstActive === -1) firstActive = t;
      lastActive = t;
      activeFrames++;
    }
  }

  let start = 0;
  let end = n;
  if (activeFrames >= 4 && firstActive >= 0 && lastActive >= firstActive) {
    const margin = Math.max(2, Math.round(0.08 * (lastActive - firstActive + 1)));
    start = Math.max(0, firstActive - margin);
    end = Math.min(n, lastActive + margin + 1);
  }

  // Uniform linear resampling to T = 24
  const sliceLen = end - start;
  for (let i = 0; i < TSL2D_SEQ_LEN; i++) {
    const pos = sliceLen > 1 ? (i * (sliceLen - 1)) / (TSL2D_SEQ_LEN - 1) : 0;
    const lo = start + Math.floor(pos);
    const hi = Math.min(lo + 1, end - 1);
    const alpha = pos - Math.floor(pos);
    const fLo = normFrames[lo];
    const fHi = normFrames[hi];
    const base = i * TSL2D_FEAT_DIM;

    for (let d = 0; d < 84; d++) {
      out[base + d] = fLo[d] * (1 - alpha) + fHi[d] * alpha;
    }
    const lhOn = fLo[84] * (1 - alpha) + fHi[84] * alpha >= 0.5 ? 1 : 0;
    const rhOn = fLo[85] * (1 - alpha) + fHi[85] * alpha >= 0.5 ? 1 : 0;
    out[base + 84] = lhOn;
    out[base + 85] = rhOn;
    if (lhOn === 0) out.fill(0, base, base + 42);
    if (rhOn === 0) out.fill(0, base + 42, base + 84);
  }

  return out;
}
