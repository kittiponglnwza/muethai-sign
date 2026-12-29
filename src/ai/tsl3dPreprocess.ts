/**
 * Independent Operation 3D Preprocessing Pipeline (RGB-Estimated X, Y, Z + Depth Gating).
 *
 * Exact 1:1 parity with `ml/scripts/dual_dataset_pipeline.py` (3D branch):
 *   Input:  rolling buffer of `FrameSnapshotLike`
 *   Output: Float32Array of shape [24, 130] (flattened length = 3120)
 *     - [0..62]    : Left Hand 21 landmarks * 3 (x_torso, y_torso_iso, z_norm)
 *     - [63..125]  : Right Hand 21 landmarks * 3 (x_torso, y_torso_iso, z_norm)
 *     - [126..127] : [lh_present, rh_present] in {0, 1}
 *     - [128..129] : [lh_z_valid, rh_z_valid] in {0, 1}
 *
 * NOTE: RGB-derived Z from MediaPipe is monocular estimated relative depth anchored
 * at the wrist (z0 = 0), NOT true LiDAR/RGB-D sensor depth.
 */
import type { FrameSnapshotLike } from './tsl51Pipeline';

export const TSL3D_SEQ_LEN = 24;
export const TSL3D_FEAT_DIM = 130;

export type DepthNormStrategy = 'shoulder_z' | 'palm_z' | 'robust_palm_z';

export interface DepthQualityStats {
  zValidRatio: number;
  lhZValidRatio: number;
  rhZValidRatio: number;
  isDepthReliable: boolean;
}

const REST_Y_THRESH = 1.02;
const REST_Y_RANGE = 0.15;
const COORD_CLIP = 4.0;
const PALM_Z_CLIP = 3.5;
const Z_MIN_STD_VALID = 0.0001;
const Z_MAX_ABS_VALID_RATIO = 3.5;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

function median3(a: number, b: number, c: number): number {
  if (a > b) {
    if (b > c) return b;
    return a > c ? c : a;
  }
  if (a > c) return a;
  return b > c ? c : b;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function stdNonWrist(zRel: Float32Array): number {
  let sum = 0;
  for (let i = 1; i < 21; i++) sum += zRel[i];
  const mean = sum / 20;
  let sq = 0;
  for (let i = 1; i < 21; i++) {
    const d = zRel[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / 20);
}

/**
 * Inspects a rolling frame buffer to measure whether monocular RGB Z estimates
 * are non-degenerate and reliable (used by Auto Mode and 3D telemetry).
 */
export function computeDepthQualityStats(
  buffer: readonly FrameSnapshotLike[],
): DepthQualityStats {
  const n = buffer.length;
  if (n === 0) {
    return { zValidRatio: 0, lhZValidRatio: 0, rhZValidRatio: 0, isDepthReliable: false };
  }

  const widthList: number[] = [];
  for (let t = 0; t < n; t++) {
    const pts = buffer[t].pts;
    if (
      Number.isFinite(pts[0]) &&
      Number.isFinite(pts[1]) &&
      Number.isFinite(pts[3]) &&
      Number.isFinite(pts[4])
    ) {
      widthList.push(Math.hypot(pts[0] - pts[3], pts[1] - pts[4]));
    }
  }
  const shScale = Math.max(widthList.length > 0 ? median(widthList) : 0.25, 0.10);

  let lhPresent = 0;
  let rhPresent = 0;
  let lhValid = 0;
  let rhValid = 0;
  const zRelTmp = new Float32Array(21);

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    const pts = snap.pts;

    for (const side of [0, 1] as const) {
      const pres = side === 0 ? snap.lhPresent : snap.rhPresent;
      const base = side === 0 ? 6 * 3 : 27 * 3;
      if (pres <= 0.5 || !Number.isFinite(pts[base]) || !Number.isFinite(pts[base + 1])) continue;
      if (side === 0) lhPresent++;
      else rhPresent++;

      let allFin = true;
      const z0 = pts[base + 2];
      let maxAbsRatio = 0;
      for (let i = 0; i < 21; i++) {
        const x = pts[base + i * 3];
        const y = pts[base + i * 3 + 1];
        const z = pts[base + i * 3 + 2];
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
          allFin = false;
          break;
        }
        const zr = z - z0;
        zRelTmp[i] = zr;
        const ratio = Math.abs(zr / shScale);
        if (ratio > maxAbsRatio) maxAbsRatio = ratio;
      }
      if (allFin && stdNonWrist(zRelTmp) >= Z_MIN_STD_VALID && maxAbsRatio <= Z_MAX_ABS_VALID_RATIO) {
        if (side === 0) lhValid++;
        else rhValid++;
      }
    }
  }

  const totalPres = lhPresent + rhPresent;
  const totalValid = lhValid + rhValid;
  const lhZValidRatio = lhPresent > 0 ? lhValid / lhPresent : 0;
  const rhZValidRatio = rhPresent > 0 ? rhValid / rhPresent : 0;
  const zValidRatio = totalPres > 0 ? totalValid / totalPres : 0;
  return {
    zValidRatio,
    lhZValidRatio,
    rhZValidRatio,
    isDepthReliable: totalPres > 0 && zValidRatio >= 0.80,
  };
}

export function build3DInputTensor(
  buffer: readonly FrameSnapshotLike[],
  normStrategy: DepthNormStrategy = 'robust_palm_z',
  targetOut?: Float32Array,
): Float32Array {
  const n = buffer.length;
  const out =
    targetOut && targetOut.length === TSL3D_SEQ_LEN * TSL3D_FEAT_DIM
      ? targetOut
      : new Float32Array(TSL3D_SEQ_LEN * TSL3D_FEAT_DIM);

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
  const shScale = Math.max(widthList.length > 0 ? median(widthList) : 0.25, 0.10);

  const lhPres = new Uint8Array(n);
  const rhPres = new Uint8Array(n);
  const lhZValid = new Uint8Array(n);
  const rhZValid = new Uint8Array(n);

  const lhXY: Float32Array[] = new Array(n);
  const rhXY: Float32Array[] = new Array(n);
  const lhZ: Float32Array[] = new Array(n);
  const rhZ: Float32Array[] = new Array(n);
  const zRelTmp = new Float32Array(21);
  const zClip = normStrategy === 'shoulder_z' ? COORD_CLIP : PALM_Z_CLIP;

  for (let t = 0; t < n; t++) {
    const snap = buffer[t];
    const src = snap.pts;

    const lxy = new Float32Array(42);
    const rxy = new Float32Array(42);
    const lz = new Float32Array(21);
    const rz = new Float32Array(21);

    for (const side of [0, 1] as const) {
      const presFlag = side === 0 ? snap.lhPresent : snap.rhPresent;
      const base = side === 0 ? 6 * 3 : 27 * 3;
      const dstXY = side === 0 ? lxy : rxy;
      const dstZ = side === 0 ? lz : rz;
      const presArr = side === 0 ? lhPres : rhPres;
      const zValArr = side === 0 ? lhZValid : rhZValid;

      if (presFlag > 0.5 && Number.isFinite(src[base]) && Number.isFinite(src[base + 1])) {
        presArr[t] = 1;
        let allFin = true;
        const z0 = src[base + 2];
        let maxAbsShRatio = 0;

        for (let i = 0; i < 21; i++) {
          const hx = src[base + i * 3];
          const hy = src[base + i * 3 + 1];
          const hz = src[base + i * 3 + 2];
          if (Number.isFinite(hx) && Number.isFinite(hy)) {
            dstXY[i * 2] = clamp((hx - ox) / shScale, -COORD_CLIP, COORD_CLIP);
            dstXY[i * 2 + 1] = clamp((hy - oy) / shScale, -COORD_CLIP, COORD_CLIP);
          } else {
            allFin = false;
          }
          if (Number.isFinite(hz) && Number.isFinite(z0)) {
            const zr = hz - z0;
            zRelTmp[i] = zr;
            const r = Math.abs(zr / shScale);
            if (r > maxAbsShRatio) maxAbsShRatio = r;
          } else {
            allFin = false;
          }
        }

        if (allFin && stdNonWrist(zRelTmp) >= Z_MIN_STD_VALID && maxAbsShRatio <= Z_MAX_ABS_VALID_RATIO) {
          zValArr[t] = 1;
          let zDenom = shScale;
          if (normStrategy !== 'shoulder_z') {
            const x0 = src[base];
            const y0 = src[base + 1];
            const d5 = Math.hypot(src[base + 5 * 3] - x0, src[base + 5 * 3 + 1] - y0);
            const d9 = Math.hypot(src[base + 9 * 3] - x0, src[base + 9 * 3 + 1] - y0);
            const d17 = Math.hypot(src[base + 17 * 3] - x0, src[base + 17 * 3 + 1] - y0);
            zDenom = Math.max((d5 + d9 + d17) / 3.0, 0.02);
          }
          for (let i = 0; i < 21; i++) {
            dstZ[i] = clamp(zRelTmp[i] / zDenom, -zClip, zClip);
          }
        }
      }
    }

    lhXY[t] = lxy;
    rhXY[t] = rxy;
    lhZ[t] = lz;
    rhZ[t] = rz;
  }

  // Optional 3-frame temporal median filter on Z for `robust_palm_z`
  if (normStrategy === 'robust_palm_z' && n >= 3) {
    for (const [zArr, zVal] of [
      [lhZ, lhZValid],
      [rhZ, rhZValid],
    ] as const) {
      const filtered: Float32Array[] = new Array(n);
      for (let t = 0; t < n; t++) {
        const cur = new Float32Array(zArr[t]);
        if (zVal[t] === 1) {
          const t0 = Math.max(0, t - 1);
          const t2 = Math.min(n - 1, t + 1);
          if (zVal[t0] === 1 && zVal[t2] === 1) {
            for (let i = 0; i < 21; i++) {
              cur[i] = clamp(median3(zArr[t0][i], zArr[t][i], zArr[t2][i]), -PALM_Z_CLIP, PALM_Z_CLIP);
            }
          }
        }
        filtered[t] = cur;
      }
      for (let t = 0; t < n; t++) zArr[t] = filtered[t];
    }
  }

  // Suppress motionless lap-resting hands identically to 2D
  for (const side of [0, 1] as const) {
    const presArr = side === 0 ? lhPres : rhPres;
    const zValArr = side === 0 ? lhZValid : rhZValid;
    const xyArr = side === 0 ? lhXY : rhXY;
    const zArr = side === 0 ? lhZ : rhZ;
    let minY = Infinity;
    let maxY = -Infinity;
    let count = 0;
    for (let t = 0; t < n; t++) {
      if (presArr[t] === 1) {
        const wy = xyArr[t][1];
        if (wy < minY) minY = wy;
        if (wy > maxY) maxY = wy;
        count++;
      }
    }
    if (count > 0 && minY > REST_Y_THRESH && maxY - minY < REST_Y_RANGE) {
      for (let t = 0; t < n; t++) {
        presArr[t] = 0;
        zValArr[t] = 0;
        xyArr[t].fill(0);
        zArr[t].fill(0);
      }
    }
  }

  // Active-sign temporal trimming
  let firstActive = -1;
  let lastActive = -1;
  let activeFrames = 0;
  for (let t = 0; t < n; t++) {
    const lhAct = lhPres[t] === 1 && lhXY[t][1] < REST_Y_THRESH;
    const rhAct = rhPres[t] === 1 && rhXY[t][1] < REST_Y_THRESH;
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

  // Assemble per-frame 130-dim vectors in [start..end)
  const sliceLen = end - start;
  const normFrames: Float32Array[] = new Array(sliceLen);
  for (let k = 0; k < sliceLen; k++) {
    const t = start + k;
    const f = new Float32Array(TSL3D_FEAT_DIM);
    for (let i = 0; i < 21; i++) {
      f[i * 3] = lhXY[t][i * 2];
      f[i * 3 + 1] = lhXY[t][i * 2 + 1];
      f[i * 3 + 2] = lhZ[t][i];
      f[63 + i * 3] = rhXY[t][i * 2];
      f[63 + i * 3 + 1] = rhXY[t][i * 2 + 1];
      f[63 + i * 3 + 2] = rhZ[t][i];
    }
    f[126] = lhPres[t];
    f[127] = rhPres[t];
    f[128] = lhZValid[t];
    f[129] = rhZValid[t];
    normFrames[k] = f;
  }

  // Uniform linear resampling to T = 24
  for (let i = 0; i < TSL3D_SEQ_LEN; i++) {
    const pos = sliceLen > 1 ? (i * (sliceLen - 1)) / (TSL3D_SEQ_LEN - 1) : 0;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, sliceLen - 1);
    const alpha = pos - lo;
    const fLo = normFrames[lo];
    const fHi = normFrames[hi];
    const base = i * TSL3D_FEAT_DIM;

    for (let d = 0; d < 126; d++) {
      out[base + d] = fLo[d] * (1 - alpha) + fHi[d] * alpha;
    }
    const lhOn = fLo[126] * (1 - alpha) + fHi[126] * alpha >= 0.5 ? 1 : 0;
    const rhOn = fLo[127] * (1 - alpha) + fHi[127] * alpha >= 0.5 ? 1 : 0;
    const lhZv = lhOn === 1 && fLo[128] * (1 - alpha) + fHi[128] * alpha >= 0.5 ? 1 : 0;
    const rhZv = rhOn === 1 && fLo[129] * (1 - alpha) + fHi[129] * alpha >= 0.5 ? 1 : 0;

    out[base + 126] = lhOn;
    out[base + 127] = rhOn;
    out[base + 128] = lhZv;
    out[base + 129] = rhZv;

    if (lhOn === 0) out.fill(0, base, base + 63);
    if (rhOn === 0) out.fill(0, base + 63, base + 126);
    if (lhZv === 0) {
      for (let j = 0; j < 21; j++) out[base + j * 3 + 2] = 0;
    }
    if (rhZv === 0) {
      for (let j = 0; j < 21; j++) out[base + 63 + j * 3 + 2] = 0;
    }
  }

  return out;
}
