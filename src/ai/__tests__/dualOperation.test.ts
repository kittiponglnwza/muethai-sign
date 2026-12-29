import { describe, expect, it } from 'vitest';
import type { Point3D } from '../../engine';
import type { TrackingFrame } from '../../vision/handTracker';
import { extractRawSnapshot, RawFrameSnapshot } from '../tsl51Onnx';
import { build2DInputTensor, TSL2D_FEAT_DIM, TSL2D_SEQ_LEN } from '../tsl2dPreprocess';
import {
  build3DInputTensor,
  computeDepthQualityStats,
  TSL3D_FEAT_DIM,
  TSL3D_SEQ_LEN,
} from '../tsl3dPreprocess';
import {
  DualOperationRecognizer,
  ParallelComparisonResult,
} from '../dualOperationRecognizer';

function makePose(aspectRatio = 4 / 3): Point3D[] {
  const hw = 1 / aspectRatio;
  const pose: Point3D[] = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, z: -0.2 }));
  pose[11] = { x: 0.625, y: 0.35 / hw, z: -0.2 };
  pose[12] = { x: 0.375, y: 0.35 / hw, z: -0.2 };
  pose[13] = { x: 0.66, y: 0.55 / hw, z: -0.2 };
  pose[14] = { x: 0.34, y: 0.55 / hw, z: -0.2 };
  pose[15] = { x: 0.65, y: 0.72 / hw, z: -0.2 };
  pose[16] = { x: 0.35, y: 0.48 / hw, z: -0.2 };
  return pose;
}

function makeHand(
  wristX: number,
  wristYIso: number,
  aspectRatio = 4 / 3,
  tipZOffset = -0.045,
): Point3D[] {
  const hw = 1 / aspectRatio;
  return Array.from({ length: 21 }, (_, i) => ({
    x: wristX + ((i % 5) - 2) * 0.008,
    y: (wristYIso - Math.floor(i / 4) * 0.014 - (i % 4) * 0.004) / hw,
    z: i === 0 ? 0.0 : tipZOffset * (i / 20),
  }));
}

function makeSnapshots(
  count = 16,
  w = 640,
  h = 480,
  tipZOffset = -0.045,
): RawFrameSnapshot[] {
  const ar = w / h;
  const out: RawFrameSnapshot[] = [];
  for (let t = 0; t < count; t++) {
    const frame: TrackingFrame = {
      pose: makePose(ar),
      hands: [
        {
          handedness: 'Right',
          landmarks: makeHand(0.42 + t * 0.005, 0.38 - t * 0.003, ar, tipZOffset),
          score: 0.96,
        },
      ],
    };
    out.push(extractRawSnapshot(frame, t * 40, w, h));
  }
  return out;
}

describe('Operation 2D Independent Preprocessing (build2DInputTensor)', () => {
  it('produces exact [24, 86] tensor with zero dependence on Z coordinates and aspect-ratio invariance', () => {
    const s1 = makeSnapshots(16, 640, 480, -0.045);
    const s2 = makeSnapshots(16, 640, 480, 0.95); // radically different Z
    const s3 = makeSnapshots(16, 1280, 720, -0.045); // 16:9 aspect ratio

    const t1 = build2DInputTensor(s1);
    const t2 = build2DInputTensor(s2);
    const t3 = build2DInputTensor(s3);

    expect(t1.length).toBe(TSL2D_SEQ_LEN * TSL2D_FEAT_DIM);
    for (let i = 0; i < t1.length; i++) {
      expect(Number.isFinite(t1[i])).toBe(true);
      expect(t1[i]).toBe(t2[i]); // bit-identical regardless of Z
      expect(t1[i]).toBeCloseTo(t3[i], 4); // aspect-ratio invariant
    }
  });
});

describe('Operation 3D Independent Preprocessing (build3DInputTensor & DepthQuality)', () => {
  it('produces [24, 130] tensor with exact XY parity vs 2D and valid depth flags', () => {
    const snaps = makeSnapshots(16, 640, 480, -0.05);
    const t2d = build2DInputTensor(snaps);
    const t3d = build3DInputTensor(snaps, 'robust_palm_z');

    expect(t3d.length).toBe(TSL3D_SEQ_LEN * TSL3D_FEAT_DIM);
    const quality = computeDepthQualityStats(snaps);
    expect(quality.isDepthReliable).toBe(true);
    expect(quality.rhZValidRatio).toBe(1);

    for (let f = 0; f < 24; f++) {
      const b2 = f * TSL2D_FEAT_DIM;
      const b3 = f * TSL3D_FEAT_DIM;
      // Exact XY parity for right hand (21 joints)
      for (let j = 0; j < 21; j++) {
        expect(t3d[b3 + 63 + j * 3]).toBeCloseTo(t2d[b2 + 42 + j * 2], 5);
        expect(t3d[b3 + 63 + j * 3 + 1]).toBeCloseTo(t2d[b2 + 42 + j * 2 + 1], 5);
      }
      // Wrist z0 === 0 and non-wrist Z non-zero
      expect(t3d[b3 + 63 + 2]).toBe(0);
      expect(t3d[b3 + 127]).toBe(1); // rh_present
      expect(t3d[b3 + 129]).toBe(1); // rh_z_valid
    }
  });

  it('flags flat/missing RGB depth (z=0) as unreliable and zeroes Z channels cleanly', () => {
    const flatSnaps = makeSnapshots(16, 640, 480, 0.0);
    const quality = computeDepthQualityStats(flatSnaps);
    expect(quality.isDepthReliable).toBe(false);
    expect(quality.zValidRatio).toBe(0);

    const t3d = build3DInputTensor(flatSnaps, 'robust_palm_z');
    for (let f = 0; f < 24; f++) {
      const b3 = f * TSL3D_FEAT_DIM;
      expect(t3d[b3 + 128]).toBe(0);
      expect(t3d[b3 + 129]).toBe(0);
      for (let j = 0; j < 21; j++) {
        expect(t3d[b3 + 63 + j * 3 + 2]).toBe(0);
      }
    }
  });

  it('suppresses single-frame Z depth spike in robust_palm_z via 3-frame temporal median', () => {
    const snaps = makeSnapshots(16, 640, 480, -0.045);
    // Inject a single-frame depth spike at frame 8 on right index tip (landmark 8)
    snaps[8].pts[27 * 3 + 8 * 3 + 2] = -0.35;

    const rawPalm = build3DInputTensor(snaps, 'palm_z');
    const robustPalm = build3DInputTensor(snaps, 'robust_palm_z');

    let maxAbsRaw = 0;
    let maxAbsRobust = 0;
    for (let f = 0; f < 24; f++) {
      const b3 = f * TSL3D_FEAT_DIM;
      maxAbsRaw = Math.max(maxAbsRaw, Math.abs(rawPalm[b3 + 63 + 8 * 3 + 2]));
      maxAbsRobust = Math.max(maxAbsRobust, Math.abs(robustPalm[b3 + 63 + 8 * 3 + 2]));
    }
    expect(maxAbsRobust).toBeLessThan(maxAbsRaw);
  });
});

describe('DualOperationRecognizer real ONNX models (2D, 3D, Legacy-167, Low-Memory, Parallel Compare)', () => {
  async function createLocalDual(
    initialMode: '2d' | '3d' | 'auto' | 'legacy-167',
    extra: {
      lowMemoryDevice?: boolean;
      fail3d?: boolean;
      onParallelCompare?: (r: ParallelComparisonResult) => void;
    } = {},
  ) {
    const fs = await import('node:fs/promises');
    const path = await import('node:path');
    const { pathToFileURL } = await import('node:url');
    const root = process.cwd();
    const wasmDirUrl = pathToFileURL(
      path.join(root, 'node_modules/onnxruntime-web/dist/'),
    ).href;

    const readJson = async (rel: string) =>
      JSON.parse(await fs.readFile(path.join(root, rel), 'utf8'));
    const readBytes = async (rel: string) =>
      new Uint8Array(await fs.readFile(path.join(root, rel)));

    return new DualOperationRecognizer(1500, undefined, {
      initialMode,
      lowMemoryDevice: extra.lowMemoryDevice ?? false,
      wasmPaths: wasmDirUrl,
      onParallelCompare: extra.onParallelCompare,
      endpoints: {
        '2d': {
          loadModelBytes: () => readBytes('public/models/muethai_2d_v1.onnx'),
          loadLabels: () => readJson('public/models/label_map_dual_52.json'),
          loadMeta: () => readJson('public/models/muethai_2d_v1_meta.json'),
        },
        '3d': {
          loadModelBytes: async () => {
            if (extra.fail3d) throw new Error('Simulated 3D model load failure');
            return readBytes('public/models/muethai_3d_v1.onnx');
          },
          loadLabels: () => readJson('public/models/label_map_dual_52.json'),
          loadMeta: () => readJson('public/models/muethai_3d_v1_meta.json'),
        },
        'legacy-167': {
          loadModelBytes: () => readBytes('public/models/tsl51_model.onnx'),
          loadLabels: () => readJson('public/models/label_map.json'),
        },
      },
    });
  }

  function pushSyntheticFrames(rec: DualOperationRecognizer, zOffset = -0.045) {
    for (let t = 0; t < 16; t++) {
      const frame: TrackingFrame = {
        pose: makePose(4 / 3),
        hands: [
          {
            handedness: 'Right',
            landmarks: makeHand(0.42 + t * 0.008, 0.40 - t * 0.005, 4 / 3, zOffset),
            score: 0.96,
          },
        ],
      };
      rec.pushFrame(frame, t * 50, 640, 480);
    }
  }

  it('loads and runs Operation 2D, Operation 3D, and Legacy 167 independently with single-session unloading on low-memory devices', async () => {
    const rec = await createLocalDual('2d', { lowMemoryDevice: true });
    expect(await rec.init()).toBe(true);
    expect(rec.getActiveOperation()).toBe('2d');
    expect(rec.getCapabilities().inputShape).toEqual([1, 24, 86]);
    expect(rec.getCapabilities().totalClasses).toBe(52);
    expect(rec.getLoadedOperations()).toEqual(['2d']);

    pushSyntheticFrames(rec, -0.045);
    const pred2d = await rec.predictLatest(800);
    expect(pred2d).not.toBeNull();
    expect(pred2d!.operationUsed).toBe('2d');
    expect(Number.isFinite(pred2d!.confidence)).toBe(true);

    // Switch to 3D Mode -> must unload 2D on lowMemoryDevice
    expect(await rec.setMode('3d')).toBe(true);
    expect(rec.getActiveOperation()).toBe('3d');
    expect(rec.getCapabilities().inputShape).toEqual([1, 24, 130]);
    expect(rec.getLoadedOperations()).toEqual(['3d']);

    pushSyntheticFrames(rec, -0.045);
    const pred3d = await rec.predictLatest(800);
    expect(pred3d).not.toBeNull();
    expect(pred3d!.operationUsed).toBe('3d');
    expect(pred3d!.depthValidRatio).toBe(1);

    // Also confirm 3D runs cleanly with flat/missing Z (z=0)
    rec.clear();
    pushSyntheticFrames(rec, 0.0);
    const pred3dFlat = await rec.predictLatest(800);
    expect(pred3dFlat).not.toBeNull();
    expect(pred3dFlat!.depthValidRatio).toBe(0);
    expect(Number.isFinite(pred3dFlat!.confidence)).toBe(true);

    // Switch to Legacy 167 Mode -> confirms old production model is preserved & restorable
    expect(await rec.setMode('legacy-167')).toBe(true);
    expect(rec.getActiveOperation()).toBe('legacy-167');
    expect(rec.getCapabilities().inputShape).toEqual([1, 24, 128]);
    expect(rec.getCapabilities().totalClasses).toBe(167);
    expect(rec.getLoadedOperations()).toEqual(['legacy-167']);

    pushSyntheticFrames(rec, -0.045);
    const predLegacy = await rec.predictLatest(800);
    expect(predLegacy).not.toBeNull();
    expect(predLegacy!.operationUsed).toBe('legacy-167');

    await rec.dispose();
  });

  it('gracefully falls back from 3D to 2D if 3D model fails to load', async () => {
    const rec = await createLocalDual('3d', { fail3d: true });
    expect(await rec.init()).toBe(true);
    expect(rec.getActiveOperation()).toBe('2d');
    expect(rec.getOperationError('3d')).toContain('Simulated 3D model load failure');
    await rec.dispose();
  });

  it('executes experimental non-blocking Parallel Comparison Mode on the same snapshot', async () => {
    let comparison: ParallelComparisonResult | null = null;
    const rec = await createLocalDual('2d', {
      onParallelCompare: (r) => {
        comparison = r;
      },
    });
    expect(await rec.init()).toBe(true);
    const enableRes = await rec.setParallelCompareEnabled(true);
    expect(enableRes.ok).toBe(true);

    pushSyntheticFrames(rec, -0.05);
    const pred = await rec.predictLatest(800);
    expect(pred).not.toBeNull();

    // Wait briefly for the non-blocking background comparison pass to finish
    for (let i = 0; i < 40 && !comparison; i++) {
      await new Promise((r) => setTimeout(r, 25));
    }
    expect(comparison).not.toBeNull();
    expect(comparison!.op2d.operation).toBe('2d');
    expect(comparison!.op3d.operation).toBe('3d');
    expect(typeof comparison!.agree).toBe('boolean');
    expect(comparison!.depthValidRatio).toBe(1);

    await rec.dispose();
  });

  it('Auto Mode routes to 3D when RGB depth is reliable and falls back to 2D on flat depth or low-memory devices', async () => {
    const rec = await createLocalDual('auto', { lowMemoryDevice: false });
    expect(await rec.init()).toBe(true);
    expect(rec.getActiveOperation()).toBe('3d');

    // Reliable RGB depth -> stays on 3D
    pushSyntheticFrames(rec, -0.045);
    const pred3d = await rec.predictLatest(800);
    expect(pred3d).not.toBeNull();
    expect(pred3d!.operationUsed).toBe('3d');

    // Flat/missing depth (z=0) -> dynamically falls back to 2D
    rec.clear();
    pushSyntheticFrames(rec, 0.0);
    const predFallback2d = await rec.predictLatest(1600);
    expect(predFallback2d).not.toBeNull();
    expect(predFallback2d!.operationUsed).toBe('2d');
    expect(rec.getActiveOperation()).toBe('2d');

    await rec.dispose();

    // Low-memory / iPad device -> prefers lighter 2D in Auto Mode
    const lowMemRec = await createLocalDual('auto', { lowMemoryDevice: true });
    expect(await lowMemRec.init()).toBe(true);
    expect(lowMemRec.getActiveOperation()).toBe('2d');
    await lowMemRec.dispose();
  });
});
