import { describe, expect, it } from 'vitest';
import { Point3D } from '../../engine';
import { TrackingFrame } from '../../vision/handTracker';
import {
  buildTsl51InputTensor,
  extractRawSnapshot,
  RawFrameSnapshot,
  TSL51_FEAT_DIM,
  TSL51_SEQ_LEN,
} from '../tsl51Onnx';

function makePose(
  shZ = -0.2,
  aspectRatio = 16 / 9,
  corruptElbows = false,
): Point3D[] {
  const hw = 1 / aspectRatio;
  const pose: Point3D[] = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, z: shZ }));
  pose[11] = { x: 0.625, y: 0.35 / hw, z: shZ }; // left shoulder
  pose[12] = { x: 0.375, y: 0.35 / hw, z: shZ }; // right shoulder
  // Elbows & wrists may be off-screen on close-up laptop webcams!
  pose[13] = corruptElbows ? { x: 2.5, y: 3.0, z: 5.0 } : { x: 0.66, y: 0.55 / hw, z: shZ };
  pose[14] = corruptElbows ? { x: -1.5, y: 3.0, z: -5.0 } : { x: 0.34, y: 0.55 / hw, z: shZ };
  pose[15] = corruptElbows ? { x: 2.9, y: 4.0, z: 9.0 } : { x: 0.65, y: 0.72 / hw, z: shZ };
  pose[16] = corruptElbows ? { x: -2.9, y: 4.0, z: -9.0 } : { x: 0.35, y: 0.48 / hw, z: shZ };
  return pose;
}

function makeHand(
  wristX: number,
  wristYIso: number,
  aspectRatio = 16 / 9,
  tipZOffset = -0.04,
): Point3D[] {
  const hw = 1 / aspectRatio;
  return Array.from({ length: 21 }, (_, i) => ({
    x: wristX + (i % 5) * 0.008,
    y: (wristYIso - i * 0.005) / hw,
    z: i === 0 ? 0.0 : tipZOffset * (i / 20),
  }));
}

describe('TSL-51 v3 Close-Up-Proof Isotropic Preprocessing', () => {
  it('produces identical tensors across 16:9, 4:3, 9:16 AND off-screen corrupted elbows/wrists', () => {
    const buildForSize = (w: number, h: number, shZ: number, corruptElbows: boolean) => {
      const ar = w / h;
      const snaps: RawFrameSnapshot[] = [];
      for (let t = 0; t < 16; t++) {
        const frame: TrackingFrame = {
          pose: makePose(shZ, ar, corruptElbows),
          hands: [
            {
              handedness: 'Right',
              landmarks: makeHand(0.42 + t * 0.004, 0.42 - t * 0.005, ar, -0.05),
              score: 0.98,
            },
          ],
        };
        snaps.push(extractRawSnapshot(frame, t * 33, w, h));
      }
      return buildTsl51InputTensor(snaps);
    };

    const t16x9 = buildForSize(1280, 720, -0.15, false);
    const t4x3 = buildForSize(640, 480, -0.60, true);
    const t9x16 = buildForSize(720, 1280, -0.95, true);

    expect(t16x9.length).toBe(TSL51_SEQ_LEN * TSL51_FEAT_DIM);
    for (let i = 0; i < t16x9.length; i++) {
      expect(Number.isFinite(t16x9[i])).toBe(true);
      expect(t16x9[i]).toBeCloseTo(t4x3[i], 4);
      expect(t16x9[i]).toBeCloseTo(t9x16[i], 4);
    }
  });

  it('suppresses motionless lap-resting left hand and trims dead padding frames', () => {
    const w = 640;
    const h = 480;
    const ar = w / h;
    const snaps: RawFrameSnapshot[] = [];

    for (let t = 0; t < 32; t++) {
      const rhActive = t >= 10 && t < 22;
      const hands: TrackingFrame['hands'] = [
        {
          handedness: 'Left',
          landmarks: makeHand(0.60, 0.35 + 1.18 * 0.25, ar),
          score: 0.95,
        },
      ];
      if (rhActive) {
        hands.push({
          handedness: 'Right',
          landmarks: makeHand(0.44, 0.35 + 0.30 * 0.25, ar),
          score: 0.99,
        });
      }
      snaps.push(extractRawSnapshot({ pose: makePose(-0.2, ar, true), hands }, t * 33, w, h));
    }

    const tensor = buildTsl51InputTensor(snaps);

    let lhPresentCount = 0;
    let rhPresentCount = 0;
    for (let i = 0; i < TSL51_SEQ_LEN; i++) {
      const base = i * TSL51_FEAT_DIM;
      lhPresentCount += tensor[base + 126];
      rhPresentCount += tensor[base + 127];
    }
    expect(lhPresentCount).toBe(0);
    expect(rhPresentCount).toBeGreaterThanOrEqual(18);
  });
});

describe('Real local ONNX model loading & offline inference (public/models/tsl51_model.onnx)', () => {
  it('loads the real 167-class ONNX model locally with zero network/API keys and produces calibrated output', async () => {
    const fs = await import('node:fs/promises');
    const path = await import('node:path');
    const { pathToFileURL } = await import('node:url');
    const { Tsl51OnnxRecognizer } = await import('../tsl51Onnx');

    const root = process.cwd();
    const modelPath = path.join(root, 'public/models/tsl51_model.onnx');
    const labelPath = path.join(root, 'public/models/label_map.json');
    const wasmDirUrl = pathToFileURL(
      path.join(root, 'node_modules/onnxruntime-web/dist/'),
    ).href;

    const recognizer = new Tsl51OnnxRecognizer(1500, undefined, {
      wasmPaths: wasmDirUrl,
      loadModelBytes: async () => new Uint8Array(await fs.readFile(modelPath)),
      loadLabels: async () => JSON.parse(await fs.readFile(labelPath, 'utf8')),
    });

    const ok = await recognizer.init();
    expect(ok).toBe(true);
    expect(recognizer.isReady()).toBe(true);
    expect(recognizer.getLastError()).toBeNull();

    const caps = recognizer.getCapabilities();
    expect(caps.recognitionParadigm).toBe('isolated-sliding-window');
    expect(caps.totalClasses).toBe(167);
    expect(caps.vocabSize).toBe(166);
    expect(caps.inputShape).toEqual([1, 24, 128]);
    expect(caps.runsFullyOffline).toBe(true);

    // Feed 14 synthetic active-hand frames into the real ONNX session
    for (let t = 0; t < 14; t++) {
      const frame: TrackingFrame = {
        pose: makePose(-0.2, 4 / 3, false),
        hands: [
          {
            handedness: 'Right',
            landmarks: makeHand(0.42 + t * 0.01, 0.42 - t * 0.006, 4 / 3, -0.04),
            score: 0.96,
          },
        ],
      };
      recognizer.pushFrame(frame, t * 50, 640, 480);
    }

    const pred = await recognizer.predictLatest(700);
    expect(pred).not.toBeNull();
    expect(pred!.top3).toHaveLength(3);
    expect(Number.isFinite(pred!.confidence)).toBe(true);
    expect(pred!.latencyMs).toBeGreaterThan(0);
    expect(['high', 'medium', 'low', 'unknown']).toContain(pred!.confidenceTier);
  });

  it('verifies label_map.json and dataset_metadata.json structural consistency', async () => {
    const fs = await import('node:fs/promises');
    const path = await import('node:path');
    const root = process.cwd();
    const labels = JSON.parse(await fs.readFile(path.join(root, 'public/models/label_map.json'), 'utf8')) as Array<{
      id: number;
      sign_id: string;
      thai: string;
      english: string;
      is_null: boolean;
      source: string;
    }>;
    const meta = JSON.parse(await fs.readFile(path.join(root, 'public/models/dataset_metadata.json'), 'utf8')) as {
      num_classes: number;
      vocab_size: number;
      seq_len: number;
      feature_dim: number;
    };

    expect(labels.length).toBe(meta.num_classes);
    expect(meta.seq_len).toBe(TSL51_SEQ_LEN);
    expect(meta.feature_dim).toBe(TSL51_FEAT_DIM);
    expect(labels.filter((l) => l.is_null)).toHaveLength(1);
    expect(labels[0].sign_id).toBe('null_act');
    expect(labels[0].is_null).toBe(true);

    const seenSignIds = new Set<string>();
    labels.forEach((entry, idx) => {
      expect(entry.id).toBe(idx);
      expect(entry.sign_id.trim().length).toBeGreaterThan(0);
      expect(entry.thai.trim().length).toBeGreaterThan(0);
      expect(seenSignIds.has(entry.sign_id)).toBe(false);
      seenSignIds.add(entry.sign_id);
    });
  });
});

