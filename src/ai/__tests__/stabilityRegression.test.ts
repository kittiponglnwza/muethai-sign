import { describe, expect, it, vi } from 'vitest';
import { MotionSignEngine, Point3D } from '../../engine';
import { HeadGestureTracker } from '../../vision/faceExpression';
import { drawTrackingOverlay, HandTracker, TrackingFrame } from '../../vision/handTracker';
import { CloudEnhancementProvider } from '../cloudProvider';
import { computeHandMotionAnchor, shouldRefreshAutoActivity } from '../liveDraft';
import { CloudStatusEvent, TwoPassStreamingCoordinator } from '../streamingInterpreter';
import { Tsl51OnnxRecognizer } from '../tsl51Onnx';
import { InferenceCadenceScheduler, Tsl51LabelInfo } from '../tsl51Pipeline';

const MOCK_LABELS: Tsl51LabelInfo[] = [
  { id: 0, sign_id: 'null_act', thai: 'ไม่มีท่า (พักมือ)', english: 'Null', is_null: true },
  { id: 1, sign_id: 'hello', thai: 'สวัสดี', english: 'Hello', is_null: false },
  { id: 2, sign_id: 'thanks', thai: 'ขอบคุณ', english: 'Thank you', is_null: false },
];

function makePose(): Point3D[] {
  const pose: Point3D[] = Array.from({ length: 25 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  pose[11] = { x: 0.4, y: 0.4, z: 0 };
  pose[12] = { x: 0.6, y: 0.4, z: 0 };
  pose[15] = { x: 0.38, y: 0.55, z: 0 };
  pose[16] = { x: 0.62, y: 0.55, z: 0 };
  return pose;
}

function makeActiveFrame(step: number): TrackingFrame {
  const wx = 0.52 + Math.sin(step * 0.6) * 0.06;
  const wy = 0.42 + Math.cos(step * 0.5) * 0.03;
  const landmarks: Point3D[] = Array.from({ length: 21 }, (_, i) => ({
    x: wx + (i % 5) * 0.008,
    y: wy - Math.floor(i / 5) * 0.008,
    z: 0,
  }));
  return {
    pose: makePose(),
    hands: [{ landmarks, handedness: 'Right', score: 0.96 }],
  };
}

function attachMockSession(
  recognizer: Tsl51OnnxRecognizer,
  runImpl: (feeds: Record<string, unknown>) => Promise<{ logits: { data: Float32Array; dispose: () => void } }>,
): { disposeCalls: number } {
  const tracker = { disposeCalls: 0 };
  const fakeOrt = {
    Tensor: class MockTensor {
      type: string;
      data: Float32Array;
      dims: number[];
      constructor(type: string, data: Float32Array, dims: number[]) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
      dispose(): void {
        tracker.disposeCalls++;
      }
    },
  };
  const fakeSession = { run: runImpl, release: vi.fn(async () => undefined) };
  const internal = recognizer as unknown as {
    ort: unknown;
    session: unknown;
    labels: Tsl51LabelInfo[];
  };
  internal.ort = fakeOrt;
  internal.session = fakeSession;
  internal.labels = MOCK_LABELS;
  return tracker;
}

describe('Tsl51OnnxRecognizer queue stability, concurrency & error recovery', () => {
  it('bounds queued tasks, serializes session.run strictly, and drops oldest snapshots under slow inference', async () => {
    const recognizer = new Tsl51OnnxRecognizer(1350, { minConsistentVotes: 1 }, { maxPendingTasks: 3 });

    let concurrent = 0;
    let maxConcurrent = 0;
    let totalRuns = 0;
    const resolvers: Array<() => void> = [];

    attachMockSession(recognizer, async () => {
      concurrent++;
      maxConcurrent = Math.max(maxConcurrent, concurrent);
      totalRuns++;
      await new Promise<void>((r) => resolvers.push(r));
      concurrent--;
      return {
        logits: {
          data: new Float32Array([-4.0, 5.0, -3.0]),
          dispose: vi.fn(),
        },
      };
    });

    for (let i = 0; i < 12; i++) {
      recognizer.pushFrame(makeActiveFrame(i), i * 40);
    }

    // Enqueue 10 slow video-timeline predictions
    const promises = Array.from({ length: 10 }, (_, idx) =>
      recognizer.predictLatest(500 + idx * 160, { queueIfBusy: true }),
    );

    // Non-queued live call while busy must immediately return null without colliding
    const liveDuringBusy = await recognizer.predictLatest(2000, { queueIfBusy: false });
    expect(liveDuringBusy).toBeNull();

    // Pending count must remain strictly bounded (1 active + <= 3 queued)
    expect(recognizer.getPendingCount()).toBeLessThanOrEqual(4);

    // Drain all remaining slow tasks
    while (resolvers.length > 0 || recognizer.getPendingCount() > 0) {
      const next = resolvers.shift();
      if (next) next();
      await Promise.resolve();
      await new Promise((r) => setTimeout(r, 0));
    }

    const results = await Promise.all(promises);
    expect(maxConcurrent).toBe(1);
    expect(totalRuns).toBeLessThanOrEqual(4);
    expect(results.filter((r) => r === null).length).toBeGreaterThanOrEqual(6);
    expect(recognizer.getPendingCount()).toBe(0);
  });

  it('cancels queued tasks immediately on resetAll() so stale predictions never commit tokens', async () => {
    const recognizer = new Tsl51OnnxRecognizer(1350, { minConsistentVotes: 1 }, { maxPendingTasks: 4 });
    let releaseFirst!: () => void;

    attachMockSession(recognizer, async () => {
      await new Promise<void>((r) => {
        releaseFirst = r;
      });
      return {
        logits: {
          data: new Float32Array([-4.0, 5.5, -3.0]),
          dispose: vi.fn(),
        },
      };
    });

    for (let i = 0; i < 12; i++) {
      recognizer.pushFrame(makeActiveFrame(i), i * 40);
    }

    const p1 = recognizer.predictLatest(500, { queueIfBusy: true });
    const p2 = recognizer.predictLatest(660, { queueIfBusy: true });
    const p3 = recognizer.predictLatest(820, { queueIfBusy: true });

    // Trigger reset while p1 is active and p2/p3 are queued
    recognizer.resetAll();

    // Queued tasks p2 and p3 must resolve immediately to null
    expect(await p2).toBeNull();
    expect(await p3).toBeNull();

    // Even when p1's underlying session.run resolves later, it must be discarded cleanly
    releaseFirst();
    expect(await p1).toBeNull();
    expect(recognizer.getSegmentedTokens()).toHaveLength(0);
  });

  it('does not pollute Live Translator segmenter queue when commitToSegmenter is false (Practice Mode)', async () => {
    const recognizer = new Tsl51OnnxRecognizer(1350, { minConsistentVotes: 1 });
    attachMockSession(recognizer, async () => ({
      logits: {
        data: new Float32Array([-4.0, 5.5, -3.0]),
        dispose: vi.fn(),
      },
    }));

    for (let i = 0; i < 12; i++) {
      recognizer.pushFrame(makeActiveFrame(i), i * 40);
    }

    const pred = await recognizer.predictLatest(500, { commitToSegmenter: false });
    expect(pred).not.toBeNull();
    expect(pred?.decision.status).toBe('recognized');
    expect(pred?.committedToken).toBeNull();
    expect(recognizer.getSegmentedTokens()).toHaveLength(0);
  });

  it('records inference error in getLastError(), disposes tensor, and recovers on next run', async () => {
    const recognizer = new Tsl51OnnxRecognizer(1350, { minConsistentVotes: 1 });
    let shouldFail = true;
    const tracker = attachMockSession(recognizer, async () => {
      if (shouldFail) {
        throw new Error('WASM OOM simulated');
      }
      return {
        logits: {
          data: new Float32Array([-4.0, 5.5, -3.0]),
          dispose: vi.fn(),
        },
      };
    });

    for (let i = 0; i < 12; i++) {
      recognizer.pushFrame(makeActiveFrame(i), i * 40);
    }

    const failed = await recognizer.predictLatest(500);
    expect(failed).toBeNull();
    expect(recognizer.getLastError()).toContain('WASM OOM simulated');
    expect(tracker.disposeCalls).toBe(1);

    shouldFail = false;
    const recovered = await recognizer.predictLatest(660);
    expect(recovered).not.toBeNull();
    expect(recognizer.getLastError()).toBeNull();
    expect(tracker.disposeCalls).toBe(2);
  });

  it('handles init() failure gracefully and permits retry without permanently locking initPromise', async () => {
    let attempts = 0;
    const recognizer = new Tsl51OnnxRecognizer(1350, undefined, {
      loadLabels: async () => {
        attempts++;
        throw new Error('Simulated missing label_map.json');
      },
      loadModelBytes: async () => new Uint8Array([1, 2, 3]),
    });

    const ok1 = await recognizer.init();
    expect(ok1).toBe(false);
    expect(recognizer.isReady()).toBe(false);
    expect(recognizer.getLastError()).toBeTruthy();

    const ok2 = await recognizer.init();
    expect(ok2).toBe(false);
    expect(attempts).toBe(2);
  });

  it('resets stale future snapshots on backward timestamp seek in pushFrame()', async () => {
    const recognizer = new Tsl51OnnxRecognizer(1350, { minConsistentVotes: 1 });
    for (let i = 0; i < 12; i++) {
      recognizer.pushFrame(makeActiveFrame(i), 5000 + i * 40);
    }
    // Seek backward to 1000ms
    recognizer.pushFrame(makeActiveFrame(0), 1000);
    recognizer.pushFrame(makeActiveFrame(1), 1040);

    const internalBuffer = (recognizer as unknown as { buffer: Array<{ timestampMs: number }> }).buffer;
    expect(internalBuffer.map((b) => b.timestampMs)).toEqual([1000, 1040]);
  });
});

describe('Backward seek & timestamp regression handling across pipeline trackers', () => {
  it('resets InferenceCadenceScheduler on short backward seeks (< 2 * strideMs)', () => {
    const sched = new InferenceCadenceScheduler(160);
    expect(sched.shouldInfer(160, true)).toBe(true);
    expect(sched.shouldInfer(320, true)).toBe(true);
    expect(sched.shouldInfer(480, true)).toBe(true);
    // Short backward seek by 180ms (from 480ms back to 300ms)
    expect(sched.shouldInfer(300, true)).toBe(false);
    // Next grid boundary after 300ms is 320ms (must NOT stay frozen until 640ms!)
    expect(sched.shouldInfer(320, true)).toBe(true);
    expect(sched.shouldInfer(480, true)).toBe(true);
  });

  it('purges future samples in HeadGestureTracker and MotionSignEngine on backward timestamps', () => {
    const head = new HeadGestureTracker(950);
    head.push({ pitchDeg: 0, yawDeg: -12, rollDeg: 0 }, 5000);
    head.push({ pitchDeg: 0, yawDeg: 12, rollDeg: 0 }, 5200);
    // Backward seek to 1000ms should reset prior 5000ms samples cleanly
    const gesture = head.push({ pitchDeg: 0, yawDeg: 0, rollDeg: 0 }, 1000);
    expect(gesture).toBe('neutral');

    const motion = new MotionSignEngine(2000);
    motion.push([], 5000, null);
    motion.push([], 5100, null);
    motion.push([], 1000, null);
    expect(motion.getBuffer().map((s) => s.timestampMs)).toEqual([1000]);
  });
});

describe('Offline-First Adaptive Pause & Swap-Invariant Hand Anchor', () => {
  it('does NOT reset idle timer on stationary hands in offline-first mode (allowVisionCapture=false)', () => {
    expect(
      shouldRefreshAutoActivity({
        handMoved: false,
        allowVisionCapture: false,
        capturedFrameCount: 0,
      }),
    ).toBe(false);

    expect(
      shouldRefreshAutoActivity({
        handMoved: true,
        allowVisionCapture: false,
        capturedFrameCount: 0,
      }),
    ).toBe(true);

    // Still allows warm-up when opt-in Cloud Vision capture is active
    expect(
      shouldRefreshAutoActivity({
        handMoved: false,
        allowVisionCapture: true,
        capturedFrameCount: 1,
      }),
    ).toBe(true);
  });

  it('computes identical motion anchor regardless of two-hand array ordering', () => {
    const makeHandAt = (x: number, y: number) => ({
      landmarks: Array.from({ length: 21 }, () => ({ x, y })),
    });
    const a1 = computeHandMotionAnchor([makeHandAt(0.2, 0.4), makeHandAt(0.8, 0.6)]);
    const a2 = computeHandMotionAnchor([makeHandAt(0.8, 0.6), makeHandAt(0.2, 0.4)]);
    expect(a1).not.toBeNull();
    expect(a1!.x).toBeCloseTo(a2!.x, 6);
    expect(a1!.y).toBeCloseTo(a2!.y, 6);
  });
});

describe('TwoPassStreamingCoordinator bounded memory & abort status cleanup', () => {
  it('bounds internal history map to 200 entries over long-running sessions', () => {
    const coord = new TwoPassStreamingCoordinator({
      cloudSettings: { enabled: false, allowCameraFrames: false },
    });

    for (let i = 1; i <= 250; i++) {
      coord.finalize({
        tokens: [{ thai: 'สวัสดี', confidence: 0.92, confidenceTier: 'high' }],
        batchKey: `batch-${i}`,
      });
    }

    expect(coord.getEntry(1)).toBeUndefined();
    expect(coord.getEntry(50)).toBeUndefined();
    expect(coord.getEntry(51)?.thai).toBe('สวัสดี');
    expect(coord.getEntry(250)?.thai).toBe('สวัสดี');
  });

  it('emits status off when abortInFlightCloud cancels an active Cloud request', async () => {
    const statuses: CloudStatusEvent[] = [];
    let aborted = false;

    const slowProvider: CloudEnhancementProvider = {
      name: 'slow-mock',
      compose: async (req) =>
        new Promise((_resolve, reject) => {
          req.signal?.addEventListener('abort', () => {
            aborted = true;
            reject(new DOMException('Aborted', 'AbortError'));
          });
        }),
      interpretVision: vi.fn(),
    };

    const coord = new TwoPassStreamingCoordinator({
      cloudProvider: slowProvider,
      cloudSettings: { enabled: true, allowCameraFrames: false },
      hooks: { onCloudStatus: (ev) => statuses.push(ev) },
    });

    const { cloudPromise } = coord.finalize({
      tokens: [
        { thai: 'วันนี้', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'คุณ', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'ข้าว', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'กิน', confidence: 0.9, confidenceTier: 'high' },
      ],
      batchKey: 'abort-test',
    });

    expect(statuses.some((s) => s.state === 'enhancing')).toBe(true);
    coord.abortInFlightCloud();
    expect(aborted).toBe(true);
    expect(statuses[statuses.length - 1]?.state).toBe('off');
    expect(await cloudPromise).toBeNull();
  });
});

describe('HandTracker error containment & Safari canvas compatibility', () => {
  it('catches transient HandLandmarker.detectForVideo exceptions instead of killing the render loop', () => {
    const tracker = new HandTracker();
    const internal = tracker as unknown as { landmarker: unknown };
    internal.landmarker = {
      detectForVideo: () => {
        throw new Error('WebGL context lost');
      },
      close: vi.fn(),
    };

    const fakeVideo = {
      readyState: 4,
      videoWidth: 640,
      videoHeight: 480,
    } as unknown as HTMLVideoElement;

    const frame = tracker.detectFrame(fakeVideo, 100);
    expect(frame.hands).toEqual([]);
    tracker.close();
  });

  it('draws tracking overlay safely when CanvasRenderingContext2D.roundRect is unavailable (older Safari)', () => {
    const calls: string[] = [];
    const mockCtx = {
      save: () => calls.push('save'),
      restore: () => calls.push('restore'),
      clearRect: () => calls.push('clearRect'),
      beginPath: () => calls.push('beginPath'),
      moveTo: () => calls.push('moveTo'),
      lineTo: () => calls.push('lineTo'),
      arc: () => calls.push('arc'),
      arcTo: () => calls.push('arcTo'),
      closePath: () => calls.push('closePath'),
      stroke: () => calls.push('stroke'),
      fill: () => calls.push('fill'),
      fillText: () => calls.push('fillText'),
      setLineDash: () => calls.push('setLineDash'),
      measureText: () => ({ width: 50 }),
      // Intentionally omit roundRect to simulate Safari <15.4
    } as unknown as CanvasRenderingContext2D;

    const frame = makeActiveFrame(1);
    expect(() =>
      drawTrackingOverlay(mockCtx, 640, 480, frame, {
        mirrored: true,
        showSkeleton: true,
        guideZone: 'chin',
      }),
    ).not.toThrow();
    expect(calls).toContain('arcTo');
  });
});
