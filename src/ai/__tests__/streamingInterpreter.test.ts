import { describe, expect, it, vi } from 'vitest';
import {
  CloudEnhancementProvider,
  GeminiCloudProvider,
} from '../cloudProvider';
import { CloudInterpreterError, GeminiSignResponse } from '../geminiInterpreter';
import {
  CloudStatusEvent,
  FinalizedSentenceEntry,
  TwoPassStreamingCoordinator,
} from '../streamingInterpreter';

function makeMockProvider(
  composeImpl: CloudEnhancementProvider['compose'],
): CloudEnhancementProvider {
  return {
    name: 'mock-cloud',
    compose: composeImpl,
    interpretVision: vi.fn(),
  };
}

describe('TwoPassStreamingCoordinator (Offline-First Acceptance Tests)', () => {
  it('works 100% offline with Gemini disabled and no API key configured (never touches cloud)', () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch');
    const drafts: string[] = [];
    const finals: FinalizedSentenceEntry[] = [];
    const spoken: Array<{ thai: string; id: number }> = [];
    const statuses: CloudStatusEvent[] = [];

    const coord = new TwoPassStreamingCoordinator({
      cloudProvider: null,
      cloudSettings: { enabled: false, allowCameraFrames: false },
      hooks: {
        onDraft: (d) => drafts.push(d.thai),
        onFinalize: (e) => finals.push(e),
        onSpeak: (thai, id) => spoken.push({ thai, id }),
        onCloudStatus: (s) => statuses.push(s),
      },
    });

    // Pass 1: Live Draft updates in real time without TTS or history
    const d1 = coord.updateLiveDraft([{ thai: 'ฉัน', confidence: 0.92, confidenceTier: 'high' }]);
    const d2 = coord.updateLiveDraft([
      { thai: 'ฉัน', confidence: 0.92, confidenceTier: 'high' },
      { thai: 'ข้าว', confidence: 0.9, confidenceTier: 'high' },
      { thai: 'กิน', confidence: 0.91, confidenceTier: 'high' },
    ]);
    expect(d1.thai).toBe('ฉัน');
    expect(d2.thai).toBe('ฉันกินข้าว');
    expect(finals).toHaveLength(0);
    expect(spoken).toHaveLength(0);

    // Pass 2: Offline Final commits immediately with exactly-once TTS & history
    const { entry, cloudPromise } = coord.finalize({
      tokens: [
        { thai: 'ฉัน', confidence: 0.92, confidenceTier: 'high' },
        { thai: 'ข้าว', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'กิน', confidence: 0.91, confidenceTier: 'high' },
      ],
      batchKey: 'batch-1',
    });

    expect(cloudPromise).toBeNull();
    expect(entry?.stage).toBe('offline-final');
    expect(entry?.thai).toBe('ฉันกินข้าว');
    expect(finals).toHaveLength(1);
    expect(spoken).toEqual([{ thai: 'ฉันกินข้าว', id: 1 }]);
    expect(statuses[statuses.length - 1]?.state).toBe('off');
    expect(fetchSpy).not.toHaveBeenCalled();
    fetchSpy.mockRestore();
  });

  it('enforces exactly-once finalization and exactly-once TTS on repeated finalize calls', () => {
    const finals: FinalizedSentenceEntry[] = [];
    const spoken: string[] = [];

    const coord = new TwoPassStreamingCoordinator({
      cloudSettings: { enabled: false, allowCameraFrames: false },
      hooks: {
        onFinalize: (e) => finals.push(e),
        onSpeak: (thai) => spoken.push(thai),
      },
    });

    const tokens = [
      { thai: 'สวัสดี', confidence: 0.95, confidenceTier: 'high' as const },
      { thai: 'ฉัน', confidence: 0.9, confidenceTier: 'high' as const },
      { thai: 'สบายดี', confidence: 0.92, confidenceTier: 'high' as const },
    ];

    coord.finalize({ tokens, batchKey: 'same-batch' });
    coord.finalize({ tokens, batchKey: 'same-batch' });
    coord.finalize({ tokens, batchKey: 'same-batch' });

    expect(finals).toHaveLength(1);
    expect(spoken).toHaveLength(1);
    expect(spoken[0]).toBe('สวัสดี ฉันสบายดี');
  });

  it('skips unnecessary Cloud calls for simple high-confidence sentences even when Cloud is enabled', () => {
    const composeMock = vi.fn();
    const statuses: CloudStatusEvent[] = [];

    const coord = new TwoPassStreamingCoordinator({
      cloudProvider: makeMockProvider(composeMock),
      cloudSettings: { enabled: true, allowCameraFrames: false },
      hooks: { onCloudStatus: (s) => statuses.push(s) },
    });

    const { entry, cloudPromise } = coord.finalize({
      tokens: [
        { thai: 'ฉัน', confidence: 0.95, confidenceTier: 'high' },
        { thai: 'ข้าว', confidence: 0.92, confidenceTier: 'high' },
        { thai: 'กิน', confidence: 0.93, confidenceTier: 'high' },
      ],
      batchKey: 'simple-1',
    });

    expect(entry?.thai).toBe('ฉันกินข้าว');
    expect(cloudPromise).toBeNull();
    expect(composeMock).not.toHaveBeenCalled();
    expect(statuses.some((s) => s.state === 'skipped')).toBe(true);
  });

  it('runs optional Pass 2b Cloud enhancement in background, upgrading in place with NO duplicate history or TTS', async () => {
    const finals: FinalizedSentenceEntry[] = [];
    const enhanced: FinalizedSentenceEntry[] = [];
    const spoken: string[] = [];

    const provider = makeMockProvider(async () => ({
      isSigning: true,
      thai: 'วันนี้คุณจะไปกินข้าวที่ไหนครับ',
      english: 'Where are you going to eat today?',
      signsDetected: ['วันนี้', 'คุณ', 'ข้าว', 'กิน', 'ไป', 'ที่ไหน'],
      confidence: 'high',
      model: 'gemini-3.8-flash',
    }));

    const coord = new TwoPassStreamingCoordinator({
      cloudProvider: provider,
      cloudSettings: { enabled: true, allowCameraFrames: false },
      hooks: {
        onFinalize: (e) => finals.push(e),
        onEnhance: (e) => enhanced.push(e),
        onSpeak: (thai) => spoken.push(thai),
      },
    });

    // Complex 6-token sentence warrants optional Cloud enhancement
    const { entry, cloudPromise } = coord.finalize({
      tokens: [
        { thai: 'วันนี้', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'คุณ', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'ข้าว', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'กิน', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'ไป', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'ที่ไหน', confidence: 0.9, confidenceTier: 'high' },
      ],
      batchKey: 'complex-1',
    });

    // Offline final happens immediately & synchronously!
    expect(entry?.stage).toBe('offline-final');
    expect(entry?.thai).toBe('วันนี้คุณไปกินข้าวที่ไหน');
    expect(finals).toHaveLength(1);
    expect(spoken).toEqual(['วันนี้คุณไปกินข้าวที่ไหน']);

    // Cloud upgrades the same sentenceId in place without re-speaking or adding a 2nd history item
    const upgraded = await cloudPromise;
    expect(upgraded?.sentenceId).toBe(entry?.sentenceId);
    expect(upgraded?.stage).toBe('cloud-enhanced');
    expect(upgraded?.thai).toBe('วันนี้คุณจะไปกินข้าวที่ไหนครับ');
    expect(enhanced).toHaveLength(1);
    expect(finals).toHaveLength(1);
    expect(spoken).toHaveLength(1);
  });

  it('falls back cleanly to Offline Final on Cloud timeout, rate-limit, and network failures', async () => {
    for (const err of [
      new CloudInterpreterError('timeout', 'Cloud timed out'),
      new CloudInterpreterError('rate-limit', 'HTTP 429', 429),
      new CloudInterpreterError('network', 'Failed to fetch'),
      new CloudInterpreterError('invalid-response', 'Malformed JSON'),
    ]) {
      const statuses: CloudStatusEvent[] = [];
      const enhanced: FinalizedSentenceEntry[] = [];

      const coord = new TwoPassStreamingCoordinator({
        cloudProvider: makeMockProvider(async () => {
          throw err;
        }),
        cloudSettings: { enabled: true, allowCameraFrames: false },
        hooks: {
          onEnhance: (e) => enhanced.push(e),
          onCloudStatus: (s) => statuses.push(s),
        },
      });

      const { entry, cloudPromise } = coord.finalize({
        tokens: [
          { thai: 'วันนี้', confidence: 0.88, confidenceTier: 'high' },
          { thai: 'ฉัน', confidence: 0.9, confidenceTier: 'high' },
          { thai: 'ข้าว', confidence: 0.88, confidenceTier: 'high' },
          { thai: 'กิน', confidence: 0.9, confidenceTier: 'high' },
        ],
        batchKey: `err-${err.code}`,
      });

      expect(entry?.thai).toBe('วันนี้ฉันกินข้าว');
      const finalAfterCloud = await cloudPromise;
      expect(finalAfterCloud?.stage).toBe('offline-final');
      expect(finalAfterCloud?.thai).toBe('วันนี้ฉันกินข้าว');
      expect(enhanced).toHaveLength(0);
      expect(statuses[statuses.length - 1]?.state).toBe('fallback');
      expect(statuses[statuses.length - 1]?.errorCode).toBe(err.code);
    }
  });

  it('prevents stale Cloud responses from overwriting a newer sentence', async () => {
    let resolveSlow!: (v: GeminiSignResponse) => void;
    const slowPromise = new Promise<GeminiSignResponse>((r) => {
      resolveSlow = r;
    });

    const enhanced: FinalizedSentenceEntry[] = [];
    const coord = new TwoPassStreamingCoordinator({
      cloudProvider: makeMockProvider(async () => slowPromise),
      cloudSettings: { enabled: true, allowCameraFrames: false },
      hooks: { onEnhance: (e) => enhanced.push(e) },
    });

    // Sentence #1 kicks off a slow cloud call
    const s1 = coord.finalize({
      tokens: [
        { thai: 'วันนี้', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'ฉัน', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'ข้าว', confidence: 0.9, confidenceTier: 'high' },
        { thai: 'กิน', confidence: 0.9, confidenceTier: 'high' },
      ],
      batchKey: 's1',
    });
    expect(s1.entry?.sentenceId).toBe(1);

    // Sentence #2 finalizes BEFORE Sentence #1's cloud response arrives
    const s2 = coord.finalize({
      tokens: [{ thai: 'ขอบคุณ', confidence: 0.95, confidenceTier: 'high' }],
      batchKey: 's2',
    });
    expect(s2.entry?.sentenceId).toBe(2);
    expect(coord.getActiveSentenceId()).toBe(2);

    // Now the stale response for Sentence #1 finally resolves -> MUST be discarded!
    resolveSlow({
      isSigning: true,
      thai: 'คำตอบเก่าที่ไม่ควรทับประโยคใหม่',
      english: 'Stale response',
      signsDetected: ['วันนี้'],
      confidence: 'high',
    });

    const s1Result = await s1.cloudPromise;
    expect(s1Result).toBeNull();
    expect(enhanced).toHaveLength(0);
    expect(coord.getEntry(2)?.thai).toBe('ขอบคุณ');
  });

  it('blocks camera frame uploads in GeminiCloudProvider without explicit user consent', async () => {
    const provider = new GeminiCloudProvider();
    await expect(
      provider.interpretVision({
        frames: ['base64-frame'],
        kinematics: [],
        recentContext: [],
        cameraFramesConsented: false,
      }),
    ).rejects.toThrow(/ยังไม่ได้อนุญาตให้ส่งภาพกล้อง/);
  });
});
