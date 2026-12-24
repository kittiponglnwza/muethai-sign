import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { MotionSignEngine, TUTORIAL_LESSONS } from '../../engine';
import {
  INTERACTIVE_LESSONS,
  renderLessonReferenceMedia,
} from '../referenceArt';

const PUBLIC_DIR = resolve(process.cwd(), 'public');

describe('SIGNLINK Thai Sign Language Academy curriculum integrity', () => {
  it('has 20 unique lessons with hand orientation, movement descriptions, and Thai steps', () => {
    expect(INTERACTIVE_LESSONS.length).toBe(20);
    const ids = new Set(INTERACTIVE_LESSONS.map((l) => l.id));
    expect(ids.size).toBe(20);

    for (const lesson of INTERACTIVE_LESSONS) {
      expect(lesson.handOrientationTh.trim().length).toBeGreaterThan(5);
      expect(lesson.movementPathTh.trim().length).toBeGreaterThan(5);
      expect(lesson.stepsTh.length).toBeGreaterThanOrEqual(2);
      expect(['tsl', 'universal']).toContain(lesson.origin);

      // Never substitute ASL letters for Thai Sign Language lessons
      if (lesson.origin === 'tsl') {
        expect(lesson.titleEn.toLowerCase()).not.toContain('asl letter');
        expect(lesson.titleTh.toLowerCase()).not.toContain('asl');
      }
    }
  });

  it('ships real H.264 MP4 instructional videos on disk for all video-backed TSL lessons', () => {
    const videoLessons = INTERACTIVE_LESSONS.filter((l) => Boolean(l.videoUrl));
    expect(videoLessons.length).toBeGreaterThanOrEqual(15);

    for (const lesson of videoLessons) {
      const rel = lesson.videoUrl!.replace(/^\//, '');
      const fullPath = resolve(PUBLIC_DIR, rel);
      expect(existsSync(fullPath), `Missing video asset: ${fullPath}`).toBe(true);
      expect(lesson.videoAttribution).toContain('CC BY-NC-SA 4.0');
    }
  });

  it('renders video player with graceful fallback and supports diagram mode toggle', () => {
    const hello = INTERACTIVE_LESSONS[0];
    const staticFallback = TUTORIAL_LESSONS.find((t) => t.id === hello.id);

    const videoHtml = renderLessonReferenceMedia(hello, staticFallback, {
      preferDiagram: false,
      playbackSpeed: 0.5,
    });
    expect(videoHtml).toContain('<video');
    expect(videoHtml).toContain('lesson-demo-video');
    expect(videoHtml).toContain('lesson-video-fallback');

    const diagramHtml = renderLessonReferenceMedia(hello, staticFallback, {
      preferDiagram: true,
      playbackSpeed: 0.75,
    });
    expect(diagramHtml).not.toContain('<video');
  });

  it('evaluates every curriculum lesson ID safely in MotionSignEngine', () => {
    const engine = new MotionSignEngine();
    for (const lesson of INTERACTIVE_LESSONS) {
      const res = engine.evaluateLessonMotion(lesson.id);
      expect(res.overallScore).toBe(0);
      expect(res.passed).toBe(false);
    }
  });
});
