import { analyzeHandPose, Handedness, Point3D } from '../engine';
import type { DetectedHand, TrackingFrame } from './types';

/**
 * Resolves anatomical Left/Right handedness by anchoring detected hand wrists
 * to MediaPipe Pose wrists (15 = Left, 16 = Right), falling back to raw
 * MediaPipe handedness when torso is out of frame.
 */
export function resolveAnatomicalHandedness(
  wrist: Point3D,
  rawCategoryName: string | undefined,
  pose: readonly Point3D[] | null,
): Handedness {
  const poseLeftWrist = pose?.[15];
  const poseRightWrist = pose?.[16];
  if (poseLeftWrist && poseRightWrist) {
    const dLeft = Math.hypot(wrist.x - poseLeftWrist.x, wrist.y - poseLeftWrist.y);
    const dRight = Math.hypot(wrist.x - poseRightWrist.x, wrist.y - poseRightWrist.y);
    return dLeft < dRight ? 'Left' : 'Right';
  }
  return rawCategoryName === 'Left' ? 'Right' : 'Left';
}

function describeHandZone(
  handCenter: Point3D,
  pose: readonly Point3D[] | null,
): string {
  if (pose && pose.length > 12) {
    const nose = pose[0];
    const mouthY = pose[9] && pose[10] ? (pose[9].y + pose[10].y) / 2 : nose.y + 0.06;
    const shoulderY = (pose[11].y + pose[12].y) / 2;
    const chestX = (pose[11].x + pose[12].x) / 2;
    const shoulderSpan = Math.max(Math.abs(pose[11].x - pose[12].x), 0.14);

    if (handCenter.y <= nose.y + 0.03) return 'forehead/head';
    if (handCenter.y <= mouthY + 0.08 && Math.abs(handCenter.x - nose.x) < shoulderSpan * 0.8) {
      return 'chin/mouth';
    }
    if (handCenter.y <= shoulderY + 0.22 && Math.abs(handCenter.x - chestX) < shoulderSpan * 0.75) {
      return 'chest-center';
    }
    if (handCenter.y > shoulderY + 0.22) return 'lower-torso';
    return 'side-space';
  }

  if (handCenter.y < 0.34) return 'upper-frame/head';
  if (handCenter.y < 0.68) return 'mid-frame/chest';
  return 'lower-frame';
}

function describeHandShape(hand: DetectedHand): string {
  try {
    const a = analyzeHandPose(hand.landmarks, hand.worldLandmarks);
    const ext = (['thumb', 'index', 'middle', 'ring', 'pinky'] as const).filter(
      (f) => a[f] === 'extended',
    );
    if (a.thumbIndexPinch && a.middle === 'extended' && a.ring === 'extended') return 'ok-pinch';
    if (a.thumbPointingUp && ext.length <= 2 && a.index === 'curled') return 'thumbs-up';
    if (a.thumbPointingDown && ext.length <= 2 && a.index === 'curled') return 'thumbs-down';
    if (ext.length === 5) return 'open-5';
    if (ext.length === 0) return 'fist/closed';
    if (ext.length === 1 && ext[0] === 'index') return 'index-point';
    if (ext.length === 2 && a.index === 'extended' && a.middle === 'extended') {
      return a.indexMiddleSpread ? 'v-spread' : 'index+middle-together';
    }
    if (ext.length === 2 && a.thumb === 'extended' && a.pinky === 'extended') return 'y/phone';
    if (ext.length === 3 && a.thumb === 'extended' && a.index === 'extended' && a.pinky === 'extended') {
      return 'ily';
    }
    return `ext:[${ext.join(',')}]`;
  } catch {
    return 'hand';
  }
}

/**
 * Generates compact kinematic telemetry for optional Gemini Vision multimodal fusion.
 */
export function summarizeFrameKinematics(
  frame: TrackingFrame,
  elapsedSec: number,
): string {
  const faceNote = frame.facialExpression ? ` | ${frame.facialExpression.telemetryTag}` : '';
  if (frame.hands.length === 0) {
    return `t=${elapsedSec.toFixed(1)}s: no hands visible${faceNote}`;
  }
  const parts = frame.hands.map((h) => {
    const center = h.landmarks[9];
    const zone = describeHandZone(center, frame.pose);
    const shape = describeHandShape(h);
    const side = h.handedness === 'Left' ? 'L' : 'R';
    return `${side}(${shape} @ ${zone}, x=${center.x.toFixed(2)}, y=${center.y.toFixed(2)})`;
  });
  let twoHandNote = '';
  if (frame.hands.length === 2) {
    const d = Math.hypot(
      frame.hands[0].landmarks[9].x - frame.hands[1].landmarks[9].x,
      frame.hands[0].landmarks[9].y - frame.hands[1].landmarks[9].y,
    );
    if (d < 0.16) twoHandNote = ' [hands-touching/close]';
  }
  return `t=${elapsedSec.toFixed(1)}s: ${parts.join(' + ')}${twoHandNote}${faceNote}`;
}
