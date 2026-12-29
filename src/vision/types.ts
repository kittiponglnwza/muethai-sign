import type { Handedness, Point3D } from '../engine';
import type { FacialExpressionState } from './faceExpression';

export interface DetectedHand {
  landmarks: Point3D[];
  worldLandmarks?: Point3D[];
  handedness: Handedness;
  score: number;
}

export interface TrackingFrame {
  hands: DetectedHand[];
  pose: Point3D[] | null;
  face?: Point3D[] | null;
  facialExpression?: FacialExpressionState | null;
  /** Exact captured video snapshot canvas matching the landmarks 1:1 (zero frame desync). */
  frameCanvas?: HTMLCanvasElement | null;
}

export interface OverlayOptions {
  mirrored: boolean;
  isRecording?: boolean;
  showSkeleton?: boolean;
  showFace?: boolean;
  guideZone?: 'chin' | 'two-hand' | 'center';
}
