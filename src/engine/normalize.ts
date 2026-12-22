import { FEATURE_LENGTH, Handedness, LANDMARK_COUNT, Point3D } from './types';

const EPSILON = 1e-6;

/**
 * Normalizes 21 MediaPipe hand landmarks into a 63-float feature vector:
 * 1. Translate so the wrist (index 0) is at the origin (0, 0, 0).
 * 2. Mirror X for left hands so Left and Right hands share one canonical space.
 * 3. Scale by the maximum Euclidean radius from the wrist so all values stay in [-1, 1].
 *
 * Pure math with flat Float32Array output — designed for 1:1 swap to Rust/Wasm later.
 */
export function normalizeLandmarks(
  landmarks: readonly Point3D[],
  handedness: Handedness = 'Right',
): Float32Array {
  if (landmarks.length !== LANDMARK_COUNT) {
    throw new Error(
      `Expected ${LANDMARK_COUNT} hand landmarks, received ${landmarks.length}.`,
    );
  }

  const wrist = landmarks[0];
  const mirrorSign = handedness === 'Left' ? -1 : 1;
  const output = new Float32Array(FEATURE_LENGTH);

  let maxRadius = 0;

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const pt = landmarks[i];
    const dx = (pt.x - wrist.x) * mirrorSign;
    const dy = pt.y - wrist.y;
    const dz = pt.z - wrist.z;

    const offset = i * 3;
    output[offset] = dx;
    output[offset + 1] = dy;
    output[offset + 2] = dz;

    const radius = Math.hypot(dx, dy, dz);
    if (radius > maxRadius) {
      maxRadius = radius;
    }
  }

  const scale = maxRadius > EPSILON ? maxRadius : 1;
  for (let i = 0; i < FEATURE_LENGTH; i++) {
    output[i] /= scale;
  }

  return output;
}
