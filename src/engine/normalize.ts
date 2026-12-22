import { FEATURE_LENGTH, LANDMARK_COUNT, Point3D } from './types';

const EPSILON = 1e-6;

/**
 * Normalizes 21 MediaPipe hand landmarks into a 42-float (2D x, y) feature vector:
 * 1. Translate so the wrist (index 0) sits at (0, 0).
 * 2. Canonicalize horizontal palm orientation (flip X if index MCP is left of pinky MCP)
 *    so Left and Right hands and mirrored webcams map into the exact same space.
 * 3. Divide all coordinates by the maximum absolute coordinate so values lie in [-1, 1].
 *
 * Matches standard MediaPipe ASL keypoint datasets and stays 1:1 portable to Rust/Wasm.
 */
export function normalizeLandmarks(landmarks: readonly Point3D[]): Float32Array {
  if (landmarks.length !== LANDMARK_COUNT) {
    throw new Error(
      `Expected ${LANDMARK_COUNT} hand landmarks, received ${landmarks.length}.`,
    );
  }

  const wrist = landmarks[0];
  const indexMcpDx = landmarks[5].x - wrist.x;
  const pinkyMcpDx = landmarks[17].x - wrist.x;
  const flipX = indexMcpDx < pinkyMcpDx ? -1 : 1;

  const output = new Float32Array(FEATURE_LENGTH);
  let maxAbs = 0;

  for (let i = 0; i < LANDMARK_COUNT; i++) {
    const pt = landmarks[i];
    const dx = (pt.x - wrist.x) * flipX;
    const dy = pt.y - wrist.y;

    const offset = i * 2;
    output[offset] = dx;
    output[offset + 1] = dy;

    const absX = Math.abs(dx);
    const absY = Math.abs(dy);
    if (absX > maxAbs) maxAbs = absX;
    if (absY > maxAbs) maxAbs = absY;
  }

  const scale = maxAbs > EPSILON ? maxAbs : 1;
  for (let i = 0; i < FEATURE_LENGTH; i++) {
    output[i] /= scale;
  }

  return output;
}
