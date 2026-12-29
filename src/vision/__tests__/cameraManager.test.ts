import { describe, expect, it } from 'vitest';
import {
  buildCameraConstraints,
  describeCameraError,
  pickNextCameraSelection,
  shouldDefaultMirror,
} from '../cameraManager';

describe('cameraManager front/rear switching & constraints', () => {
  it('defaults mirror ON for front camera and OFF for rear environment camera', () => {
    expect(shouldDefaultMirror('user')).toBe(true);
    expect(shouldDefaultMirror('environment')).toBe(false);
  });

  it('builds facingMode constraints when no explicit deviceId is selected', () => {
    const c = buildCameraConstraints({ facingMode: 'environment' });
    expect(c.audio).toBe(false);
    expect(typeof c.video).toBe('object');
    const v = c.video as MediaTrackConstraints;
    expect(v.facingMode).toEqual({ ideal: 'environment' });
    expect(v.deviceId).toBeUndefined();
  });

  it('prefers exact deviceId constraint when cycling desktop webcams', () => {
    const c = buildCameraConstraints({ facingMode: 'user', deviceId: 'cam-usb-2' });
    const v = c.video as MediaTrackConstraints;
    expect(v.deviceId).toEqual({ exact: 'cam-usb-2' });
    expect(v.facingMode).toBeUndefined();
  });

  it('toggles user <-> environment when fewer than 2 enumerated video inputs exist', () => {
    const next1 = pickNextCameraSelection({ facingMode: 'user' }, []);
    expect(next1).toEqual({ facingMode: 'environment', deviceId: undefined, label: 'กล้องหลัง' });

    const next2 = pickNextCameraSelection({ facingMode: 'environment' }, [
      { deviceId: 'only-1', label: 'Integrated Webcam' },
    ]);
    expect(next2).toEqual({ facingMode: 'user', deviceId: undefined, label: 'กล้องหน้า' });
  });

  it('cycles across multiple physical cameras and infers rear camera facingMode from label', () => {
    const devices = [
      { deviceId: 'cam-front', label: 'Front Camera' },
      { deviceId: 'cam-back', label: 'Back Dual Wide Camera' },
    ];
    const next = pickNextCameraSelection(
      { facingMode: 'user', deviceId: 'cam-front' },
      devices,
    );
    expect(next.deviceId).toBe('cam-back');
    expect(next.facingMode).toBe('environment');
    expect(shouldDefaultMirror(next.facingMode)).toBe(false);

    const wrap = pickNextCameraSelection(
      { facingMode: 'environment', deviceId: 'cam-back' },
      devices,
    );
    expect(wrap.deviceId).toBe('cam-front');
    expect(wrap.facingMode).toBe('user');
  });

  it('formats permission denied camera errors into clear Thai guidance', () => {
    const info = describeCameraError(new DOMException('denied', 'NotAllowedError'));
    expect(info.title).toContain('สิทธิ์กล้อง');
    expect(info.detail.length).toBeGreaterThan(10);
  });
});
