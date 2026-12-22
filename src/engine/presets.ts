import { NONE_LABEL, SignPreset } from './types';

export const DEFAULT_ASL_PRESETS: SignPreset[] = [
  { label: 'A', hint: 'Closed fist, thumb pressed along the side of index finger' },
  { label: 'B', hint: 'Four fingers straight up together, thumb tucked across palm' },
  { label: 'C', hint: 'All fingers and thumb curved into a C shape' },
  { label: 'L', hint: 'Index finger straight up, thumb out to the side' },
  { label: 'O', hint: 'Fingertips curved to meet thumb tip in an O ring' },
  { label: 'V', hint: 'Index and middle fingers up in a V (peace sign)' },
  { label: 'W', hint: 'Index, middle, and ring fingers spread up; thumb holds pinky' },
  { label: 'Y', hint: 'Thumb and pinky extended out, middle three fingers folded' },
  {
    label: NONE_LABEL,
    hint: 'Neutral / resting hand (helps prevent false detections)',
    isSpecial: true,
  },
];
