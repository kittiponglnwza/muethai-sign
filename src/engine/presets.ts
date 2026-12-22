import { NONE_LABEL, SignPreset } from './types';

export const DEFAULT_ASL_PRESETS: SignPreset[] = [
  { label: 'A', hint: 'Closed fist with thumb resting along the side of index finger' },
  { label: 'B', hint: 'Four fingers straight up together, thumb tucked across palm' },
  { label: 'C', hint: 'Fingers and thumb curved into a C shape' },
  { label: 'D', hint: 'Index finger straight up, thumb touches middle fingertip' },
  { label: 'F', hint: 'Thumb and index touch in a circle, middle/ring/pinky up (OK)' },
  { label: 'I', hint: 'Pinky finger straight up, all other fingers folded' },
  { label: 'L', hint: 'Index finger up and thumb out to the side in an L' },
  { label: 'O', hint: 'All fingertips curved together to meet the thumb tip' },
  { label: 'U', hint: 'Index and middle fingers straight up together' },
  { label: 'V', hint: 'Index and middle fingers up and spread apart in a V' },
  { label: 'W', hint: 'Index, middle, and ring fingers spread up; thumb holds pinky' },
  { label: 'Y', hint: 'Thumb and pinky extended out, middle three fingers folded' },
  {
    label: NONE_LABEL,
    hint: 'Neutral resting hand to prevent accidental triggers',
    isSpecial: true,
  },
];
