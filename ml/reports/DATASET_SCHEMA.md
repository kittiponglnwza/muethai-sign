# MueThai Sign — Canonical Dataset Schema (`DATASET_SCHEMA.md`)

**Schema Version:** `muethai.dataset.v2`  
**Applies To:**
- Clean offline training manifests (`ml/data/clean_splits/*.json`)
- In-app **MueThai Dataset Studio** local exports (`src/studio/datasetStudio.ts`)
- Continuous Sign Language Recognition (CSLR) sentence manifests (`ml/scripts/experimental_cslr_ctc.py`)

---

## 1. Design Principles

1. **Signer-First Provenance:** Every clip MUST carry a pseudonymous `signer_id` and `session_id` so train/val/test splits can be partitioned strictly by signer with zero leakage.
2. **License Isolation:** Every record carries `license_track` (`Track_A_CommercialSafe` | `Track_B_NonCommercial`) and `source_license` so training scripts reject cross-track contamination automatically.
3. **Privacy-By-Default:** No personally identifiable information (real names, emails, raw RGB face videos) is required or stored by default. Face landmarks are only recorded when `consent.face_landmarks_consented === true`.
4. **Browser ↔ Python Parity:** Landmark arrays store raw MediaPipe normalized coordinates (`[0, 1]` for `x, y`, relative depth for `z`) alongside `video.width` and `video.height` so isotropic aspect-ratio-preserving normalization (`(24, 128)`) produces identical tensors in Python (`numpy`/`PyTorch`) and browser (`src/ai/tsl51Onnx.ts`).

---

## 2. Isolated Sign Clip Record (`IsolatedSignClip`)

```json
{
  "schema_version": "muethai.dataset.v2",
  "clip_id": "studio_20261225_a1b2c3d4",
  "source_dataset": "muethai_dataset_studio",
  "source_license": "first_party_consented",
  "license_track": "Track_A_CommercialSafe",
  "signer_id": "signer_k8m2p9",
  "session_id": "sess_20261225_140500",
  "recorded_at_iso": "2026-12-25T07:05:00.000Z",
  "consent": {
    "recording_consented": true,
    "face_landmarks_consented": false,
    "consent_version": "v1.0",
    "consented_at_iso": "2026-12-25T07:04:12.000Z"
  },
  "label": {
    "sign_id": "สวัสดี_อายุเท่ากันหรือน้อยกว่า",
    "thai": "สวัสดี",
    "english": "Hello",
    "is_null": false,
    "is_custom": false,
    "annotation_status": "pending_review",
    "verified_by_expert": false,
    "reviewer_notes": ""
  },
  "video_metadata": {
    "width": 640,
    "height": 480,
    "fps": 30.0,
    "duration_ms": 1820,
    "frame_count": 54,
    "mirrored_preview": true,
    "handedness_dominance": "right",
    "lighting_note": "indoor_daylight",
    "camera_angle": "front_eye_level"
  },
  "quality": {
    "passed": true,
    "hand_presence_ratio": 0.94,
    "pose_presence_ratio": 1.0,
    "motion_energy": 0.042,
    "finite_ratio": 1.0,
    "duplicate_similarity": 0.0,
    "issues": []
  },
  "fingerprint": {
    "sha256_quantized": "...",
    "vector_32d": [0.012, -0.044, "..."]
  },
  "frames": [
    {
      "frame_idx": 0,
      "t_ms": 0,
      "pose_upper6": [[0.61, 0.42, -0.10], ["... 6 points: MP pose 11..16"]],
      "left_hand": [[0.65, 0.72, -0.02], ["... 21 points or null if absent"]],
      "right_hand": [[0.38, 0.55, -0.04], ["... 21 points or null if absent"]],
      "face_nmm6": null
    }
  ]
}
```

### Field Reference & Coordinate Definitions
| Field | Shape / Type | Description |
|---|---|---|
| `pose_upper6` | `[6][3]` or `null` | MediaPipe Pose indices `[11, 12, 13, 14, 15, 16]` (left/right shoulder, elbow, wrist). Required for shoulder-center isotropic normalization (`(sh_l + sh_r)/2`, scale = `max(shoulder_width, 0.12)`). |
| `left_hand` | `[21][3]` or `null` | Anatomical left hand 21 MediaPipe landmarks (`(x, y, z)`), locked via upper-body wrist proximity (`handTracker.ts`). |
| `right_hand` | `[21][3]` or `null` | Anatomical right hand 21 MediaPipe landmarks (`(x, y, z)`). |
| `face_nmm6` | `[6][3]` or `null` | Optional consented facial NMM points (MediaPipe FaceMesh indices `[105, 70, 300, 334, 61, 291]` — outer/inner eyebrows and mouth corners). Always `null` if `face_landmarks_consented === false`. |
| `label.annotation_status` | enum | `pending_review` \| `approved` \| `flagged` \| `expert_verified` \| `rejected` |

---

## 3. Model Input Tensor Schema (`(T=24, F=128)`)

Both the existing baseline (`public/models/tsl51_model.onnx`) and new retrained isolated models consume the exact isotropic landmark tensor `float32[batch, 24, 128]`:

1. **Isotropic Aspect Correction:** Multiply `y` by `hw = height / width` (so `(x, y)` distances are physically isotropic regardless of 4:3, 5:4, or 16:9 aspect ratios, matching `src/ai/tsl51Onnx.ts:buildTsl51InputTensor`).
2. **Shoulder-Frame Normalization:**
   - Origin `(ox, oy)` = median shoulder midpoint `(shoulder_L + shoulder_R) / 2` across valid frames (fallback `(0.5, 0.5 * hw)`).
   - Scale `S = max(median(hypot(shoulder_L - shoulder_R)), 0.10)` (fallback `0.25`).
   - Hand landmarks transformed as `(x - ox)/S`, `(y_iso - oy)/S`, wrist-relative `(z - z_wrist)/S`, clipped to `[-4.0, 4.0]`.
3. **Resting-Hand Suppression & Active-Span Trimming:** Suppress static hands resting below torso threshold (`y > 1.02` with range `< 0.15`), trim leading/trailing inactive margins (`8%`), and linearly resample to `T = 24` frames.
4. **128-Dim Feature Vector per Frame:**
   - `[0..62]` (63 dims): Left hand `21 × (x, y, z)` normalized (`0` if absent).
   - `[63..125]` (63 dims): Right hand `21 × (x, y, z)` normalized (`0` if absent).
   - `[126]` (1 dim): `lh_present` binary flag (`1.0` if finite left hand, else `0.0`).
   - `[127]` (1 dim): `rh_present` binary flag (`1.0` if finite right hand, else `0.0`).

---

## 4. Automated Quality & Duplicate Gates

| Check | Threshold (Active Sign) | Threshold (`null_act`) | Action |
|---|---|---|---|
| Minimum frame count | `>= 12` frames (`>= 400 ms`) | `>= 12` frames | Fail QA (reject clip) |
| Finite landmark ratio | `>= 0.98` | `>= 0.98` | Fail QA |
| Hand presence ratio | `>= 0.35` of frames | Any (`0.0` allowed for empty/resting) | Fail QA for active signs |
| Minimum motion energy | `>= 0.002` mean frame delta (warning only for static signs) | Any | Warn if static |
| Exact duplicate hash | `sha256_quantized` match | `sha256_quantized` match | Flag / block cross-split leakage |
| Near-duplicate cosine similarity | `>= 0.992` on flattened normalized `(24, 128)` trajectory | `>= 0.995` | Flag as near-duplicate; **hard error if crossing train/val/test splits** |

---

## 5. Continuous Sign Sentence Schema (`ContinuousSentenceClip`, Experimental CSLR)

Used by `ml/scripts/experimental_cslr_ctc.py` for real sentence-level recordings (such as `TSL-51/user_sentence`):

```json
{
  "schema_version": "muethai.cslr.v1",
  "clip_id": "กรุงเทพ_var_1__ฉัน_var_1__เที่ยว_var_1__ชอบ_var_1_no_space_0",
  "source_dataset": "tsl51_user_sentence",
  "license_track": "Track_B_NonCommercial",
  "signer_id": "primary_collection_01",
  "recording_variation": "no_space",
  "gloss_sequence": ["กรุงเทพ_var_1", "ฉัน_var_1", "เที่ยว_var_1", "ชอบ_var_1"],
  "gloss_clean": ["กรุงเทพ", "ฉัน", "เที่ยว", "ชอบ"],
  "thai_translation": "ฉันชอบเที่ยวกรุงเทพ",
  "frame_count": 301,
  "fps": 30.0,
  "landmark_path": "landmarks/user_sentence/..."
}
```
