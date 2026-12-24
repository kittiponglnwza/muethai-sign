"""
Phase 2.2 (v4 — TSL-100 Expanded Vocabulary):
Combines 3 Verified MediaPipe Holistic Thai Sign Language Sources into ONE unified
(T = 24, D = 128) Close-Up-Proof Hands-Only Isotropic Dataset covering **100 Thai Signs
& Conversation Phrases + `null_act` (101 classes total)**:

1. TSL-51 (Chulalongkorn Univ., CC BY-NC-SA 4.0):
   - 51 core Thai words + `null_act` across expert_01, expert_02, TTRS, NADT (thsl),
     Royal Society (thdict) + webcam calib (156) & strictly held-out user_sign[test] (391).
2. wassidak/Thai-sign-language-translator (GitHub, MediaPipe Holistic 1662-dim):
   - 28 everyday Thai conversation phrases & greetings (`ยินดีที่ได้รู้จัก`, `แล้วพบกันใหม่`,
     `โชคดี`, `ฉันไม่สบาย`, `ฉันไม่เข้าใจ`, `คุณสบายดีไหม`, `คุณชื่ออะไร`, etc.)
   - Plus extra webcam samples merged into `สวัสดี`, `ขอบคุณ`, and `null_act` (`wait`).
   - Strict 80/20 clip-level split (24 train / 6 held-out test per class).
3. AruchaK/Mediapipe_ThaiHandSign (MIT License, MediaPipe Holistic 1662-dim):
   - 21 curated everyday Thai verbs & nouns (`ฝนตก`, `หนาว`, `กลับ`, `รอ`, `คุย`, `ฟัง`,
     `มอง`, `ขนม`, `ขึ้น`, `ลง`, `ยก`, `แบก`, `ตก`, `กระโดด`, `ตัด`, `จำได้`, `แนะนำ`,
     `เจอ`, `หาย`, `เชื่อ`, `อยู่`).
   - Strict 80/20 clip-level split (9–10 train / 2–3 held-out test per class).

Exact 128-dim Browser-Compatible Tensor Layout per Frame (T = 24):
  - [0..62]   : 21 Left-Hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
  - [63..125] : 21 Right-Hand landmarks * 3 (x_torso, y_torso_iso, z_wrist_rel)
  - [126..127]: [lh_present, rh_present]
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_TSL51 = ROOT / "data" / "raw_tsl51"
RAW_WASSIDAK = ROOT / "data" / "raw_wassidak" / "Collect_Data"
RAW_ARUCHAK = ROOT / "data" / "raw_aruchak"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

SEQ_LEN = 24
FEAT_DIM = 128
MAX_AUG_PRIMARY = 14
MAX_AUG_RARE = 28
MAX_AUG_SCRAPED = 24
REST_Y_THRESH = 1.02
REST_Y_RANGE = 0.15
SEED = 42

SHOULDER_COLS = ["l_shoulder_x", "l_shoulder_y", "r_shoulder_x", "r_shoulder_y"]
LH_COLS = [f"lh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
RH_COLS = [f"rh_{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

# 52 Canonical TSL-51 classes
TSL51_GLOSS: dict[str, tuple[str, str]] = {
    "null_act": ("ไม่มีท่า (พักมือ)", "Null / Rest"),
    "กรุงเทพ_var_1": ("กรุงเทพฯ", "Bangkok"),
    "กลัว_var_1": ("กลัว", "Scared / Afraid"),
    "กิน_var_1": ("กิน", "Eat"),
    "เกิด_var_2": ("เกิด", "Born"),
    "ขอโทษ_อายุเท่ากันหรือน้อยกว่า": ("ขอโทษ", "Sorry"),
    "ขอบคุณ_เปิดมือสองข้าง": ("ขอบคุณ", "Thank you"),
    "ขนมปัง_var_1": ("ขนมปัง", "Bread"),
    "ข้าว_var_1": ("ข้าว", "Rice / Meal"),
    "คุณ_var_1": ("คุณ", "You"),
    "ไข่_var_2": ("ไข่", "Egg"),
    "ง่วง_var_1": ("ง่วงนอน", "Sleepy"),
    "ฉัน_var_1": ("ฉัน", "I / Me"),
    "ฉัน_var_2": ("ฉัน", "I / Me"),
    "ชื่อ_var_1": ("ชื่อ", "Name"),
    "ชอบ_var_1": ("ชอบ", "Like"),
    "ดี_var_1": ("ดี", "Good"),
    "ด้วยกัน_var_1": ("ด้วยกัน", "Together"),
    "ตลาด_var_4": ("ตลาด", "Market"),
    "แต่งงาน_var_1": ("แต่งงาน", "Marry"),
    "ถาม_ทำท่ามือถามไปยังผู้นั้น": ("ถาม", "Ask"),
    "ที่ไหน_var_1": ("ที่ไหน", "Where"),
    "ทำงาน_var_2": ("ทำงาน", "Work"),
    "ทำไม_var_1": ("ทำไม", "Why"),
    "เที่ยว_var_1": ("เที่ยว", "Travel"),
    "น้อง_var_1": ("น้อง", "Younger sibling"),
    "บ้าน_var_1": ("บ้าน", "Home / House"),
    "พรุ่งนี้_var_1": ("พรุ่งนี้", "Tomorrow"),
    "พี่_var_1": ("พี่", "Older sibling"),
    "ภาษามือ_var_1": ("ภาษามือ", "Sign language"),
    "แม่_var_1": ("แม่", "Mother"),
    "แมว_var_1": ("แมว", "Cat"),
    "ยาย_var_1": ("ยาย", "Grandmother"),
    "อยู่บ้าน_var_1": ("อยู่บ้าน", "Stay home"),
    "อย่า_var_1": ("อย่า", "Don't"),
    "อะไร_var_1": ("อะไร", "What"),
    "ร้อน_สองมือ": ("ร้อน", "Hot"),
    "เรียน_var_1": ("เรียน", "Study / Learn"),
    "เรียก_var_1": ("เรียก", "Call"),
    "โรงเรียน_var_1": ("โรงเรียน", "School"),
    "วันหยุด_var_1": ("วันหยุด", "Holiday / Day off"),
    "วันนี้_var_1": ("วันนี้", "Today"),
    "สบายดี_var_1": ("สบายดี", "Fine / Well"),
    "สวัสดี_อายุเท่ากันหรือน้อยกว่า": ("สวัสดี", "Hello"),
    "หูหนวก_var_2": ("หูหนวก", "Deaf"),
    "เหนื่อย_var_1": ("เหนื่อย", "Tired"),
    "เหงา_var_1": ("เหงา", "Lonely"),
    "เช้า_var_1": ("เช้า", "Morning"),
    "ไป_var_2": ("ไป", "Go"),
    "แฟน_var_1": ("แฟน", "Partner / Boyfriend / Girlfriend"),
    "โกรธ_var_1": ("โกรธ", "Angry"),
    "โสด_var_1": ("โสด", "Single"),
}

# 28 New Practical Thai Conversation Phrases from wassidak (plus 3 merged into TSL-51)
WASSIDAK_MERGE_INTO_TSL51: dict[str, str] = {
    "wait": "null_act",
    "สวัสดี": "สวัสดี_อายุเท่ากันหรือน้อยกว่า",
    "ขอบคุณ": "ขอบคุณ_เปิดมือสองข้าง",
}
WASSIDAK_NEW_PHRASES: dict[str, tuple[str, str]] = {
    "ขอโทษที่มาสาย": ("ขอโทษที่มาสาย", "Sorry I'm late"),
    "คุณกินข้าวแล้วหรือยัง": ("คุณกินข้าวแล้วหรือยัง", "Have you eaten yet?"),
    "คุณจะกลับบ้านกี่โมง": ("คุณจะกลับบ้านกี่โมง", "What time are you going home?"),
    "คุณชื่ออะไร": ("คุณชื่ออะไร", "What is your name?"),
    "คุณทำงานอะไร": ("คุณทำงานอะไร", "What do you do for work?"),
    "คุณสบายดีไหม": ("คุณสบายดีไหม", "How are you?"),
    "คุณอายุเท่าไหร่": ("คุณอายุเท่าไหร่", "How old are you?"),
    "คุณเข้าใจไหม": ("คุณเข้าใจไหม", "Do you understand?"),
    "คุณเหนื่อยไหม": ("คุณเหนื่อยไหม", "Are you tired?"),
    "ฉันกำลังจะกลับบ้าน": ("ฉันกำลังจะกลับบ้าน", "I'm going home"),
    "ฉันกำลังทานข้าว": ("ฉันกำลังทานข้าว", "I'm eating right now"),
    "ฉันขอโทษ": ("ฉันขอโทษ", "I'm sorry"),
    "ฉันทำงานเป็นคนขับรถแท็กซี่": ("ฉันทำงานเป็นคนขับแท็กซี่", "I work as a taxi driver"),
    "ฉันทำงานเป็นช่างทำผม": ("ฉันทำงานเป็นช่างทำผม", "I work as a hairdresser"),
    "ฉันสบายดี": ("ฉันสบายดี", "I'm doing well"),
    "ฉันหิวข้าว": ("ฉันหิวข้าว", "I'm hungry"),
    "ฉันไปหาหมอ": ("ฉันไปหาหมอ", "I'm going to see a doctor"),
    "ฉันไม่สบาย": ("ฉันไม่สบาย", "I'm not feeling well"),
    "ฉันไม่เข้าใจ": ("ฉันไม่เข้าใจ", "I don't understand"),
    "ฉันไม่เป็นไร": ("ฉันไม่เป็นไร", "I'm okay / Never mind"),
    "พรุ่งนี้คุณจะไปไหน": ("พรุ่งนี้คุณจะไปไหน", "Where are you going tomorrow?"),
    "ยินดีที่ได้รู้จัก": ("ยินดีที่ได้รู้จัก", "Nice to meet you"),
    "วันนี้อากาศดี": ("วันนี้อากาศดี", "Nice weather today"),
    "เมื่อวานฉันไปเที่ยว": ("เมื่อวานฉันไปเที่ยว", "Yesterday I went out"),
    "เมื่อวานไปไหนมา": ("เมื่อวานไปไหนมา", "Where did you go yesterday?"),
    "แล้วพบกันใหม่": ("แล้วพบกันใหม่", "See you again"),
    "โชคดี": ("โชคดี", "Good luck"),
    "ไปกินข้าวด้วยกันไหม": ("ไปกินข้าวด้วยกันไหม", "Want to eat together?"),
}

# 87 Curated Everyday Thai Words, Careers, News Figures & Full Thai Alphabet from AruchaK (MIT License)
ARUCHAK_MERGE_INTO_TSL51: dict[str, str] = {
    "hello": "สวัสดี_อายุเท่ากันหรือน้อยกว่า",
    "today": "วันนี้_var_1",
    "อะไร": "อะไร_var_1",
}
ARUCHAK_NEW_WORDS: dict[str, tuple[str, str]] = {
    "rain": ("ฝนตก", "Rain"),
    "cold": ("หนาว", "Cold"),
    "go_back": ("กลับ", "Go back / Return"),
    "รอ": ("รอ", "Wait"),
    "คุย": ("คุย", "Chat / Talk"),
    "ฟัง": ("ฟัง", "Listen"),
    "มอง": ("มอง", "Look / Watch"),
    "ขนม": ("ขนม", "Snack / Dessert"),
    "ขึ้น": ("ขึ้น", "Go up / Up"),
    "ลง": ("ลง", "Go down / Down"),
    "lift": ("ยก", "Lift"),
    "carry": ("แบก", "Carry"),
    "fall": ("ตก", "Fall"),
    "กระโดด": ("กระโดด", "Jump"),
    "ตัด": ("ตัด", "Cut"),
    "จำได้": ("จำได้", "Remember"),
    "แนะนำ": ("แนะนำ", "Introduce / Recommend"),
    "เจอ": ("เจอ", "Meet / Find"),
    "หาย": ("หาย", "Lost / Disappear"),
    "เชื่อ": ("เชื่อ", "Believe / Trust"),
    "อยู่": ("อยู่", "Stay / Be at"),
    "ชน": ("ชน", "Crash / Collide"),
    "ดูเหมือน": ("ดูเหมือน", "Seem / Look like"),
    "ทำหาย": ("ทำหาย", "Lose (something)"),
    "นักเขียนโปรแกรม": ("นักเขียนโปรแกรม", "Programmer"),
    "ปลูก": ("ปลูก", "Plant / Grow"),
    "ผ่าน": ("ผ่าน", "Pass"),
    "พนักงานขาย": ("พนักงานขาย", "Salesperson"),
    "พา": ("พา", "Take / Bring along"),
    "พ่อครัว": ("พ่อครัว", "Chef / Cook"),
    "รวม": ("รวม", "Combine / Total"),
    "วาง": ("วาง", "Put down / Place"),
    "สมัคร": ("สมัคร", "Apply / Register"),
    "เจ้าหน้าที่ตำรวจ": ("เจ้าหน้าที่ตำรวจ", "Police officer"),
    "เนื้อลูกแกะ": ("เนื้อลูกแกะ", "Lamb meat"),
    "เนื้อหมู": ("เนื้อหมู", "Pork"),
    "เฝ้า": ("เฝ้า", "Guard / Watch over"),
    "เศรษฐา ทวีสิน": ("เศรษฐา ทวีสิน", "Srettha Thavisin"),
    "แพทองธาร ชินวัตร": ("แพทองธาร ชินวัตร", "Paetongtarn Shinawatra"),
    "อนุทิน ชาญวีรกูล": ("อนุทิน ชาญวีรกูล", "Anutin Charnvirakul"),
    "ยิ่งลักษณ์ ชินวัตร": ("ยิ่งลักษณ์ ชินวัตร", "Yingluck Shinawatra"),
    "พีระพันธุ์ สาลีรัฐวิภาค": ("พีระพันธุ์ สาลีรัฐวิภาค", "Pirapan Salirathavibhaga"),
    "ศิริกัญญา ตันสกุล": ("ศิริกัญญา ตันสกุล", "Sirikanya Tansakun"),
    "วราวุธ ศิลปะอาชา": ("วราวุธ ศิลปะอาชา", "Varawut Silpa-archa"),
    "สุชัชวีร์ สุวรรณสวัสดิ์": ("สุชัชวีร์ สุวรรณสวัสดิ์", "Suchatvee Suwansawat"),
    "สุวัจน์ ลิปตพัลลภ": ("สุวัจน์ ลิปตพัลลภ", "Suwat Liptapanlop"),
    "ก": ("ตัวอักษร ก", "Thai letter ก"),
    "ข": ("ตัวอักษร ข", "Thai letter ข"),
    "ค": ("ตัวอักษร ค", "Thai letter ค"),
    "ฆ": ("ตัวอักษร ฆ", "Thai letter ฆ"),
    "ง": ("ตัวอักษร ง", "Thai letter ง"),
    "จ": ("ตัวอักษร จ", "Thai letter จ"),
    "ฉ": ("ตัวอักษร ฉ", "Thai letter ฉ"),
    "ช": ("ตัวอักษร ช", "Thai letter ช"),
    "ซ": ("ตัวอักษร ซ", "Thai letter ซ"),
    "ญ": ("ตัวอักษร ญ", "Thai letter ญ"),
    "ฎ": ("ตัวอักษร ฎ", "Thai letter ฎ"),
    "ฏ": ("ตัวอักษร ฏ", "Thai letter ฏ"),
    "ฐ": ("ตัวอักษร ฐ", "Thai letter ฐ"),
    "ฑ": ("ตัวอักษร ฑ", "Thai letter ฑ"),
    "ฒ": ("ตัวอักษร ฒ", "Thai letter ฒ"),
    "ณ": ("ตัวอักษร ณ", "Thai letter ณ"),
    "ด": ("ตัวอักษร ด", "Thai letter ด"),
    "ต": ("ตัวอักษร ต", "Thai letter ต"),
    "ถ": ("ตัวอักษร ถ", "Thai letter ถ"),
    "ท": ("ตัวอักษร ท", "Thai letter ท"),
    "ธ": ("ตัวอักษร ธ", "Thai letter ธ"),
    "น": ("ตัวอักษร น", "Thai letter น"),
    "บ": ("ตัวอักษร บ", "Thai letter บ"),
    "ป": ("ตัวอักษร ป", "Thai letter ป"),
    "ผ": ("ตัวอักษร ผ", "Thai letter ผ"),
    "ฝ": ("ตัวอักษร ฝ", "Thai letter ฝ"),
    "พ": ("ตัวอักษร พ", "Thai letter พ"),
    "ฟ": ("ตัวอักษร ฟ", "Thai letter ฟ"),
    "ภ": ("ตัวอักษร ภ", "Thai letter ภ"),
    "ม": ("ตัวอักษร ม", "Thai letter ม"),
    "ย": ("ตัวอักษร ย", "Thai letter ย"),
    "ร": ("ตัวอักษร ร", "Thai letter ร"),
    "ล": ("ตัวอักษร ล", "Thai letter ล"),
    "ว": ("ตัวอักษร ว", "Thai letter ว"),
    "ศ": ("ตัวอักษร ศ", "Thai letter ศ"),
    "ษ": ("ตัวอักษร ษ", "Thai letter ษ"),
    "ส": ("ตัวอักษร ส", "Thai letter ส"),
    "ห": ("ตัวอักษร ห", "Thai letter ห"),
    "ฬ": ("ตัวอักษร ฬ", "Thai letter ฬ"),
    "อ": ("ตัวอักษร อ", "Thai letter อ"),
    "ฮ": ("ตัวอักษร ฮ", "Thai letter ฮ"),
}


def normalize_raw_arrays(
    sh_raw: np.ndarray,  # (N, 4): [l_sh_x, l_sh_y, r_sh_x, r_sh_y] (NaN if missing)
    lh_raw: np.ndarray,  # (N, 21, 3) (NaN if missing)
    rh_raw: np.ndarray,  # (N, 21, 3) (NaN if missing)
    width_px: float,
    height_px: float,
) -> np.ndarray | None:
    """
    Core unified normalization -> (24, 128) float32 tensor.
    Exact 1:1 parity with `src/ai/tsl51Onnx.ts:buildTsl51InputTensor`!
    """
    n_total = sh_raw.shape[0]
    if n_total < 2:
        return None

    hw = float(height_px / width_px) if (width_px > 0 and height_px > 0) else 0.75
    sh = sh_raw.astype(np.float32).copy()
    lh = lh_raw.astype(np.float32).copy()
    rh = rh_raw.astype(np.float32).copy()

    sh[:, 1] *= hw
    sh[:, 3] *= hw
    lh[:, :, 1] *= hw
    rh[:, :, 1] *= hw

    valid_sh = (
        np.isfinite(sh[:, 0]) & np.isfinite(sh[:, 1]) &
        np.isfinite(sh[:, 2]) & np.isfinite(sh[:, 3])
    )
    if np.any(valid_sh):
        ox = float(np.median((sh[valid_sh, 0] + sh[valid_sh, 2]) / 2.0))
        oy = float(np.median((sh[valid_sh, 1] + sh[valid_sh, 3]) / 2.0))
        widths = np.hypot(
            sh[valid_sh, 0] - sh[valid_sh, 2],
            sh[valid_sh, 1] - sh[valid_sh, 3],
        )
        scale = float(max(np.median(widths), 0.10))
    else:
        ox, oy, scale = 0.5, 0.5 * hw, 0.25

    lh_pres = (np.isfinite(lh[:, 0, 0]) & np.isfinite(lh[:, 0, 1])).astype(np.float32)
    rh_pres = (np.isfinite(rh[:, 0, 0]) & np.isfinite(rh[:, 0, 1])).astype(np.float32)

    def norm_hand(h_arr: np.ndarray, pres: np.ndarray) -> np.ndarray:
        out = np.zeros_like(h_arr, dtype=np.float32)
        valid = pres > 0.5
        if np.any(valid):
            out[valid, :, 0] = (h_arr[valid, :, 0] - ox) / scale
            out[valid, :, 1] = (h_arr[valid, :, 1] - oy) / scale
            z0 = np.where(np.isfinite(h_arr[valid, 0:1, 2]), h_arr[valid, 0:1, 2], 0.0)
            out[valid, :, 2] = (h_arr[valid, :, 2] - z0) / scale
            out = np.where(np.isfinite(out), out, 0.0)
            out = np.clip(out, -4.0, 4.0)
        return out

    lh_norm = norm_hand(lh, lh_pres)
    rh_norm = norm_hand(rh, rh_pres)

    for h_norm, pres in ((lh_norm, lh_pres), (rh_norm, rh_pres)):
        valid = pres > 0.5
        if np.any(valid):
            wy = h_norm[valid, 0, 1]
            if float(np.min(wy)) > REST_Y_THRESH and float(np.max(wy) - np.min(wy)) < REST_Y_RANGE:
                pres[:] = 0.0
                h_norm[:] = 0.0

    active = (
        ((lh_pres > 0.5) & (lh_norm[:, 0, 1] < REST_Y_THRESH)) |
        ((rh_pres > 0.5) & (rh_norm[:, 0, 1] < REST_Y_THRESH))
    )
    active_idx = np.where(active)[0]
    if len(active_idx) >= 4:
        first_a = int(active_idx[0])
        last_a = int(active_idx[-1])
        margin = max(2, int(round(0.08 * (last_a - first_a + 1))))
        start = max(0, first_a - margin)
        end = min(n_total, last_a + margin + 1)
    else:
        start, end = 0, n_total

    feat = np.concatenate(
        [
            lh_norm[start:end].reshape(-1, 63),
            rh_norm[start:end].reshape(-1, 63),
            lh_pres[start:end, None],
            rh_pres[start:end, None],
        ],
        axis=1,
    ).astype(np.float32)

    n = feat.shape[0]
    if n == SEQ_LEN:
        return feat
    if n == 1:
        return np.repeat(feat, SEQ_LEN, axis=0)
    src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    out = np.empty((SEQ_LEN, FEAT_DIM), dtype=np.float32)
    for d in range(FEAT_DIM):
        out[:, d] = np.interp(dst_t, src_t, feat[:, d])

    lh_on = out[:, 126] >= 0.5
    rh_on = out[:, 127] >= 0.5
    out[:, 126] = lh_on.astype(np.float32)
    out[:, 127] = rh_on.astype(np.float32)
    out[~lh_on, 0:63] = 0.0
    out[~rh_on, 63:126] = 0.0
    return out


def normalize_landmark_df(df: pd.DataFrame, width_px: float, height_px: float) -> np.ndarray | None:
    if len(df) < 2:
        return None
    sh_raw = df.reindex(columns=SHOULDER_COLS).to_numpy(dtype=np.float32)
    lh_raw = df.reindex(columns=LH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    rh_raw = df.reindex(columns=RH_COLS).to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    return normalize_raw_arrays(sh_raw, lh_raw, rh_raw, width_px, height_px)


def normalize_holistic_1662(seq: np.ndarray, width_px: float = 640.0, height_px: float = 480.0) -> np.ndarray | None:
    """Converts standard MediaPipe Holistic (N, 1662) .npy sequence to exact (24, 128) v4 tensor."""
    if seq.ndim != 2 or seq.shape[1] != 1662 or seq.shape[0] < 2:
        return None
    N = seq.shape[0]
    pose = seq[:, :132].reshape(N, 33, 4)
    sh_raw = np.full((N, 4), np.nan, dtype=np.float32)
    pose_valid = (pose[:, 11, 0] != 0.0) & (pose[:, 12, 0] != 0.0)
    sh_raw[pose_valid, 0] = pose[pose_valid, 11, 0]
    sh_raw[pose_valid, 1] = pose[pose_valid, 11, 1]
    sh_raw[pose_valid, 2] = pose[pose_valid, 12, 0]
    sh_raw[pose_valid, 3] = pose[pose_valid, 12, 1]

    lh = seq[:, 1536:1599].reshape(N, 21, 3).astype(np.float32).copy()
    rh = seq[:, 1599:1662].reshape(N, 21, 3).astype(np.float32).copy()
    lh_absent = ~np.any(lh != 0.0, axis=(1, 2))
    rh_absent = ~np.any(rh != 0.0, axis=(1, 2))
    lh[lh_absent] = np.nan
    rh[rh_absent] = np.nan

    return normalize_raw_arrays(sh_raw, lh, rh, width_px, height_px)


def build_zip_index(zip_paths: list[Path]) -> tuple[dict[str, tuple[zipfile.ZipFile, str]], list[zipfile.ZipFile]]:
    index: dict[str, tuple[zipfile.ZipFile, str]] = {}
    handles: list[zipfile.ZipFile] = []
    for zp in zip_paths:
        if not zp.exists():
            continue
        zf = zipfile.ZipFile(zp, "r")
        handles.append(zf)
        for member in zf.namelist():
            if member.endswith(".csv"):
                index[Path(member).name] = (zf, member)
    return index, handles


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Load TSL-51 metadata
    expert_df = pd.read_csv(RAW_TSL51 / "metadata" / "expert_metadata.csv")
    user_df = pd.read_csv(RAW_TSL51 / "metadata" / "user_sign_metadata.csv")
    expert_df["sign_id"] = expert_df["sign_id"].astype(str).str.strip()
    user_df["sign_id"] = user_df["sign_id"].astype(str).str.strip()

    ep = expert_df[expert_df["source_group"] == "expert-primary"].copy()
    sc = expert_df[expert_df["source_group"] == "web-scraped"].copy()
    sc_no_flip = sc[~sc["augmentation_type"].astype(str).str.lower().str.contains("hflip|mirror", na=False)].copy()

    # Discover available AruchaK .npz files
    aruchak_available = [
        name for name in ARUCHAK_NEW_WORDS
        if (RAW_ARUCHAK / f"{name}.npz").exists()
    ]
    wassidak_available = [
        name for name in WASSIDAK_NEW_PHRASES
        if (RAW_WASSIDAK / name).is_dir()
    ]

    # Build canonical label map:
    # First 52 IDs = exact canonical sorted TSL-51 IDs (100% backward compatible!)
    tsl51_ids = sorted(set(ep["sign_id"]).union(set(user_df["sign_id"])))
    label_map: list[dict] = []
    class_to_idx: dict[str, int] = {}

    for sid in tsl51_ids:
        idx = len(label_map)
        th, en = TSL51_GLOSS.get(sid, (sid.split("_")[0], sid))
        class_to_idx[sid] = idx
        label_map.append({
            "id": idx,
            "sign_id": sid,
            "thai": th,
            "english": en,
            "is_null": sid == "null_act",
            "source": "tsl51",
        })

    for phrase in sorted(wassidak_available):
        sid = f"phrase_{phrase}"
        idx = len(label_map)
        th, en = WASSIDAK_NEW_PHRASES[phrase]
        class_to_idx[sid] = idx
        label_map.append({
            "id": idx,
            "sign_id": sid,
            "thai": th,
            "english": en,
            "is_null": False,
            "source": "wassidak_phrases",
        })

    for word in sorted(aruchak_available):
        sid = f"vocab_{word}"
        idx = len(label_map)
        th, en = ARUCHAK_NEW_WORDS[word]
        class_to_idx[sid] = idx
        label_map.append({
            "id": idx,
            "sign_id": sid,
            "thai": th,
            "english": en,
            "is_null": False,
            "source": "aruchak_mit",
        })

    print(
        f"Canonical v4 Expanded Vocabulary: {len(label_map)} classes total "
        f"(51 TSL-51 + 1 null + {len(wassidak_available)} Thai phrases + {len(aruchak_available)} everyday words)",
        flush=True,
    )

    # 2. Load TSL-51 splits (exact same leakage-free video-grouped split!)
    orig_ep = ep[ep["is_augmented"] == False].copy()
    signers_per_sign = orig_ep.groupby("sign_id")["signer_name"].nunique().to_dict()
    rare_signs = {s for s, cnt in signers_per_sign.items() if cnt < 2} | {"null_act"}

    val_orig_ids: set[str] = set()
    train_orig_ids: set[str] = set()
    for (sign_id, signer_name), grp in orig_ep.groupby(["sign_id", "signer_name"]):
        vids = sorted(grp["original_video_id"].unique().tolist())
        rng.shuffle(vids)
        n_val = max(1, int(round(len(vids) * 0.2))) if len(vids) >= 3 else 0
        for v in vids[:n_val]:
            val_orig_ids.add(v)
        for v in vids[n_val:]:
            train_orig_ids.add(v)
    assert len(val_orig_ids & train_orig_ids) == 0

    train_rows = []
    for _, grp in ep[ep["original_video_id"].isin(train_orig_ids)].groupby("original_video_id"):
        origs = grp[grp["is_augmented"] == False]
        augs = grp[grp["is_augmented"] == True]
        train_rows.append(origs)
        cap = MAX_AUG_RARE if str(grp["sign_id"].iloc[0]) in rare_signs else MAX_AUG_PRIMARY
        if len(augs) > 0:
            train_rows.append(augs.sample(n=min(cap, len(augs)), random_state=SEED))

    scraped_rows = []
    for _, grp in sc_no_flip.groupby("original_video_id"):
        origs = grp[grp["is_augmented"] == False]
        augs = grp[grp["is_augmented"] == True]
        scraped_rows.append(origs)
        if len(augs) > 0:
            scraped_rows.append(augs.sample(n=min(MAX_AUG_SCRAPED, len(augs)), random_state=SEED))

    train_experts_meta = pd.concat(train_rows + scraped_rows, ignore_index=True)
    val_meta = orig_ep[orig_ep["original_video_id"].isin(val_orig_ids)].copy()
    user_calib_meta = user_df[user_df["subset"] == "calib"].copy()
    user_test_meta = user_df[user_df["subset"] == "test"].copy()

    zip_index, zip_handles = build_zip_index([
        RAW_TSL51 / "landmarks" / "expert_primary_02.zip",
        RAW_TSL51 / "landmarks" / "expert_primary_03.zip",
        RAW_TSL51 / "landmarks" / "expert_scraped.zip",
    ])

    def load_zip_split(meta: pd.DataFrame, split_name: str) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for i, row in enumerate(meta.itertuples(index=False), start=1):
            entry = zip_index.get(Path(str(row.landmark_path)).name)
            if not entry:
                continue
            zf, member = entry
            try:
                with zf.open(member) as fp:
                    df = pd.read_csv(io.BytesIO(fp.read()))
                w = float(row.width_extracted) if pd.notna(row.width_extracted) else 1280.0
                h = float(row.height_extracted) if pd.notna(row.height_extracted) else 720.0
                arr = normalize_landmark_df(df, w, h)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
            except Exception:
                pass
            if i % 4000 == 0:
                print(f"  [{split_name}] processed {i}/{len(meta)}...", flush=True)
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    def load_user_split(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for row in meta.itertuples(index=False):
            p = RAW_TSL51 / str(row.landmark_path)
            if not p.exists():
                p = RAW_TSL51 / "landmarks" / "user_sign" / Path(str(row.landmark_path)).name
            if not p.exists():
                continue
            try:
                df = pd.read_csv(p)
                w = float(row.width_extracted) if pd.notna(row.width_extracted) else 640.0
                h = float(row.height_extracted) if pd.notna(row.height_extracted) else 480.0
                arr = normalize_landmark_df(df, w, h)
                if arr is not None:
                    xs.append(arr)
                    ys.append(class_to_idx[str(row.sign_id)])
            except Exception:
                pass
        return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

    try:
        X_tsl_train, y_tsl_train = load_zip_split(train_experts_meta, "tsl51_train")
        X_val, y_val = load_zip_split(val_meta, "tsl51_val")
        X_calib, y_calib = load_user_split(user_calib_meta)
        X_tsl_test, y_tsl_test = load_user_split(user_test_meta)
    finally:
        for zf in zip_handles:
            zf.close()

    # 3. Load wassidak (28 new phrases + 3 merged into TSL-51), strict 80/20 clip split!
    X_extra_tr_list, y_extra_tr_list = [], []
    X_extra_te_list, y_extra_te_list = [], []

    if RAW_WASSIDAK.is_dir():
        print("Processing wassidak 31 Thai conversation phrases...", flush=True)
        for folder in sorted(RAW_WASSIDAK.iterdir()):
            if not folder.is_dir():
                continue
            name = folder.name
            if name in WASSIDAK_MERGE_INTO_TSL51:
                cls_id = class_to_idx[WASSIDAK_MERGE_INTO_TSL51[name]]
                is_new = False
            elif name in WASSIDAK_NEW_PHRASES:
                cls_id = class_to_idx[f"phrase_{name}"]
                is_new = True
            else:
                continue

            clip_dirs = sorted(
                [c for c in folder.iterdir() if c.is_dir()],
                key=lambda p: int(p.name) if p.name.isdigit() else 999,
            )
            clips_norm = []
            for cdir in clip_dirs:
                fpaths = sorted(cdir.glob("*.npy"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999)
                if len(fpaths) < 6:
                    continue
                seq = np.stack([np.load(fp) for fp in fpaths], axis=0)
                arr = normalize_holistic_1662(seq, 640.0, 480.0)
                if arr is not None:
                    clips_norm.append(arr)
            if not clips_norm:
                continue
            perm = rng.permutation(len(clips_norm))
            n_test = max(2, int(round(len(clips_norm) * 0.2)))
            te_idx = perm[:n_test]
            tr_idx = perm[n_test:]
            for idx in tr_idx:
                X_extra_tr_list.append(clips_norm[idx])
                y_extra_tr_list.append(cls_id)
            if is_new:
                for idx in te_idx:
                    X_extra_te_list.append(clips_norm[idx])
                    y_extra_te_list.append(cls_id)

    # 4. Load AruchaK (up to 87 new Thai words + 3 merged into TSL-51, MIT license), strict 80/20 clip split!
    if RAW_ARUCHAK.is_dir():
        print(f"Processing {len(aruchak_available)} AruchaK MIT Thai words + merges...", flush=True)
        for word, target_tsl_id in ARUCHAK_MERGE_INTO_TSL51.items():
            npz_path = RAW_ARUCHAK / f"{word}.npz"
            if not npz_path.exists() or target_tsl_id not in class_to_idx:
                continue
            cls_id = class_to_idx[target_tsl_id]
            raw_clips = np.load(npz_path)["clips"]
            for seq in raw_clips:
                arr = normalize_holistic_1662(seq, 640.0, 480.0)
                if arr is not None:
                    X_extra_tr_list.append(arr)
                    y_extra_tr_list.append(cls_id)

        for word in sorted(aruchak_available):
            cls_id = class_to_idx[f"vocab_{word}"]
            raw_clips = np.load(RAW_ARUCHAK / f"{word}.npz")["clips"]
            clips_norm = []
            for seq in raw_clips:
                arr = normalize_holistic_1662(seq, 640.0, 480.0)
                if arr is not None:
                    clips_norm.append(arr)
            if len(clips_norm) < 4:
                continue
            perm = rng.permutation(len(clips_norm))
            n_test = max(2, int(round(len(clips_norm) * 0.2)))
            te_idx = perm[:n_test]
            tr_idx = perm[n_test:]
            for idx in tr_idx:
                X_extra_tr_list.append(clips_norm[idx])
                y_extra_tr_list.append(cls_id)
            for idx in te_idx:
                X_extra_te_list.append(clips_norm[idx])
                y_extra_te_list.append(cls_id)

    X_extra_tr = np.stack(X_extra_tr_list, axis=0)
    y_extra_tr = np.array(y_extra_tr_list, dtype=np.int64)
    X_extra_te = np.stack(X_extra_te_list, axis=0)
    y_extra_te = np.array(y_extra_te_list, dtype=np.int64)

    print(
        f"\nLoaded v4 TSL-100 tensors ({len(label_map)} classes, T={SEQ_LEN}, D={FEAT_DIM}):\n"
        f"  TSL-51 train (experts+dicts): {X_tsl_train.shape}\n"
        f"  TSL-51 val   (expert origs):  {X_val.shape}\n"
        f"  TSL-51 calib (webcam 156):    {X_calib.shape}\n"
        f"  TSL-51 test  (heldout 391):   {X_tsl_test.shape}\n"
        f"  Extra train  (wassidak+MIT):  {X_extra_tr.shape}\n"
        f"  Extra test   (heldout 20%):   {X_extra_te.shape}",
        flush=True,
    )

    np.savez_compressed(
        PROC_DIR / "tsl51_clean_splits.npz",
        X_train=X_tsl_train,
        y_train=y_tsl_train,
        X_val=X_val,
        y_val=y_val,
        X_calib=X_calib,
        y_calib=y_calib,
        X_test=X_tsl_test,
        y_test=y_tsl_test,
        X_extra_train=X_extra_tr,
        y_extra_train=y_extra_tr,
        X_extra_test=X_extra_te,
        y_extra_test=y_extra_te,
    )

    (PROC_DIR / "label_map.json").write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metadata = {
        "dataset": f"SIGNLINK TSL-{len(label_map)-1} Multi-Source v4 (TSL-51 + wassidak Thai Phrases + AruchaK MIT Everyday Vocab)",
        "sources": [
            "Namonpas/thai-sign-language-tsl51 (Chulalongkorn Univ. · CC BY-NC-SA 4.0 · 51 words + null)",
            f"wassidak/Thai-sign-language-translator ({len(wassidak_available)} everyday Thai phrases)",
            f"AruchaK/Mediapipe_ThaiHandSign (MIT License · {len(aruchak_available)} everyday Thai verbs/nouns)",
        ],
        "license": "CC BY-NC-SA 4.0 (Non-commercial research & educational use only)",
        "seq_len": SEQ_LEN,
        "feature_dim": FEAT_DIM,
        "num_classes": len(label_map),
        "vocab_size": len(label_map) - 1,
        "splits": {
            "tsl51_train": int(len(y_tsl_train)),
            "tsl51_val": int(len(y_val)),
            "tsl51_webcam_calib": int(len(y_calib)),
            "tsl51_heldout_test": int(len(y_tsl_test)),
            "extra_train_orig": int(len(y_extra_tr)),
            "extra_heldout_test": int(len(y_extra_te)),
        },
    }
    (PROC_DIR / "dataset_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved v4 TSL-{len(label_map)-1} dataset -> {PROC_DIR}", flush=True)


if __name__ == "__main__":
    main()
