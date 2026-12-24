"""
Downloads 21 curated everyday Thai Sign Language words from AruchaK/Mediapipe_ThaiHandSign
(MIT License, MediaPipe Holistic 1662-dim landmarks) into compact per-class .npz files
at `ml/data/raw_aruchak/`.
"""

from __future__ import annotations

import io
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "raw_aruchak"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROOT_FOLDER_ID = "1KYh-4drGo-J1xYOIgOe9ldKfKVsviWBA"
CLIPS_PER_WORD = 10
FRAME_STRIDE = 3  # 10 frames out of 30 (interpolated cleanly to T=24)

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})
_ADAPTER = HTTPAdapter(pool_connections=40, pool_maxsize=40)
_SESSION.mount("https://", _ADAPTER)
_SESSION.mount("http://", _ADAPTER)

TARGET_WORDS: dict[str, tuple[str, str]] = {
    # 21 Original curated everyday words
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
    # 3 Multi-signer boosts merged into TSL-51
    "hello": ("สวัสดี", "Hello"),
    "today": ("วันนี้", "Today"),
    "อะไร": ("อะไร", "What"),
    # 16 Everyday actions, careers & food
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
    # 9 Thai news & political figures
    "เศรษฐา ทวีสิน": ("เศรษฐา ทวีสิน", "Srettha Thavisin"),
    "แพทองธาร ชินวัตร": ("แพทองธาร ชินวัตร", "Paetongtarn Shinawatra"),
    "อนุทิน ชาญวีรกูล": ("อนุทิน ชาญวีรกูล", "Anutin Charnvirakul"),
    "ยิ่งลักษณ์ ชินวัตร": ("ยิ่งลักษณ์ ชินวัตร", "Yingluck Shinawatra"),
    "พีระพันธุ์ สาลีรัฐวิภาค": ("พีระพันธุ์ สาลีรัฐวิภาค", "Pirapan Salirathavibhaga"),
    "ศิริกัญญา ตันสกุล": ("ศิริกัญญา ตันสกุล", "Sirikanya Tansakun"),
    "วราวุธ ศิลปะอาชา": ("วราวุธ ศิลปะอาชา", "Varawut Silpa-archa"),
    "สุชัชวีร์ สุวรรณสวัสดิ์": ("สุชัชวีร์ สุวรรณสวัสดิ์", "Suchatvee Suwansawat"),
    "สุวัจน์ ลิปตพัลลภ": ("สุวัจน์ ลิปตพัลลภ", "Suwat Liptapanlop"),
    # 41 Thai alphabet fingerspelling consonants (ก-ฮ)
    "ก": ("ตัวอักษร ก", "Thai letter ก (Ko Kai)"),
    "ข": ("ตัวอักษร ข", "Thai letter ข (Kho Khai)"),
    "ค": ("ตัวอักษร ค", "Thai letter ค (Kho Khwai)"),
    "ฆ": ("ตัวอักษร ฆ", "Thai letter ฆ (Kho Rakhang)"),
    "ง": ("ตัวอักษร ง", "Thai letter ง (Ngo Ngu)"),
    "จ": ("ตัวอักษร จ", "Thai letter จ (Cho Chan)"),
    "ฉ": ("ตัวอักษร ฉ", "Thai letter ฉ (Cho Ching)"),
    "ช": ("ตัวอักษร ช", "Thai letter ช (Cho Chang)"),
    "ซ": ("ตัวอักษร ซ", "Thai letter ซ (So So)"),
    "ญ": ("ตัวอักษร ญ", "Thai letter ญ (Yo Ying)"),
    "ฎ": ("ตัวอักษร ฎ", "Thai letter ฎ (Do Chada)"),
    "ฏ": ("ตัวอักษร ฏ", "Thai letter ฏ (To Patak)"),
    "ฐ": ("ตัวอักษร ฐ", "Thai letter ฐ (Tho Than)"),
    "ฑ": ("ตัวอักษร ฑ", "Thai letter ฑ (Tho Montho)"),
    "ฒ": ("ตัวอักษร ฒ", "Thai letter ฒ (Tho Phuthao)"),
    "ณ": ("ตัวอักษร ณ", "Thai letter ณ (No Nen)"),
    "ด": ("ตัวอักษร ด", "Thai letter ด (Do Dek)"),
    "ต": ("ตัวอักษร ต", "Thai letter ต (To Tao)"),
    "ถ": ("ตัวอักษร ถ", "Thai letter ถ (Tho Thung)"),
    "ท": ("ตัวอักษร ท", "Thai letter ท (Tho Thahan)"),
    "ธ": ("ตัวอักษร ธ", "Thai letter ธ (Tho Thong)"),
    "น": ("ตัวอักษร น", "Thai letter น (No Nu)"),
    "บ": ("ตัวอักษร บ", "Thai letter บ (Bo Baimai)"),
    "ป": ("ตัวอักษร ป", "Thai letter ป (Po Pla)"),
    "ผ": ("ตัวอักษร ผ", "Thai letter ผ (Pho Phung)"),
    "ฝ": ("ตัวอักษร ฝ", "Thai letter ฝ (Fo Fa)"),
    "พ": ("ตัวอักษร พ", "Thai letter พ (Pho Phan)"),
    "ฟ": ("ตัวอักษร ฟ", "Thai letter ฟ (Fo Fan)"),
    "ภ": ("ตัวอักษร ภ", "Thai letter ภ (Pho Samphao)"),
    "ม": ("ตัวอักษร ม", "Thai letter ม (Mo Ma)"),
    "ย": ("ตัวอักษร ย", "Thai letter ย (Yo Yak)"),
    "ร": ("ตัวอักษร ร", "Thai letter ร (Ro Ruea)"),
    "ล": ("ตัวอักษร ล", "Thai letter ล (Lo Ling)"),
    "ว": ("ตัวอักษร ว", "Thai letter ว (Wo Waen)"),
    "ศ": ("ตัวอักษร ศ", "Thai letter ศ (So Sala)"),
    "ษ": ("ตัวอักษร ษ", "Thai letter ษ (So Ruesi)"),
    "ส": ("ตัวอักษร ส", "Thai letter ส (So Suea)"),
    "ห": ("ตัวอักษร ห", "Thai letter ห (Ho Hip)"),
    "ฬ": ("ตัวอักษร ฬ", "Thai letter ฬ (Lo Chula)"),
    "อ": ("ตัวอักษร อ", "Thai letter อ (O Ang)"),
    "ฮ": ("ตัวอักษร ฮ", "Thai letter ฮ (Ho Nokhuk)"),
}


def list_folder(fid: str) -> list[tuple[str, str]]:
    url = f"https://drive.google.com/embeddedfolderview?id={fid}#list"
    for attempt in range(3):
        try:
            resp = _SESSION.get(url, timeout=20)
            resp.raise_for_status()
            html = resp.text
            return list(zip(
                re.findall(r'<div class="flip-entry-title">(.*?)</div>', html),
                re.findall(r'id="entry-([^"]+)"', html),
            ))
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return []


def download_npy(fid: str) -> np.ndarray | None:
    url = f"https://drive.google.com/uc?export=download&id={fid}"
    for attempt in range(3):
        try:
            resp = _SESSION.get(url, timeout=20)
            raw = resp.content
            if raw[:6] != b"\x93NUMPY":
                time.sleep(1.0 * (attempt + 1))
                continue
            return np.load(io.BytesIO(raw)).astype(np.float32)
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    return None


def download_word(name: str, fid: str) -> int:
    out_path = OUT_DIR / f"{name}.npz"
    if out_path.exists():
        data = np.load(out_path)["clips"]
        print(f"  [cached] {name}: {data.shape}", flush=True)
        return len(data)

    clip_folders = sorted(
        list_folder(fid),
        key=lambda x: int(x[0]) if x[0].isdigit() else 999,
    )[:CLIPS_PER_WORD]

    # Fetch clip file lists in parallel
    with ThreadPoolExecutor(max_workers=12) as ex:
        raw_lists = list(ex.map(lambda c: list_folder(c[1]), clip_folders))

    clip_file_lists = []
    for raw_files in raw_lists:
        files = sorted(
            [f for f in raw_files if f[0].endswith(".npy")],
            key=lambda x: int(x[0].split(".")[0]) if x[0].split(".")[0].isdigit() else 999,
        )[::FRAME_STRIDE]
        if len(files) >= 8:
            clip_file_lists.append(files)

    # Flatten all frames across all clips into one parallel keep-alive pool
    flat_tasks = [(ci, fid_f) for ci, flist in enumerate(clip_file_lists) for _, fid_f in flist]
    per_clip: list[list[np.ndarray]] = [[] for _ in clip_file_lists]
    with ThreadPoolExecutor(max_workers=32) as ex:
        results = list(ex.map(lambda item: (item[0], download_npy(item[1])), flat_tasks))
    for ci, arr in results:
        if arr is not None and arr.shape == (1662,):
            per_clip[ci].append(arr)

    all_clips = [np.stack(frames, axis=0) for frames in per_clip if len(frames) >= 6]

    if all_clips:
        # Pad/trim to common frame count for neat saving, or store object array
        min_len = min(c.shape[0] for c in all_clips)
        stacked = np.stack([c[:min_len] for c in all_clips], axis=0)
        np.savez_compressed(out_path, clips=stacked)
        print(f"  [saved] {name} ({TARGET_WORDS[name][0]}): {stacked.shape}", flush=True)
        return len(stacked)
    print(f"  [WARN] {name}: 0 clips downloaded", flush=True)
    return 0


def main() -> None:
    t0 = time.perf_counter()
    root_entries = dict(list_folder(ROOT_FOLDER_ID))
    print(f"Found {len(root_entries)} folders in AruchaK MP_DATA3; fetching {len(TARGET_WORDS)} curated words...", flush=True)
    ok_words = 0
    for name in TARGET_WORDS:
        fid = root_entries.get(name)
        if not fid:
            print(f"  [MISSING] {name}", flush=True)
            continue
        n = download_word(name, fid)
        if n > 0:
            ok_words += 1
    print(f"Done in {time.perf_counter() - t0:.1f}s! Downloaded {ok_words}/{len(TARGET_WORDS)} words -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
