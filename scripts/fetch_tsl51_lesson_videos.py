"""
Download and transcode verified, non-scraped Thai Sign Language (TSL-51)
instructional videos from Hugging Face (Namonpas/thai-sign-language-tsl51)
into lightweight browser-native H.264 MP4 clips for SIGNLINK Academy.

Dataset source: https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51
License: CC BY-NC-SA 4.0 (Non-commercial research & educational use only).
"""

from __future__ import annotations

import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

HF_BASE = (
    "https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51/resolve/main/"
)
OUT_DIR = Path(__file__).resolve().parents[1] / "public" / "videos" / "tsl51"

CLIPS: list[tuple[str, str, str]] = [
    ("hello-wave.mp4", "videos/user_sign/สวัสดี_อายุเท่ากันหรือน้อยกว่า_0.mp4", "สวัสดี (Hello)"),
    ("me-point.mp4", "videos/user_sign/ฉัน_var_1_0.mp4", "ฉัน / ผม (I / Me)"),
    ("name-sign.mp4", "videos/user_sign/ชื่อ_var_1_0.mp4", "ชื่อ (Name)"),
    (
        "intro-sentence.mp4",
        "videos/user_sentence/สวัสดี_อายุเท่ากันหรือน้อยกว่า__ฉัน_var_1__สบายดี_var_1_no_space_0.mp4",
        "ประโยค: สวัสดี ฉัน สบายดี",
    ),
    ("fine-well.mp4", "videos/user_sign/สบายดี_var_1_0.mp4", "สบายดี (Fine / Well)"),
    ("thank-you.mp4", "videos/user_sign/ขอบคุณ_เปิดมือสองข้าง_0.mp4", "ขอบคุณ (Thank you)"),
    ("sorry-chest.mp4", "videos/user_sign/ขอโทษ_อายุเท่ากันหรือน้อยกว่า_0.mp4", "ขอโทษ (Sorry)"),
    ("good-yes.mp4", "videos/user_sign/ดี_var_1_0.mp4", "ดี (Good)"),
    ("no-stop.mp4", "videos/user_sign/อย่า_var_1_0.mp4", "อย่า / ไม่เอา (Don't)"),
    ("eat-food.mp4", "videos/user_sign/กิน_var_1_0.mp4", "กิน (Eat)"),
    ("drink-water.mp4", "videos/user_sign/น้ำ_var_1_0.mp4", "น้ำ / ดื่มน้ำ (Water)"),
    ("where-sign.mp4", "videos/user_sign/ที่ไหน_var_1_0.mp4", "ที่ไหน (Where)"),
    ("what-sign.mp4", "videos/user_sign/อะไร_var_1_0.mp4", "อะไร (What)"),
    ("tsl-learn.mp4", "videos/user_sign/ภาษามือ_var_1_0.mp4", "ภาษามือ (Sign language)"),
    ("call-sign.mp4", "videos/user_sign/เรียก_var_1_0.mp4", "เรียก / ติดต่อ (Call)"),
    (
        "daily-sentence.mp4",
        "videos/user_sentence/ขอบคุณ_เปิดมือสองข้าง__ฉัน_var_1__สบายดี_var_1_no_space_0.mp4",
        "ประโยค: ขอบคุณ ฉัน สบายดี",
    ),
]


def download_and_transcode(out_name: str, remote_rel: str) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / out_name
    url = HF_BASE + urllib.parse.quote(remote_rel, safe="/")

    with tempfile.TemporaryDirectory() as tmp:
        raw_path = Path(tmp) / "raw.mp4"
        req = urllib.request.Request(url, headers={"User-Agent": "SIGNLINK-Academy/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_path.write_bytes(resp.read())

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(raw_path),
            "-vf",
            "scale=-2:360",
            "-c:v",
            "libx264",
            "-profile:v",
            "baseline",
            "-level",
            "3.0",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "28",
            "-preset",
            "medium",
            "-an",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        return out_path.stat().st_size


def write_attribution(sizes: dict[str, int]) -> None:
    lines = [
        "# Authentic Thai Sign Language Video Attribution",
        "",
        "- **Source Dataset:** TSL-51 (`Namonpas/thai-sign-language-tsl51`, Chulalongkorn University)",
        "- **Repository URL:** https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51",
        "- **License:** `CC BY-NC-SA 4.0` (Attribution-NonCommercial-ShareAlike 4.0 International — strictly for non-commercial educational and research use)",
        "- **Processing:** Transcoded from original `mp4v` clips to web-compatible H.264 (`avc1`, `yuv420p`, 360p, muted, `faststart`) using `scripts/fetch_tsl51_lesson_videos.py`. No third-party scraped dictionary videos were used.",
        "",
        "| Local File | Sign | Original Dataset Path | Size (KB) |",
        "|---|---|---|---:|",
    ]
    for out_name, remote_rel, label in CLIPS:
        kb = sizes.get(out_name, 0) / 1024.0
        lines.append(f"| `{out_name}` | {label} | `{remote_rel}` | {kb:.1f} |")
    (OUT_DIR / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    sizes: dict[str, int] = {}
    total_bytes = 0
    for out_name, remote_rel, label in CLIPS:
        size = download_and_transcode(out_name, remote_rel)
        sizes[out_name] = size
        total_bytes += size
        print(f"OK  {out_name:22s} ({size / 1024:6.1f} KB) <- {label}")
    write_attribution(sizes)
    print(f"\nDone: {len(CLIPS)} clips, total {total_bytes / (1024 * 1024):.2f} MB -> {OUT_DIR}")


if __name__ == "__main__":
    main()
