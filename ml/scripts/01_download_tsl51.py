"""
Phase 2.1: Download ONLY verified, clean, non-scraped TSL-51 landmark files from Hugging Face.
License: CC BY-NC-SA 4.0 (Non-commercial research use only).
Source: https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51

EXPLICITLY EXCLUDES `landmarks/expert_scraped.zip` (web-scraped third-party dictionary data)
to avoid copyright contamination and cross-dataset leakage.
"""

from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_tsl51"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print(f"Downloading clean TSL-51 subset (NO scraped data) -> {RAW_DIR}")
    snapshot_download(
        repo_id="Namonpas/thai-sign-language-tsl51",
        repo_type="dataset",
        local_dir=str(RAW_DIR),
        allow_patterns=[
            "README.md",
            "metadata/expert_metadata.csv",
            "metadata/user_sign_metadata.csv",
            "metadata/sentence_metadata.csv",
            "landmarks/expert_primary_02.zip",
            "landmarks/expert_primary_03.zip",
            "landmarks/user_sign/*.csv",
        ],
        ignore_patterns=[
            "landmarks/expert_scraped.zip",
            "videos/*",
        ],
    )
    print("Download complete!")
    for sub in ["metadata", "landmarks"]:
        p = RAW_DIR / sub
        if p.exists():
            files = list(p.rglob("*"))
            file_count = sum(1 for f in files if f.is_file())
            total_mb = sum(f.stat().st_size for f in files if f.is_file()) / (1024 * 1024)
            print(f"  {sub}/: {file_count} files ({total_mb:.1f} MB)")


if __name__ == "__main__":
    main()
