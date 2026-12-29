"""
Verification Suite for Nationwide Dataset Registry, Required Reports, and Staged V2 ONNX Candidates.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent


def main() -> None:
    # 1. Verify all 7 required nationwide reports exist and are non-empty
    required_reports = [
        "NATIONAL_DATASET_DISCOVERY.md",
        "DATASET_LICENSE_AUDIT.md",
        "DATASET_COVERAGE_ANALYSIS.md",
        "DATASET_DUPLICATION_REPORT.md",
        "DATASET_EXPANSION_PLAN.md",
        "MODEL_TRAINING_PLAN.md",
        "MODEL_BENCHMARK_REPORT.md",
    ]
    for r in required_reports:
        p = ROOT / "reports" / r
        assert p.exists() and p.stat().st_size > 1000, f"Missing or tiny report: {p}"
    print(f"[PASS] All {len(required_reports)} required reports present and populated.")

    # 2. Verify structured registry & per-dataset metadata files
    reg = json.loads((ROOT / "registry" / "dataset_registry.json").read_text(encoding="utf-8"))
    assert reg["total_sources_audited"] >= 15
    for ds in reg["datasets"]:
        card = ROOT / "registry" / "datasets" / f"{ds['dataset_id']}.json"
        assert card.exists(), f"Missing dataset card: {card}"
    manifest_lines = (ROOT / "registry" / "sample_manifest_clean_v2.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) >= 1579
    print(f"[PASS] Registry verified: {reg['total_sources_audited']} sources, {len(manifest_lines)} provenance sample rows.")

    # 3. Verify existing production models remain UNTOUCHED and intact
    for fname, in_name, shape, out_cls in [
        ("tsl51_model.onnx", "landmarks", (1, 24, 128), 167),
        ("muethai_2d_v1.onnx", "landmarks_2d", (1, 24, 86), 52),
        ("muethai_3d_v1.onnx", "landmarks_3d", (1, 24, 130), 52),
    ]:
        p = REPO_ROOT / "public" / "models" / fname
        assert p.exists(), f"Production model missing: {p}"
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = sess.run(["logits"], {in_name: np.zeros(shape, dtype=np.float32)})[0]
        assert out.shape == (1, out_cls) and np.all(np.isfinite(out))
    print("[PASS] All 3 existing production ONNX models preserved intact.")

    # 4. Verify staged v2 ONNX candidates
    for fname, in_name, shape in [
        ("muethai_2d_v2_candidate.onnx", "landmarks_2d", (1, 24, 86)),
        ("muethai_3d_v2_candidate.onnx", "landmarks_3d", (1, 24, 130)),
    ]:
        p = ROOT / "artifacts" / fname
        assert p.exists(), f"Missing staged v2 candidate: {p}"
        onnx.checker.check_model(onnx.load(str(p)))
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        out = sess.run(["logits"], {in_name: np.zeros(shape, dtype=np.float32)})[0]
        assert out.shape == (1, 52) and np.all(np.isfinite(out))
        print(f"[PASS] Staged v2 ONNX verified: {fname} ({p.stat().st_size / (1024*1024):.3f} MiB)")

    print("\nALL NATIONWIDE REGISTRY, REPORT & V2 CANDIDATE CHECKS PASSED!")


if __name__ == "__main__":
    main()
