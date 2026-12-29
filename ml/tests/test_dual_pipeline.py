"""
Phase G — Automated ML Pipeline, Dataset Integrity, Model Shape, and ONNX Compatibility Tests.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DUAL_DIR = ROOT / "data" / "dual_v1"
MODELS_DIR = REPO_ROOT / "public" / "models"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dataset_integrity_and_signer_isolation() -> None:
    val_mod = _load_module("val_dual", ROOT / "scripts" / "validate_dual_dataset.py")
    report = val_mod.validate()
    assert report["status"] == "PASS"
    assert report["passed_checks"] == report["total_checks"]
    print(f"[PASS] Dataset integrity & zero-leakage ({report['passed_checks']}/{report['total_checks']})")


def test_2d_and_3d_training_pipeline_forward_backward() -> None:
    m2d = _load_module("t2d", ROOT / "scripts" / "train_2d_model.py")
    m3d = _load_module("t3d", ROOT / "scripts" / "train_3d_model.py")

    # 2D forward + backward + augmentation
    x2 = torch.randn(16, 24, 86)
    x2[:, :, 84:86] = 1.0
    y = torch.randint(0, 52, (16,))
    x2_aug, y2_aug = m2d.augment_2d_batch(x2, y)
    assert x2_aug.shape == (16, 24, 86)
    assert torch.all(torch.isfinite(x2_aug))
    for arch in ("DualStream2DSEResNetTCN", "DualStream2DTCNBiGRU"):
        net = m2d.build_2d_model(arch, num_classes=52, dropout=0.2)
        out = net(x2_aug)
        assert out.shape == (16, 52)
        loss = torch.nn.functional.cross_entropy(out, y2_aug)
        loss.backward()
        assert torch.isfinite(loss)

    # 3D forward + backward + augmentation (including z_valid=0 fallback)
    cfg3 = json.loads((ROOT / "configs" / "train_3d_config.json").read_text(encoding="utf-8"))
    x3 = torch.randn(16, 24, 130)
    x3[:, :, 126:130] = 1.0
    x3_aug, y3_aug = m3d.augment_3d_batch(x3, y, z_already_palm_scaled=True, cfg=cfg3)
    assert x3_aug.shape == (16, 24, 130)
    assert torch.all(torch.isfinite(x3_aug))
    for arch in ("DepthGated3DSEResNetTCN", "DepthGated3DTCNBiGRU"):
        net = m3d.build_3d_model(arch, num_classes=52, dropout=0.2, z_already_palm_scaled=True)
        out = net(x3_aug)
        assert out.shape == (16, 52)
        loss = torch.nn.functional.cross_entropy(out, y3_aug)
        loss.backward()
        assert torch.isfinite(loss)

        # Missing Z test (z_valid=0)
        x3_no_z = x3_aug.clone()
        x3_no_z[:, :, 2:63:3] = 0.0
        x3_no_z[:, :, 65:126:3] = 0.0
        x3_no_z[:, :, 128:130] = 0.0
        with torch.no_grad():
            out_nz = net(x3_no_z)
        assert out_nz.shape == (16, 52) and torch.all(torch.isfinite(out_nz))

    print("[PASS] 2D & 3D training pipeline forward/backward & missing-depth tests")


def test_onnx_exports_shapes_and_legacy_restorable() -> None:
    specs = [
        ("muethai_2d_v1.onnx", "landmarks_2d", (1, 24, 86), (1, 52)),
        ("muethai_3d_v1.onnx", "landmarks_3d", (1, 24, 130), (1, 52)),
        ("tsl51_model.onnx", "landmarks", (1, 24, 128), (1, 167)),  # Legacy production model preserved!
    ]
    for fname, in_name, in_shape, out_shape in specs:
        p = MODELS_DIR / fname
        assert p.exists(), f"Missing ONNX model: {p}"
        m = onnx.load(str(p))
        onnx.checker.check_model(m)
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        assert sess.get_inputs()[0].name == in_name
        dummy = np.zeros(in_shape, dtype=np.float32)
        out = sess.run(["logits"], {in_name: dummy})[0]
        assert out.shape == out_shape, f"{fname}: expected {out_shape}, got {out.shape}"
        assert np.all(np.isfinite(out))
        print(f"[PASS] ONNX verified: {fname} | input={in_name}{in_shape} -> output={out.shape} | size={p.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    test_dataset_integrity_and_signer_isolation()
    test_2d_and_3d_training_pipeline_forward_backward()
    test_onnx_exports_shapes_and_legacy_restorable()
    print("\nALL ML PIPELINE & ONNX TESTS PASSED!")
