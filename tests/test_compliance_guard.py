"""Unit tests for the hard compliance firewall and training manifest auditor."""
from __future__ import annotations

from pathlib import Path

import pytest

from ink3d.compliance.guard import ComplianceError, ComplianceGuard


def test_all_13_gp_volumes_loaded() -> None:
    guard = ComplianceGuard()
    assert len(guard.volumes) == 13
    expected = {
        "PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268",
        "PHerc0358", "PHerc0800", "PHerc0813", "PHerc0826", "PHerc1203",
        "PHerc1218", "PHerc1447", "PHerc1545",
    }
    assert set(guard.volumes.keys()) == expected


def test_blocks_reserved_top_third_and_safety_margin_for_training() -> None:
    guard = ComplianceGuard()
    info = guard.get_gp_volume_info("PHerc0211")
    assert info is not None
    vid = info["volume_id"]
    safe_max = info["safe_train_z_range"][1]
    res_start = info["reserved_z_range"][0]

    # Strictly inside legal lower-2/3 succeeds
    ok = guard.check_region("PHerc0211", vid, (0, safe_max), mode="train")
    assert ok["allowed"] is True
    assert ok["touches_reserved_eval_region"] is False

    # Touching safety margin raises ComplianceError by default
    with pytest.raises(ComplianceError, match="safety buffer"):
        guard.check_region("PHerc0211", vid, (0, safe_max + 1), mode="train")

    # Touching official reserved top-1/3 raises across ALL training/pseudo/distill modes
    for mode in ("train", "finetune", "ssl_pretrain", "distill", "pseudo_label", "manual_label"):
        with pytest.raises(ComplianceError, match="reserved"):
            guard.check_region("PHerc0211", vid, (res_start - 10, res_start + 10), mode=mode)  # type: ignore[arg-type]

    # Inspection / inference on reserved region is explicitly allowed by rules
    insp = guard.check_region("PHerc0211", vid, (res_start, res_start + 256), mode="eval_inspect")
    assert insp["allowed"] is True
    assert insp["touches_reserved_eval_region"] is True


def test_blocks_secondary_high_res_scan_of_gp_scroll_for_training() -> None:
    guard = ComplianceGuard()
    # PHerc1203 has a secondary 2.403 um scan (20260319130212)
    with pytest.raises(ComplianceError, match="Secondary scan"):
        guard.check_region("PHerc1203", "20260319130212", (0, 256), mode="train")

    # Non-GP scrolls pass cleanly
    ok = guard.check_region("PHerc0139", "20250728140407", (0, 2000), mode="train")
    assert ok["allowed"] is True
    assert ok["is_gp_scroll"] is False


def test_checkpoint_allowlist_blocks_unknown_provenance() -> None:
    guard = ComplianceGuard()
    assert guard.check_checkpoint("scrollprize/dinovol_ps8_9.6um_101626")["allowed"] is True
    assert guard.check_checkpoint("scrollprize/surface_recto_3dunet")["allowed"] is True
    assert guard.check_checkpoint("scrollprize/ink_9um")["allowed"] is True

    with pytest.raises(ComplianceError, match="BLOCKED_UNKNOWN_PROVENANCE"):
        guard.check_checkpoint("scrollprize/hecate")
    with pytest.raises(ComplianceError, match="BLOCKED_UNKNOWN_PROVENANCE"):
        guard.check_checkpoint("scrollprize/surface_m7_nnunet")
    with pytest.raises(ComplianceError, match="not in compliance/provenance_audit.json"):
        guard.check_checkpoint("random_user/unaudited_model")


def test_inference_crop_2p5mm_enforcement() -> None:
    spec = ComplianceGuard.validate_inference_crop((256, 256, 256), voxel_size_um=9.362)
    assert spec.max_side_mm <= 2.5

    with pytest.raises(ComplianceError, match="2.5 mm"):
        ComplianceGuard.validate_inference_crop((268, 256, 256), voxel_size_um=9.362)

    # At 8.64 um, 289^3 = 2.497 mm passes, 290^3 = 2.5056 mm fails
    assert ComplianceGuard.validate_inference_crop((289, 289, 289), voxel_size_um=8.640).max_side_mm <= 2.5
    with pytest.raises(ComplianceError, match="2.5 mm"):
        ComplianceGuard.validate_inference_crop((290, 256, 256), voxel_size_um=8.640)


def test_training_manifest_recording_and_re_audit(tmp_path: Path) -> None:
    manifest = tmp_path / "training_manifest.jsonl"
    guard = ComplianceGuard(manifest_path=manifest)
    guard.check_region("PHerc0139", "20250728140407", (100, 356), y_range=(0, 256), x_range=(0, 256), mode="train")
    guard.check_region("PHerc0211", "20250821151803", (1000, 1256), y_range=(0, 256), x_range=(0, 256), mode="pseudo_label")

    report = guard.audit_manifest(manifest)
    assert report["passed"] is True
    assert report["total_records"] == 2

    # Tamper with manifest to inject a reserved region and confirm auditor catches it
    with manifest.open("a", encoding="utf-8") as fh:
        fh.write(
            '{"scroll":"PHerc0211","volume_id":"20250821151803","z_range":[15000,15256],'
            '"y_range":[0,256],"x_range":[0,256],"mode":"train","dataset_tag":"bad","recorded_at_utc":"now"}\n'
        )
    bad_report = guard.audit_manifest(manifest)
    assert bad_report["passed"] is False
    assert bad_report["violations_count"] == 1
