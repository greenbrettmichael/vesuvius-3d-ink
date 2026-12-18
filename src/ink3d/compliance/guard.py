"""Hard compliance firewall for the Vesuvius Challenge 3D Ink Detection Prize.

Enforces:
1. Zero training/distillation/pseudo-labeling overlap with the reserved highest-z third
   of all 13 Grand Prize 8-9 um scroll volumes (plus a configurable safety margin).
2. Blocking of secondary scans covering reserved scrolls (e.g., PHerc1203 2.403 um)
   unless exact physical z-registration proves zero overlap.
3. Checkpoint provenance allowlist (exempt official DINOVOL + audited non-GP models only).
4. Strict <= 2.5 mm per-side inference crop validation across all voxel spacings.
5. Auditable training-region coordinate manifest generation for prize submission.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

DEFAULT_COMPLIANCE_DIR = Path(__file__).resolve().parents[3] / "compliance"
MAX_CROP_MM = 2.5

UsageMode = Literal[
    "train",
    "finetune",
    "ssl_pretrain",
    "distill",
    "pseudo_label",
    "manual_label",
    "eval_inspect",
    "inference",
]

TRAINING_MODES: frozenset[str] = frozenset(
    {"train", "finetune", "ssl_pretrain", "distill", "pseudo_label", "manual_label"}
)


class ComplianceError(RuntimeError):
    """Raised whenever an operation violates 3D Ink Detection Prize rules."""


@dataclass(frozen=True)
class CropSpec:
    """Physical + voxel crop dimensions for inference compliance checks."""

    crop_zyx: tuple[int, int, int]
    voxel_size_um: float

    @property
    def side_mm(self) -> tuple[float, float, float]:
        return tuple((n * self.voxel_size_um) / 1000.0 for n in self.crop_zyx)  # type: ignore[return-value]

    @property
    def max_side_mm(self) -> float:
        return max(self.side_mm)


@dataclass(frozen=True)
class TrainingRegionRecord:
    """Auditable record of a single training region used by any model."""

    scroll: str
    volume_id: str
    z_range: tuple[int, int]
    y_range: tuple[int, int]
    x_range: tuple[int, int]
    mode: str
    dataset_tag: str
    recorded_at_utc: str


class ComplianceGuard:
    """Authoritative runtime compliance enforcer and manifest recorder."""

    def __init__(
        self,
        gp_volumes_path: Path | None = None,
        provenance_path: Path | None = None,
        manifest_path: Path | None = None,
    ) -> None:
        comp_dir = DEFAULT_COMPLIANCE_DIR
        self.gp_volumes_path = gp_volumes_path or (comp_dir / "gp_volumes.json")
        self.provenance_path = provenance_path or (comp_dir / "provenance_audit.json")
        self.manifest_path = manifest_path

        self._gp_data = json.loads(self.gp_volumes_path.read_text())
        self._provenance = json.loads(self.provenance_path.read_text())
        self.volumes: dict[str, dict] = self._gp_data["volumes"]
        self.checkpoints: dict[str, dict] = self._provenance["checkpoints"]

        # Map canonical normalized scroll names (case-insensitive) -> canonical key
        self._scroll_lookup: dict[str, str] = {k.lower(): k for k in self.volumes}

    def resolve_gp_scroll(self, scroll: str) -> str | None:
        return self._scroll_lookup.get(scroll.strip().lower())

    def get_gp_volume_info(self, scroll: str) -> dict | None:
        key = self.resolve_gp_scroll(scroll)
        return self.volumes[key] if key else None

    def check_region(
        self,
        scroll: str,
        volume_id: str,
        z_range: tuple[int, int],
        mode: UsageMode = "train",
        *,
        y_range: tuple[int, int] | None = None,
        x_range: tuple[int, int] | None = None,
        dataset_tag: str = "unspecified",
        allow_within_safety_margin: bool = False,
        record_manifest: bool = True,
    ) -> dict:
        """Validate whether `(scroll, volume_id, z_range)` is legal for `mode`.

        Raises `ComplianceError` if a training mode touches a reserved region,
        safety buffer, or un-registered secondary scan of a Grand Prize scroll.
        """
        z0, z1 = int(z_range[0]), int(z_range[1])
        if z0 < 0 or z1 <= z0:
            raise ValueError(f"Invalid z_range ({z0}, {z1}): must satisfy 0 <= z0 < z1")

        gp_info = self.get_gp_volume_info(scroll)
        is_training = mode in TRAINING_MODES

        if gp_info is None:
            result = {
                "allowed": True,
                "scroll": scroll,
                "volume_id": volume_id,
                "z_range": [z0, z1],
                "mode": mode,
                "is_gp_scroll": False,
                "note": "Non-GP scroll; eligible for training and evaluation.",
            }
        else:
            canonical_scroll = gp_info["scroll"]
            listed_vid = gp_info["volume_id"]
            reserved_start, z_dim = gp_info["reserved_z_range"]
            safe_max = gp_info["safe_train_z_range"][1]

            if z1 > z_dim and listed_vid in volume_id:
                raise ValueError(f"z1={z1} exceeds volume Z dimension {z_dim} for {canonical_scroll}")

            # Secondary scan of a Grand Prize scroll (e.g. PHerc1203 2.403um)
            if listed_vid not in volume_id:
                if is_training:
                    raise ComplianceError(
                        f"BLOCKED: Secondary scan '{volume_id}' of GP scroll '{canonical_scroll}' "
                        f"(listed GP volume is '{listed_vid}'). Rule prohibits any scan at any "
                        "resolution overlapping the reserved physical top-1/3. Blocked until "
                        "exact physical z-registration is audited."
                    )
                result = {
                    "allowed": True,
                    "scroll": canonical_scroll,
                    "volume_id": volume_id,
                    "z_range": [z0, z1],
                    "mode": mode,
                    "is_gp_scroll": True,
                    "note": "Secondary GP scan permitted for non-training inspection/inference only.",
                }
            else:
                cutoff = reserved_start if allow_within_safety_margin else safe_max
                if is_training and z1 > cutoff:
                    boundary_kind = (
                        f"official reserved boundary z>={reserved_start}"
                        if z1 > reserved_start
                        else f"safety buffer boundary z>{safe_max} (reserved starts at {reserved_start})"
                    )
                    raise ComplianceError(
                        f"BLOCKED [{mode}]: {canonical_scroll}/{volume_id} z_range=[{z0}, {z1}) "
                        f"violates {boundary_kind}. Max safe training z is {safe_max}."
                    )
                touches_reserved = z1 > reserved_start
                result = {
                    "allowed": True,
                    "scroll": canonical_scroll,
                    "volume_id": volume_id,
                    "z_range": [z0, z1],
                    "mode": mode,
                    "is_gp_scroll": True,
                    "touches_reserved_eval_region": touches_reserved,
                    "safe_train_z_max": safe_max,
                    "reserved_z_start": reserved_start,
                    "note": (
                        "Inspection/inference on reserved region (development inspection allowed; "
                        "NEVER feed outputs back into training or pseudo-labels)."
                        if touches_reserved
                        else "Strictly inside legal lower-2/3 training zone."
                    ),
                }

        if is_training and record_manifest and self.manifest_path is not None:
            self._append_manifest(
                TrainingRegionRecord(
                    scroll=result["scroll"],
                    volume_id=volume_id,
                    z_range=(z0, z1),
                    y_range=y_range or (0, -1),
                    x_range=x_range or (0, -1),
                    mode=mode,
                    dataset_tag=dataset_tag,
                    recorded_at_utc=datetime.now(timezone.utc).isoformat(),
                )
            )
        return result

    def check_checkpoint(self, checkpoint_id: str) -> dict:
        """Enforce strict allowlist on external Hugging Face / pretrained checkpoints."""
        info = self.checkpoints.get(checkpoint_id)
        if info is None:
            raise ComplianceError(
                f"BLOCKED: Checkpoint '{checkpoint_id}' is not in compliance/provenance_audit.json. "
                "Audit its exact training scrolls and add an allowlist entry before use."
            )
        status = info["status"]
        if status not in {"ALLOWED_EXEMPT", "ALLOWED_COMPLIANT"}:
            raise ComplianceError(
                f"BLOCKED: Checkpoint '{checkpoint_id}' has status '{status}': {info.get('reason', '')}"
            )
        return {"checkpoint_id": checkpoint_id, "allowed": True, **info}

    @staticmethod
    def validate_inference_crop(crop_zyx: tuple[int, int, int], voxel_size_um: float) -> CropSpec:
        """Ensure inference crop never exceeds the hard 2.5 mm per-side limit."""
        if voxel_size_um <= 0:
            raise ValueError(f"voxel_size_um must be positive, got {voxel_size_um}")
        if any(c <= 0 for c in crop_zyx):
            raise ValueError(f"crop_zyx must be positive, got {crop_zyx}")
        spec = CropSpec(crop_zyx=crop_zyx, voxel_size_um=voxel_size_um)
        if spec.max_side_mm > MAX_CROP_MM + 1e-9:
            max_vox = int(math.floor((MAX_CROP_MM * 1000.0) / voxel_size_um))
            raise ComplianceError(
                f"BLOCKED: Inference crop {crop_zyx} at {voxel_size_um:.3f} um/vox has max side "
                f"{spec.max_side_mm:.4f} mm > {MAX_CROP_MM} mm limit (max allowed = {max_vox} vox/side)."
            )
        return spec

    def _append_manifest(self, record: TrainingRegionRecord) -> None:
        assert self.manifest_path is not None
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record)) + "\n")

    def audit_manifest(self, manifest_path: Path) -> dict:
        """Re-verify every entry in a training coordinate manifest JSONL file."""
        records = [
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        violations = []
        for idx, rec in enumerate(records):
            try:
                self.check_region(
                    scroll=rec["scroll"],
                    volume_id=rec["volume_id"],
                    z_range=tuple(rec["z_range"]),
                    mode=rec["mode"],
                    record_manifest=False,
                )
            except ComplianceError as exc:
                violations.append({"line": idx + 1, "record": rec, "error": str(exc)})
        return {
            "manifest_path": str(manifest_path),
            "total_records": len(records),
            "violations_count": len(violations),
            "passed": len(violations) == 0,
            "violations": violations,
        }
