"""Build authoritative compliance/gp_volumes.json and compliance/provenance_audit.json from live S3 OME-Zarr metadata."""
from __future__ import annotations

import json
import math
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

# Official 13 2027 Grand Prize 8-9 um scroll volumes listed at https://scrollprize.org/prizes#2027-grand-prize
GP_SCROLLS: list[tuple[str, str]] = [
    ("PHerc0125", "20250821151825"),
    ("PHerc0191", "20250821151635"),
    ("PHerc0211", "20250821151803"),
    ("PHerc0257", "20250821151750"),
    ("PHerc0268", "20251110183117"),
    ("PHerc0358", "20250821151737"),
    ("PHerc0800", "20250521135224"),
    ("PHerc0813", "20250821151723"),
    ("PHerc0826", "20250821151701"),
    ("PHerc1203", "20250820131727"),
    ("PHerc1218", "20250521120456"),
    ("PHerc1447", "20250521151220"),
    ("PHerc1545", "20250821151648"),
]

SAFETY_MARGIN_VOX = 256  # Extra voxel buffer below the official 2/3*Z reserved cutoff


def _list_prefixes(prefix: str) -> list[str]:
    url = f"{BASE_URL}/?list-type=2&prefix={prefix}&delimiter=/"
    with urllib.request.urlopen(url, timeout=20) as resp:
        root = ET.fromstring(resp.read())
    return [p.text for p in root.findall("s3:CommonPrefixes/s3:Prefix", S3_NS) if p.text]


def _get_zarr_meta(prefix: str) -> dict:
    p = prefix.rstrip("/")
    with urllib.request.urlopen(f"{BASE_URL}/{p}/0/.zarray", timeout=20) as resp:
        return json.loads(resp.read().decode())


def _parse_um(name: str) -> float | None:
    m = re.search(r"([0-9]+\.[0-9]+)um", name)
    return float(m.group(1)) if m else None


def build_gp_volumes() -> dict:
    volumes: dict[str, dict] = {}
    for scroll, vol_id in GP_SCROLLS:
        vols = _list_prefixes(f"{scroll}/volumes/")
        std_vols = [v for v in vols if vol_id in v and v.endswith("-masked.zarr/")]
        if not std_vols:
            raise RuntimeError(f"Could not locate masked Zarr v2 for {scroll}/{vol_id}: {vols}")
        other_vols = [v for v in vols if v.endswith("-masked.zarr/") and vol_id not in v]
        segs = _list_prefixes(f"{scroll}/segments/")

        zarr_prefix = std_vols[0].rstrip("/")
        meta = _get_zarr_meta(zarr_prefix)
        z_dim, y_dim, x_dim = meta["shape"]
        vox_um = _parse_um(zarr_prefix)
        if vox_um is None:
            raise RuntimeError(f"Could not parse voxel size from {zarr_prefix}")

        # Official rule: highest-z third of the listed volume's z-voxel range
        reserved_z_start = math.floor(2 * z_dim / 3)
        safe_train_z_max = max(0, reserved_z_start - SAFETY_MARGIN_VOX)

        secondary_scans = []
        for ov in other_vols:
            om = _get_zarr_meta(ov)
            secondary_scans.append(
                {
                    "zarr_prefix": ov.rstrip("/"),
                    "zarr_url": f"{BASE_URL}/{ov.rstrip('/')}",
                    "voxel_size_um": _parse_um(ov),
                    "shape_zyx": om["shape"],
                    "policy": "BLOCK_ALL_TRAINING_UNLESS_EXACT_Z_REGISTERED",
                    "reason": "Rule excludes any other scan at any resolution covering the same physical reserved region.",
                }
            )

        volumes[scroll] = {
            "scroll": scroll,
            "volume_id": vol_id,
            "zarr_prefix": zarr_prefix,
            "zarr_url": f"{BASE_URL}/{zarr_prefix}",
            "voxel_size_um": vox_um,
            "shape_zyx": [z_dim, y_dim, x_dim],
            "chunks_zyx": meta["chunks"],
            "dtype": meta["dtype"],
            "reserved_z_range": [reserved_z_start, z_dim],
            "safe_train_z_range": [0, safe_train_z_max],
            "safety_margin_vox": SAFETY_MARGIN_VOX,
            "max_crop_vox_2p5mm": int(math.floor(2500.0 / vox_um)),
            "public_segments_count": len(segs),
            "public_segments": [s.rstrip("/").split("/")[-1] for s in segs],
            "other_scans_same_scroll": secondary_scans,
        }

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rule_reference": "https://scrollprize.org/prizes#3d-ink-detection-prize",
        "max_crop_mm": 2.5,
        "safety_margin_vox": SAFETY_MARGIN_VOX,
        "volumes": volumes,
    }


def build_provenance_audit() -> dict:
    return {
        "schema_version": "1.0.0",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "ALLOWLIST_ONLY — Any external checkpoint with unpublished or potentially overlapping training scrolls is BLOCKED for training/distillation/pseudo-labeling.",
        "checkpoints": {
            "scrollprize/dinovol_ps8_9.6um_101626": {
                "status": "ALLOWED_EXEMPT",
                "reason": "Official DINOVOL checkpoint on huggingface.co/scrollprize — explicitly exempted by 3D Ink Detection Prize rules.",
                "url": "https://huggingface.co/scrollprize/dinovol_ps8_9.6um_101626",
            },
            "scrollprize/dinovol_8um_ps192_102126": {
                "status": "ALLOWED_EXEMPT",
                "reason": "Official DINOVOL checkpoint on huggingface.co/scrollprize — explicitly exempted by 3D Ink Detection Prize rules.",
                "url": "https://huggingface.co/scrollprize/dinovol_8um_ps192_102126",
            },
            "scrollprize/g256_compassrope_qknorm_step_781000": {
                "status": "ALLOWED_EXEMPT",
                "reason": "Official DINOVOL collection checkpoint on huggingface.co/scrollprize — explicitly exempted by 3D Ink Detection Prize rules.",
                "url": "https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000",
            },
            "scrollprize/dinovol_v2_ps8_with_paris4_352500": {
                "status": "ALLOWED_EXEMPT",
                "reason": "Official DINOVOL checkpoint on huggingface.co/scrollprize — explicitly exempted by 3D Ink Detection Prize rules.",
                "url": "https://huggingface.co/scrollprize/dinovol_v2_ps8_with_paris4_352500",
            },
            "scrollprize/surface_recto_3dunet": {
                "status": "ALLOWED_COMPLIANT",
                "training_scrolls": ["PHerc0139", "PHerc1667", "PHerc0343P", "PHerc0500P2", "MAN_Bp"],
                "gp_overlap": False,
                "reason": "Model card enumerates exact training scrolls; zero overlap with the 13 Grand Prize volumes.",
                "url": "https://huggingface.co/scrollprize/surface_recto_3dunet",
            },
            "scrollprize/ink_9um": {
                "status": "ALLOWED_COMPLIANT",
                "training_scrolls": ["PHerc0139", "PHerc1667", "PHercParis4", "PHerc0814"],
                "gp_overlap": False,
                "reason": "Model card enumerates exact 24 pooled + 5 native segments across 4 non-GP scrolls.",
                "url": "https://huggingface.co/scrollprize/ink_9um",
            },
            "scrollprize/ink_3d_dino_guided": {
                "status": "ALLOWED_COMPLIANT",
                "training_scrolls": ["PHercParis4", "PHerc0139", "PHerc0500P2", "PHerc0814", "PHerc0841", "PHerc1667", "MAN5", "PHerc0009B"],
                "gp_overlap": False,
                "reason": "Model card & arXiv:2606.29085 enumerate exact 8 non-GP training scrolls + exempt DINOVOL guidance.",
                "url": "https://huggingface.co/scrollprize/ink_3d_dino_guided",
            },
            "scrollprize/fiber_hz_vt": {
                "status": "ALLOWED_COMPLIANT",
                "training_scrolls": ["PHercParis4", "Scroll2", "Scroll3", "Scroll4"],
                "gp_overlap": False,
                "reason": "Trained on legacy 7.91 um Diamond Light Source fiber skeletons (non-GP scrolls).",
                "url": "https://huggingface.co/scrollprize/fiber_hz_vt",
            },
            "scrollprize/hecate": {
                "status": "BLOCKED_UNKNOWN_PROVENANCE",
                "training_scrolls": None,
                "gp_overlap": "UNKNOWN",
                "reason": "Exact weak-3D teacher scroll list is unpublished (flagged unknown in inkbench). Excluded to guarantee zero reserved-data risk.",
                "url": "https://huggingface.co/scrollprize/hecate",
            },
            "scrollprize/surface_m7_nnunet": {
                "status": "BLOCKED_UNKNOWN_PROVENANCE",
                "training_scrolls": None,
                "gp_overlap": "UNKNOWN",
                "reason": "Kaggle Dataset100_VesuviusSurface (786 volumes) does not publish a complete PHerc scroll mapping. Use surface_recto_3dunet instead.",
                "url": "https://huggingface.co/scrollprize/surface_m7_nnunet",
            },
        },
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "compliance"
    out_dir.mkdir(parents=True, exist_ok=True)
    gp = build_gp_volumes()
    (out_dir / "gp_volumes.json").write_text(json.dumps(gp, indent=2) + "\n")
    prov = build_provenance_audit()
    (out_dir / "provenance_audit.json").write_text(json.dumps(prov, indent=2) + "\n")
    print(f"Wrote {len(gp['volumes'])} GP volumes to {out_dir / 'gp_volumes.json'}")
    print(f"Wrote {len(prov['checkpoints'])} checkpoint audits to {out_dir / 'provenance_audit.json'}")


if __name__ == "__main__":
    main()
