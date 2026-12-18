"""Official 3D Ink Detection Prize Whole-Volume / z-ROI Streaming Inference Entrypoint.

Strictly prize-compliant:
- Takes any local or remote OME-Zarr CT volume (`--input-zarr`) and writes an OME-NGFF v0.4
  `uint8` Zarr v2 3D ink prediction store (`--output-zarr`) for the whole volume or any z-ROI
  (`--z-start`, `--z-end`).
- Strictly single-crop (`<= 2.5 mm`, `256^3` at `9.362 um`), zero segmentation, zero mesh,
  zero umbilicus, zero whole-volume statistics, identical weights across all scrolls.
- Bounded RAM via a `crop_size`-slice ring buffer (automatic chunked on-disk Zarr ring for
  full-scroll cross-sections) + empty-crop skipping + optional atomic per-tile resume.

Example (whole volume or reserved z-ROI):
    uv run python scripts/predict_volume.py \\
      --input-zarr /path/to/PHerc0211.zarr \\
      --output-zarr /path/to/PHerc0211_ink3d.ome.zarr \\
      --z-start 12688 --z-end 19032
"""
from __future__ import annotations

import sys
from pathlib import Path

import typer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ink3d.inference.predict_zarr import volume

if __name__ == "__main__":
    typer.run(volume)
