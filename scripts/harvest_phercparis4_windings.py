"""Phase 26 Track A Step 1: Harvest Diverse 100%-Compliant PHercParis4 2.4 um Winding Slabs.

Harvests ~400 diverse 17x384x384 slabs across 7 full-scroll PHercParis4 windings
(w010-027 through w120-121, spanning >5,200 cm^2 of inner-to-outer scroll papyrus)
plus the human-labeled 20230702185753 segment, all strictly non-GP and ComplianceGuard-logged.

For every winding slab:
  - Extracts crisp 17x384x384 2.4um@L2 CT slab oriented papyrus (-d) -> air (+d).
  - Reads exact UV-aligned precomputed cleared `scrollprize/ink_3d_dino_guided`
    (`v3-78k-fullsup-L2-3d-ink-max.zarr`, ALLOWED_COMPLIANT) 2.4 um teacher map.
  - Computes live cleared v2.5 3-reader map on the crisp 2.4 um slab (0.983 ROC on PHercParis4).
  - Saves consensus soft teacher (`0.5 * p_dino3d + 0.5 * p_v25_2um`) + metadata as compact
    uint8 .npz files (memory-safe, exact schema compatibility with v2.5 caches).
"""
from __future__ import annotations

import json
import math
import struct
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from numcodecs import Zstd

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import audit_gp_multiscroll_letters as agp
import hunt_gp_10letters as hgp
from fit_physics_2um_to_9um import run_v25_on_slab
from ink3d.compliance.guard import ComplianceGuard
from ink3d.data.catalog import L1_MULTISCROLL_SEGMENTS, S3_BASE
from ink3d.data.tifxyz import TifXYZSurface
from ink3d.data.zarr_io import CompliantZarrVolume
from ink3d.inference.incrop_sheet_peel import load_cleared_readers

P4_BASE = f"{S3_BASE}/PHercParis4/segments/"
P4_ZARR_URL = L1_MULTISCROLL_SEGMENTS["p4_0702"].zarr_url
P4_VOL_ID = L1_MULTISCROLL_SEGMENTS["p4_0702"].volume_id

WINDINGS = [
    "20260701183124-w010-027",
    "20260701183125-w028-037",
    "20260701183126-w038-045",
    "20260701183129-w059-063",
    "20260701183134-w081-084",
    "20260701183141-w104-106",
    "20260701183147-w120-121",
]


class Zarr3Sharded2D:
    """Minimal HTTP reader + disk cache for Zarr v3 sharding_indexed 2D uint8 arrays."""

    def __init__(self, base_url: str, level: int, cache_dir: Path) -> None:
        self.base_url = base_url.rstrip("/")
        self.level = int(level)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.cache_dir / f"meta_L{self.level}.json"
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text())
        else:
            raw = urllib.request.urlopen(f"{self.base_url}/{self.level}/zarr.json", timeout=20).read()
            meta_path.write_bytes(raw)
            self.meta = json.loads(raw)
        self.shape = tuple(int(x) for x in self.meta["shape"])
        self.sh_h, self.sh_w = self.meta["chunk_grid"]["configuration"]["chunk_shape"]
        cfg = self.meta["codecs"][0]["configuration"]
        self.in_h, self.in_w = cfg["chunk_shape"]
        self.has_crc = any(c.get("name") == "crc32c" for c in cfg.get("index_codecs", []))
        self.dec = Zstd()
        self._mem_cache: dict[tuple[int, int], np.ndarray] = {}

    def _read_shard(self, sr: int, sc: int) -> np.ndarray:
        key = (sr, sc)
        if key in self._mem_cache:
            return self._mem_cache[key]
        fp = self.cache_dir / f"L{self.level}_{sr}_{sc}.bin"
        if fp.exists():
            raw = fp.read_bytes()
        else:
            url = f"{self.base_url}/{self.level}/c/{sr}/{sc}"
            try:
                raw = urllib.request.urlopen(url, timeout=25).read()
                fp.write_bytes(raw)
            except Exception:
                arr = np.zeros((self.sh_h, self.sh_w), dtype=np.uint8)
                self._mem_cache[key] = arr
                return arr
        nr, nc = self.sh_h // self.in_h, self.sh_w // self.in_w
        idx_off = len(raw) - (nr * nc * 16) - (4 if self.has_crc else 0)
        out = np.zeros((self.sh_h, self.sh_w), dtype=np.uint8)
        for i in range(nr):
            for j in range(nc):
                off, nb = struct.unpack_from("<QQ", raw, idx_off + (i * nc + j) * 16)
                if off == (1 << 64) - 1 or nb == 0:
                    continue
                buf = self.dec.decode(raw[off:off + nb])
                out[i * self.in_h:(i + 1) * self.in_h, j * self.in_w:(j + 1) * self.in_w] = (
                    np.frombuffer(buf, dtype=np.uint8).reshape(self.in_h, self.in_w)
                )
        # Keep memory cache bounded to <= 16 shards
        if len(self._mem_cache) >= 16:
            self._mem_cache.pop(next(iter(self._mem_cache)))
        self._mem_cache[key] = out
        return out

    def read_patch(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        out = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
        sr0, sr1 = r0 // self.sh_h, (r1 - 1) // self.sh_h
        sc0, sc1 = c0 // self.sh_w, (c1 - 1) // self.sh_w
        for sr in range(sr0, sr1 + 1):
            for sc in range(sc0, sc1 + 1):
                sh = self._read_shard(sr, sc)
                gr0, gr1 = sr * self.sh_h, (sr + 1) * self.sh_h
                gc0, gc1 = sc * self.sh_w, (sc + 1) * self.sh_w
                ir0, ir1 = max(r0, gr0), min(r1, gr1)
                ic0, ic1 = max(c0, gc0), min(c1, gc1)
                if ir1 > ir0 and ic1 > ic0:
                    out[ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0] = sh[ir0 - gr0:ir1 - gr0, ic0 - gc0:ic1 - gc0]
        return out

    def read_full(self) -> np.ndarray:
        H, W = self.shape
        return self.read_patch(0, H, 0, W)


def select_diverse_windows(
    low_map: np.ndarray,
    full_hw: tuple[int, int],
    *,
    hw: int = 384,
    n_pos: int = 40,
    n_blank: int = 8,
    min_dist: int = 512,
    rng: np.random.Generator,
) -> list[tuple[int, int, bool]]:
    """Select well-spaced (r0, c0, is_blank) windows using a coarse level-4 overview map."""
    H, W = full_hw
    lh, lw = low_map.shape
    sr = H / float(lh)
    sc = W / float(lw)
    kh = max(2, int(round(hw / sr)))
    kw = max(2, int(round(hw / sc)))

    # Compute window mean & max on coarse map
    t = torch.from_numpy(low_map.astype(np.float32) / 255.0)[None, None]
    win_mean = F.avg_pool2d(t, kernel_size=(kh, kw), stride=max(1, kh // 2))[0, 0].numpy()
    win_max = F.max_pool2d(t, kernel_size=(kh, kw), stride=max(1, kh // 2))[0, 0].numpy()
    stride = max(1, kh // 2)

    pos_cands: list[tuple[float, int, int]] = []
    blk_cands: list[tuple[float, int, int]] = []
    for iy in range(win_mean.shape[0]):
        for ix in range(win_mean.shape[1]):
            r0 = int(round(iy * stride * sr))
            c0 = int(round(ix * stride * sc))
            if r0 < 64 or c0 < 64 or r0 + hw > H - 64 or c0 + hw > W - 64:
                continue
            m = float(win_mean[iy, ix])
            mx = float(win_max[iy, ix])
            if 0.06 <= m <= 0.55 and mx >= 0.45:
                # Score prefers crisp readable ink columns (~12-30% coverage) + random diversity
                sc_val = (1.0 - abs(m - 0.18)) + float(rng.uniform(0.0, 0.25))
                pos_cands.append((sc_val, r0, c0))
            elif m < 0.004 and mx < 0.08:
                blk_cands.append((float(rng.uniform(0.0, 1.0)), r0, c0))

    pos_cands.sort(key=lambda x: -x[0])
    blk_cands.sort(key=lambda x: -x[0])

    chosen: list[tuple[int, int, bool]] = []

    def _pick(cands: list[tuple[float, int, int]], limit: int, is_blk: bool) -> None:
        cnt = 0
        for _, r0, c0 in cands:
            if cnt >= limit:
                break
            if all((r0 - pr) ** 2 + (c0 - pc) ** 2 >= min_dist ** 2 for pr, pc, _ in chosen):
                chosen.append((r0, c0, is_blk))
                cnt += 1

    _pick(pos_cands, n_pos, False)
    _pick(blk_cands, n_blank, True)
    return chosen


def main() -> None:
    t0 = time.time()
    out_dir = Path("data_cache/phase26_phercparis4_slabs/train")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("runs/phase26_track_a")
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path("compliance/manifests/phase26_phercparis4_windings_manifest.jsonl")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    guard = ComplianceGuard()
    guard.check_checkpoint("scrollprize/ink_3d_dino_guided")
    guard.check_checkpoint("domenicor046/reader-v4")
    guard.check_checkpoint("ruiconte/argus-v3")
    guard.check_checkpoint("domenicor046/reader-v3")

    cache_dir = Path("data_cache/zarr_http")
    z3_cache = Path("data_cache/zarr3_p4_teacher")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== LOADING CLEARED v2.5 READERS FOR 2.4um CONSENSUS TEACHER ===", flush=True)
    rdrs = load_cleared_readers((
        "reader-v4",
        "runs/phase25_release_v2p5/argus_peel_v6_116bal.pth",
        "runs/phase25_release_v2p5/reader_v3_peel_v6_116bal.pth",
    ), device=dev)
    rdrs[0].weight, rdrs[1].weight, rdrs[2].weight = 0.50, 0.30, 0.20

    vol = CompliantZarrVolume(
        P4_ZARR_URL,
        scroll="PHercParis4",
        volume_id=P4_VOL_ID,
        level=2,
        cache_dir=cache_dir,
        guard=guard,
    )
    vsh = vol.info.shape_zyx
    rng = np.random.default_rng(2026)
    hw = 384
    offsets = list(range(-8, 9))

    manifest_rows: list[dict[str, Any]] = []
    previews: list[dict[str, Any]] = []
    total_saved = 0
    total_pos = 0
    total_blk = 0

    def _extract_and_save(
        tag: str,
        surf: TifXYZSurface,
        r0: int,
        c0: int,
        p_dino: np.ndarray,
        is_blank_cand: bool,
        gt_ink: np.ndarray | None = None,
        gt_sup: np.ndarray | None = None,
    ) -> bool:
        nonlocal total_saved, total_pos, total_blk
        # Resume-friendly: skip if already harvested on disk!
        for pref in ("blank", "p2um"):
            ex = out_dir / f"PHercParis4_{tag}_{pref}_r{r0:05d}_c{c0:05d}.npz"
            if ex.exists():
                total_saved += 1
                if pref == "blank":
                    total_blk += 1
                else:
                    total_pos += 1
                return True
        zyx, nrm, val = surf.eval_patch(slice(r0, r0 + hw), slice(c0, c0 + hw), pyramid_level=2, normal_sign=1.0)
        if float(val.mean()) < 0.90:
            return False
        pad = 16
        z0 = max(0, int(np.floor(zyx[val, 0].min())) - pad)
        z1 = min(vsh[0], int(np.ceil(zyx[val, 0].max())) + pad)
        y0 = max(0, int(np.floor(zyx[val, 1].min())) - pad)
        y1 = min(vsh[1], int(np.ceil(zyx[val, 1].max())) + pad)
        x0 = max(0, int(np.floor(zyx[val, 2].min())) - pad)
        x1 = min(vsh[2], int(np.ceil(zyx[val, 2].max())) + pad)
        # Skip overly curved huge bounding boxes to keep S3 bandwidth blazing fast
        if (z1 - z0) * (y1 - y0) * (x1 - x0) > 65_000_000:
            return False

        # Verify compliance on L0 z-range
        guard.check_region("PHercParis4", P4_VOL_ID, (z0 * 4, z1 * 4), mode="train")

        crop = vol.read_crop(
            (z0, z1), (y0, y1), (x0, x1),
            mode="train",
            dataset_tag=f"p26_p4_{tag}",
            record_manifest=False,
        ).astype(np.float32)
        orig = np.array([z0, y0, x0], dtype=np.float32)
        slab = np.nan_to_num(hgp.sample_slab_fast(crop, orig, zyx, nrm, offsets), nan=0.0).astype(np.float32)
        # Verify real papyrus tissue exists (not pure empty background)
        if float(slab[:, val].std()) < 12.0 or float(slab[:, val].mean()) < 25.0:
            return False

        # Orient papyrus (-d) -> air (+d) cleanly
        if float(slab[5:8, val].mean()) < float(slab[9:12, val].mean()):
            nrm = -nrm
            slab = np.nan_to_num(hgp.sample_slab_fast(crop, orig, zyx, nrm, offsets), nan=0.0).astype(np.float32)

        # Evaluate cleared v2.5 ensemble on crisp 2.4um@L2 slab (0.983 ROC!)
        p_v25 = run_v25_on_slab(rdrs, slab, dev)
        # Double-check polarity on inked patches: if reversed slab correlates better with p_dino, flip!
        if not is_blank_cand and float(p_dino.max()) > 0.35:
            p_v25_rev = run_v25_on_slab(rdrs, slab[::-1].copy(), dev)
            c_fwd = float(np.corrcoef(p_v25[val], p_dino[val])[0, 1]) if float(p_v25[val].std()) > 1e-4 else -1.0
            c_rev = float(np.corrcoef(p_v25_rev[val], p_dino[val])[0, 1]) if float(p_v25_rev[val].std()) > 1e-4 else -1.0
            if c_rev > c_fwd + 0.08:
                slab = slab[::-1].copy()
                p_v25 = p_v25_rev

        # Strict blank verification: must have LOW response on BOTH p_dino AND p_v25!
        if is_blank_cand:
            if float(p_dino.max()) > 0.15 or float(p_v25.max()) > 0.18:
                return False
            teacher_soft = np.zeros((hw, hw), dtype=np.float32)
            is_blk = True
            total_blk += 1
        else:
            # Consensus of pure-3D DINOvol-guided 2.4um teacher + v2.5 2.4um teacher!
            # Require reasonable agreement so damaged/misaligned patches are filtered out!
            if gt_ink is not None and gt_sup is not None:
                teacher_soft = np.clip(0.55 * p_v25 + 0.45 * p_dino, 0.0, 1.0).astype(np.float32)
            else:
                corr_t = float(np.corrcoef(p_v25[val], p_dino[val])[0, 1]) if (p_v25[val].std() > 1e-4 and p_dino[val].std() > 1e-4) else 0.0
                if corr_t < 0.45 or float(p_v25.max()) < 0.35:
                    return False
                teacher_soft = np.clip(0.55 * p_v25 + 0.45 * p_dino, 0.0, 1.0).astype(np.float32)
            is_blk = False
            total_pos += 1

        has_gt = 1 if (gt_ink is not None and gt_sup is not None) else 0
        ink_u8 = (gt_ink > 0.5).astype(np.uint8) if has_gt else (teacher_soft >= 0.40).astype(np.uint8)
        sup_u8 = (gt_sup & val).astype(np.uint8) if has_gt else val.astype(np.uint8)
        fname = f"PHercParis4_{tag}_{'blank' if is_blk else 'p2um'}_r{r0:05d}_c{c0:05d}.npz"
        np.savez_compressed(
            out_dir / fname,
            slab=np.clip(np.rint(slab), 0, 255).astype(np.uint8),
            ink=ink_u8,
            sup=sup_u8,
            mask=val.astype(np.uint8),
            teacher_2um=np.clip(np.rint(teacher_soft * 255.0), 0, 255).astype(np.uint8),
            is_blank=np.uint8(1 if is_blk else 0),
            has_gt=np.uint8(has_gt),
            is_2um_source=np.uint8(1),
            scroll="PHercParis4",
        )
        manifest_rows.append({
            "file": fname,
            "scroll": "PHercParis4",
            "volume_id": P4_VOL_ID,
            "segment": tag,
            "z_range_l0": [int(z0 * 4), int(z1 * 4)],
            "y_range_l0": [int(y0 * 4), int(y1 * 4)],
            "x_range_l0": [int(x0 * 4), int(x1 * 4)],
            "uv_l2": [int(r0), int(c0), hw],
            "is_blank": bool(is_blk),
            "has_gt": bool(has_gt),
            "mean_teacher": round(float(teacher_soft.mean()), 4),
        })
        total_saved += 1
        if len(previews) < 12 and (not is_blk or len(previews) >= 10):
            previews.append({
                "title": f"{tag} ({'BLK' if is_blk else 'INK'})",
                "ct": slab[8].copy(),
                "dino": p_dino.copy(),
                "v25": p_v25.copy(),
                "cons": teacher_soft.copy(),
            })
        return True

    # 1. Harvest human-labeled 20230702185753 segment (~28 inked + ~6 blank directly from human GT masks!)
    print("\n=== 1. HARVESTING HUMAN-LABELED PHercParis4/20230702185753 ===", flush=True)
    spec_0702 = L1_MULTISCROLL_SEGMENTS["p4_0702"]
    surf_0702 = TifXYZSurface.load(spec_0702.tifxyz_url, cache_dir=cache_dir)
    H0, W0 = surf_0702.shape_at_level(2)
    ink_0702 = agp._load_2d_mask(spec_0702.inklabels_url, level=2, cache_dir=cache_dir)
    sup_0702 = agp._load_2d_mask(spec_0702.supervision_url, level=2, cache_dir=cache_dir)
    gi0, gs0 = agp._resample_labels_to_mesh_uv(ink_0702, sup_0702, (H0, W0), (0, H0, 0, W0))
    t0702_url = f"{P4_BASE}20230702185753/ink-detection/PHercParis4-20230702185753-2.4um-0.22m-78keV-volume-20260411134726-ink3d-20260428123845-v3-78k-fullsup-L2-3d-ink-max.zarr"
    z0_0702 = Zarr3Sharded2D(t0702_url, level=0, cache_dir=z3_cache / "0702")
    # Pick well-spaced human-GT inked & blank windows directly from gi0/gs0
    wins_0702: list[tuple[int, int, bool]] = []
    pos0_cands, blk0_cands = [], []
    for r0 in range(128, H0 - hw - 128, 256):
        for c0 in range(128, W0 - hw - 128, 256):
            sf = float((gs0[r0:r0 + hw, c0:c0 + hw] > 0.5).mean())
            if sf < 0.85:
                continue
            inf = float((gi0[r0:r0 + hw, c0:c0 + hw] > 0.5).mean())
            if 0.10 <= inf <= 0.45:
                pos0_cands.append((1.0 - abs(inf - 0.25) + float(rng.uniform(0, 0.15)), r0, c0))
            elif inf < 0.002:
                blk0_cands.append((float(rng.uniform(0, 1)), r0, c0))
    pos0_cands.sort(key=lambda x: -x[0])
    blk0_cands.sort(key=lambda x: -x[0])
    for cands, lim, is_b in [(pos0_cands, 28, False), (blk0_cands, 6, True)]:
        cnt = 0
        for _, r0, c0 in cands:
            if cnt >= lim:
                break
            if all((r0 - pr) ** 2 + (c0 - pc) ** 2 >= 512 ** 2 for pr, pc, _ in wins_0702):
                wins_0702.append((r0, c0, is_b))
                cnt += 1
    n0 = 0
    for r0, c0, is_blk in wins_0702:
        p_dino = z0_0702.read_patch(r0, r0 + hw, c0, c0 + hw).astype(np.float32) / 255.0
        g_i = gi0[r0:r0 + hw, c0:c0 + hw] > 0.5
        g_s = gs0[r0:r0 + hw, c0:c0 + hw] > 0.5
        if _extract_and_save("0702", surf_0702, r0, c0, p_dino, is_blk, gt_ink=g_i, gt_sup=g_s):
            n0 += 1
    print(f"  Saved {n0} slabs from 20230702185753 ({time.time()-t0:.0f}s)", flush=True)

    # 2. Harvest 7 full-scroll PHercParis4 windings (~24 inked + ~5 blank each -> ~200+ diverse 384x384 slabs!)
    print("\n=== 2. HARVESTING 7 FULL-SCROLL PHercParis4 WINDINGS (w010-027 .. w120-121) ===", flush=True)
    for w in WINDINGS:
        wid = w.split("-")[0]
        wshort = w.split("-", 1)[1]
        m_url = f"{P4_BASE}{w}/mesh/{wid}-on-20260411134726-2.4um.tifxyz"
        t_url = f"{P4_BASE}{w}/ink-detection/PHercParis4-{wid}-2.4um-0.22m-78keV-volume-20260411134726-ink3d-20260428123845-v3-78k-fullsup-L2-3d-ink-max.zarr"
        surf_w = TifXYZSurface.load(m_url, cache_dir=cache_dir)
        Hw, Ww = surf_w.shape_at_level(2)
        z0_w = Zarr3Sharded2D(t_url, level=0, cache_dir=z3_cache / wshort)
        z4_w = Zarr3Sharded2D(t_url, level=4, cache_dir=z3_cache / wshort)
        Ht, Wt = z0_w.shape
        Huse, Wuse = min(Hw, Ht), min(Ww, Wt)
        wins = select_diverse_windows(z4_w.read_full(), (Huse, Wuse), hw=hw, n_pos=24, n_blank=6, min_dist=640, rng=rng)
        nw = 0
        for r0, c0, is_blk in wins:
            p_dino = z0_w.read_patch(r0, r0 + hw, c0, c0 + hw).astype(np.float32) / 255.0
            if _extract_and_save(wshort, surf_w, r0, c0, p_dino, is_blk):
                nw += 1
        print(f"  {w:25s}: saved {nw:2d} slabs (cum={total_saved}, pos={total_pos}, blk={total_blk}, {time.time()-t0:.0f}s)", flush=True)

    # Write compliance manifest
    with manifest_path.open("w") as f:
        for row in manifest_rows:
            f.write(json.dumps(row) + "\n")
    print(f"\nWrote {len(manifest_rows)} rows -> {manifest_path}", flush=True)

    # Render 12-slab visual verification contact sheet!
    if previews:
        nrows = min(6, len(previews))
        fig, axes = plt.subplots(nrows, 4, figsize=(14, 3.0 * nrows))
        fig.suptitle(f"PHercParis4 2.4um Winding Harvest Preview ({total_saved} slabs: {total_pos} ink, {total_blk} blank)", fontsize=12, fontweight="bold")
        for i in range(nrows):
            pr = previews[i]
            axes[i, 0].imshow(pr["ct"], cmap="gray"); axes[i, 0].set_title(f"{pr['title']}\nCT d=0 (2.4um L2)", fontsize=8.5)
            axes[i, 1].imshow(1.0 - pr["dino"], cmap="gray", vmin=0, vmax=1); axes[i, 1].set_title("ink_3d_dino_guided\n(Cleared 3D Teacher)", fontsize=8.5)
            axes[i, 2].imshow(1.0 - pr["v25"], cmap="gray", vmin=0, vmax=1); axes[i, 2].set_title("v2.5 on 2.4um L2\n(Cleared 2.5D Teacher)", fontsize=8.5)
            axes[i, 3].imshow(1.0 - pr["cons"], cmap="gray", vmin=0, vmax=1); axes[i, 3].set_title("Consensus Target\n(0.55 v2.5 + 0.45 DINO3D)", fontsize=8.5)
            for j in range(4):
                axes[i, j].axis("off")
        plt.tight_layout()
        fig.savefig(fig_dir / "phercparis4_harvest_preview.png", dpi=125)
        plt.close(fig)
        print(f"Saved preview -> {fig_dir / 'phercparis4_harvest_preview.png'}", flush=True)

    print(f"\nDONE: {total_saved} PHercParis4 slabs ({total_pos} inked, {total_blk} blank) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
