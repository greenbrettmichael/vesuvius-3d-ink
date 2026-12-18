"""TifXYZ mesh loader, Zarr v3 sharded 2D label reader, and sub-voxel surface geometry.

Supports anonymous HTTPS streaming from `s3://vesuvius-challenge-open-data` with
transparent local disk caching so Phase 1 experiments run fast and deterministically.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import requests
import tifffile
from numcodecs import blosc
from scipy.ndimage import map_coordinates

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
DEFAULT_CACHE_ROOT = Path("data_cache")


def _cached_fetch(url: str, cache_path: Path, timeout: int = 30) -> bytes:
    """Fetch `url` with transparent local disk caching."""
    if cache_path.exists():
        return cache_path.read_bytes()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    tmp.replace(cache_path)
    return resp.content


def _url_slug(url: str) -> str:
    clean = url.rstrip("/")
    h = hashlib.sha1(clean.encode("utf-8")).hexdigest()[:12]
    tail = clean.split("/")[-1]
    return f"{tail}_{h}"


def read_zarr3_sharded_2d(
    base_url_or_path: str | Path,
    *,
    level: int = 0,
    cache_dir: Path | None = DEFAULT_CACHE_ROOT / "labels_zarr3",
    timeout: int = 30,
) -> np.ndarray:
    """Read a 2D Zarr v3 sharded uint8/int array (`inklabels.zarr`, `supervision.zarr`).

    Handles standard Vesuvius S3 Zarr v3 `sharding_indexed` (`blosc` inner chunks,
    little-endian uint64 offset/nbytes index + 4-byte crc32c trailer) at any pyramid `level`
    (e.g. `level=0` for native 9.362 um, `level=2` for 4x pooled 2.4 um -> 9.6 um).
    """
    src = str(base_url_or_path).rstrip("/")
    lv = str(int(level))
    is_http = src.startswith(("http://", "https://"))

    if is_http and cache_dir is not None:
        slug_dir = cache_dir / f"{_url_slug(src)}_L{lv}"
        meta_bytes = _cached_fetch(f"{src}/{lv}/zarr.json", slug_dir / f"{lv}_zarr.json", timeout=timeout)
    elif is_http:
        r = requests.get(f"{src}/{lv}/zarr.json", timeout=timeout)
        r.raise_for_status()
        meta_bytes = r.content
        slug_dir = None
    else:
        meta_bytes = (Path(src) / lv / "zarr.json").read_bytes()
        slug_dir = None

    meta: dict[str, Any] = json.loads(meta_bytes.decode("utf-8"))
    H, W = int(meta["shape"][0]), int(meta["shape"][1])
    shard_h, shard_w = meta["chunk_grid"]["configuration"]["chunk_shape"]
    codecs = meta["codecs"]
    if not codecs or codecs[0]["name"] != "sharding_indexed":
        raise ValueError(f"Unsupported Zarr v3 codec layout at {src}: {codecs}")
    inner_h, inner_w = codecs[0]["configuration"]["chunk_shape"]
    dtype = np.dtype(meta["data_type"])
    fill_val = meta.get("fill_value", 0)
    out = np.full((H, W), fill_val, dtype=dtype)

    n_sr = math.ceil(H / shard_h)
    n_sc = math.ceil(W / shard_w)
    ic_r = shard_h // inner_h
    ic_c = shard_w // inner_w
    idx_bytes = ic_r * ic_c * 16 + 4
    EMPTY = (1 << 64) - 1

    for sr in range(n_sr):
        for sc in range(n_sc):
            if is_http:
                chunk_url = f"{src}/{lv}/c/{sr}/{sc}"
                if slug_dir is not None:
                    cpath = slug_dir / f"c_{sr}_{sc}.bin"
                    try:
                        raw_shard = _cached_fetch(chunk_url, cpath, timeout=timeout)
                    except requests.HTTPError as exc:
                        if exc.response is not None and exc.response.status_code == 404:
                            continue
                        raise
                else:
                    resp = requests.get(chunk_url, timeout=timeout)
                    if resp.status_code == 404:
                        continue
                    resp.raise_for_status()
                    raw_shard = resp.content
            else:
                cpath = Path(src) / lv / "c" / str(sr) / str(sc)
                if not cpath.exists():
                    continue
                raw_shard = cpath.read_bytes()

            buf = memoryview(raw_shard)
            index = np.frombuffer(buf[-idx_bytes:-4], dtype="<u8").reshape(ic_r, ic_c, 2)
            for ir in range(ic_r):
                r0 = sr * shard_h + ir * inner_h
                if r0 >= H:
                    continue
                r1 = min(r0 + inner_h, H)
                for ic in range(ic_c):
                    off, nbytes = int(index[ir, ic, 0]), int(index[ir, ic, 1])
                    if off == EMPTY or nbytes == 0:
                        continue
                    c0 = sc * shard_w + ic * inner_w
                    if c0 >= W:
                        continue
                    c1 = min(c0 + inner_w, W)
                    decompressed = blosc.decompress(bytes(buf[off : off + nbytes]))
                    tile = np.frombuffer(decompressed, dtype=dtype).reshape(inner_h, inner_w)
                    out[r0:r1, c0:c1] = tile[: r1 - r0, : c1 - c0]

    return out


@dataclass
class TifXYZSurface:
    """Coarse `tifxyz` parametric surface mesh `(v, u) -> (z, y, x)` in CT voxel space."""

    z_coarse: np.ndarray  # (Hc, Wc) float32, invalid < 0
    y_coarse: np.ndarray  # (Hc, Wc) float32
    x_coarse: np.ndarray  # (Hc, Wc) float32
    scale_yx: tuple[float, float]  # e.g. (0.05, 0.05) -> 20x upsampling to full-res UV
    meta: dict[str, Any]
    source: str

    @property
    def coarse_shape(self) -> tuple[int, int]:
        return int(self.z_coarse.shape[0]), int(self.z_coarse.shape[1])

    @property
    def full_shape(self) -> tuple[int, int]:
        hc, wc = self.coarse_shape
        sy, sx = self.scale_yx
        return int(round(hc / sy)), int(round(wc / sx))

    @property
    def valid_coarse(self) -> np.ndarray:
        return (self.z_coarse >= 0) & (self.y_coarse >= 0) & (self.x_coarse >= 0)

    def bbox_zyx(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        v = self.valid_coarse
        if not np.any(v):
            raise ValueError(f"No valid vertices in tifxyz surface {self.source}")
        return (
            (float(self.z_coarse[v].min()), float(self.z_coarse[v].max())),
            (float(self.y_coarse[v].min()), float(self.y_coarse[v].max())),
            (float(self.x_coarse[v].min()), float(self.x_coarse[v].max())),
        )

    @classmethod
    def load(
        cls,
        url_or_path: str | Path,
        *,
        cache_dir: Path | None = DEFAULT_CACHE_ROOT / "tifxyz",
        timeout: int = 30,
    ) -> "TifXYZSurface":
        src = str(url_or_path).rstrip("/")
        is_http = src.startswith(("http://", "https://"))
        if is_http:
            slug_dir = (cache_dir / _url_slug(src)) if cache_dir is not None else None
            if slug_dir is not None:
                meta_b = _cached_fetch(f"{src}/meta.json", slug_dir / "meta.json", timeout=timeout)
                z_b = _cached_fetch(f"{src}/z.tif", slug_dir / "z.tif", timeout=timeout)
                y_b = _cached_fetch(f"{src}/y.tif", slug_dir / "y.tif", timeout=timeout)
                x_b = _cached_fetch(f"{src}/x.tif", slug_dir / "x.tif", timeout=timeout)
            else:
                meta_b = requests.get(f"{src}/meta.json", timeout=timeout).content
                z_b = requests.get(f"{src}/z.tif", timeout=timeout).content
                y_b = requests.get(f"{src}/y.tif", timeout=timeout).content
                x_b = requests.get(f"{src}/x.tif", timeout=timeout).content
            import io

            meta = json.loads(meta_b.decode("utf-8"))
            z = tifffile.imread(io.BytesIO(z_b)).astype(np.float32)
            y = tifffile.imread(io.BytesIO(y_b)).astype(np.float32)
            x = tifffile.imread(io.BytesIO(x_b)).astype(np.float32)
        else:
            p = Path(src)
            meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
            z = tifffile.imread(p / "z.tif").astype(np.float32)
            y = tifffile.imread(p / "y.tif").astype(np.float32)
            x = tifffile.imread(p / "x.tif").astype(np.float32)

        scale_raw = meta.get("scale", [0.05, 0.05])
        scale_yx = (float(scale_raw[0]), float(scale_raw[1]))
        return cls(
            z_coarse=z,
            y_coarse=y,
            x_coarse=x,
            scale_yx=scale_yx,
            meta=meta,
            source=src,
        )

    def shape_at_level(self, pyramid_level: int = 0) -> tuple[int, int]:
        full_h, full_w = self.full_shape
        step = 1 << int(pyramid_level)
        return full_h // step, full_w // step

    def eval_patch(
        self,
        r_slice: slice,
        c_slice: slice,
        *,
        pyramid_level: int = 0,
        normal_sign: float = 1.0,
        normal_offset_vox: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate `(coords_zyx, normals_zyx, valid_mask)` on `[r_slice, c_slice]` at `pyramid_level`.

        Guards strictly against interpolating across invalid (`< 0`) coarse mesh holes:
        a UV pixel is valid iff all 4 bounding coarse vertices are valid.
        For `pyramid_level > 0` (e.g. `level=2` mapping 2.4 um tifxyz -> 9.6 um OME-Zarr),
        applies exact OME-Zarr box-average coordinate alignment:
            uv_0 = uv_L * 2^L + 0.5 * (2^L - 1)
            zyx_L = (zyx_0 + 0.5) / 2^L - 0.5
        while keeping unit normals invariant.

        Args:
            r_slice, c_slice: UV slices at `pyramid_level` (row = V, col = U).
            pyramid_level: Non-negative OME-Zarr pyramid level (`0` = native mesh resolution).
            normal_sign: `+1.0` or `-1.0` multiplier on `normalize(cross(du, dv))`.
            normal_offset_vox: Constant shift `d` (in `pyramid_level` voxels) along oriented normal.

        Returns:
            coords_zyx: `(H, W, 3)` float32 CT coordinates `(z, y, x)` at `pyramid_level`.
            normals_zyx: `(H, W, 3)` float32 unit normal vectors `(nz, ny, nx)`.
            valid_mask: `(H, W)` bool mask of valid surface pixels.
        """
        lv = int(pyramid_level)
        if lv < 0:
            raise ValueError(f"pyramid_level must be >= 0, got {lv}")
        ds = float(1 << lv)
        uv_shift = 0.5 * (ds - 1.0)

        lv_h, lv_w = self.shape_at_level(lv)
        r0, r1, rstep = r_slice.indices(lv_h)
        c0, c1, cstep = c_slice.indices(lv_w)
        sy, sx = self.scale_yx

        rr = (np.arange(r0, r1, rstep, dtype=np.float32) * ds + uv_shift) * sy
        cc = (np.arange(c0, c1, cstep, dtype=np.float32) * ds + uv_shift) * sx
        RR, CC = np.meshgrid(rr, cc, indexing="ij")

        hc, wc = self.coarse_shape
        r_lo = np.clip(np.floor(RR).astype(np.int32), 0, hc - 1)
        r_hi = np.clip(np.ceil(RR).astype(np.int32), 0, hc - 1)
        c_lo = np.clip(np.floor(CC).astype(np.int32), 0, wc - 1)
        c_hi = np.clip(np.ceil(CC).astype(np.int32), 0, wc - 1)

        vc = self.valid_coarse
        valid = (
            vc[r_lo, c_lo]
            & vc[r_lo, c_hi]
            & vc[r_hi, c_lo]
            & vc[r_hi, c_hi]
            & (RR >= 0.0)
            & (RR <= hc - 1.0)
            & (CC >= 0.0)
            & (CC <= wc - 1.0)
        )

        # Bilinear interpolation on coarse grid
        pz = map_coordinates(self.z_coarse, [RR, CC], order=1, mode="nearest")
        py = map_coordinates(self.y_coarse, [RR, CC], order=1, mode="nearest")
        px = map_coordinates(self.x_coarse, [RR, CC], order=1, mode="nearest")
        coords = np.stack([pz, py, px], axis=-1).astype(np.float32)
        if lv > 0:
            coords = (coords + 0.5) / ds - 0.5

        # Smooth surface tangents & unit normals (axis 0 = V/row, axis 1 = U/col)
        dv, du = np.gradient(coords, axis=(0, 1))
        normals = np.cross(du, dv) * float(normal_sign)
        mag = np.linalg.norm(normals, axis=-1, keepdims=True)
        good_n = (mag[..., 0] > 1e-5) & valid
        normals = np.where(good_n[..., None], normals / np.clip(mag, 1e-6, None), 0.0).astype(
            np.float32
        )
        valid = valid & good_n

        if normal_offset_vox != 0.0:
            coords = coords + float(normal_offset_vox) * normals

        coords = np.where(valid[..., None], coords, -1.0).astype(np.float32)
        return coords, normals, valid
