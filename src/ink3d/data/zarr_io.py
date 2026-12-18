"""Cloud-native OME-Zarr reader with compliance firewall & local chunk caching."""
from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import zarr

from ink3d.compliance.guard import ComplianceGuard, UsageMode


class _SparseCachedHTTPStore(MutableMapping):
    """Read-only HTTP Zarr store with local disk caching and clean HTTP 404 sparse-chunk handling.

    Unlike `fsspec` `simplecache::http://`, which raises `KeyError` on an entire batch when
    a single masked-out Zarr chunk returns HTTP 404, this store handles every chunk key
    independently, returning `KeyError` ONLY for the missing chunk (so Zarr fills it with
    `fill_value=0`) and caching both hit chunks and 404 tombstones on disk.
    """

    def __init__(self, base_url: str, cache_dir: Path | None = None, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        retry = Retry(
            total=5,
            connect=5,
            read=5,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "HEAD"],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=32)
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)
        if cache_dir is not None:
            slug = hashlib.sha1(self.base_url.encode("utf-8")).hexdigest()[:16]
            self.cache_root: Path | None = cache_dir / f"zarr_{slug}"
            self.cache_root.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_root = None

    def _cache_paths(self, key: str) -> tuple[Path, Path] | None:
        if self.cache_root is None:
            return None
        safe = key.lstrip("/").replace("/", "__")
        return self.cache_root / safe, self.cache_root / f"{safe}.missing"

    def __getitem__(self, key: str) -> bytes:
        cp = self._cache_paths(key)
        if cp is not None:
            data_p, miss_p = cp
            if data_p.exists():
                return data_p.read_bytes()
            if miss_p.exists():
                raise KeyError(key)

        url = f"{self.base_url}/{key.lstrip('/')}"
        resp = self._session.get(url, timeout=self.timeout)
        if resp.status_code == 404:
            if cp is not None:
                cp[1].touch()
            raise KeyError(key)
        resp.raise_for_status()
        data = resp.content
        if cp is not None:
            tmp = cp[0].with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(cp[0])
        return data

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        try:
            self[key]
            return True
        except KeyError:
            return False

    def __setitem__(self, key: str, value: bytes) -> None:
        raise PermissionError("HTTP Zarr store is read-only")

    def __delitem__(self, key: str) -> None:
        raise PermissionError("HTTP Zarr store is read-only")

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


@dataclass(frozen=True)
class ZarrVolumeInfo:
    url: str
    level: int
    shape_zyx: tuple[int, int, int]
    chunks_zyx: tuple[int, int, int]
    dtype: str
    scale_factor: float


class CompliantZarrVolume:
    """Streams subvolumes from HTTP/S3 or local OME-Zarr stores with hard compliance checks."""

    def __init__(
        self,
        zarr_url: str,
        *,
        scroll: str,
        volume_id: str,
        level: int = 0,
        cache_dir: Path | None = None,
        guard: ComplianceGuard | None = None,
    ) -> None:
        self.zarr_url = zarr_url.rstrip("/")
        self.scroll = scroll
        self.volume_id = volume_id
        self.level = level
        self.scale_factor = float(2**level)
        self.guard = guard or ComplianceGuard()

        store: Any
        if self.zarr_url.startswith(("http://", "https://")):
            store = _SparseCachedHTTPStore(self.zarr_url, cache_dir=cache_dir)
        else:
            store = zarr.DirectoryStore(self.zarr_url)

        self._group = zarr.open_group(store, mode="r")
        self._arr = self._group[str(level)]

    @property
    def info(self) -> ZarrVolumeInfo:
        return ZarrVolumeInfo(
            url=self.zarr_url,
            level=self.level,
            shape_zyx=tuple(int(s) for s in self._arr.shape),  # type: ignore[arg-type]
            chunks_zyx=tuple(int(c) for c in self._arr.chunks),  # type: ignore[arg-type]
            dtype=str(self._arr.dtype),
            scale_factor=self.scale_factor,
        )

    def read_crop(
        self,
        z_range: tuple[int, int],
        y_range: tuple[int, int],
        x_range: tuple[int, int],
        *,
        mode: UsageMode = "eval_inspect",
        dataset_tag: str = "zarr_stream",
        record_manifest: bool = True,
    ) -> np.ndarray:
        """Read `[z0:z1, y0:y1, x0:x1]` at `self.level`, validating full-res Z coordinates."""
        z0, z1 = int(z_range[0]), int(z_range[1])
        y0, y1 = int(y_range[0]), int(y_range[1])
        x0, x1 = int(x_range[0]), int(x_range[1])

        # Convert pyramid-level coordinates back to level-0 coordinates for compliance check
        scale = int(self.scale_factor)
        self.guard.check_region(
            scroll=self.scroll,
            volume_id=self.volume_id,
            z_range=(z0 * scale, z1 * scale),
            y_range=(y0 * scale, y1 * scale),
            x_range=(x0 * scale, x1 * scale),
            mode=mode,
            dataset_tag=dataset_tag,
            record_manifest=record_manifest,
        )
        return np.asarray(self._arr[z0:z1, y0:y1, x0:x1])
