"""Standalone bit-exact PyTorch loader for `AlexSychovUN/atlas-mini-h-allowed` (MIT).

Uses ONLY prize-compliant weights:
  - Base backbone: `scrollprize/g256_compassrope_qknorm_step_781000` (ALLOWED_EXEMPT DINOVOL),
    fetched via HTTP range requests (reads only the ~256 MB teacher backbone from the 2.6 GB ckpt).
  - Surface decoder + last 4 tuned blocks: `AlexSychovUN/atlas-mini-h-allowed`
    (MIT, revision `0a1df90a37f9c93fb75cebde00498dd961ba8b25`, trained strictly on the 12,868
    `3DINK_PRIZE_ALLOWED` patches of `ATLAS-15k@fabd0c5`, 0 reserved-region overlap).

Zero external `villa` dependency. Converts AtlasMiniH's native `(nx, ny, nz)` output normal
to our repo's `(nz, ny, nx)` convention automatically.
"""
from __future__ import annotations

import collections
import hashlib
import io
import os
import pickle
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from ink3d.models.dinovol.vendor_model import DinoVitStudentTeacher

ATLAS_ALLOWED_REPO = "AlexSychovUN/atlas-mini-h-allowed"
ATLAS_ALLOWED_REV = "0a1df90a37f9c93fb75cebde00498dd961ba8b25"
ATLAS_ALLOWED_FILE = "atlas-mini-h.safetensors"

COMPASS_CKPT_URL = (
    "https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000/resolve/"
    "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae/g256_compass_qknorm_checkpoint_step_781000.pt"
)
COMPASS_BACKBONE_DIGEST = "e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116"

ATLAS_BACKBONE_CFG: dict[str, Any] = {
    "attention_type": "full",
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": (96, 96, 96),
    "embed_dim": 480,
    "patch_size": (8, 8, 8),
    "embedding_type": "deeper",
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": True,
    "depth": 10,
    "num_heads": 10,
    "qkv_bias": False,
    "qkv_fused": True,
    "qk_norm": True,
    "mlp_ratio": 7.2,
    "swiglu_mlp": True,
    "scale_mlp": False,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.0,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "block_chunks": 0,
    "rope_type": "compass",
    "rope_kwargs": {
        "shift_coords": None,
        "jitter_coords": None,
        "rescale_coords": None,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "attention_backend": "flash",
    "checkpoint_save_attention": False,
    "deeper_embed_norm_backend": "torch",
}

_DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "BoolStorage": np.bool_,
}
_TensorDesc = collections.namedtuple("_TensorDesc", "storage offset shape stride")


def _open_url(url: str, headers: dict[str, str] | None = None, tries: int = 4):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **(headers or {})})
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as err:
            if err.code < 500 or attempt == tries - 1:
                raise
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


class _RemoteZip:
    def __init__(self, url: str) -> None:
        self.url = url
        with _open_url(url, {"Range": "bytes=0-0"}) as resp:
            if resp.status != 206:
                raise RuntimeError("Server does not support HTTP Range requests")
            self.size = int(resp.headers["Content-Range"].split("/")[1])
        self.members = self._directory()

    def read(self, start: int, stop: int) -> bytes:
        with _open_url(self.url, {"Range": f"bytes={start}-{stop - 1}"}) as resp:
            if resp.status != 206:
                raise RuntimeError("Range request rejected")
            data = resp.read()
        if len(data) != stop - start:
            raise RuntimeError("Short HTTP read")
        return data

    def _directory(self) -> dict[str, tuple[int, int]]:
        tail = self.read(self.size - 65536, self.size)
        end = tail.rfind(b"PK\x06\x06")
        if end < 0:
            raise RuntimeError("Expected zip64 checkpoint directory")
        length, start = struct.unpack("<QQ", tail[end + 40 : end + 56])
        directory = self.read(start, start + length)
        members: dict[str, tuple[int, int]] = {}
        pos = 0
        while directory[pos : pos + 4] == b"PK\x01\x02":
            method = struct.unpack("<H", directory[pos + 10 : pos + 12])[0]
            packed, unpacked, n_name, n_extra, n_comment = struct.unpack("<IIHHH", directory[pos + 20 : pos + 34])
            offset = struct.unpack("<I", directory[pos + 42 : pos + 46])[0]
            name_end = pos + 46 + n_name
            name = directory[pos + 46 : name_end].decode()
            extra = directory[name_end : name_end + n_extra]
            epos = 0
            while epos + 4 <= len(extra):
                kind, elen = struct.unpack("<HH", extra[epos : epos + 4])
                if kind == 1:
                    cnt = elen // 8
                    wide = list(struct.unpack(f"<{cnt}Q", extra[epos + 4 : epos + 4 + 8 * cnt]))
                    if unpacked == 0xFFFFFFFF:
                        wide.pop(0)
                    if packed == 0xFFFFFFFF:
                        packed = wide.pop(0)
                    if offset == 0xFFFFFFFF:
                        offset = wide.pop(0)
                epos += 4 + elen
            if method != 0:
                raise RuntimeError(f"Unexpected compressed member {name}")
            members[name] = (offset, packed)
            pos = name_end + n_extra + n_comment
        return members

    @staticmethod
    def _data_start(header: bytes) -> int:
        if header[:4] != b"PK\x03\x04":
            raise RuntimeError("Missing zip local header")
        return 30 + sum(struct.unpack("<HH", header[26:30]))

    def member(self, name: str) -> bytes:
        offset, size = self.members[name]
        start = offset + self._data_start(self.read(offset, offset + 30))
        return self.read(start, start + size)

    def many(self, names: list[str], merge_gap: int = 200_000) -> dict[str, bytes]:
        slack = 1024
        runs: list[list[Any]] = []
        for name in sorted(names, key=lambda n: self.members[n][0]):
            offset, size = self.members[name]
            stop = min(offset + size + slack, self.size)
            if runs and offset - runs[-1][1] < merge_gap:
                runs[-1][1] = stop
                runs[-1][2].append(name)
            else:
                runs.append([offset, stop, [name]])
        out: dict[str, bytes] = {}
        for start, stop, group in runs:
            data = self.read(start, stop)
            for name in group:
                offset, size = self.members[name]
                begin = offset - start + self._data_start(data[offset - start : offset - start + 30])
                chunk = data[begin : begin + size]
                out[name] = chunk if len(chunk) == size else self.member(name)
        return out


class _IgnoredObj:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _SafeTensorIndex(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, shape, stride, *rest: _TensorDesc(storage, offset, shape, stride)
        if name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module.startswith("torch") and name.endswith("Storage"):
            return name
        return _IgnoredObj


def _state_digest(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        arr = state[k].detach().cpu().contiguous().numpy()
        h.update(f"{k} {arr.dtype} {arr.shape}".encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def ensure_compass_backbone_weights(cache_path: Path = Path("data_cache/weights/dinovol_g256_compass_781k_backbone.pt")) -> Path:
    """Range-fetch ONLY the ~256 MB teacher backbone from the 2.6 GB exempt DINOvol checkpoint."""
    if cache_path.is_file():
        sd = torch.load(cache_path, map_location="cpu", weights_only=True)
        if _state_digest(sd) == COMPASS_BACKBONE_DIGEST:
            return cache_path

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print("[atlas-mini-h] Range-fetching ~256 MB exempt g256_compassrope teacher backbone...", flush=True)
    rz = _RemoteZip(COMPASS_CKPT_URL)
    pkl_name = next(n for n in rz.members if n.endswith("/data.pkl"))
    folder = pkl_name[: -len("data.pkl")] + "data/"
    unpickler = _SafeTensorIndex(io.BytesIO(rz.member(pkl_name)))
    unpickler.persistent_load = lambda pid: pid[1:]  # type: ignore[method-assign]
    ckpt = unpickler.load()
    teacher = ckpt["method"]["state"]["teacher"]
    bb_descs = {
        k[len("backbone.") :]: v
        for k, v in teacher.items()
        if k.startswith("backbone.") and isinstance(v, _TensorDesc)
    }
    member_names = sorted({f"{folder}{d.storage[1]}" for d in bb_descs.values()})
    raw_blobs = rz.many(member_names)

    state: dict[str, torch.Tensor] = {}
    for k, d in bb_descs.items():
        kind, key = d.storage[:2]
        flat = np.frombuffer(raw_blobs[f"{folder}{key}"], dtype=_DTYPES[kind])[d.offset :]
        byte_strides = tuple(int(s) * flat.itemsize for s in d.stride)
        view = np.lib.stride_tricks.as_strided(flat, shape=tuple(d.shape), strides=byte_strides)
        state[k] = torch.from_numpy(np.ascontiguousarray(view))

    got = _state_digest(state)
    if got != COMPASS_BACKBONE_DIGEST:
        raise RuntimeError(f"Backbone digest mismatch: got {got}, expected {COMPASS_BACKBONE_DIGEST}")

    tmp = cache_path.with_suffix(".pt.part")
    torch.save(state, tmp)
    os.replace(tmp, cache_path)
    print(f"[atlas-mini-h] Saved verified compass backbone -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return cache_path


class _AtlasBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.first = nn.Conv3d(inputs, outputs, 3, padding=1, bias=False)
        self.norm_first = nn.GroupNorm(8, outputs)
        self.second = nn.Conv3d(outputs, outputs, 3, padding=1, bias=False)
        self.norm_second = nn.GroupNorm(8, outputs)
        self.skip = nn.Conv3d(inputs, outputs, 1, bias=False) if inputs != outputs else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm_first(self.first(x)))
        s = self.skip(x)
        del x
        y = self.norm_second(self.second(y))
        y = y + s
        del s
        return F.silu(y)


def _reduce(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv3d(inputs, outputs, 1, bias=False), nn.GroupNorm(8, outputs), nn.SiLU())


class _AtlasDecoder(nn.Module):
    def __init__(self, widths: tuple[int, int, int, int] = (120, 88, 56, 32)) -> None:
        super().__init__()
        c3, c2, c1, c0 = widths
        self.tokens = _reduce(480, c3)
        self.bottom = _AtlasBlock(c3, c3)
        self.skip2 = _reduce(128, c2)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.block2 = _AtlasBlock(2 * c2, c2)
        self.skip1 = _reduce(64, c1)
        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.block1 = _AtlasBlock(2 * c1, c1)
        self.skip0 = _reduce(32, c0)
        self.up0 = nn.ConvTranspose3d(c1, c0, 2, stride=2)
        self.block0 = _AtlasBlock(2 * c0 + 1, c0)
        self.refine = _AtlasBlock(c0, c0)
        self.band = nn.Conv3d(c0, 1, 1)
        self.normal = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.SiLU(),
            nn.Conv3d(c0, 3, 1),
        )

    def forward(
        self,
        ct: torch.Tensor,
        tokens: torch.Tensor,
        skips: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.bottom(self.tokens(tokens))
        x = self.block2(torch.cat((self.up2(x), self.skip2(skips[2])), dim=1))
        x = self.block1(torch.cat((self.up1(x), self.skip1(skips[1])), dim=1))
        x = self.block0(torch.cat((self.up0(x), self.skip0(skips[0]), ct.to(x.dtype)), dim=1))
        x = self.refine(x)
        return self.band(x).float(), F.normalize(self.normal(x).float(), dim=1, eps=1e-6)


class AtlasMiniHAllowed(nn.Module):
    """Standalone `AlexSychovUN/atlas-mini-h-allowed` recto surface model."""

    def __init__(self, backbone_state: dict[str, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.backbone = DinoVitStudentTeacher._build_backbone(ATLAS_BACKBONE_CFG)
        if backbone_state is not None:
            self.backbone.load_state_dict(backbone_state, strict=True)
        self.backbone.return_embed_skips = True
        self.decoder = _AtlasDecoder()

    def forward(self, ct_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`ct_raw`: `(B, 1, Z, Y, X)` raw CT. Returns `(band_logits, normal_zyx)`."""
        x = ct_raw.float()
        if x.ndim == 4:
            x = x[:, None]
        x = (x - x.mean(dim=(2, 3, 4), keepdim=True)) / x.std(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
        b, _, d, h, w = x.shape
        features = self.backbone.forward_features(x)
        tokens = features["x_norm_patchtokens"].transpose(1, 2).reshape(b, 480, d // 8, h // 8, w // 8)
        band_logits, normal_xyz = self.decoder(x, tokens, features["embed_skips"][:3])
        # AtlasMiniH predicts (nx, ny, nz); flip channel axis to our (nz, ny, nx) convention!
        normal_zyx = normal_xyz.flip(dims=[1])
        return band_logits, normal_zyx

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: torch.device | str = "cuda",
        weights_path: Path | None = None,
        backbone_cache: Path = Path("data_cache/weights/dinovol_g256_compass_781k_backbone.pt"),
    ) -> "AtlasMiniHAllowed":
        bb_path = ensure_compass_backbone_weights(backbone_cache)
        bb_sd = torch.load(bb_path, map_location="cpu", weights_only=True)
        model = cls(backbone_state=bb_sd)

        sf_path = (
            Path(weights_path)
            if weights_path is not None
            else Path(hf_hub_download(ATLAS_ALLOWED_REPO, ATLAS_ALLOWED_FILE, revision=ATLAS_ALLOWED_REV))
        )
        sd = load_file(str(sf_path))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if k.startswith("decoder.")]
        if unexpected or bad_missing:
            raise RuntimeError(f"AtlasMiniHAllowed load mismatch: unexpected={unexpected[:5]}, bad_missing={bad_missing[:5]}")
        return model.to(device).eval()
