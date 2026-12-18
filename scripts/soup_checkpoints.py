"""Zero-cost trajectory weight-souping for compatible pure-3D checkpoints.

Averages EMA floating-point state_dict tensors across late checkpoints along the
same training lineage (e.g. Diverse14 ep2 + ep1 + Diverse8 ep3) to improve
out-of-distribution generalization at 1x inference cost.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def _extract_state(ckpt: dict) -> dict[str, torch.Tensor]:
    if "ema_state" in ckpt and isinstance(ckpt["ema_state"], dict):
        return ckpt["ema_state"]
    return ckpt["model_state"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    weights = args.weights if args.weights else [1.0] * len(args.ckpts)
    assert len(weights) == len(args.ckpts), "weights length must match ckpts"
    wsum = float(sum(weights))
    weights = [float(w) / wsum for w in weights]

    loaded = [torch.load(p, map_location="cpu", weights_only=False) for p in args.ckpts]
    states = [_extract_state(c) for c in loaded]
    keys = list(states[0].keys())
    for st in states[1:]:
        assert list(st.keys()) == keys, "Incompatible checkpoint state_dict keys!"

    soup_sd: dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = states[0][k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float32)
            for w, st in zip(weights, states):
                acc += w * st[k].float()
            soup_sd[k] = acc.to(dtype=t0.dtype)
        else:
            soup_sd[k] = t0.clone()

    payload = {
        "epoch": loaded[0].get("epoch", 0),
        "model_state": soup_sd,
        "config": loaded[0].get("config", {}),
        "is_ema": True,
        "soup_sources": [str(p) for p in args.ckpts],
        "soup_weights": weights,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    print(f"Saved weight soup ({len(args.ckpts)} ckpts, weights={[round(w,3) for w in weights]}) -> {args.out}")


if __name__ == "__main__":
    main()
