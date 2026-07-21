#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Average Zipformer/RNN-T checkpoints produced by this project's trainer.py.

The checkpoint format expected here is:
{
    "epoch": int,
    "best_wer": float,
    "encoder": encoder.state_dict(),
    "decoder": decoder.state_dict(),
    "joiner": joiner.state_dict(),
    "optimizer": optimizer.state_dict(),      # ignored when averaging
    "scheduler": scheduler.state_dict(),      # ignored when averaging
    "args": dict,
}

Only encoder/decoder/joiner floating-point tensors are averaged.
Non-floating tensors, if any, are copied from the last checkpoint.
The output checkpoint can be loaded by trainer.load(...). It intentionally
sets optimizer/scheduler to None because averaged model weights should usually
be used for evaluation or fine-tuning with a freshly initialized optimizer.
"""

import argparse
import glob
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple

import torch

MODEL_KEYS = ("encoder", "decoder", "joiner")


def _natural_key(path: str):
    """Sort paths naturally, so epoch-9 comes before epoch-10."""
    name = os.path.basename(path)
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def _find_checkpoints(pattern: str) -> List[str]:
    paths = sorted(glob.glob(pattern), key=_natural_key)
    if not paths:
        raise FileNotFoundError(f"No checkpoints matched pattern: {pattern}")
    return paths


def _select_last_n(paths: List[str], last_n: Optional[int]) -> List[str]:
    if last_n is None:
        return paths
    if last_n <= 0:
        raise ValueError(f"--last-n must be positive, got {last_n}")
    if len(paths) < last_n:
        raise ValueError(f"Requested last {last_n} checkpoints, but only found {len(paths)}")
    return paths[-last_n:]


def _average_state_dicts(state_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Average a list of state_dicts with identical keys."""
    if len(state_dicts) == 0:
        raise ValueError("state_dicts is empty")

    ref_keys = list(state_dicts[0].keys())
    ref_key_set = set(ref_keys)

    for i, sd in enumerate(state_dicts[1:], start=1):
        if set(sd.keys()) != ref_key_set:
            missing = sorted(ref_key_set - set(sd.keys()))
            extra = sorted(set(sd.keys()) - ref_key_set)
            raise RuntimeError(
                f"state_dict key mismatch at index {i}: missing={missing[:10]}, extra={extra[:10]}"
            )

    avg = {}
    n = len(state_dicts)

    for key in ref_keys:
        first = state_dicts[0][key]
        if not torch.is_tensor(first):
            # This is unusual for state_dict, but keep it robust.
            avg[key] = state_dicts[-1][key]
            continue

        for i, sd in enumerate(state_dicts[1:], start=1):
            cur = sd[key]
            if not torch.is_tensor(cur):
                raise RuntimeError(f"Key {key} is tensor in ckpt0 but non-tensor in ckpt{i}")
            if tuple(cur.shape) != tuple(first.shape):
                raise RuntimeError(
                    f"Shape mismatch for key {key}: ckpt0={tuple(first.shape)}, ckpt{i}={tuple(cur.shape)}"
                )
            if cur.dtype != first.dtype:
                raise RuntimeError(
                    f"Dtype mismatch for key {key}: ckpt0={first.dtype}, ckpt{i}={cur.dtype}"
                )

        if torch.is_floating_point(first) or torch.is_complex(first):
            # Accumulate in float64 for better numerical stability, then cast back.
            acc = torch.zeros_like(first, dtype=torch.float64, device="cpu")
            for sd in state_dicts:
                acc.add_(sd[key].detach().cpu().to(torch.float64))
            acc.div_(float(n))
            avg[key] = acc.to(dtype=first.dtype)
        else:
            # integer buffers, counters, etc. copy from the last checkpoint.
            avg[key] = state_dicts[-1][key].detach().cpu().clone()

    return avg


def _load_checkpoint(path: str) -> Dict:
    print(f"Loading: {path}")
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Checkpoint is not a dict: {path}")
    for key in MODEL_KEYS:
        if key not in ckpt:
            raise KeyError(f"Checkpoint {path} does not contain key: {key}")
    return ckpt


def average_checkpoints(paths: List[str], out_path: str) -> Dict:
    if len(paths) < 2:
        raise ValueError("At least two checkpoints are required for averaging")

    ckpts = [_load_checkpoint(p) for p in paths]
    last = ckpts[-1]

    out = {}

    for key in MODEL_KEYS:
        print(f"Averaging {key} ...")
        out[key] = _average_state_dicts([ckpt[key] for ckpt in ckpts])

    # Keep lightweight metadata from the last checkpoint.
    # Do NOT keep optimizer/scheduler states because they do not correspond to averaged weights.
    out["epoch"] = int(last.get("epoch", -1))
    out["best_wer"] = float(min(float(ckpt.get("best_wer", float("inf"))) for ckpt in ckpts))
    out["best_val_loss"] = float(
        min(float(ckpt.get("best_val_loss", float("inf"))) for ckpt in ckpts)
    )
    out["optimizer"] = None
    out["scheduler"] = None
    out["args"] = {
        "averaged": True,
        "num_checkpoints": len(paths),
        "checkpoint_paths": paths,
        "best_wer": out["best_wer"],
        "best_val_loss": out["best_val_loss"],
        "last_epoch": int(last.get("epoch", -1)),
        "last_args": last.get("args", {}),
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    torch.save(out, out_path)

    print("=" * 80)
    print(f"Saved averaged checkpoint: {out_path}")
    print(f"Averaged {len(paths)} checkpoints:")
    for p in paths:
        print(f"  {p}")
    print("This checkpoint contains averaged encoder/decoder/joiner weights only.")
    print("optimizer/scheduler are set to None intentionally.")
    print("=" * 80)

    return out


def main():
    parser = argparse.ArgumentParser(
        description="Average Zipformer/RNN-T checkpoints generated by trainer.py"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--ckpts",
        nargs="+",
        help="Explicit checkpoint paths to average, in the order you want.",
    )
    group.add_argument(
        "--pattern",
        type=str,
        help='Glob pattern, e.g. "./logs/epoch-*.pt".',
    )
    parser.add_argument(
        "--last-n",
        type=int,
        default=None,
        help="When using --pattern, average only the last N matched checkpoints after natural sorting.",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output checkpoint path, e.g. ./logs/avg-last-5.pt",
    )

    args = parser.parse_args()

    if args.ckpts is not None:
        paths = args.ckpts
    else:
        paths = _find_checkpoints(args.pattern)
        paths = _select_last_n(paths, args.last_n)

    paths = [os.path.abspath(p) for p in paths]
    average_checkpoints(paths, args.out)


if __name__ == "__main__":
    main()
