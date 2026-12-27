"""PyTorch Residual Deep Value Network for 1GAME Star Merge + JSON browser exporter."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from sim import FEAT_DIM


class StarMergeValueNet(nn.Module):
    """
    Compact Residual MLP Value Network (~76K params).
    Input:  92-dim board + upcoming-orb feature vector.
    Output: Scalar expected future discounted score (in units of score / reward_scale).
    """

    def __init__(self, in_dim: int = FEAT_DIM, h1: int = 192, h2: int = 128):
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2

        self.in_proj = nn.Linear(in_dim, h1)
        self.in_ln = nn.LayerNorm(h1)

        self.res1 = nn.Linear(h1, h1)
        self.res1_ln = nn.LayerNorm(h1)
        self.res2 = nn.Linear(h1, h1)
        self.res2_ln = nn.LayerNorm(h1)

        self.fc2 = nn.Linear(h1, h2)
        self.fc2_ln = nn.LayerNorm(h2)
        self.head = nn.Linear(h2, 1)

        self.act = nn.SiLU()

        nn.init.uniform_(self.head.weight, -0.02, 0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.in_ln(self.in_proj(x)))
        r = self.act(self.res1_ln(self.res1(h)))
        r = self.res2_ln(self.res2(r))
        h = self.act(h + r)
        h = self.act(self.fc2_ln(self.fc2(h)))
        return self.head(h).squeeze(-1)


def _round_list(t: torch.Tensor, digits: int = 5):
    arr = t.detach().cpu().float().tolist()
    if isinstance(arr, list):
        if arr and isinstance(arr[0], list):
            return [[round(v, digits) for v in row] for row in arr]
        return [round(v, digits) for v in arr]
    return round(float(arr), digits)


def export_weights_to_json(
    model: StarMergeValueNet,
    out_path: str | Path,
    meta: dict | None = None,
    reward_scale: float = 1000.0,
    gamma: float = 0.94,
    death_penalty: float = 5.0,
    skill_costs: dict | None = None,
) -> None:
    """Export trained PyTorch weights to a compact zero-dependency JSON for browser JS inference."""
    model.eval()
    payload = {
        "format": "1game-star-merge-valuenet-v2",
        "in_dim": model.in_dim,
        "h1": model.h1,
        "h2": model.h2,
        "reward_scale": reward_scale,
        "gamma": gamma,
        "death_penalty": death_penalty,
        "skill_costs": skill_costs or {"swap": 0.26, "shake": 0.55, "bomb": 0.72},
        "meta": meta or {},
        "layers": {
            "in_proj": {"w": _round_list(model.in_proj.weight), "b": _round_list(model.in_proj.bias)},
            "in_ln": {"w": _round_list(model.in_ln.weight), "b": _round_list(model.in_ln.bias)},
            "res1": {"w": _round_list(model.res1.weight), "b": _round_list(model.res1.bias)},
            "res1_ln": {"w": _round_list(model.res1_ln.weight), "b": _round_list(model.res1_ln.bias)},
            "res2": {"w": _round_list(model.res2.weight), "b": _round_list(model.res2.bias)},
            "res2_ln": {"w": _round_list(model.res2_ln.weight), "b": _round_list(model.res2_ln.bias)},
            "fc2": {"w": _round_list(model.fc2.weight), "b": _round_list(model.fc2.bias)},
            "fc2_ln": {"w": _round_list(model.fc2_ln.weight), "b": _round_list(model.fc2_ln.bias)},
            "head": {"w": _round_list(model.head.weight), "b": _round_list(model.head.bias)},
        },
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
