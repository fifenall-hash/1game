"""Comprehensive benchmark: Random vs Greedy vs DL 1-Step vs DL 2-Step vs DL 2-Step+Skills."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from model import StarMergeValueNet
from sim import PLANET_NAMES, StarMergeEnv, eval_drops_batch_omp, get_candidate_xs, pack_env_boards
from train import evaluate_policy


def eval_baseline(mode: str, num_episodes: int = 16, num_slots: int = 19, seed_offset: int = 20000) -> dict:
    envs = [StarMergeEnv(num_slots=num_slots, use_skills=False, seed=seed_offset + i) for i in range(num_episodes)]
    rng = np.random.default_rng(seed_offset)
    active = list(range(num_episodes))

    while active:
        act_envs = [envs[i] for i in active]
        buf, cnts = pack_env_boards(act_envs)
        dt = np.array([e.current_tier for e in act_envs], dtype=np.int32)
        nt = np.array([e.next_tier for e in act_envs], dtype=np.int32)
        _, rews, dones, _, _ = eval_drops_batch_omp(buf, cnts, dt, nt, num_slots, max_frames=94, return_afterstates=False)

        next_active = []
        for row, idx in enumerate(active):
            e = envs[idx]
            xs = get_candidate_xs(e.current_tier, num_slots)
            if mode == "random":
                k = int(rng.integers(0, num_slots))
            else:
                q = rews[row] - dones[row] * 5000.0 + rng.uniform(0, 0.01, size=num_slots)
                k = int(np.argmax(q))
            _, done = e.step_drop(float(xs[k]), use_swap=False)
            if not done and e.steps < 900:
                next_active.append(idx)
        active = next_active

    scores = [e.score for e in envs]
    tiers = [e.highest_tier for e in envs]
    return {
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "max_score": float(np.max(scores)),
        "max_tier": int(np.max(tiers)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 1GAME Star Merge AI v2")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--slots", type=int, default=19)
    parser.add_argument("--checkpoint", type=str, default=str(Path(__file__).resolve().parent / "checkpoints" / "best_model.pt"))
    args = parser.parse_args()

    print(f"=== {args.episodes}-Episode Unseen Benchmark (seeds 20000..{20000 + args.episodes - 1}) ===", flush=True)
    rnd = eval_baseline("random", args.episodes, args.slots)
    print(f"  [Random]                   Mean {rnd['mean_score']:7.1f} | Median {rnd['median_score']:7.1f} | Max {rnd['max_score']:7.1f} | Best: {PLANET_NAMES[rnd['max_tier']]}", flush=True)

    grd = eval_baseline("greedy", args.episodes, args.slots)
    print(f"  [Greedy 1-Step]            Mean {grd['mean_score']:7.1f} | Median {grd['median_score']:7.1f} | Max {grd['max_score']:7.1f} | Best: {PLANET_NAMES[grd['max_tier']]}", flush=True)

    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = StarMergeValueNet().to(device)
        data = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(data["model"])

        dl1 = evaluate_policy(model, device, num_episodes=args.episodes, num_slots=args.slots, use_2step=False, use_skills=False, seed_offset=20000)
        print(f"  [DL ValueNet 1-Step]       Mean {dl1['mean_score']:7.1f} | Median {dl1['median_score']:7.1f} | Max {dl1['max_score']:7.1f} | Best: {PLANET_NAMES[dl1['max_tier']]}", flush=True)

        dl2 = evaluate_policy(model, device, num_episodes=args.episodes, num_slots=args.slots, use_2step=True, use_skills=False, seed_offset=20000)
        print(f"  [DL ValueNet 2-Step]       Mean {dl2['mean_score']:7.1f} | Median {dl2['median_score']:7.1f} | Max {dl2['max_score']:7.1f} | Best: {PLANET_NAMES[dl2['max_tier']]} | Sup: {dl2['supernovas']}", flush=True)

        dl_full = evaluate_policy(model, device, num_episodes=args.episodes, num_slots=args.slots, use_2step=True, use_skills=True, seed_offset=20000)
        print(f"  [DL 2-Step + All Skills]   Mean {dl_full['mean_score']:7.1f} | Median {dl_full['median_score']:7.1f} | Max {dl_full['max_score']:7.1f} | Best: {PLANET_NAMES[dl_full['max_tier']]} | Sup: {dl_full['supernovas']} | Skills: {dl_full['avg_skills']}", flush=True)
    else:
        print(f"  Checkpoint not found: {ckpt}", flush=True)


if __name__ == "__main__":
    main()
