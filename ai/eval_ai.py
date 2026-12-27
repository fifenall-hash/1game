"""Benchmark: Random vs Greedy-Merge vs Trained Deep Value Network."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from model import StarMergeValueNet
from sim import PLANET_NAMES, StarMergeEnv
from train import DEATH_PENALTY, GAMMA, REWARD_SCALE, evaluate_policy


def eval_baseline(mode: str, num_episodes: int = 20, num_slots: int = 19, seed_offset: int = 20000) -> dict:
    scores, tiers, steps = [], [], []
    for i in range(num_episodes):
        env = StarMergeEnv(num_slots=num_slots, seed=seed_offset + i)
        rng = np.random.default_rng(seed_offset + i)
        while not env.done and env.steps < 700:
            xs, _, rewards, dones = env.evaluate_all_actions()
            if mode == "random":
                k = int(rng.integers(0, num_slots))
            else:
                # Greedy 1-step merge + avoid immediate death
                q = rewards - dones * 5000.0 + rng.uniform(0, 0.01, size=num_slots)
                k = int(np.argmax(q))
            env.step_x(float(xs[k]))
        scores.append(env.score)
        tiers.append(env.highest_tier)
        steps.append(env.steps)
    return {
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "max_score": float(np.max(scores)),
        "mean_steps": float(np.mean(steps)),
        "max_tier": int(np.max(tiers)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 1GAME Star Merge AI")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--slots", type=int, default=19)
    parser.add_argument("--checkpoint", type=str, default=str(Path(__file__).resolve().parent / "checkpoints" / "best_model.pt"))
    args = parser.parse_args()

    print(f"Running {args.episodes}-episode benchmark ({args.slots} slots)...")
    rnd = eval_baseline("random", args.episodes, args.slots)
    print(f"  [Random]          Mean {rnd['mean_score']:7.1f} | Median {rnd['median_score']:7.1f} | Max {rnd['max_score']:7.1f} | Best: {PLANET_NAMES[rnd['max_tier']]}")

    grd = eval_baseline("greedy", args.episodes, args.slots)
    print(f"  [Greedy 1-Step]   Mean {grd['mean_score']:7.1f} | Median {grd['median_score']:7.1f} | Max {grd['max_score']:7.1f} | Best: {PLANET_NAMES[grd['max_tier']]}")

    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = StarMergeValueNet().to(device)
        data = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(data["model"])
        dl = evaluate_policy(model, device, num_episodes=args.episodes, num_slots=args.slots, seed_offset=20000)
        print(f"  [Deep Value Net]  Mean {dl['mean_score']:7.1f} | Median {dl['median_score']:7.1f} | Max {dl['max_score']:7.1f} | Best: {PLANET_NAMES[dl['max_tier']]}")
    else:
        print(f"  [Deep Value Net] Checkpoint not found at {ckpt}")


if __name__ == "__main__":
    main()
