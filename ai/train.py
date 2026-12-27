"""
Self-play TD(lambda) Deep Value Network trainer for 1GAME Star Merge.
Runs fast C physics across vectorized environments and trains PyTorch ResMLP on CUDA (RTX 5080).
Automatically exports best weights to ../ai-weights.json for browser PWA inference.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model import StarMergeValueNet, export_weights_to_json
from sim import FEAT_DIM, PLANET_NAMES, StarMergeEnv, extract_features_from_c, mirror_orbs_x

REWARD_SCALE = 1000.0
GAMMA = 0.94
TD_LAMBDA = 0.65
DEATH_PENALTY = 5.0


class ReplayBuffer:
    def __init__(self, capacity: int = 160_000):
        self.capacity = capacity
        self.feats = np.zeros((capacity, FEAT_DIM), dtype=np.float32)
        self.targets = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add_batch(self, feats: np.ndarray, targets: np.ndarray) -> None:
        n = len(targets)
        if n == 0:
            return
        if n >= self.capacity:
            self.feats[:] = feats[-self.capacity:]
            self.targets[:] = targets[-self.capacity:]
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.feats[self.ptr:end] = feats
            self.targets[self.ptr:end] = targets
        else:
            first = self.capacity - self.ptr
            self.feats[self.ptr:] = feats[:first]
            self.targets[self.ptr:] = targets[:first]
            rem = n - first
            self.feats[:rem] = feats[first:]
            self.targets[:rem] = targets[first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = np.random.randint(0, self.size, size=batch_size)
        return self.feats[idx], self.targets[idx]


@torch.no_grad()
def compute_td_lambda_targets(
    episode: List[Tuple[np.ndarray, np.ndarray, float, bool]],
    target_net: StarMergeValueNet,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    episode[t] = (afterstate_feat, mirrored_afterstate_feat, reward_at_t, done_at_t)
    Returns augmented (feats, td_lambda_targets) including horizontal-flip mirror pairs.
    """
    T = len(episode)
    if T == 0:
        return np.empty((0, FEAT_DIM), dtype=np.float32), np.empty((0,), dtype=np.float32)

    feats = np.stack([e[0] for e in episode], axis=0)
    m_feats = np.stack([e[1] for e in episode], axis=0)
    rewards = np.array([e[2] for e in episode], dtype=np.float32)
    dones = np.array([e[3] for e in episode], dtype=np.bool_)

    # Average target_net prediction over original & mirrored for lower-variance bootstrap
    v_orig = target_net(torch.from_numpy(feats).to(device)).cpu().numpy()
    v_mirr = target_net(torch.from_numpy(m_feats).to(device)).cpu().numpy()
    v_est = 0.5 * (v_orig + v_mirr)

    targets = np.zeros(T, dtype=np.float32)
    g_next = 0.0

    for t in range(T - 1, -1, -1):
        if dones[t]:
            targets[t] = 0.0
            g_next = 0.0
        elif t == T - 1:
            targets[t] = v_est[t]
            g_next = v_est[t]
        else:
            r_next = rewards[t + 1] / REWARD_SCALE - (DEATH_PENALTY if dones[t + 1] else 0.0)
            boot = 0.0 if dones[t + 1] else float(v_est[t + 1])
            g_curr = r_next + GAMMA * ((1.0 - TD_LAMBDA) * boot + TD_LAMBDA * g_next)
            targets[t] = g_curr
            g_next = g_curr

    # Horizontal-flip augmentation doubles training data and enforces symmetry
    all_feats = np.concatenate([feats, m_feats], axis=0)
    all_targets = np.concatenate([targets, targets], axis=0)
    return all_feats, all_targets


@torch.no_grad()
def evaluate_policy(
    model: StarMergeValueNet,
    device: torch.device,
    num_episodes: int = 12,
    num_slots: int = 19,
    seed_offset: int = 10000,
) -> dict:
    model.eval()
    envs = [StarMergeEnv(num_slots=num_slots, seed=seed_offset + i) for i in range(num_episodes)]
    active = list(range(num_episodes))

    while active:
        all_feats = []
        meta = []
        for idx in active:
            xs, feats, rewards, dones = envs[idx].evaluate_all_actions()
            all_feats.append(feats)
            meta.append((idx, xs, rewards, dones))

        batch = torch.from_numpy(np.concatenate(all_feats, axis=0)).to(device)
        vals = model(batch).cpu().numpy().reshape(len(active), num_slots)

        next_active = []
        for row, (idx, xs, rewards, dones) in enumerate(meta):
            q = (rewards / REWARD_SCALE) + GAMMA * (1.0 - dones) * vals[row] - dones * DEATH_PENALTY
            best_k = int(np.argmax(q))
            _, done, _ = envs[idx].step_x(float(xs[best_k]))
            if not done and envs[idx].steps < 700:
                next_active.append(idx)
        active = next_active

    scores = [e.score for e in envs]
    tiers = [e.highest_tier for e in envs]
    steps = [e.steps for e in envs]
    return {
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "max_score": float(np.max(scores)),
        "mean_steps": float(np.mean(steps)),
        "max_tier": int(np.max(tiers)),
        "mean_tier": float(np.mean(tiers)),
    }


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[1GAME AI] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    model = StarMergeValueNet().to(device)
    target_net = StarMergeValueNet().to(device)

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_path = Path(__file__).resolve().parent.parent / "ai-weights.json"

    if args.resume and (ckpt_dir / "latest.pt").exists():
        state = torch.load(ckpt_dir / "latest.pt", map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        print("[1GAME AI] Resumed from latest.pt")

    target_net.load_state_dict(model.state_dict())
    target_net.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.episodes, eta_min=args.lr * 0.1)

    buffer = ReplayBuffer(capacity=180_000)
    envs = [StarMergeEnv(num_slots=args.slots, seed=args.seed + i) for i in range(args.num_envs)]
    ep_buffers: List[List[Tuple[np.ndarray, np.ndarray, float, bool]]] = [[] for _ in range(args.num_envs)]

    completed_episodes = 0
    total_moves = 0
    recent_scores = deque(maxlen=40)
    recent_tiers = deque(maxlen=40)
    best_eval_score = -1.0
    t0 = time.time()

    print(f"[1GAME AI] Training for {args.episodes} episodes ({args.num_envs} parallel envs, {args.slots} slots)...")

    while completed_episodes < args.episodes:
        progress = min(1.0, completed_episodes / max(1, args.episodes))
        eps = args.eps_start * ((args.eps_end / args.eps_start) ** progress)
        temp = args.temp_start * ((args.temp_end / args.temp_start) ** progress)

        # 1. Batch simulate all candidate actions across all parallel envs in C
        all_feats = []
        meta = []
        for i, env in enumerate(envs):
            xs, feats, rewards, dones = env.evaluate_all_actions()
            all_feats.append(feats)
            meta.append((xs, feats, rewards, dones))

        # 2. Single batched RTX 5080 GPU forward pass
        model.eval()
        with torch.no_grad():
            batch_tensor = torch.from_numpy(np.concatenate(all_feats, axis=0)).to(device)
            vals = model(batch_tensor).cpu().numpy().reshape(args.num_envs, args.slots)

        # 3. Select actions & step each env
        finished_this_step = []
        for i, env in enumerate(envs):
            xs, feats, rewards, dones = meta[i]
            q = (rewards / REWARD_SCALE) + GAMMA * (1.0 - dones) * vals[i] - dones * DEATH_PENALTY

            if np.random.random() < eps:
                # Prefer non-terminal random move when available
                alive_idx = np.where(dones == 0)[0]
                if len(alive_idx) > 0:
                    chosen = int(np.random.choice(alive_idx))
                else:
                    chosen = int(np.random.randint(0, args.slots))
            else:
                # Boltzmann softmax exploration over Q values
                scaled = (q - np.max(q)) / max(0.015, temp)
                probs = np.exp(np.clip(scaled, -30.0, 0.0))
                probs_sum = probs.sum()
                if probs_sum > 0 and np.isfinite(probs_sum):
                    probs /= probs_sum
                    chosen = int(np.random.choice(args.slots, p=probs))
                else:
                    chosen = int(np.argmax(q))

            chosen_x = float(xs[chosen])
            reward, done, _ = env.step_x(chosen_x)
            total_moves += 1

            # Record exact afterstate feature + horizontal mirror
            after_feat = extract_features_from_c(env.orbs, env.count, env.current_tier)
            mirr_feat = extract_features_from_c(mirror_orbs_x(env.orbs, env.count), env.count, env.current_tier)
            ep_buffers[i].append((after_feat, mirr_feat, reward, done))

            if done or env.steps >= 700:
                finished_this_step.append((i, env.score, env.highest_tier, ep_buffers[i]))
                ep_buffers[i] = []
                env.reset()

        # 4. Process finished episodes -> compute TD(lambda) targets -> push to replay buffer
        if finished_this_step:
            for _, ep_score, ep_tier, ep_data in finished_this_step:
                f_arr, t_arr = compute_td_lambda_targets(ep_data, target_net, device)
                buffer.add_batch(f_arr, t_arr)
                completed_episodes += 1
                recent_scores.append(ep_score)
                recent_tiers.append(ep_tier)

            # 5. Gradient updates on RTX 5080
            if buffer.size >= args.min_buffer:
                model.train()
                grad_steps = max(4, len(finished_this_step) * args.grad_steps_per_ep)
                losses = []
                for _ in range(grad_steps):
                    bf, bt = buffer.sample(args.batch_size)
                    x_t = torch.from_numpy(bf).to(device)
                    y_t = torch.from_numpy(bt).to(device)
                    pred = model(x_t)
                    loss = F.smooth_l1_loss(pred, y_t, beta=0.5)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    losses.append(float(loss.item()))
                for _ in range(len(finished_this_step)):
                    scheduler.step()

                # Soft Polyak target network update
                tau = 0.04
                with torch.no_grad():
                    for p, tp in zip(model.parameters(), target_net.parameters()):
                        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

                if completed_episodes % args.log_every < len(finished_this_step):
                    elapsed = time.time() - t0
                    mean_s = float(np.mean(recent_scores))
                    max_s = float(np.max(recent_scores))
                    best_t = PLANET_NAMES[int(np.max(recent_tiers))]
                    mean_loss = float(np.mean(losses))
                    print(
                        f"Ep {completed_episodes:4d}/{args.episodes} | "
                        f"Moves {total_moves:7d} | "
                        f"TrainAvg {mean_s:7.1f} (Max {max_s:7.1f}, Top {best_t}) | "
                        f"Loss {mean_loss:.4f} | eps {eps:.3f} | {elapsed:.1f}s",
                        flush=True,
                    )

            # 6. Periodic Greedy Evaluation & Export
            if completed_episodes % args.eval_every < len(finished_this_step) or completed_episodes >= args.episodes:
                ev = evaluate_policy(model, device, num_episodes=14, num_slots=args.slots)
                top_name = PLANET_NAMES[ev["max_tier"]]
                print(
                    f"  >>> [EVAL @ Ep {completed_episodes}] "
                    f"Mean {ev['mean_score']:.1f} | Median {ev['median_score']:.1f} | "
                    f"Max {ev['max_score']:.1f} | AvgSteps {ev['mean_steps']:.1f} | "
                    f"BestPlanet: {top_name} (tier {ev['max_tier']})",
                    flush=True,
                )
                torch.save({"model": model.state_dict(), "episodes": completed_episodes, "eval": ev}, ckpt_dir / "latest.pt")
                if ev["mean_score"] > best_eval_score:
                    best_eval_score = ev["mean_score"]
                    torch.save({"model": model.state_dict(), "episodes": completed_episodes, "eval": ev}, ckpt_dir / "best_model.pt")
                    export_weights_to_json(
                        model,
                        export_path,
                        meta={
                            "episodes": completed_episodes,
                            "total_moves": total_moves,
                            "eval_mean_score": round(ev["mean_score"], 1),
                            "eval_max_score": round(ev["max_score"], 1),
                            "eval_max_tier": ev["max_tier"],
                            "eval_max_planet": top_name,
                        },
                        reward_scale=REWARD_SCALE,
                        gamma=GAMMA,
                        death_penalty=DEATH_PENALTY,
                    )
                    print(f"  >>> [SAVED BEST] Exported {export_path.name} (Eval Mean {best_eval_score:.1f})")

    print(f"[1GAME AI] Done in {time.time() - t0:.1f}s! Best Eval Mean Score: {best_eval_score:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1GAME Star Merge Deep Value Network")
    parser.add_argument("--episodes", type=int, default=480)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--slots", type=int, default=19)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-steps-per-ep", type=int, default=10)
    parser.add_argument("--min-buffer", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--eps-start", type=float, default=0.22)
    parser.add_argument("--eps-end", type=float, default=0.02)
    parser.add_argument("--temp-start", type=float, default=0.35)
    parser.add_argument("--temp-end", type=float, default=0.03)
    parser.add_argument("--log-every", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
