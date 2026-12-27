"""
High-speed 24-core OpenMP + RTX 5080 CUDA TD(lambda) RL trainer for 1GAME Star Merge.
Supports:
  - Resuming seamlessly from existing best_model.pt / latest.pt checkpoints
  - 2-Step Beam Lookahead (current orb + next orb)
  - Full Skill Action Space (Swap + Shake Left/Right + Top-6 Targeted Bomb)
  - Automatic best-score export to ../ai-weights.json
"""

from __future__ import annotations

import argparse
import ctypes
import time
from collections import deque
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model import StarMergeValueNet, export_weights_to_json
from sim import (
    COrb,
    FEAT_DIM,
    MAX_ORBS,
    PLANET_NAMES,
    SKILL_SLOTS,
    StarMergeEnv,
    eval_drops_batch_omp,
    eval_skills_batch_omp,
    extract_features_from_c,
    get_candidate_xs,
    mirror_orbs_x,
    pack_env_boards,
)

REWARD_SCALE = 1000.0
GAMMA = 0.94
TD_LAMBDA = 0.65
DEATH_PENALTY = 5.0

SKILL_COSTS = {
    "swap": 0.26,
    "shake": 0.55,
    "bomb": 0.72,
}


class ReplayBuffer:
    def __init__(self, capacity: int = 360_000):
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
def choose_actions_batch(
    envs: List[StarMergeEnv],
    last_was_skill: List[bool],
    model: StarMergeValueNet,
    device: torch.device,
    num_slots: int = 19,
    beam_k: int = 4,
    lookahead_slots: int = 11,
    use_2step: bool = True,
    use_skills: bool = True,
    eps: float = 0.0,
    temp: float = 0.0,
) -> List[Tuple[str, float]]:
    """
    Unified OpenMP + GPU action planner over:
      - Normal drops (with optional 2-step beam lookahead using next_tier)
      - Swap + Drop (with optional 2-step lookahead)
      - Shake (-1 / +1)
      - Bomb (top-6 strategic orb targets)
    Returns list of (action_type, param):
      ("drop", x), ("swap_drop", x), ("shake", dir), ("bomb", target_idx)
    """
    B = len(envs)
    model.eval()

    boards_buf, counts = pack_env_boards(envs)
    cur_tiers = np.array([e.current_tier for e in envs], dtype=np.int32)
    nxt_tiers = np.array([e.next_tier for e in envs], dtype=np.int32)

    # 1. Step-1 Normal Drops (OpenMP 24-core)
    f1, r1, d1, ob1, oc1 = eval_drops_batch_omp(
        boards_buf, counts, cur_tiers, nxt_tiers, num_slots,
        max_frames=94, return_afterstates=use_2step,
    )
    v1 = model(torch.from_numpy(f1.reshape(-1, FEAT_DIM)).to(device)).cpu().numpy().reshape(B, num_slots)
    q1 = (r1 / REWARD_SCALE) + GAMMA * (1.0 - d1) * v1 - d1 * DEATH_PENALTY

    # 2. Step-2 Beam Lookahead (current + next orb!)
    if use_2step and beam_k > 0:
        elem_size = ctypes.sizeof(COrb)
        src_base = ctypes.addressof(ob1)
        beam_indices = np.zeros((B, beam_k), dtype=np.int32)
        b2_buf = (COrb * (B * beam_k * MAX_ORBS))()
        b2_base = ctypes.addressof(b2_buf)
        b2_counts = np.zeros(B * beam_k, dtype=np.int32)
        b2_dt = np.zeros(B * beam_k, dtype=np.int32)
        b2_nt = np.full(B * beam_k, -1, dtype=np.int32)  # -1 -> spawn prior distribution

        for i in range(B):
            top_k = np.argpartition(-q1[i], min(beam_k - 1, num_slots - 1))[:beam_k]
            beam_indices[i] = top_k
            for bk, slot in enumerate(top_k):
                dst_idx = i * beam_k + bk
                src_slot = i * num_slots + int(slot)
                cnt = int(oc1[i, slot])
                b2_counts[dst_idx] = cnt
                b2_dt[dst_idx] = nxt_tiers[i]
                if cnt > 0:
                    ctypes.memmove(
                        b2_base + dst_idx * MAX_ORBS * elem_size,
                        src_base + src_slot * MAX_ORBS * elem_size,
                        cnt * elem_size,
                    )

        f2, r2, d2, _, _ = eval_drops_batch_omp(
            b2_buf, b2_counts, b2_dt, b2_nt, lookahead_slots,
            max_frames=88, return_afterstates=False,
        )
        v2 = model(torch.from_numpy(f2.reshape(-1, FEAT_DIM)).to(device)).cpu().numpy().reshape(B, beam_k, lookahead_slots)
        q2_inner = (r2.reshape(B, beam_k, lookahead_slots) / REWARD_SCALE) + GAMMA * (1.0 - d2.reshape(B, beam_k, lookahead_slots)) * v2 - d2.reshape(B, beam_k, lookahead_slots) * DEATH_PENALTY
        best_after_s1 = np.max(q2_inner, axis=-1)  # [B, beam_k]

        # Back up 2-step Q for beam candidates; gently suppress unexpanded slots so beam winners stand cleanly
        q_drop = q1 - 0.15
        for i in range(B):
            for bk in range(beam_k):
                slot = int(beam_indices[i, bk])
                done1 = float(d1[i, slot])
                q_drop[i, slot] = (r1[i, slot] / REWARD_SCALE) + GAMMA * (1.0 - done1) * float(best_after_s1[i, bk]) - done1 * DEATH_PENALTY
    else:
        q_drop = q1

    # 3. Skill Action Space: Swap + Drop, Shake, Bomb
    swap_q = None
    swap_slots = 13
    swap_env_map = {}
    if use_skills:
        swap_idxs = [i for i, e in enumerate(envs) if e.skills["swap"] > 0 and e.current_tier != e.next_tier]
        if swap_idxs:
            swap_envs = [envs[i] for i in swap_idxs]
            sb_buf, s_cnts = pack_env_boards(swap_envs)
            s_dt = np.array([e.next_tier for e in swap_envs], dtype=np.int32)
            s_nt = np.array([e.current_tier for e in swap_envs], dtype=np.int32)
            sf1, sr1, sd1, sob1, soc1 = eval_drops_batch_omp(
                sb_buf, s_cnts, s_dt, s_nt, swap_slots, max_frames=90, return_afterstates=use_2step
            )
            sv1 = model(torch.from_numpy(sf1.reshape(-1, FEAT_DIM)).to(device)).cpu().numpy().reshape(len(swap_idxs), swap_slots)
            sq1 = (sr1 / REWARD_SCALE) + GAMMA * (1.0 - sd1) * sv1 - sd1 * DEATH_PENALTY

            if use_2step:
                # 2-step check on top-2 swap candidates per swap-eligible env
                s_beam = 2
                elem_size = ctypes.sizeof(COrb)
                src_base = ctypes.addressof(sob1)
                sb2_buf = (COrb * (len(swap_idxs) * s_beam * MAX_ORBS))()
                sb2_base = ctypes.addressof(sb2_buf)
                sb2_cnts = np.zeros(len(swap_idxs) * s_beam, dtype=np.int32)
                sb2_dt = np.zeros(len(swap_idxs) * s_beam, dtype=np.int32)
                sb2_nt = np.full(len(swap_idxs) * s_beam, -1, dtype=np.int32)
                s_top = np.zeros((len(swap_idxs), s_beam), dtype=np.int32)

                for j, env_i in enumerate(swap_idxs):
                    tk = np.argpartition(-sq1[j], s_beam - 1)[:s_beam]
                    s_top[j] = tk
                    for bk, slot in enumerate(tk):
                        dst = j * s_beam + bk
                        src_slot = j * swap_slots + int(slot)
                        cnt = int(soc1[j, slot])
                        sb2_cnts[dst] = cnt
                        sb2_dt[dst] = envs[env_i].current_tier
                        if cnt > 0:
                            ctypes.memmove(
                                sb2_base + dst * MAX_ORBS * elem_size,
                                src_base + src_slot * MAX_ORBS * elem_size,
                                cnt * elem_size,
                            )

                sf2, sr2, sd2, _, _ = eval_drops_batch_omp(
                    sb2_buf, sb2_cnts, sb2_dt, sb2_nt, 9, max_frames=84, return_afterstates=False
                )
                sv2 = model(torch.from_numpy(sf2.reshape(-1, FEAT_DIM)).to(device)).cpu().numpy().reshape(len(swap_idxs), s_beam, 9)
                sq2 = (sr2.reshape(len(swap_idxs), s_beam, 9) / REWARD_SCALE) + GAMMA * (1.0 - sd2.reshape(len(swap_idxs), s_beam, 9)) * sv2 - sd2.reshape(len(swap_idxs), s_beam, 9) * DEATH_PENALTY
                s_best2 = np.max(sq2, axis=-1)
                for j in range(len(swap_idxs)):
                    for bk in range(s_beam):
                        slot = int(s_top[j, bk])
                        done1 = float(sd1[j, slot])
                        sq1[j, slot] = (sr1[j, slot] / REWARD_SCALE) + GAMMA * (1.0 - done1) * float(s_best2[j, bk]) - done1 * DEATH_PENALTY

            swap_q = sq1
            for j, env_i in enumerate(swap_idxs):
                swap_env_map[env_i] = j

        # Shake + Bomb batch (OpenMP 24-core)
        can_shake = np.array([1 if (e.skills["shake"] > 0 and e.count >= 4) else 0 for e in envs], dtype=np.int32)
        can_bomb = np.array([1 if (e.skills["bomb"] > 0 and e.count >= 4) else 0 for e in envs], dtype=np.int32)
        if can_shake.any() or can_bomb.any():
            sk_f, sk_r, sk_d, sk_valid, sk_param = eval_skills_batch_omp(
                boards_buf, counts, cur_tiers, can_shake, can_bomb, max_frames=94
            )
            sk_v = model(torch.from_numpy(sk_f.reshape(-1, FEAT_DIM)).to(device)).cpu().numpy().reshape(B, SKILL_SLOTS)
            sk_q = (sk_r / REWARD_SCALE) + GAMMA * (1.0 - sk_d) * sk_v - sk_d * DEATH_PENALTY
        else:
            sk_valid = np.zeros((B, SKILL_SLOTS), dtype=np.int32)
            sk_q = np.full((B, SKILL_SLOTS), -1e9, dtype=np.float32)
            sk_param = np.zeros((B, SKILL_SLOTS), dtype=np.int32)
            sk_d = np.ones((B, SKILL_SLOTS), dtype=np.int32)
    else:
        sk_valid = None

    # 4. Select best unified action per env
    actions: List[Tuple[str, float]] = []
    for i, env in enumerate(envs):
        xs_cur = get_candidate_xs(env.current_tier, num_slots)
        cand_actions: List[Tuple[str, float]] = [("drop", float(xs_cur[k])) for k in range(num_slots)]
        cand_qs: List[float] = [float(q_drop[i, k]) for k in range(num_slots)]
        cand_dones: List[int] = [int(d1[i, k]) for k in range(num_slots)]

        all_drops_fatal = all(d == 1 for d in cand_dones)

        if use_skills:
            # Swap + Drop best candidate
            if i in swap_env_map:
                j = swap_env_map[i]
                best_sk = int(np.argmax(swap_q[j]))
                xs_nxt = get_candidate_xs(env.next_tier, swap_slots)
                cost = SKILL_COSTS["swap"] * (0.5 if env.skills["swap"] >= 5 else 1.0)
                cand_actions.append(("swap_drop", float(xs_nxt[best_sk])))
                cand_qs.append(float(swap_q[j, best_sk]) - cost)
                cand_dones.append(0)

            # Shake & Bomb (prevent consecutive skill loops unless emergency!)
            if (not last_was_skill[i]) or all_drops_fatal:
                for s in range(SKILL_SLOTS):
                    if not sk_valid[i, s]:
                        continue
                    if s < 2:
                        cost = SKILL_COSTS["shake"] * (0.5 if env.skills["shake"] >= 4 else 1.0)
                        if all_drops_fatal:
                            cost *= 0.25
                        cand_actions.append(("shake", float(sk_param[i, s])))
                        cand_qs.append(float(sk_q[i, s]) - cost)
                        cand_dones.append(int(sk_d[i, s]))
                    else:
                        cost = SKILL_COSTS["bomb"] * (0.5 if env.skills["bomb"] >= 4 else 1.0)
                        if all_drops_fatal:
                            cost *= 0.25
                        cand_actions.append(("bomb", float(sk_param[i, s])))
                        cand_qs.append(float(sk_q[i, s]) - cost)
                        cand_dones.append(int(sk_d[i, s]))

        q_arr = np.array(cand_qs, dtype=np.float32)
        if eps > 0.0 and np.random.random() < eps:
            alive = [idx for idx, dn in enumerate(cand_dones) if dn == 0]
            chosen = int(np.random.choice(alive)) if alive else int(np.random.randint(0, len(cand_actions)))
        elif temp > 0.0:
            scaled = (q_arr - np.max(q_arr)) / max(0.015, temp)
            probs = np.exp(np.clip(scaled, -30.0, 0.0))
            psum = probs.sum()
            if psum > 0 and np.isfinite(psum):
                probs /= psum
                chosen = int(np.random.choice(len(cand_actions), p=probs))
            else:
                chosen = int(np.argmax(q_arr))
        else:
            chosen = int(np.argmax(q_arr))

        actions.append(cand_actions[chosen])

    return actions


@torch.no_grad()
def compute_td_lambda_targets(
    episode: List[Tuple[np.ndarray, np.ndarray, float, bool]],
    target_net: StarMergeValueNet,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    T = len(episode)
    if T == 0:
        return np.empty((0, FEAT_DIM), dtype=np.float32), np.empty((0,), dtype=np.float32)

    feats = np.stack([e[0] for e in episode], axis=0)
    m_feats = np.stack([e[1] for e in episode], axis=0)
    rewards = np.array([e[2] for e in episode], dtype=np.float32)
    dones = np.array([e[3] for e in episode], dtype=np.bool_)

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

    all_feats = np.concatenate([feats, m_feats], axis=0)
    all_targets = np.concatenate([targets, targets], axis=0)
    return all_feats, all_targets


@torch.no_grad()
def evaluate_policy(
    model: StarMergeValueNet,
    device: torch.device,
    num_episodes: int = 16,
    num_slots: int = 19,
    beam_k: int = 4,
    lookahead_slots: int = 11,
    use_2step: bool = True,
    use_skills: bool = True,
    seed_offset: int = 10000,
) -> dict:
    model.eval()
    envs = [StarMergeEnv(num_slots=num_slots, use_skills=use_skills, seed=seed_offset + i) for i in range(num_episodes)]
    last_skill = [False] * num_episodes
    active = list(range(num_episodes))

    while active:
        act_envs = [envs[i] for i in active]
        act_ls = [last_skill[i] for i in active]
        chosen = choose_actions_batch(
            act_envs, act_ls, model, device,
            num_slots=num_slots, beam_k=beam_k, lookahead_slots=lookahead_slots,
            use_2step=use_2step, use_skills=use_skills, eps=0.0, temp=0.0,
        )
        next_active = []
        for idx, (act_type, param) in zip(active, chosen):
            e = envs[idx]
            if act_type == "drop":
                _, done = e.step_drop(param, use_swap=False)
                last_skill[idx] = False
            elif act_type == "swap_drop":
                _, done = e.step_drop(param, use_swap=True)
                last_skill[idx] = False
            elif act_type == "shake":
                _, done = e.step_shake(int(param))
                last_skill[idx] = True
            else:
                _, done = e.step_bomb(int(param))
                last_skill[idx] = True

            if not done and e.steps < 900:
                next_active.append(idx)
        active = next_active

    scores = [e.score for e in envs]
    tiers = [e.highest_tier for e in envs]
    steps = [e.steps for e in envs]
    supernovas = sum(e.supernovas for e in envs)
    swaps = float(np.mean([e.skills_used["swap"] for e in envs]))
    shakes = float(np.mean([e.skills_used["shake"] for e in envs]))
    bombs = float(np.mean([e.skills_used["bomb"] for e in envs]))
    return {
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "max_score": float(np.max(scores)),
        "mean_steps": float(np.mean(steps)),
        "max_tier": int(np.max(tiers)),
        "mean_tier": float(np.mean(tiers)),
        "supernovas": int(supernovas),
        "avg_skills": {"swap": round(swaps, 1), "shake": round(shakes, 1), "bomb": round(bombs, 1)},
    }


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[1GAME AI v2] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    model = StarMergeValueNet().to(device)
    target_net = StarMergeValueNet().to(device)

    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_path = Path(__file__).resolve().parent.parent / "ai-weights.json"

    start_episodes = 0
    best_eval_score = -1.0

    if args.resume:
        resume_file = ckpt_dir / "best_model.pt"
        if not resume_file.exists():
            resume_file = ckpt_dir / "latest.pt"
        if resume_file.exists():
            state = torch.load(resume_file, map_location=device, weights_only=True)
            model.load_state_dict(state["model"])
            start_episodes = int(state.get("episodes", 0))
            print(f"[1GAME AI v2] Resumed from {resume_file.name} (prior episodes={start_episodes})", flush=True)

    target_net.load_state_dict(model.state_dict())
    target_net.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.episodes), eta_min=args.lr * 0.12)

    buffer = ReplayBuffer(capacity=360_000)
    envs = [StarMergeEnv(num_slots=args.slots, use_skills=args.skills, seed=args.seed + i) for i in range(args.num_envs)]
    last_skill = [False] * args.num_envs
    ep_buffers: List[List[Tuple[np.ndarray, np.ndarray, float, bool]]] = [[] for _ in range(args.num_envs)]

    # Baseline eval before resuming so we only overwrite ai-weights.json when strictly better
    init_ev = evaluate_policy(
        model, device, num_episodes=16, num_slots=args.slots,
        beam_k=args.beam, lookahead_slots=args.lookahead_slots,
        use_2step=args.two_step, use_skills=args.skills,
    )
    best_eval_score = init_ev["mean_score"]
    print(
        f"  >>> [INIT EVAL (2-step={args.two_step}, skills={args.skills})] "
        f"Mean {init_ev['mean_score']:.1f} | Median {init_ev['median_score']:.1f} | "
        f"Max {init_ev['max_score']:.1f} | Best: {PLANET_NAMES[init_ev['max_tier']]} | "
        f"Supernovas: {init_ev['supernovas']} | Skills: {init_ev['avg_skills']}",
        flush=True,
    )
    export_weights_to_json(
        model, export_path,
        meta={
            "episodes": start_episodes,
            "eval_mean_score": round(init_ev["mean_score"], 1),
            "eval_max_score": round(init_ev["max_score"], 1),
            "eval_max_tier": init_ev["max_tier"],
            "eval_max_planet": PLANET_NAMES[init_ev["max_tier"]],
            "supernovas": init_ev["supernovas"],
            "two_step": args.two_step,
            "skills": args.skills,
        },
        reward_scale=REWARD_SCALE, gamma=GAMMA, death_penalty=DEATH_PENALTY, skill_costs=SKILL_COSTS,
    )

    completed_episodes = 0
    total_moves = 0
    recent_scores = deque(maxlen=64)
    recent_tiers = deque(maxlen=64)
    recent_supernovas = deque(maxlen=64)
    t0 = time.time()

    print(
        f"[1GAME AI v2] Running +{args.episodes} episodes "
        f"({args.num_envs} parallel envs, 24-core OpenMP, 2-step={args.two_step}, skills={args.skills})...",
        flush=True,
    )

    while completed_episodes < args.episodes:
        progress = min(1.0, completed_episodes / max(1, args.episodes))
        eps = args.eps_start * ((args.eps_end / args.eps_start) ** progress)
        temp = args.temp_start * ((args.temp_end / args.temp_start) ** progress)

        chosen = choose_actions_batch(
            envs, last_skill, model, device,
            num_slots=args.slots, beam_k=args.beam, lookahead_slots=args.lookahead_slots,
            use_2step=args.two_step, use_skills=args.skills, eps=eps, temp=temp,
        )

        finished_this_step = []
        for i, (act_type, param) in enumerate(chosen):
            env = envs[i]
            if act_type == "drop":
                reward, done = env.step_drop(param, use_swap=False)
                last_skill[i] = False
            elif act_type == "swap_drop":
                reward, done = env.step_drop(param, use_swap=True)
                last_skill[i] = False
            elif act_type == "shake":
                reward, done = env.step_shake(int(param))
                last_skill[i] = True
            else:
                reward, done = env.step_bomb(int(param))
                last_skill[i] = True

            total_moves += 1
            after_feat = extract_features_from_c(env.orbs, env.count, env.current_tier)
            mirr_feat = extract_features_from_c(mirror_orbs_x(env.orbs, env.count), env.count, env.current_tier)
            ep_buffers[i].append((after_feat, mirr_feat, reward, done))

            if done or env.steps >= 900:
                finished_this_step.append((i, env.score, env.highest_tier, env.supernovas, ep_buffers[i]))
                ep_buffers[i] = []
                last_skill[i] = False
                env.reset()

        if finished_this_step:
            for _, ep_score, ep_tier, ep_sup, ep_data in finished_this_step:
                f_arr, t_arr = compute_td_lambda_targets(ep_data, target_net, device)
                buffer.add_batch(f_arr, t_arr)
                completed_episodes += 1
                recent_scores.append(ep_score)
                recent_tiers.append(ep_tier)
                recent_supernovas.append(ep_sup)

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

                tau = 0.03
                with torch.no_grad():
                    for p, tp in zip(model.parameters(), target_net.parameters()):
                        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)

                if completed_episodes % args.log_every < len(finished_this_step):
                    elapsed = time.time() - t0
                    mean_s = float(np.mean(recent_scores))
                    max_s = float(np.max(recent_scores))
                    best_t = PLANET_NAMES[int(np.max(recent_tiers))]
                    sups = int(np.sum(recent_supernovas))
                    mean_loss = float(np.mean(losses))
                    tot_ep = start_episodes + completed_episodes
                    print(
                        f"Ep {completed_episodes:4d}/{args.episodes} (Total {tot_ep:4d}) | "
                        f"Moves {total_moves:7d} | "
                        f"TrainAvg {mean_s:7.1f} (Max {max_s:7.1f}, Top {best_t}, Sup {sups}) | "
                        f"Loss {mean_loss:.4f} | eps {eps:.3f} | {elapsed:.1f}s",
                        flush=True,
                    )

            if completed_episodes % args.eval_every < len(finished_this_step) or completed_episodes >= args.episodes:
                ev = evaluate_policy(
                    model, device, num_episodes=16, num_slots=args.slots,
                    beam_k=args.beam, lookahead_slots=args.lookahead_slots,
                    use_2step=args.two_step, use_skills=args.skills,
                )
                tot_ep = start_episodes + completed_episodes
                top_name = PLANET_NAMES[ev["max_tier"]]
                print(
                    f"  >>> [EVAL @ Ep {tot_ep}] "
                    f"Mean {ev['mean_score']:.1f} | Median {ev['median_score']:.1f} | "
                    f"Max {ev['max_score']:.1f} | AvgSteps {ev['mean_steps']:.1f} | "
                    f"Best: {top_name} (t{ev['max_tier']}) | Sup: {ev['supernovas']} | Skills: {ev['avg_skills']}",
                    flush=True,
                )
                torch.save({"model": model.state_dict(), "episodes": tot_ep, "eval": ev}, ckpt_dir / "latest.pt")
                if ev["mean_score"] > best_eval_score:
                    best_eval_score = ev["mean_score"]
                    torch.save({"model": model.state_dict(), "episodes": tot_ep, "eval": ev}, ckpt_dir / "best_model.pt")
                    export_weights_to_json(
                        model,
                        export_path,
                        meta={
                            "episodes": tot_ep,
                            "total_moves": total_moves,
                            "eval_mean_score": round(ev["mean_score"], 1),
                            "eval_max_score": round(ev["max_score"], 1),
                            "eval_max_tier": ev["max_tier"],
                            "eval_max_planet": top_name,
                            "supernovas": ev["supernovas"],
                            "two_step": args.two_step,
                            "skills": args.skills,
                        },
                        reward_scale=REWARD_SCALE,
                        gamma=GAMMA,
                        death_penalty=DEATH_PENALTY,
                        skill_costs=SKILL_COSTS,
                    )
                    print(f"  >>> [NEW BEST!] Auto-updated {export_path.name} (Eval Mean {best_eval_score:.1f})", flush=True)

    print(f"[1GAME AI v2] Finished +{completed_episodes} episodes in {time.time() - t0:.1f}s! Best Eval Mean: {best_eval_score:.1f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1GAME Star Merge Deep Value Net v2 (2-Step + Skills + OpenMP)")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--slots", type=int, default=19)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--lookahead-slots", type=int, default=11)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-steps-per-ep", type=int, default=8)
    parser.add_argument("--min-buffer", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eps-start", type=float, default=0.10)
    parser.add_argument("--eps-end", type=float, default=0.015)
    parser.add_argument("--temp-start", type=float, default=0.12)
    parser.add_argument("--temp-end", type=float, default=0.015)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-two-step", dest="two_step", action="store_false")
    parser.add_argument("--no-skills", dest="skills", action="store_false")
    parser.add_argument("--cpu", action="store_true")
    parser.set_defaults(two_step=True, skills=True)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
