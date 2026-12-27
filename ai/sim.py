"""24-core OpenMP C-accelerated physics simulator & full-skill RL environment for 1GAME Star Merge."""

from __future__ import annotations

import ctypes
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

BOARD_W = 360.0
BOARD_H = 520.0
WALL = 8.0
DROP_Y = 50.0
DANGER_Y = 108.0
NUM_TIERS = 11
FEAT_DIM = 92
MAX_ORBS = 96
SKILL_SLOTS = 8  # 2 shakes + 6 strategic bomb targets

PLANET_R = [15.0, 20.0, 26.0, 32.0, 39.0, 47.0, 55.0, 64.0, 73.0, 83.0, 94.0]
PLANET_NAMES = [
    "별가루", "꼬마 달", "수성 젤리", "금성 버블", "지구 행성",
    "화성 베리", "목성 링", "토성 고리", "천왕성 크리스탈", "해왕성 노바", "태양 킹"
]


class COrb(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("vx", ctypes.c_float),
        ("vy", ctypes.c_float),
        ("tier", ctypes.c_int),
    ]


def _load_or_compile_lib() -> ctypes.CDLL:
    ai_dir = Path(__file__).resolve().parent
    src = ai_dir / "physics.c"
    ext = ".dll" if os.name == "nt" else ".so"
    dll = ai_dir / f"physics{ext}"

    need_build = (not dll.exists()) or (src.stat().st_mtime > dll.stat().st_mtime)
    if need_build:
        gcc = shutil.which("gcc")
        if not gcc and os.name == "nt" and Path(r"C:\mingw64\bin\gcc.exe").exists():
            gcc = r"C:\mingw64\bin\gcc.exe"
        if not gcc:
            raise RuntimeError("gcc not found. Install MinGW-w64 gcc to compile ai/physics.c.")
        cmd = [gcc, "-O3", "-fopenmp", "-shared", "-o", str(dll), str(src), "-lm"]
        if os.name != "nt":
            cmd.insert(3, "-fPIC")
        subprocess.run(cmd, check=True)

    # Ensure MinGW runtime DLLs (libgomp) are findable on Windows
    if os.name == "nt" and Path(r"C:\mingw64\bin").exists():
        os.add_dll_directory(r"C:\mingw64\bin")

    lib = ctypes.CDLL(str(dll))
    lib.get_feat_dim.restype = ctypes.c_int
    lib.get_skill_slots.restype = ctypes.c_int

    lib.extract_features.argtypes = [
        ctypes.POINTER(COrb), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.extract_features.restype = None

    common_sim_args = [
        ctypes.POINTER(COrb), ctypes.c_int,
    ]
    sim_out_args = [
        ctypes.POINTER(COrb), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]

    lib.simulate_drop.argtypes = common_sim_args + [ctypes.c_int, ctypes.c_float, ctypes.c_int] + sim_out_args
    lib.simulate_drop.restype = None

    lib.simulate_shake.argtypes = common_sim_args + [ctypes.c_int, ctypes.c_int] + sim_out_args
    lib.simulate_shake.restype = None

    lib.simulate_bomb.argtypes = common_sim_args + [ctypes.c_int, ctypes.c_int] + sim_out_args
    lib.simulate_bomb.restype = None

    lib.evaluate_batch_omp.argtypes = [
        ctypes.POINTER(COrb), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(COrb), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.evaluate_batch_omp.restype = None

    lib.evaluate_skills_batch_omp.argtypes = [
        ctypes.POINTER(COrb), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.evaluate_skills_batch_omp.restype = None

    assert lib.get_feat_dim() == FEAT_DIM
    assert lib.get_skill_slots() == SKILL_SLOTS
    return lib


_LIB = _load_or_compile_lib()


def pick_spawn_tier(score: float, rng: random.Random) -> int:
    r = rng.random()
    if score < 120:
        if r < 0.42:
            return 0
        if r < 0.74:
            return 1
        if r < 0.93:
            return 2
        return 3
    if r < 0.30:
        return 0
    if r < 0.56:
        return 1
    if r < 0.78:
        return 2
    if r < 0.93:
        return 3
    return 4


def get_candidate_xs(tier: int, num_slots: int = 19) -> np.ndarray:
    r = PLANET_R[tier]
    lo = WALL + r + 2.0
    hi = BOARD_W - WALL - r - 2.0
    return np.linspace(lo, hi, num_slots, dtype=np.float32)


def mirror_orbs_x(orbs_arr: ctypes.Array, count: int) -> ctypes.Array:
    mirrored = (COrb * MAX_ORBS)()
    for i in range(count):
        mirrored[i].x = BOARD_W - orbs_arr[i].x
        mirrored[i].y = orbs_arr[i].y
        mirrored[i].vx = -orbs_arr[i].vx
        mirrored[i].vy = orbs_arr[i].vy
        mirrored[i].tier = orbs_arr[i].tier
    return mirrored


def extract_features_from_c(orbs_arr: ctypes.Array, count: int, next_tier: int) -> np.ndarray:
    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    _LIB.extract_features(
        orbs_arr, count, int(next_tier),
        feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    return feat


def eval_drops_batch_omp(
    boards_buf: ctypes.Array,
    counts: np.ndarray,
    drop_tiers: np.ndarray,
    next_tiers: np.ndarray,
    num_slots: int,
    max_frames: int = 96,
    return_afterstates: bool = False,
):
    """Run OpenMP-parallel drop simulation across B boards x num_slots candidates."""
    B = len(counts)
    total = B * num_slots
    counts_c = np.ascontiguousarray(counts, dtype=np.int32)
    dt_c = np.ascontiguousarray(drop_tiers, dtype=np.int32)
    nt_c = np.ascontiguousarray(next_tiers, dtype=np.int32)

    out_feats = np.zeros((B, num_slots, FEAT_DIM), dtype=np.float32)
    out_rews = np.zeros((B, num_slots), dtype=np.float32)
    out_dones = np.zeros((B, num_slots), dtype=np.int32)

    if return_afterstates:
        out_boards = (COrb * (total * MAX_ORBS))()
        out_counts = np.zeros((B, num_slots), dtype=np.int32)
        out_boards_ptr = out_boards
        out_counts_ptr = out_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    else:
        out_boards = None
        out_counts = None
        out_boards_ptr = ctypes.POINTER(COrb)()
        out_counts_ptr = ctypes.POINTER(ctypes.c_int)()

    _LIB.evaluate_batch_omp(
        boards_buf,
        counts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        dt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        B, num_slots, max_frames,
        out_boards_ptr, out_counts_ptr,
        out_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_rews.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_dones.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_feats, out_rews, out_dones, out_boards, out_counts


def eval_skills_batch_omp(
    boards_buf: ctypes.Array,
    counts: np.ndarray,
    current_tiers: np.ndarray,
    can_shake: np.ndarray,
    can_bomb: np.ndarray,
    max_frames: int = 96,
):
    """Run OpenMP-parallel Shake (2 dirs) + Bomb (top 6 targets) simulation across B boards."""
    B = len(counts)
    counts_c = np.ascontiguousarray(counts, dtype=np.int32)
    ct_c = np.ascontiguousarray(current_tiers, dtype=np.int32)
    cs_c = np.ascontiguousarray(can_shake, dtype=np.int32)
    cb_c = np.ascontiguousarray(can_bomb, dtype=np.int32)

    out_feats = np.zeros((B, SKILL_SLOTS, FEAT_DIM), dtype=np.float32)
    out_rews = np.zeros((B, SKILL_SLOTS), dtype=np.float32)
    out_dones = np.zeros((B, SKILL_SLOTS), dtype=np.int32)
    out_valid = np.zeros((B, SKILL_SLOTS), dtype=np.int32)
    out_param = np.zeros((B, SKILL_SLOTS), dtype=np.int32)

    _LIB.evaluate_skills_batch_omp(
        boards_buf,
        counts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ct_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        cs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        cb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        B, max_frames,
        out_feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_rews.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_dones.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_param.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_feats, out_rews, out_dones, out_valid, out_param


def pack_env_boards(envs: List["StarMergeEnv"]) -> Tuple[ctypes.Array, np.ndarray]:
    B = len(envs)
    buf = (COrb * (B * MAX_ORBS))()
    counts = np.zeros(B, dtype=np.int32)
    elem_size = ctypes.sizeof(COrb)
    base_addr = ctypes.addressof(buf)
    for i, env in enumerate(envs):
        c = env.count
        counts[i] = c
        if c > 0:
            ctypes.memmove(base_addr + i * MAX_ORBS * elem_size, ctypes.addressof(env.orbs), c * elem_size)
    return buf, counts


class StarMergeEnv:
    """Full-featured Star Merge RL environment with Swap / Shake / Bomb skills & refills."""

    def __init__(self, num_slots: int = 19, max_frames: int = 100, use_skills: bool = True, seed: int | None = None):
        self.num_slots = num_slots
        self.max_frames = max_frames
        self.use_skills = use_skills
        self.rng = random.Random(seed)
        self.orbs = (COrb * MAX_ORBS)()
        self.count = 0
        self.score = 0.0
        self.steps = 0
        self.highest_tier = 0
        self.supernovas = 0
        self.current_tier = 0
        self.next_tier = 1
        self.done = False
        self.skills = {"swap": 3, "shake": 2, "bomb": 1}
        self.next_refill = {"swap": 1200.0, "shake": 1800.0, "bomb": 1600.0}
        self.skills_used = {"swap": 0, "shake": 0, "bomb": 0}
        self.reset()

    def reset(self) -> np.ndarray:
        self.count = 0
        self.score = 0.0
        self.steps = 0
        self.highest_tier = 0
        self.supernovas = 0
        self.done = False
        self.current_tier = pick_spawn_tier(0.0, self.rng)
        self.next_tier = pick_spawn_tier(0.0, self.rng)
        if self.use_skills:
            self.skills = {"swap": 3, "shake": 2, "bomb": 1}
        else:
            self.skills = {"swap": 0, "shake": 0, "bomb": 0}
        self.next_refill = {"swap": 1200.0, "shake": 1800.0, "bomb": 1600.0}
        self.skills_used = {"swap": 0, "shake": 0, "bomb": 0}
        return self.get_features()

    def get_features(self) -> np.ndarray:
        return extract_features_from_c(self.orbs, self.count, self.current_tier)

    def get_mirrored_features(self) -> np.ndarray:
        m_orbs = mirror_orbs_x(self.orbs, self.count)
        return extract_features_from_c(m_orbs, self.count, self.current_tier)

    def _apply_score_and_refills(self, reward: float, supernovas: int) -> None:
        self.score += reward
        self.supernovas += supernovas
        if not self.use_skills:
            return
        if supernovas > 0:
            self.skills["bomb"] = min(4, self.skills["bomb"] + supernovas)
            self.skills["shake"] = min(4, self.skills["shake"] + supernovas)
        while self.score >= self.next_refill["swap"]:
            self.next_refill["swap"] += 1200.0
            self.skills["swap"] = min(5, self.skills["swap"] + 1)
        while self.score >= self.next_refill["bomb"]:
            self.next_refill["bomb"] += 1600.0
            self.skills["bomb"] = min(4, self.skills["bomb"] + 1)
        while self.score >= self.next_refill["shake"]:
            self.next_refill["shake"] += 1800.0
            self.skills["shake"] = min(4, self.skills["shake"] + 1)

    def step_drop(self, drop_x: float, use_swap: bool = False) -> Tuple[float, bool]:
        if use_swap and self.skills["swap"] > 0:
            self.skills["swap"] -= 1
            self.skills_used["swap"] += 1
            self.current_tier, self.next_tier = self.next_tier, self.current_tier

        out_orbs = (COrb * MAX_ORBS)()
        out_count = ctypes.c_int(0)
        out_reward = ctypes.c_float(0.0)
        out_merges = ctypes.c_int(0)
        out_max_tier = ctypes.c_int(0)
        out_sup = ctypes.c_int(0)
        out_go = ctypes.c_int(0)

        _LIB.simulate_drop(
            self.orbs, self.count, int(self.current_tier), float(drop_x), self.max_frames,
            out_orbs, ctypes.byref(out_count), ctypes.byref(out_reward),
            ctypes.byref(out_merges), ctypes.byref(out_max_tier), ctypes.byref(out_sup), ctypes.byref(out_go),
        )

        self.orbs = out_orbs
        self.count = out_count.value
        reward = float(out_reward.value)
        self.steps += 1
        if out_max_tier.value > self.highest_tier:
            self.highest_tier = out_max_tier.value
        self._apply_score_and_refills(reward, out_sup.value)
        self.done = bool(out_go.value) or (self.count >= MAX_ORBS - 2)

        self.current_tier = self.next_tier
        self.next_tier = pick_spawn_tier(self.score, self.rng)
        return reward, self.done

    def step_shake(self, direction: int = 1) -> Tuple[float, bool]:
        if self.skills["shake"] <= 0 or self.count <= 0:
            return 0.0, self.done
        self.skills["shake"] -= 1
        self.skills_used["shake"] += 1

        out_orbs = (COrb * MAX_ORBS)()
        out_count = ctypes.c_int(0)
        out_reward = ctypes.c_float(0.0)
        out_merges = ctypes.c_int(0)
        out_max_tier = ctypes.c_int(0)
        out_sup = ctypes.c_int(0)
        out_go = ctypes.c_int(0)

        _LIB.simulate_shake(
            self.orbs, self.count, int(direction), self.max_frames,
            out_orbs, ctypes.byref(out_count), ctypes.byref(out_reward),
            ctypes.byref(out_merges), ctypes.byref(out_max_tier), ctypes.byref(out_sup), ctypes.byref(out_go),
        )

        self.orbs = out_orbs
        self.count = out_count.value
        reward = float(out_reward.value)
        self.steps += 1
        if out_max_tier.value > self.highest_tier:
            self.highest_tier = out_max_tier.value
        self._apply_score_and_refills(reward, out_sup.value)
        self.done = bool(out_go.value)
        return reward, self.done

    def step_bomb(self, target_idx: int) -> Tuple[float, bool]:
        if self.skills["bomb"] <= 0 or target_idx < 0 or target_idx >= self.count:
            return 0.0, self.done
        self.skills["bomb"] -= 1
        self.skills_used["bomb"] += 1

        out_orbs = (COrb * MAX_ORBS)()
        out_count = ctypes.c_int(0)
        out_reward = ctypes.c_float(0.0)
        out_merges = ctypes.c_int(0)
        out_max_tier = ctypes.c_int(0)
        out_sup = ctypes.c_int(0)
        out_go = ctypes.c_int(0)

        _LIB.simulate_bomb(
            self.orbs, self.count, int(target_idx), self.max_frames,
            out_orbs, ctypes.byref(out_count), ctypes.byref(out_reward),
            ctypes.byref(out_merges), ctypes.byref(out_max_tier), ctypes.byref(out_sup), ctypes.byref(out_go),
        )

        self.orbs = out_orbs
        self.count = out_count.value
        reward = float(out_reward.value)
        self.steps += 1
        if out_max_tier.value > self.highest_tier:
            self.highest_tier = out_max_tier.value
        self._apply_score_and_refills(reward, out_sup.value)
        self.done = bool(out_go.value)
        return reward, self.done
