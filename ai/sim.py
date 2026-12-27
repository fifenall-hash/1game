"""Fast C-accelerated physics simulator & environment for 1GAME Star Merge."""

from __future__ import annotations

import ctypes
import math
import os
import random
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np

BOARD_W = 360.0
BOARD_H = 520.0
WALL = 8.0
DROP_Y = 50.0
DANGER_Y = 108.0
NUM_TIERS = 11
FEAT_DIM = 92
MAX_ORBS = 96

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
            raise RuntimeError("gcc not found. Please install MinGW-w64 gcc to compile ai/physics.c.")
        cmd = [gcc, "-O3", "-shared", "-o", str(dll), str(src), "-lm"]
        if os.name != "nt":
            cmd.insert(2, "-fPIC")
        subprocess.run(cmd, check=True)

    lib = ctypes.CDLL(str(dll))
    lib.get_feat_dim.restype = ctypes.c_int

    lib.extract_features.argtypes = [
        ctypes.POINTER(COrb), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)
    ]
    lib.extract_features.restype = None

    lib.simulate_drop.argtypes = [
        ctypes.POINTER(COrb), ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.POINTER(COrb), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.simulate_drop.restype = None

    lib.evaluate_candidates.argtypes = [
        ctypes.POINTER(COrb), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int),
    ]
    lib.evaluate_candidates.restype = None

    assert lib.get_feat_dim() == FEAT_DIM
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


class StarMergeEnv:
    """Fast Star Merge RL environment backed by C physics."""

    def __init__(self, num_slots: int = 19, max_frames: int = 105, seed: int | None = None):
        self.num_slots = num_slots
        self.max_frames = max_frames
        self.rng = random.Random(seed)
        self.orbs = (COrb * MAX_ORBS)()
        self.count = 0
        self.score = 0.0
        self.steps = 0
        self.highest_tier = 0
        self.current_tier = 0
        self.next_tier = 1
        self.done = False
        self.reset()

    def reset(self) -> np.ndarray:
        self.count = 0
        self.score = 0.0
        self.steps = 0
        self.highest_tier = 0
        self.done = False
        self.current_tier = pick_spawn_tier(0.0, self.rng)
        self.next_tier = pick_spawn_tier(0.0, self.rng)
        return self.get_features()

    def get_features(self) -> np.ndarray:
        return extract_features_from_c(self.orbs, self.count, self.next_tier)

    def get_mirrored_features(self) -> np.ndarray:
        m_orbs = mirror_orbs_x(self.orbs, self.count)
        return extract_features_from_c(m_orbs, self.count, self.next_tier)

    def evaluate_all_actions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Simulate all candidate X drops in C and return (xs, features[K,D], rewards[K], dones[K])."""
        xs = get_candidate_xs(self.current_tier, self.num_slots)
        feats = np.zeros((self.num_slots, FEAT_DIM), dtype=np.float32)
        rewards = np.zeros(self.num_slots, dtype=np.float32)
        dones = np.zeros(self.num_slots, dtype=np.int32)

        _LIB.evaluate_candidates(
            self.orbs, self.count, int(self.current_tier), int(self.next_tier),
            xs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.num_slots, self.max_frames,
            feats.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dones.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        return xs, feats, rewards, dones

    def step_x(self, drop_x: float) -> Tuple[float, bool, dict]:
        out_orbs = (COrb * MAX_ORBS)()
        out_count = ctypes.c_int(0)
        out_reward = ctypes.c_float(0.0)
        out_merges = ctypes.c_int(0)
        out_max_tier = ctypes.c_int(0)
        out_go = ctypes.c_int(0)

        _LIB.simulate_drop(
            self.orbs, self.count, int(self.current_tier), float(drop_x), self.max_frames,
            out_orbs, ctypes.byref(out_count), ctypes.byref(out_reward),
            ctypes.byref(out_merges), ctypes.byref(out_max_tier), ctypes.byref(out_go),
        )

        self.orbs = out_orbs
        self.count = out_count.value
        reward = float(out_reward.value)
        self.score += reward
        self.steps += 1
        if out_max_tier.value > self.highest_tier:
            self.highest_tier = out_max_tier.value
        self.done = bool(out_go.value) or (self.count >= MAX_ORBS - 2)

        self.current_tier = self.next_tier
        self.next_tier = pick_spawn_tier(self.score, self.rng)

        return reward, self.done, {
            "merges": out_merges.value,
            "max_tier": self.highest_tier,
            "orb_count": self.count,
        }
