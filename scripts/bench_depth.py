"""Fit-time benchmark by max_depth (CUDA).  Usage:
    python scripts/bench_depth.py [N] [rounds]
Prints one JSON object per (depth, DES) config, median of 3 fits
after a warmup fit that also triggers kernel compilation.
"""
import json
import sys
import time

import numpy as np
import torch

from packboost.core import PackBoost

N = int(sys.argv[1]) if len(sys.argv) > 1 else 262_144
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 30
F = 256  # 4*F = 1024 bitplanes = 32 lanes * 32 featsets

rng = np.random.RandomState(0)
X = rng.randint(0, 5, (N, F)).astype(np.int8)
y = (rng.randn(N) * 0.3).astype(np.float32)
era_ids = np.repeat(np.arange(64), N // 64).astype(np.int32)


def timed(depth, use_des):
    times = []
    for rep in range(4):  # rep 0 = warmup / compile
        model = PackBoost(device="cuda", nfolds=8, rounds=ROUNDS,
                          max_depth=depth, nfeatsets=32, seed=3)
        t0 = time.perf_counter()
        model.fit(X, y, era_ids=era_ids if use_des else None)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if rep > 0:
            times.append(dt)
    return float(np.median(times))


print(json.dumps({"gpu": torch.cuda.get_device_name(0), "N": N,
                  "F": F, "rounds": ROUNDS}))
DEPTHS = [int(d) for d in sys.argv[3].split(",")] if len(sys.argv) > 3 else [7, 8, 9, 10]
for depth in DEPTHS:
    for use_des in (False, True):
        dt = timed(depth, use_des)
        print(json.dumps({"depth": depth, "des": use_des,
                          "fit_s_median": round(dt, 3),
                          "rounds_per_s": round(ROUNDS / dt, 1)}), flush=True)
