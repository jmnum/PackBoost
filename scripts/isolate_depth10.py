"""Isolate each deep (D=9) kernel step with CUDA synchronisation.

Usage: python scripts/isolate_depth10.py <step>
Steps: prep repack h0 h cut adv
Each step runs alone in its process, synchronises after the GPU
call, checks exact parity vs the CPU reference, prints STEP_OK.
Run under an external timeout: a hanging kernel is named by the
last STEP_START without STEP_OK.
"""
import sys
import time

import torch

from packboost.core import PackBoost

D = 9
K0, K1, N, ROUNDS = 4, 8, 32 * 257 + 13, 3
NODES = (1 << D) - 1
CPU = PackBoost(device="cpu")
GPU = PackBoost(device="cuda")


def leaf_codes(K, Dd, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = torch.empty((K, Dd - 1, n), dtype=torch.uint16)
    for d in range(1, Dd):
        L[:, d - 1] = torch.randint(0, 1 << d, (K, n), generator=g).to(L.dtype)
    return L


def fst(rounds, k1, Dd, k0, seed=1):
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(k0, dtype=torch.uint8)
    row = base.repeat((k1 + k0 - 1) // k0)[:k1]
    F = torch.empty((rounds, k1, Dd), dtype=torch.uint8)
    for s in range(rounds):
        for d in range(Dd):
            F[s, :, d] = row[torch.randperm(k1, generator=g)]
    return F


def prep_inputs():
    torch.manual_seed(D)
    L = leaf_codes(K0, D, N, seed=D)
    Y = torch.randint(-(1 << 30), 1 << 30, (N,), dtype=torch.int32)
    P = torch.randint(-(1 << 30), 1 << 30, (N,), dtype=torch.int32)
    return L, Y, P


def sync(step):
    t = time.time()
    torch.cuda.synchronize()
    print(f"SYNC_OK {step} {round(time.time() - t, 3)}s", flush=True)


def close(a, b):
    torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0)


def step_prep():
    L, Y, P = prep_inputs()
    LE_ref, G_ref = CPU.prep_vars(L, Y, P)
    LE_out, G_out = GPU.prep_vars(L.cuda(), Y.cuda(), P.cuda())
    sync("prep")
    close(LE_out, LE_ref)
    close(G_out, G_ref)


def step_repack():
    L, Y, P = prep_inputs()
    LE_ref, _ = CPU.prep_vars(L, Y, P)
    F = fst(ROUNDS, K1, D, K0)
    LF_ref = CPU.repack(F, LE_ref, 1)
    LF_out = GPU.repack(F.cuda(), LE_ref.cuda(), 1)
    sync("repack")
    close(LF_out, LF_ref)


def step_h0():
    L, Y, P = prep_inputs()
    LE_ref, G_ref = CPU.prep_vars(L, Y, P)
    H0_ref = CPU.h0(G_ref, LE_ref, D)
    H0_out = GPU.h0(G_ref.cuda(), LE_ref.cuda(), D)
    sync("h0")
    close(H0_out, H0_ref)


def step_h():
    torch.manual_seed(D)
    L, Y, P = prep_inputs()
    LE_ref, G_ref = CPU.prep_vars(L, Y, P)
    F = fst(ROUNDS, K1, D, K0)
    LF_ref = CPU.repack(F, LE_ref, 1)
    XS = torch.randint(0, 2**32, (K1, ((N + 31) // 32) * 32),
                       dtype=torch.int64).to(torch.uint32)
    H_ref = CPU.H(XS, G_ref, LF_ref, D)
    H_out = GPU.H(XS.cuda(), G_ref.cuda(), LF_ref.cuda(), D)
    sync("h")
    close(H_out, H_ref)


def _cut_inputs():
    torch.manual_seed(D)
    L, Y, P = prep_inputs()
    LE_ref, G_ref = CPU.prep_vars(L, Y, P)
    FST = fst(ROUNDS, K1, D, K0)
    LF_ref = CPU.repack(FST, LE_ref, 1)
    H0_ref = CPU.h0(G_ref, LE_ref, D)
    XS = torch.randint(0, 2**32, (K1, ((N + 31) // 32) * 32),
                       dtype=torch.int64).to(torch.uint32)
    H_ref = CPU.H(XS, G_ref, LF_ref, D)
    F = torch.randint(0, 1 << 16, (ROUNDS, 32 * K1),
                      dtype=torch.int64).to(torch.uint16)
    return F, FST, H_ref, H0_ref


def step_cut():
    F, FST, H_ref, H0_ref = _cut_inputs()
    V_ref = torch.zeros((ROUNDS, K0, 2 * NODES), dtype=torch.int32)
    I_ref = torch.zeros((ROUNDS, K0, NODES), dtype=torch.uint16)
    V_out = torch.zeros_like(V_ref, device="cuda")
    I_out = torch.zeros_like(I_ref, device="cuda")
    kw = dict(tree_set=1, L2=1e4, lr=0.01 / K0, qgrad_bits=12, max_depth=D)
    CPU.cut(F, FST, H_ref, H0_ref[:, :NODES].contiguous(), V_ref, I_ref, **kw)
    GPU.cut(F.cuda(), FST.cuda(), H_ref.cuda(),
            H0_ref[:, :NODES].contiguous().cuda(), V_out, I_out, **kw)
    sync("cut")
    close(V_out, V_ref)
    close(I_out, I_ref)


def step_adv():
    F, FST, H_ref, H0_ref = _cut_inputs()
    V_ref = torch.zeros((ROUNDS, K0, 2 * NODES), dtype=torch.int32)
    I_ref = torch.zeros((ROUNDS, K0, NODES), dtype=torch.uint16)
    kw = dict(tree_set=1, L2=1e4, lr=0.01 / K0, qgrad_bits=12, max_depth=D)
    CPU.cut(F, FST, H_ref, H0_ref[:, :NODES].contiguous(), V_ref, I_ref, **kw)
    R, M = 4096, (N + 31) // 32
    X = torch.randint(0, 2**32, (R, M), dtype=torch.int64).to(torch.uint32)
    I_adv = torch.randint(0, R, (ROUNDS, K0, NODES)).to(torch.uint16)
    P_ref = torch.zeros(N, dtype=torch.int32)
    L_old = leaf_codes(K0, D, N, seed=D + 5)
    L_new_ref = torch.zeros_like(L_old)
    L_new_out = torch.zeros_like(L_old, device="cuda")
    CPU.advance_and_predict(P_ref, X, L_old.clone(), L_new_ref,
                            V_ref, I_adv, ROUNDS - 1)
    P_out = torch.zeros(N, dtype=torch.int32, device="cuda")
    GPU.advance_and_predict(P_out, X.cuda(), L_old.cuda(), L_new_out,
                            V_ref.cuda(), I_adv.cuda(), ROUNDS - 1)
    sync("adv")
    close(P_out, P_ref)
    close(L_new_out, L_new_ref)


STEPS = {"prep": step_prep, "repack": step_repack, "h0": step_h0,
         "h": step_h, "cut": step_cut, "adv": step_adv}

if __name__ == "__main__":
    name = sys.argv[1]
    print(f"STEP_START {name}", flush=True)
    t = time.time()
    STEPS[name]()
    print(f"STEP_OK {name} {round(time.time() - t, 2)}s", flush=True)
