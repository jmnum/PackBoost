"""CUDA parity for max_depth 9..10 (deep kernels in cuda/depth10.cu).

Every deep kernel is checked exactly against the CPU reference.
Eras are deliberately not aligned to 32-sample tiles.
"""
import numpy as np
import pytest
import torch

from packboost.core import PackBoost

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA capable runtime"
)

CPU = PackBoost(device="cpu")
GPU = PackBoost(device="cuda")


def _leaf_codes(K, D, N, seed=0):
    g = torch.Generator().manual_seed(seed)
    L = torch.empty((K, D - 1, N),
                    dtype=torch.uint8 if D <= 8 else torch.uint16)
    for d in range(1, D):
        L[:, d - 1] = torch.randint(0, 1 << d, (K, N), generator=g).to(L.dtype)
    return L


def _fst(rounds, K1, D, K0, seed=1):
    g = torch.Generator().manual_seed(seed)
    base = torch.arange(K0, dtype=torch.uint8)
    row = base.repeat((K1 + K0 - 1) // K0)[:K1]
    FST = torch.empty((rounds, K1, D), dtype=torch.uint8)
    for s in range(rounds):
        for d in range(D):
            FST[s, :, d] = row[torch.randperm(K1, generator=g)]
    return FST


@pytest.mark.parametrize("D", [9, 10])
def test_deep_prep_repack_h0_h_cut_adv_parity(D):
    torch.manual_seed(D)
    K0, K1, N, rounds = 4, 8, 32 * 257 + 13, 3
    nodes = (1 << D) - 1
    L = _leaf_codes(K0, D, N, seed=D)
    Y = torch.randint(-(1 << 30), 1 << 30, (N,), dtype=torch.int32)
    P = torch.randint(-(1 << 30), 1 << 30, (N,), dtype=torch.int32)

    LE_ref, G_ref = CPU.prep_vars(L, Y, P)
    LE_out, G_out = GPU.prep_vars(L.cuda(), Y.cuda(), P.cuda())
    assert LE_out.dtype == torch.uint64 == LE_ref.dtype
    torch.testing.assert_close(LE_out.cpu(), LE_ref, rtol=0, atol=0)
    torch.testing.assert_close(G_out.cpu(), G_ref, rtol=0, atol=0)

    FST = _fst(rounds, K1, D, K0)
    LF_ref = CPU.repack(FST, LE_ref, 1)
    LF_out = GPU.repack(FST.cuda(), LE_out, 1)
    torch.testing.assert_close(LF_out.cpu(), LF_ref, rtol=0, atol=0)

    H0_ref = CPU.h0(G_ref, LE_ref, D)
    H0_out = GPU.h0(G_ref.cuda(), LE_out, D)
    assert H0_out.shape == (K0, 1 << D, 2)
    torch.testing.assert_close(H0_out.cpu(), H0_ref, rtol=0, atol=0)

    XS = torch.randint(0, 2**32, (K1, ((N + 31) // 32) * 32),
                       dtype=torch.int64).to(torch.uint32)
    H_ref = CPU.H(XS, G_ref, LF_ref, D)
    H_out = GPU.H(XS.cuda(), G_ref.cuda(), LF_out, D)
    assert H_out.shape == (K1, nodes, 2, 32)
    torch.testing.assert_close(H_out.cpu(), H_ref, rtol=0, atol=0)

    F = torch.randint(0, 1 << 16, (rounds, 32 * K1),
                      dtype=torch.int64).to(torch.uint16)
    V_ref = torch.zeros((rounds, K0, 2 * nodes), dtype=torch.int32)
    I_ref = torch.zeros((rounds, K0, nodes), dtype=torch.uint16)
    V_out = torch.zeros_like(V_ref, device="cuda")
    I_out = torch.zeros_like(I_ref, device="cuda")
    kw = dict(tree_set=1, L2=1e4, lr=0.01 / K0, qgrad_bits=12, max_depth=D)
    CPU.cut(F, FST, H_ref, H0_ref[:, :nodes].contiguous(), V_ref, I_ref, **kw)
    GPU.cut(F.cuda(), FST.cuda(), H_out,
            H0_out[:, :nodes].contiguous(), V_out, I_out, **kw)
    torch.testing.assert_close(V_out.cpu(), V_ref, rtol=0, atol=0)
    torch.testing.assert_close(I_out.cpu(), I_ref, rtol=0, atol=0)

    # advance_and_predict with uint16 leaves. tree_set must reach
    # full depth (depths = tree_set + 1) for the deepest stored
    # leaf level to be written; rounds=3 only grew 3 levels.
    R, M = 4096, (N + 31) // 32
    X = torch.randint(0, 2**32, (R, M), dtype=torch.int64).to(torch.uint32)
    V_adv = torch.randint(-1000, 1000, (D, K0, 2 * nodes), dtype=torch.int32)
    I_adv = torch.randint(0, R, (D, K0, nodes)).to(torch.uint16)
    P_ref = torch.zeros(N, dtype=torch.int32)
    L_old = _leaf_codes(K0, D, N, seed=D + 5)
    L_new_ref = torch.zeros_like(L_old)
    L_new_out = torch.zeros_like(L_old, device="cuda")
    CPU.advance_and_predict(P_ref, X, L_old.clone(), L_new_ref,
                            V_adv, I_adv, D - 1)
    P_out = torch.zeros(N, dtype=torch.int32, device="cuda")
    GPU.advance_and_predict(P_out, X.cuda(), L_old.cuda(), L_new_out,
                            V_adv.cuda(), I_adv.cuda(), D - 1)
    torch.testing.assert_close(P_out.cpu(), P_ref, rtol=0, atol=0)
    torch.testing.assert_close(L_new_out.cpu(), L_new_ref, rtol=0, atol=0)
    # Deepest stored level (D-1) codes reach 2^(D-1)-1: 255 at
    # D=9, 511 at D=10 (uint16 really used). torch has no uint16
    # max reduction; cast first.
    assert int(L_new_ref.to(torch.int32).max()) > (1 << (D - 2)) - 1


@pytest.mark.parametrize("D", [9, 10])
def test_deep_des_histograms_parity_unaligned_eras(D):
    torch.manual_seed(100 + D)
    K0, K1, E = 4, 8, 7
    N = 32 * 257 + 13
    nodes = (1 << D) - 1
    # Era ends deliberately not multiples of 32.
    cuts = sorted(np.random.RandomState(D).choice(
        np.arange(1, N), size=E - 1, replace=False).tolist())
    era_ends = torch.tensor(cuts + [N], dtype=torch.int32)

    L = _leaf_codes(K0, D, N, seed=D)
    Y = torch.randint(-(1 << 30), 1 << 30, (N,), dtype=torch.int32)
    P = torch.randint(-(1 << 30), 1 << 30, (N,), dtype=torch.int32)
    LE, G = CPU.prep_vars(L, Y, P)
    FST = _fst(2, K1, D, K0)
    LF = CPU.repack(FST, LE, 0)
    XS = torch.randint(0, 2**32, (K1, ((N + 31) // 32) * 32),
                       dtype=torch.int64).to(torch.uint32)

    H0_ref = CPU.h0_des(G, LE, D, era_ends)
    H0_out = GPU.h0_des(G.cuda(), LE.cuda(), D, era_ends.cuda())
    assert H0_out.shape == (K0, 1 << D, E, 2)
    torch.testing.assert_close(H0_out.cpu(), H0_ref, rtol=0, atol=0)

    He_ref = CPU.h_des(XS, G, LF, D, era_ends)
    He_out = GPU.h_des(XS.cuda(), G.cuda(), LF.cuda(), D, era_ends.cuda())
    assert He_out.shape == (K1, E, nodes, 2, 32)
    torch.testing.assert_close(He_out.cpu(), He_ref, rtol=0, atol=0)


def test_deep_cut_des_parity():
    # D=9 only: the CPU cut_des reference loops in Python over nodes.
    D, K0, K1, E, rounds = 9, 2, 4, 3, 2
    nodes = (1 << D) - 1
    torch.manual_seed(9)
    H = torch.randint(-10**6, 10**6, (K1, E, nodes, 2, 32), dtype=torch.int64)
    H[:, :, :, 1, :] = torch.randint(0, 5000, (K1, E, nodes, 32))
    H0 = torch.randint(-10**6, 10**6, (K0, nodes, E, 2), dtype=torch.int64)
    H0[:, :, :, 1] = torch.randint(5000, 10000, (K0, nodes, E))
    FST = _fst(rounds, K1, D, K0)
    F = torch.randint(0, 1 << 16, (rounds, 32 * K1),
                      dtype=torch.int64).to(torch.uint16)
    V_ref = torch.zeros((rounds, K0, 2 * nodes), dtype=torch.int32)
    I_ref = torch.zeros((rounds, K0, nodes), dtype=torch.uint16)
    V_out = torch.zeros_like(V_ref, device="cuda")
    I_out = torch.zeros_like(I_ref, device="cuda")
    kw = dict(tree_set=1, L2=1e4, lr=0.01 / K0, qgrad_bits=12, max_depth=D)
    CPU.cut_des(F, FST, H, H0, V_ref, I_ref, **kw)
    GPU.cut_des(F.cuda(), FST.cuda(), H.cuda(), H0.cuda(),
                V_out, I_out, **kw)
    torch.testing.assert_close(V_out.cpu(), V_ref, rtol=0, atol=0)
    torch.testing.assert_close(I_out.cpu(), I_ref, rtol=0, atol=0)


@pytest.mark.parametrize("D", [8, 9, 10])
@pytest.mark.parametrize("use_des", [False, True])
def test_deep_fit_predict_cuda(D, use_des):
    rng = np.random.RandomState(0)
    N, F = 8192, 256
    X = rng.randint(0, 5, (N, F)).astype(np.int8)
    y = (rng.randn(N) * 0.3).astype(np.float32)
    era_ids = np.repeat(np.arange(16), N // 16).astype(np.int32) \
        if use_des else None
    model = PackBoost(device="cuda", nfolds=8, rounds=15, max_depth=D,
                      nfeatsets=32, seed=3)
    model.fit(X, y, era_ids=era_ids)
    pred = model.predict(X)
    assert pred.shape == (N,) and np.std(pred) > 0
    nodes = (1 << D) - 1
    assert model.V.shape == (15, 8, 2 * nodes)
    if D > 8:
        assert np.count_nonzero(model.V[-1, :, 2 * (nodes // 2):]
                                .cpu().numpy()) > 0
