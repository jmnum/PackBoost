"""CPU regression tests for the bit / V-slot convention.

Convention established from the code (encode_cuts -> H -> cut -> advance):

* ``encode_cuts``: bit of row ``4*f + t`` for a sample is 1 iff
  ``X[sample, f] > t`` (t in 0..3), packed LSB-first within each
  32-sample word.
* ``H`` (CPU and CUDA): ``H[:, node, 0, lane]`` sums the gradient over
  samples whose bit is **1** (``v * y``), ``H[:, node, 1, lane]`` counts
  them.  So in ``cut``, ``G0/N0`` is the bit==1 group and the complement
  ``G1/N1`` is the bit==0 group.
* ``cut`` / ``cut_des`` (CPU and CUDA) write, for node ``lo``:
  ``V[2*lo]   = value of the bit==1 group`` (``V0f``),
  ``V[2*lo+1] = value of the bit==0 group`` (``V1f``).
* Therefore ``advance_and_predict`` must add ``V[2*lo + 1 - bit]``
  (the CUDA kernel in adv.cu), *not* ``V[2*lo + 1 + bit]``: the latter
  reads the next node's slot for bit==1 samples (and clamps at the
  last node).
* Leaf codes agree on both paths: ``leaf_new = (leaf_prev << 1) | bit``
  and node index ``lo = leaf_prev + (1 << depth) - 1``.
"""

import torch

from packboost.core import PackBoost


def test_encode_cuts_bit_is_value_above_threshold():
    pack = PackBoost(device="cpu")
    # One feature, three samples with values 0, 1, 4.
    X = torch.tensor([[0], [1], [4]], dtype=torch.int8)
    XB = pack.encode_cuts(X)  # [4, 1] uint32, row t = threshold t
    # t=0: bits (0,1,1) -> 0b110 ; t=3: bits (0,0,1) -> 0b100
    assert XB.shape == (4, 1)
    assert int(XB[0, 0]) == 0b110
    assert int(XB[3, 0]) == 0b100


def test_advance_and_predict_adds_slot_for_sample_bit():
    """Distinct V slots per node: bit==1 -> V[2*lo], bit==0 -> V[2*lo+1]."""
    pack = PackBoost(device="cpu")
    K0, Dm, N, nodes = 1, 2, 4, 7  # max_depth = 3
    tree_set = 10  # depths = min(tree_set + 1, Dm + 1) = 3

    # Every node splits on feature row 0; sample bits are 1, 0, 1, 0.
    X = torch.tensor([[0b0101]], dtype=torch.uint32)  # [R=1, M=1]
    I = torch.zeros((tree_set + 1, K0, nodes), dtype=torch.uint16)
    V = torch.zeros((tree_set + 1, K0, 2 * nodes), dtype=torch.int32)
    for lo in range(nodes):
        V[tree_set, 0, 2 * lo] = 1000 + lo      # bit == 1 group
        V[tree_set, 0, 2 * lo + 1] = 2000 + lo  # bit == 0 group

    P = torch.zeros(N, dtype=torch.int32)
    # advance_and_predict reads the leaf codes stored by previous rounds
    # (L_old[f, depth-1]); seed them with the path each sample took:
    # bit==1 samples went right at every depth, bit==0 samples left.
    L_old = torch.tensor([[[1, 0, 1, 0], [3, 0, 3, 0]]], dtype=torch.uint8)
    L_new = torch.zeros_like(L_old)
    P, L_new = pack.advance_and_predict(P, X, L_old, L_new, V, I, tree_set)

    # bit==1 path visits nodes lo = 0, 2, 6 ; bit==0 path lo = 0, 1, 3.
    expected_bit1 = 1000 + 1002 + 1006
    expected_bit0 = 2000 + 2001 + 2003
    assert P.tolist() == [expected_bit1, expected_bit0,
                           expected_bit1, expected_bit0]
    # Leaf codes: depth 0 -> bit, depth 1 -> (bit << 1) | bit.
    assert L_new[0, 0].tolist() == [1, 0, 1, 0]
    assert L_new[0, 1].tolist() == [3, 0, 3, 0]


def test_cut_then_advance_bit1_sample_gets_bit1_group_value():
    """End-to-end semantics: H counts bit==1, cut stores it in V[2*lo]."""
    pack = PackBoost(device="cpu")
    # Single node (max_depth=1), one feature set, one fold.
    H = torch.zeros((1, 1, 2, 32), dtype=torch.int64)
    H[0, 0, 0, 0] = 10   # gradient sum over bit==1 samples (lane 0)
    H[0, 0, 1, 0] = 1    # count of bit==1 samples
    H0 = torch.tensor([[[0, 2]]], dtype=torch.int64)  # total: sum 0, count 2
    F = torch.zeros((1, 32), dtype=torch.uint16)      # lane 0 -> feature row 0
    FST = torch.zeros((1, 1, 1), dtype=torch.uint8)
    V = torch.zeros((1, 1, 2), dtype=torch.int32)
    I = torch.zeros((1, 1, 1), dtype=torch.uint16)

    pack.cut(F, FST, H, H0, V, I, tree_set=0, L2=1.0, lr=0.5,
             qgrad_bits=12, max_depth=1,
             min_child_weight=0.0, min_split_gain=0.0)

    # bit==1 group mean is +10/2, bit==0 group mean is -10/2.
    assert int(V[0, 0, 0]) > 0 > int(V[0, 0, 1])
    assert int(I[0, 0, 0]) == 0

    # Samples with bits 1 and 0 on feature row 0.
    X = torch.tensor([[0b01]], dtype=torch.uint32)
    P = torch.zeros(2, dtype=torch.int32)
    L_old = torch.zeros((1, 0, 2), dtype=torch.uint8)
    L_new = torch.zeros_like(L_old)
    P, _ = pack.advance_and_predict(P, X, L_old, L_new, V, I, tree_set=0)
    assert P.tolist() == [int(V[0, 0, 0]), int(V[0, 0, 1])]
