"""CPU tests for the constructor API, input validation, seeding and
save/load.  No CUDA required."""

import numpy as np
import pytest
import torch
from sklearn.base import clone

from packboost.core import PackBoost


def _toy(n=256, f=64, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 5, (n, f)).astype(np.int8)
    y = (rng.randn(n) * 0.3).astype(np.float32)
    return X, y


def _small(**kw):
    params = dict(device="cpu", nfolds=2, rounds=3, max_depth=3,
                  nfeatsets=4, seed=7)
    params.update(kw)
    return PackBoost(**params)


def test_constructor_hyperparams_get_params_and_clone():
    model = PackBoost(device="cpu", max_depth=5, nfolds=4, lr=0.05,
                      L2=1e4, rounds=123, seed=1)
    params = model.get_params()
    assert params["max_depth"] == 5
    assert params["nfolds"] == 4
    assert params["lr"] == 0.05
    assert params["L2"] == 1e4
    assert params["rounds"] == 123
    assert clone(model).get_params() == params


def test_fit_uses_constructor_then_fit_overrides():
    X, y = _toy()
    model = _small().fit(X, y)
    assert model.tree_set == 3
    assert model.n_features_ == X.shape[1]
    pred = model.predict(X[:10])
    assert pred.dtype == np.int32 and pred.shape == (10,)

    # Legacy style: hyperparameters passed to fit still work and win.
    model2 = _small().fit(X, y, rounds=2, max_depth=4)
    assert model2.tree_set == 2
    assert model2.get_params()["max_depth"] == 4


def test_same_seed_reproducible_different_seed_differs():
    X, y = _toy()
    a = _small().fit(X, y)
    b = _small().fit(X, y)
    assert torch.equal(a.V, b.V)
    assert torch.equal(a.I, b.I)
    assert torch.equal(a.FST, b.FST)
    assert np.array_equal(a.predict(X), b.predict(X))

    c = _small(seed=8).fit(X, y)
    assert not torch.equal(a.FST, c.FST)


@pytest.mark.parametrize("mutate", [
    lambda X, y: (np.where(X == 4, 5, X).astype(np.int8), y),      # X > 4
    lambda X, y: (np.where(X == 0, -1, X).astype(np.int8), y),     # X < 0
    lambda X, y: (X.astype(np.int16), y),                          # X dtype
    lambda X, y: (X, np.where(np.abs(y) > 0.1, 2.0, y).astype(np.float32)),
    lambda X, y: (X, (y * 10).astype(np.float32)),                 # |y| >= 2
    lambda X, y: (X, y.astype(np.float64)),                        # y dtype
    lambda X, y: (X, y[:-1]),                                      # y length
    lambda X, y: (X[:, 0], y),                                     # X not 2-D
])
def test_fit_rejects_bad_inputs(mutate):
    X, y = _toy()
    X_bad, y_bad = mutate(X.copy(), y.copy())
    with pytest.raises((TypeError, ValueError)):
        _small().fit(X_bad, y_bad)


@pytest.mark.parametrize("kw", [
    dict(nfolds=0), dict(nfolds=256), dict(max_depth=2),
    dict(max_depth=11), dict(rounds=0), dict(lr=0.0), dict(L2=-1.0),
    dict(nfeatsets=0), dict(seed=-1), dict(min_child_weight=-1.0),
])
def test_fit_rejects_bad_hyperparams(kw):
    X, y = _toy()
    with pytest.raises((TypeError, ValueError)):
        _small(**kw).fit(X, y)


def test_era_ids_must_be_sorted_contiguous_blocks():
    X, y = _toy()
    n = X.shape[0]
    rng = np.random.RandomState(0)
    with pytest.raises(ValueError, match="era_ids"):
        _small(rounds=1).fit(X, y, era_ids=rng.randint(0, 4, n).astype(np.int32))
    with pytest.raises(ValueError, match="era_ids"):
        _small(rounds=1).fit(X, y, era_ids=np.zeros(n - 1, dtype=np.int32))
    # Sorted blocks are accepted; labels need not be consecutive.
    era_ids = np.repeat([10, 20, 35, 100], n // 4).astype(np.int32)
    model = _small(rounds=2).fit(X, y, era_ids=era_ids)
    assert model.predict(X[:5]).shape == (5,)


def test_validation_set_must_be_paired_and_matching():
    X, y = _toy()
    with pytest.raises(ValueError):
        _small().fit(X, y, Xv=X)
    with pytest.raises(ValueError):
        _small().fit(X, y, Xv=X[:, :32].copy(), Yv=y)
    model = _small().fit(X, y, Xv=X[:32], Yv=y[:32])
    assert model.val_N == 32


def test_predict_validates_features_and_range():
    X, y = _toy()
    model = _small().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(X[:, :32].copy())
    bad = X.copy()
    bad[0, 0] = 5
    with pytest.raises(ValueError, match=r"\[0, 4\]"):
        model.predict(bad)
    with pytest.raises(RuntimeError, match="not fitted"):
        _small().predict(X)


def test_save_load_roundtrip_and_legacy_file(tmp_path):
    X, y = _toy()
    model = _small(L2=123.0).fit(X, y)
    path = model.save(str(tmp_path / "model"))
    assert path.endswith(".pth")

    # The file must be readable with weights-only unpickling.
    state = torch.load(path, weights_only=True)
    assert state["format_version"] == 1
    assert state["n_features"] == X.shape[1]
    assert state["config"]["L2"] == 123.0

    loaded = PackBoost(device="cpu").load(path)
    assert loaded.n_features_ == X.shape[1]
    assert loaded.get_params()["L2"] == 123.0
    assert np.array_equal(loaded.predict(X), model.predict(X))
    with pytest.raises(ValueError, match="features"):
        loaded.predict(X[:, :32].copy())

    # Legacy (pre-versioning) files still load; F is then unchecked.
    legacy = {k: state[k] for k in
              ("V", "I", "FST", "tree_set", "max_depth", "nfolds",
               "nfeatsets", "device", "feature_name", "comment", "train_N")}
    legacy_path = str(tmp_path / "legacy.pth")
    torch.save(legacy, legacy_path)
    loaded_legacy = PackBoost(device="cpu").load(legacy_path)
    assert np.array_equal(loaded_legacy.predict(X), model.predict(X))

    # A future format version is refused rather than misread.
    future = dict(state, format_version=999)
    future_path = str(tmp_path / "future.pth")
    torch.save(future, future_path)
    with pytest.raises(ValueError, match="format_version"):
        PackBoost(device="cpu").load(future_path)


class _Frame:
    """Minimal pandas/polars stand-in: to_numpy() + columns."""

    def __init__(self, arr, columns):
        self._arr = arr
        self.columns = columns

    def to_numpy(self):
        return self._arr


def test_dataframe_input_and_tail_weight_power(tmp_path):
    X, y = _toy()
    cols = [f"f{i}" for i in range(X.shape[1])]
    model = _small(tail_weight_power=0.5)
    assert model.get_params()["tail_weight_power"] == 0.5
    model.fit(_Frame(X, cols), _Frame(y.reshape(-1, 1), ["y"]))
    assert model.feature_name == cols
    pred = model.predict(_Frame(X[:10], cols))
    assert pred.shape == (10,)
    with pytest.raises(AssertionError, match="columns"):
        model.predict(_Frame(X[:10], cols[::-1]))

    # fit() override wins and is persisted in the saved config.
    model2 = _small().fit(X, y, tail_weight_power=1.0)
    assert model2.get_params()["tail_weight_power"] == 1.0
    path = model2.save(str(tmp_path / "tail"))
    loaded = PackBoost(device="cpu").load(path)
    assert loaded.get_params()["tail_weight_power"] == 1.0
    with pytest.raises(ValueError):
        _small(tail_weight_power=-1.0).fit(X, y)


@pytest.mark.parametrize("max_depth", [9, 10])
@pytest.mark.parametrize("use_des", [False, True])
def test_fit_predict_depth_9_10_cpu(max_depth, use_des, tmp_path):
    # Deep path: uint16 leaf codes, uint64 packed codes, 2^D-1 nodes.
    X, y = _toy(n=1024, f=64)
    era_ids = np.repeat(np.arange(8), 128).astype(np.int32) if use_des else None
    # rounds=10 so predict traverses depth 9 (uint16 leaf codes);
    # nfeatsets=2 keeps the Python cut_des reference tractable.
    model = _small(rounds=10, max_depth=max_depth, nfeatsets=2)
    model.fit(X, y, era_ids=era_ids)
    nodes = (1 << max_depth) - 1
    assert model.V.shape == (10, 2, 2 * nodes)
    assert model.I.shape == (10, 2, nodes)
    pred = model.predict(X)
    assert pred.shape == (1024,) and np.std(pred) > 0
    # Deep nodes are actually written once the tree is full depth.
    assert np.count_nonzero(model.V[-1, :, 2 * (nodes // 2):].numpy()) > 0
    path = model.save(str(tmp_path / f"deep{max_depth}"))
    loaded = PackBoost(device="cpu").load(path)
    assert loaded.max_depth == max_depth
    assert np.array_equal(loaded.predict(X), pred)


def test_prep_vars_packed_dtype_by_depth():
    pack = PackBoost(device="cpu")
    for D, dtype in [(6, torch.uint16), (7, torch.uint32), (8, torch.uint32),
                     (9, torch.uint64), (10, torch.uint64)]:
        L = torch.zeros((2, D - 1, 16),
                        dtype=torch.uint8 if D <= 8 else torch.uint16)
        for d in range(1, D):
            L[:, d - 1] = (1 << d) - 1  # max leaf code at each depth
        LE, _ = pack.prep_vars(L, torch.zeros(16, dtype=torch.int32),
                               torch.zeros(16, dtype=torch.int32))
        assert LE.dtype == dtype, f"D={D}: {LE.dtype} != {dtype}"
        # All-ones fields pack to exactly D*(D-1)/2 low bits set.
        assert int(LE[0, 0]) == (1 << (D * (D - 1) // 2)) - 1
