![PackBoost logo](docs/assets/packboost.png)

**PackBoost** is a high-performance, GPU-accelerated gradient boosting library built with **PyTorch + CUDA** and a **sklearn-like API**. It implements a clean-room version of Murky’s **ExtraFastBooster (EFB)** dataflow (bit-packing, feature sampling, warp-level ops) and integrates **Directional Era Splitting (DES)** (by Timothy DeLise) for era-aware modeling.

* **Extreme speed.** 300–380+ trees/sec at `max_depth=7`, `nfolds=8` on Numerai v5.0 (≈2.7M rows) on an A100.
* **Massive parallelism.** Train up to **32 trees in parallel** via `nfolds`.
* **Era-aware training.** **DES** integrates naturally for time-series / era-stratified data.
* **Strict parity.** CUDA kernels are tested against a vectorized PyTorch CPU reference.
* **Real results.** ~**2.0 Sharpe** on Numerai v5.0 validation with a walk-forward procedure.

> 📒 Results & profiling notebooks
> • Numerai Walkforward Validation results: [https://colab.research.google.com/drive/18X3Psh5ewhSej28QMMSllT6yqmENrO?usp=sharing](https://colab.research.google.com/drive/18X3Psh5ewhSej28QMMSllT6yqmENrO?usp=sharing)
> • Kernel profiling: [https://colab.research.google.com/drive/1MuRymjblt3gDnwydIwfNne34CvF9sgEL?usp=sharing](https://colab.research.google.com/drive/1MuRymjblt3gDnwydIwfNne34CvF9sgEL?usp=sharing)

---

## Installation

**Requirements**

* Python ≥ 3.11
* **PyTorch** with CUDA (tested on 2.x)
* **CUDA toolkit** matching your driver (tested on 12.x)
* **ninja** (recommended for faster builds)
* NVIDIA GPU (A100 tuned; others work but perf varies)
* Windows specific requirements
  * Visual Studio C++ Build Tools (configured by default with default c++ 2022 build tools path)
  * Other versions need to initialize VCVARS64_BAT_FILEPATH with the filepath to vcvars64.bat
    * e.g. `VCVARS64_BAT_FILEPATH="C:\Program Files\Microsoft Visual Studio\{20XX}\BuildTools\VC\Auxiliary\Build\vcvars64.bat"` or `"C:\Program Files (x86)\Microsoft Visual Studio\{20XX}\BuildTools\VC\Auxiliary\Build\vcvars64.bat"`

```bash
# 1) Create a fresh env
python -m venv .venv
source .venv/bin/activate

# 2) Install deps (pin your torch/cuda as needed)
pip install --upgrade pip
pip install git+https://github.com/jmnum/PackBoost.git@rebuilding-v1
pip install torch --index-url https://download.pytorch.org/whl/cu126 

```

**Notes**

* If you need to set CUDA archs:
  `export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"` (adjust for your GPU).
* The C++/CUDA extension is JIT-compiled on first CUDA use (importing
  `packboost.core` alone does not build anything, so CPU-only use works
  without a CUDA toolkit).

---

## Quickstart (tiny, GPU; CPU fallback works but is much slower)

PackBoost expects **int8 binned features** in the range **0–4** (5 bins) and
**float32 targets with |y| < 2** (targets are stored as Q30 fixed-point).
Use your own quantizer or a helper. Hyperparameters go to the constructor
(sklearn convention: `get_params`/`clone` work); `fit` also accepts them as
overrides.

```python
import numpy as np
from packboost.core import PackBoost

# Small toy data for a fast first run.
# Note: 4*F must be >= 32*nfeatsets (feature sampling without replacement).
N_train, N_test, F = 10_000, 1_000, 1_000
rng = np.random.RandomState(0)
X_train = rng.randint(0, 5, (N_train, F), dtype=np.int8)   # 5 bins (0-4)
y_train = (rng.randn(N_train) * 0.3).astype(np.float32)    # |y| < 2 required
X_test  = rng.randint(0, 5, (N_test,  F), dtype=np.int8)

# Optional era IDs for DES: must be sorted so each era is one contiguous
# block of rows (labels need not be consecutive integers).
era_ids = np.repeat(np.arange(50), N_train // 50).astype(np.int32)

model = PackBoost(
    device='cuda',     # falls back to CPU if CUDA not available
    max_depth=7,       # supported range: 3..10
    nfolds=32,         # number of parallel trees
    rounds=200,
    lr=0.07,
    L2=1e5,
    seed=42,           # fully determines both feature schedules
)

model.fit(X_train, y_train, era_ids=era_ids)  # era_ids=None disables DES

pred_q30 = model.predict(X_test)                # int32 in Q30 fixed-point
pred = pred_q30.astype(np.float64) / (1 << 30)  # convert to float
print(pred[:5])

model.save("packboost_model")                   # writes packboost_model.pth
model2 = PackBoost(device='cuda').load("packboost_model.pth")
```

---

## API

### `PackBoost.fit(...)`

```python
PackBoost(device='cuda', comment='', nfolds=8, rounds=10_000, max_depth=7,
          lr=0.07, L2=100_000.0, min_child_weight=20.0, min_split_gain=0.0,
          nfeatsets=32, qgrad_bits=12, seed=42)

def fit(self, X, y, Xv=None, Yv=None, callbacks=None, feature_name=None,
        era_ids=None, **hyperparameter_overrides) -> "PackBoost"
# Any constructor hyperparameter may also be passed to fit(); it then
# overrides (and updates) the constructor value.
```

**Required**

* `X`: `np.int8` array of shape `[N, F]`, **binned features in [0, 4]**.
* `y`: `np.float32` array of shape `[N]`, targets with **|y| < 2** (converted internally to Q30 `int32`; larger values would wrap).

**Optional / defaults**

* `Xv`, `Yv`: validation features/targets (`int8`/`float32`). Enables online validation updates.
* `nfolds`: **number of parallel trees built each round** (e.g., 8, 16, 32; range 1–255).
* `rounds`: boosting rounds (iterations).
* `max_depth`: tree depth `D` (supported range 3–10; depths 9–10 use separate deep histogram kernels, see `packboost/cuda/depth10.cu`).
* `callbacks`: list of callables `cb(booster)` run at the end of each round.
* `lr`: learning rate (distributed as `lr / nfolds` internally).
* `L2`: L2 regularization applied in cut selection.
* `nfeatsets`: **feature-set multiplicity per round**; controls how many independent 32-lane bit-schedules you sample (`et_sample_1b`). Shapes: XS is `[nfeatsets, 32*M]`.
* `qgrad_bits`: gradient quantization bits (currently fixed at 12).
* `seed`: RNG for both schedules (numpy feature schedule and torch fold schedule); same seed + same data + same device ⇒ identical model.
* `era_ids`: integer array of length `N`, **sorted non-decreasing** so each era is one contiguous block of rows (labels need not be consecutive). When provided, **DES** path is used (era boundaries are inferred; single-era if omitted). Unsorted era_ids are rejected.

**Returns**: the fitted `PackBoost` instance.

**Constraints & behavior**

* **Inputs are validated** (same for `Xv`, `Yv`): dtypes `int8`/`float32`, shapes, `X` values in [0, 4], finite `y` with |y| < 2, hyperparameter ranges, sorted `era_ids`. Violations raise `TypeError`/`ValueError` before any compute.
* Bit-packing requires `4*F < 2**16` (schedule dtype is `uint16`).
* Device selection: if `device='cuda'` but CUDA is unavailable, training falls back to CPU.
* **DES** uses computed `era_ends`; non-DES path treats the dataset as a single era.
* Predictions are maintained in **Q30** fixed-point (`int32`). Convert via `pred / (1<<30)`.

**Example with validation + callback**

```python
class LoggingCallback:
    def __init__(self, every=500): self.every = every
    def __call__(self, booster):
        t = booster.tree_set
        if t % self.every == 0:
            # Example: compute a simple running metric on validation if present
            if hasattr(booster, "Pv_") and hasattr(booster, "Yv"):
                pv = booster.Pv_.detach().cpu().numpy().astype(np.float64) / (1 << 30)
                yv = booster.Yv.detach().cpu().numpy()
                print(f"[round {t}] val_mean={pv.mean():.6f}")

model = PackBoost(device='cuda', nfolds=32, rounds=2000, max_depth=7,
                  lr=0.07, L2=1e5, nfeatsets=32)
model.fit(X_train, y_train, Xv=X_val, Yv=y_val,
          era_ids=era_ids, callbacks=[LoggingCallback(every=250)])
```

### `PackBoost.predict(X) -> np.ndarray[int32]`

* Input `X`: `np.int8` (or torch int8) in `[0,4]`, shape `[N, F]` with the same `F` as training (checked).
* Returns: `int32` Q30 predictions; convert with `/ (1<<30)`.

---

## Benchmarks

**Hardware/Software:** NVIDIA A100 (80GB), CUDA 12.x, PyTorch 2.x, Ubuntu 22.04
**Dataset:** Numerai v5.0 training (≈2.7M rows), `K=8`, `max_depth=7`
**Method:** Per-kernel averages across rounds; see profiling notebook for exact repro.

| Kernel / Stage        | PackBoost (C++/PyTorch) |   EFB (Numba) |  Speedup (EFB ÷ PB) |
| --------------------- | ----------------------: | ------------: | ------------------: |
| `prep_vars`           |                2.214 ms |      1.500 ms | 0.68× *(PB slower)* |
| `repack`              |                0.736 ms |      3.212 ms |           **4.36×** |
| `et_sample_1b`        |                0.619 ms |      1.139 ms |           **1.84×** |
| `H`                   |               15.623 ms |     18.370 ms |           **1.18×** |
| `H0`                  |                1.360 ms |      2.688 ms |           **1.98×** |
| `cut`                 |                0.009 ms |      0.089 ms |           **9.89×** |
| `advance_and_predict` |                0.405 ms |      0.619 ms |           **1.53×** |
| **Total / round**     |           **20.965 ms** | **27.617 ms** |           **1.32×** |

**Estimated Trees per Second (TPS)**

* **PackBoost:** **381.6** trees/s *(K=8, 20.97 ms/round)*
* **ExtraFastBooster:** **289.7** trees/s *(K=8, 27.62 ms/round)*

> These numbers come from the attached profiling run and the linked notebook; expect variation across hardware/toolchain.

---

## Current Limitations & Roadmap

* **Feature bins:** encoding path assumes **5 bins (0–4)**. Roadmap: up to **127 bins**.
* **GPU tuning:** kernels tuned on **A100**; performance on other GPUs may vary.
* **Gradient quantization:** `qgrad_bits=12` fixed for now; parameterization planned.
* **Max depth:** supported up to **10** (depths 9–10 run on separate kernels that avoid node-proportional shared memory; the depth ≤ 8 path is unchanged).

---

## Testing

```bash
pip install pytest
pytest -q tests/test_cpu_convention.py tests/test_cpu_api.py  # CPU only
pytest -q tests/test_cuda_kernels.py  # requires CUDA
# Parity tests compare CUDA kernels vs the vectorized CPU reference.
```

---

## Troubleshooting

* **Build fails on first import** → ensure CUDA toolkit matches driver; install `ninja`.
* **Wrong CUDA arch** → set `TORCH_CUDA_ARCH_LIST` (e.g., `8.0;8.6;8.9`).
* **Shape/index errors** → feature count and bin count must match the model’s training config.

---

## References & Acknowledgements

* Murky, **“200 trees per second with CUDA (ExtraFastBooster)”**
  [https://forum.numer.ai/t/200-trees-per-second-with-cuda/7823](https://forum.numer.ai/t/200-trees-per-second-with-cuda/7823)
* Timothy DeLise, **“Directional Era Splitting (DES)”**
  [https://www.sciencedirect.com/science/article/abs/pii/S0957417425033020](https://www.sciencedirect.com/science/article/abs/pii/S0957417425033020)

Thanks to Murky for the core EFB concepts and to Timothy DeLise for DES. PackBoost is a clean-room implementation inspired by those ideas.

---

## License

**GPLv3** — see `LICENSE`.