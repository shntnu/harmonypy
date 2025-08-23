import pytest
import numpy as np
import pandas as pd
import harmonypy as hm

cupy_ok = True
try:
    import cupy as cp  # noqa: F401
except Exception:
    cupy_ok = False

@pytest.mark.skipif(not cupy_ok, reason="CuPy not available")
def test_gpu_matches_cpu():
    meta = pd.read_csv("data/pbmc_3500_meta.tsv.gz", sep="\t")
    pcs  = pd.read_csv("data/pbmc_3500_pcs.tsv.gz", sep="\t").to_numpy()

    # keep iterations modest for CI time; seed fixed
    # Use block_size=1.0 to disable shuffling for deterministic comparison
    kw = dict(max_iter_harmony=5, max_iter_kmeans=10, random_state=0, block_size=1.0)

    # Use same dtype for both to ensure numerical consistency
    ho_cpu = hm.run_harmony(pcs, meta, ['donor'], use_cupy=False, dtype="float64", **kw)
    ho_gpu = hm.run_harmony(pcs, meta, ['donor'], use_cupy=True, dtype="float64", **kw)

    # bring both to numpy and compare
    A = np.asarray(ho_cpu.Z_corr)
    B = np.asarray(ho_gpu.Z_corr)

    # Numerical paths differ a bit; tight but realistic tolerances:
    np.testing.assert_allclose(A, B, rtol=1e-6, atol=1e-6)

    # (optional) per-PC correlation ≥ 0.999
    # import scipy.stats as st
    # cors = [st.pearsonr(A[:,i], B[:,i])[0] for i in range(A.shape[1])]
    # assert np.min(cors) >= 0.999