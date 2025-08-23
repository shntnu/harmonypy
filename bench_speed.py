import time
import numpy as np
import pandas as pd
import harmonypy as hm

# Load original data
meta_orig = pd.read_csv("data/pbmc_3500_meta.tsv.gz", sep="\t")
pcs_orig  = pd.read_csv("data/pbmc_3500_pcs.tsv.gz", sep="\t").to_numpy()

# Replicate data with noise to create larger dataset
n_reps = 10
pcs_list = []
meta_list = []

np.random.seed(42)  # For reproducibility
for i in range(n_reps):
    # Add small random noise to PCs to make each replicate slightly different
    noise = np.random.randn(*pcs_orig.shape) * 0.1  # 10% noise level
    pcs_list.append(pcs_orig + noise)

    # Keep the same donor labels - this maintains the batch correction task
    meta_list.append(meta_orig.copy())

pcs = np.vstack(pcs_list)  # 35,000 cells
meta = pd.concat(meta_list, ignore_index=True)

print(f"Dataset size: {pcs.shape[0]} cells x {pcs.shape[1]} PCs")
print(f"Donors: {meta['donor'].unique()}")

def run(tag, **kw):
    t0 = time.time()
    ho = hm.run_harmony(pcs, meta, ['donor'],
                        max_iter_harmony=10, max_iter_kmeans=20,
                        nclust=150,  # More clusters for intensive computation
                        random_state=0, **kw)
    dt = time.time() - t0
    print(f"{tag:>6}: {dt:.2f}s  Z_corr.shape={ho.Z_corr.shape}")
    return ho

# Warm-up GPU once (optional but avoids JIT cost in timing)
try:
    ho_warm = run("warmG", use_cupy=True, dtype="float32")
except Exception as e:
    print("GPU warm-up skipped:", e)

ho_cpu = run(" CPU ", use_cupy=False)
ho_gpu = run(" GPU ", use_cupy=True, dtype="float32")