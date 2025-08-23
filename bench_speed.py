import time
import numpy as np
import pandas as pd
import harmonypy as hm
import sys
import logging

# Configure logging to both file and console
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('benchmark_results.log'),
        logging.StreamHandler()
    ]
)

# Remove harmonypy's existing handlers to avoid duplicates
harmony_logger = logging.getLogger('harmonypy')
harmony_logger.handlers = []
harmony_logger.propagate = True  # Let it use our root handlers

logger = logging.getLogger(__name__)

# Load original data
meta_orig = pd.read_csv("data/pbmc_3500_meta.tsv.gz", sep="\t")
pcs_orig  = pd.read_csv("data/pbmc_3500_pcs.tsv.gz", sep="\t").to_numpy()

# Get n_reps from command line or default to 2
n_reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2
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

logger.info(f"Dataset size: {pcs.shape[0]} cells x {pcs.shape[1]} PCs")
logger.info(f"Donors: {meta['donor'].unique()}")

def run(tag, **kw):
    logger.info(f"Starting {tag.strip()} run...")
    t0 = time.time()
    ho = hm.run_harmony(pcs, meta, ['donor'],
                        max_iter_harmony=10, max_iter_kmeans=20,
                        nclust=150,  # More clusters for intensive computation
                        random_state=0, verbose=True, **kw)  # Turn off verbose for cleaner logs
    dt = time.time() - t0
    logger.info(f"{tag}: {dt:.2f}s  Z_corr.shape={ho.Z_corr.shape}")
    return ho, dt  # Return time for speedup calculation

# GPU initialization run (not timed) - ensures CUDA context, JIT compilation, and GPU boost
try:
    logger.info("Initializing GPU (warm-up run, not included in benchmark)...")
    ho_warm, warmup_time = run("GPU init", use_cupy=True, dtype="float32")
    logger.info(f"GPU initialization complete ({warmup_time:.2f}s) - starting actual benchmark")
except Exception as e:
    logger.warning(f"GPU initialization skipped: {e}")

# Run actual benchmarks
logger.info("="*60)
logger.info("Starting benchmark comparison...")
ho_cpu, cpu_time = run(" CPU ", use_cupy=False)
ho_gpu, gpu_time = run(" GPU ", use_cupy=True, dtype="float32")

# Calculate and log speedup
speedup = cpu_time / gpu_time
logger.info(f"🚀 GPU Speedup: {speedup:.2f}x faster than CPU")
logger.info(f"Absolute times - CPU: {cpu_time:.2f}s, GPU: {gpu_time:.2f}s")
logger.info(f"Time saved: {cpu_time - gpu_time:.2f}s")