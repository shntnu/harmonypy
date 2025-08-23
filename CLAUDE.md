# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Development Environment

This project uses [pixi](https://pixi.sh/) for environment management. All development commands should be run using `pixi run`.

### Building and Testing

```bash
# Run tests (default environment)
pixi run -e test pytest

# Run tests with GPU support (Linux only)
pixi run -e test-gpu pytest

# Run specific test file
pixi run -e test pytest tests/test_harmony.py

# Run specific test function
pixi run -e test pytest tests/test_harmony.py::test_harmony

# Check GPU availability (if using GPU environment)
pixi run -e gpu cuda-smoke
```

### Benchmarking

```bash
# Run benchmarks with different batch counts
pixi run bench2   # 2 batches
pixi run bench10  # 10 batches  
pixi run bench50  # 50 batches
```

### Linting

```bash
# Run flake8 linter
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
```

### Building for Distribution

```bash
# Install pixi dependencies
pixi install

# Build distribution files using hatch
hatch build
```

## Architecture

### Core Components

The harmonypy package implements the Harmony algorithm for integrating high-dimensional datasets. The main architecture consists of:

1. **harmonypy/harmony.py**: Core Harmony algorithm implementation
   - `Harmony` class: Main algorithm implementation with clustering and correction methods
   - `run_harmony()`: High-level function wrapper for easy usage
   - Supports both CPU (NumPy) and GPU (CuPy) backends

2. **harmonypy/_xp.py**: Backend abstraction layer
   - Provides seamless switching between NumPy and CuPy
   - `get_xp()`: Returns appropriate array module based on configuration
   - `asnumpy()`: Safely converts CuPy arrays back to NumPy

3. **harmonypy/lisi.py**: Local Inverse Simpson's Index (LISI) implementation
   - `compute_lisi()`: Calculates integration metrics
   - Used for evaluating the quality of data integration

### Key Design Patterns

- **Backend Abstraction**: The code uses a flexible backend system (`_xp.py`) that allows switching between NumPy (CPU) and CuPy (GPU) computation without changing the algorithm logic.

- **Matrix Operations**: The core algorithm heavily relies on matrix operations for efficiency. The Harmony class maintains several matrices:
  - `Z_orig`: Original data matrix (PCs)
  - `Z_corr`: Corrected/harmonized data
  - `R`: Soft cluster assignments
  - `Phi`: Design matrix for batch variables

- **Iterative Optimization**: The algorithm iterates between:
  1. Clustering cells (K-means or user-defined)
  2. Computing correction factors per cluster and batch
  3. Applying corrections to remove batch effects

### GPU Acceleration

When `use_cupy=True` is passed to `run_harmony()`:
- All matrix operations are performed on GPU using CuPy
- Data is transferred to GPU at the start and brought back at the end
- Significant speedup for large datasets (>10,000 cells)

### Testing Structure

- **tests/test_harmony.py**: Core algorithm tests
- **tests/test_lisi.py**: LISI metric tests  
- **tests/test_gpu_equiv.py**: GPU/CPU equivalence tests (requires GPU environment)

Tests use pre-computed reference data in `data/` directory to ensure consistency.