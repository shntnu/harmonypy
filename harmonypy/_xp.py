# harmonypy/_xp.py
import numpy as _np
try:
    import cupy as _cp
except Exception:
    _cp = None

def get_xp(use_cupy: bool):
    """Return the array module to use (numpy or cupy)."""
    if use_cupy and (_cp is not None):
        return _cp
    return _np

def is_cupy(xp):
    return (getattr(xp, "__name__", "") == "cupy")

def asnumpy(x):
    """Safely bring arrays back to host when xp is cupy; no-op for numpy."""
    try:
        import cupy as cp  # noqa: F401
        import numpy as np
        if isinstance(x, cp.ndarray):
            return cp.asnumpy(x)
    except Exception:
        pass
    return x