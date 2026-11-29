
import numpy as np

def validate_cube(cube: np.ndarray) -> dict:
    """Validate a hyperspectral cube and return basic quality information."""

    if not isinstance(cube, np.ndarray):
        raise TypeError("Input must be a NumPy array.")

    if cube.ndim != 3:
        raise ValueError("Expected cube with shape [H, W, B].")

    if any(size == 0 for size in cube.shape):
        raise ValueError("Cube dimensions cannot be empty.")

    if not np.all(np.isfinite(cube)):
        raise ValueError("Cube contains NaN or infinite values.")

    return {
        "is_valid": True,
        "height": int(cube.shape[0]),
        "width": int(cube.shape[1]),
        "band_count": int(cube.shape[2]),
        "total_values": int(cube.size),
        "data_type": str(cube.dtype),
    }

def normalize_cube(cube: np.ndarray) -> np.ndarray:
    """Normalize hyperspectral reflectance values to [0, 1]."""

    if cube.ndim != 3:
        raise ValueError("Expected cube with shape [H, W, B].")

    if not np.all(np.isfinite(cube)):
        raise ValueError("Cube contains NaN or infinite values.")

    min_value = np.min(cube)
    max_value = np.max(cube)

    if max_value == min_value:
        return np.zeros_like(cube, dtype=np.float32)

    normalized = (cube - min_value) / (max_value - min_value)

    return normalized.astype(np.float32)


def standardize_bands(cube: np.ndarray) -> np.ndarray:
    """Standardize each spectral band independently."""

    if cube.ndim != 3:
        raise ValueError("Expected cube with shape [H, W, B].")

    if not np.all(np.isfinite(cube)):
        raise ValueError("Cube contains NaN or infinite values.")

    cube_float = cube.astype(np.float64)
    mean = np.mean(cube_float, axis=(0, 1), keepdims=True)
    std = np.std(cube_float, axis=(0, 1), keepdims=True)

    std = np.where(std < 1e-8, 1.0, std)

    standardized = (cube_float - mean) / std
    standardized -= np.mean(
        standardized,
        axis=(0, 1),
        keepdims=True,
    )

    return standardized.astype(np.float32)

def get_spectral_summary(cube: np.ndarray) -> dict:
    """Generate summary information for finite spectral data."""

    if cube.ndim != 3:
        raise ValueError("Expected cube with shape [H, W, B].")

    if not np.all(np.isfinite(cube)):
        raise ValueError("Cube contains NaN or infinite values.")

    return {
        "shape": list(cube.shape),
        "band_count": int(cube.shape[2]),
        "mean": float(np.mean(cube)),
        "std": float(np.std(cube)),
        "min": float(np.min(cube)),
        "max": float(np.max(cube)),
    }

