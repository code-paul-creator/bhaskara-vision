"""
Preprocessing: cloud masking (already applied at GEE export time via
CLOUDY_PIXEL_PERCENTAGE filter), speckle filtering for SAR, and
computation of derived indices used downstream by the classification
and stress models.

Input: raw GeoTIFFs exported from data_ingestion/fetch_sentinel_data.py
Output: cleaned, index-enriched rasters ready for modeling.
"""

import numpy as np
import rasterio
from scipy.ndimage import median_filter


def load_raster(path: str) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read()
        profile = src.profile
    return arr, profile


def speckle_filter_sar(sar_array: np.ndarray, size: int = 5) -> np.ndarray:
    """
    Lee-style speckle reduction using a median filter as a fast,
    dependency-light approximation. Applied per-band (VV, VH).
    """
    filtered = np.empty_like(sar_array)
    for band in range(sar_array.shape[0]):
        filtered[band] = median_filter(sar_array[band], size=size)
    return filtered


def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Normalized Difference Vegetation Index -- vegetation vigor."""
    return np.divide(
        (nir - red), (nir + red),
        out=np.zeros_like(nir, dtype=float),
        where=(nir + red) != 0,
    )


def compute_ndmi(nir: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """Normalized Difference Moisture Index -- canopy/vegetation moisture."""
    return np.divide(
        (nir - swir), (nir + swir),
        out=np.zeros_like(nir, dtype=float),
        where=(nir + swir) != 0,
    )


def compute_sar_moisture_proxy(vv: np.ndarray, vh: np.ndarray) -> np.ndarray:
    """
    VH/VV ratio -- higher values often correlate with higher soil/canopy
    moisture content, since VH backscatter is more sensitive to volume
    scattering from moist vegetation and wet soil.
    """
    return np.divide(vh, vv, out=np.zeros_like(vv, dtype=float), where=vv != 0)


def fuse_stress_index(ndmi: np.ndarray, sar_moisture: np.ndarray,
                       ndmi_weight: float = 0.6, sar_weight: float = 0.4) -> np.ndarray:
    """
    Combine optical (NDMI) and radar (VH/VV) moisture signals into a
    single 0-1 stress index, where 1 = severe stress (low moisture),
    0 = no stress. Both inputs are min-max normalized before fusion so
    they're on a comparable scale.
    """
    def normalize(x):
        x_min, x_max = np.nanpercentile(x, 2), np.nanpercentile(x, 98)
        return np.clip((x - x_min) / (x_max - x_min + 1e-9), 0, 1)

    ndmi_norm = normalize(ndmi)
    sar_norm = normalize(sar_moisture)

    moisture_score = ndmi_weight * ndmi_norm + sar_weight * sar_norm
    stress_index = 1 - moisture_score  # invert: low moisture -> high stress
    return np.clip(stress_index, 0, 1)


def stress_to_category(stress_index: np.ndarray) -> np.ndarray:
    """Bucket continuous stress index into 5 categories matching the
    dashboard legend: No/Low/Moderate/High/Severe stress (0-4)."""
    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    return np.digitize(stress_index, bins) - 1


if __name__ == "__main__":
    print("Preprocessing module loaded. Import functions into your pipeline "
          "or notebook -- see docstrings for usage.")
