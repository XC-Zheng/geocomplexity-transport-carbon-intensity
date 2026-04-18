"""
geocomplexity_decomposition.py

Python translation of the geocomplexity decomposition workflow used in the manuscript.

What this script does
---------------------
1. Reads a point shapefile (or another vector file readable by GeoPandas).
2. Keeps a user-defined set of variables for geocomplexity calculation.
3. Reprojects the data to EPSG:3395.
4. Builds a binary K-nearest-neighbor spatial weights matrix (k = 12).
5. Computes geocomplexity decomposition for each selected variable:
   - part 1 (focal-neighbor component)
   - part 2 (neighborhood component)
   - total raw geocomplexity
   - normalized part 1, part 2, and total geocomplexity
6. Exports the combined attribute table to CSV.

Notes
-----
- This script follows the custom decomposition logic used in the R workflow.
- The original R script used geocomplexity::geocd_vector() to compute total GC and then
  compared it with a rebuilt GC from the two components. Here, the total GC is computed
  directly from the same decomposition logic for full transparency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import KNN


# =========================================================
# User settings
# =========================================================

# Update this path before running the script
SHAPEFILE_PATH = Path("/path/to/Study_area_mainarea_point_data_filtered.shp")

# Output CSV path
OUTPUT_CSV = Path("study_area_with_selected_gc_total_and_parts_knn_k12_decomposed.csv")

# Variables used in geocomplexity calculation
GC_VARS = [
    "Bus_num",
    "Area__km2_",
    "RD_MEAN",
    "wsf_MEAN",
    "light_MEAN",
    "GDP_growth",
    "urban_pop_",
    "secondary",
    "primary_in",
    "transporta",
    "shannon_in",
]

# Variables retained in the final output, but NOT used in geocomplexity calculation
KEEP_VARS = [
    "区划码",
    "city_code",
    "city_cn",
    "ID",
    "ratio",
    "perimeter",
    "ID_1",
]

# Spatial weights settings
K_NEIGHBORS = 12
PROJECTED_CRS = 3395


# =========================================================
# Helper functions
# =========================================================

def standardize_vector(x: np.ndarray) -> np.ndarray:
    """Z-score standardization with NaN support."""
    x = np.asarray(x, dtype=float)
    mask = ~np.isnan(x)
    out = np.full_like(x, np.nan, dtype=float)

    if mask.sum() == 0:
        return out

    vals = x[mask]
    std = vals.std(ddof=1)
    if np.isclose(std, 0):
        out[mask] = 0.0
    else:
        out[mask] = (vals - vals.mean()) / std
    return out


def normalize_vector(x: np.ndarray, left: float = 0.0, right: float = 1.0) -> np.ndarray:
    """Min-max normalization with NaN support."""
    x = np.asarray(x, dtype=float)
    mask = ~np.isnan(x)
    out = np.full_like(x, np.nan, dtype=float)

    if mask.sum() == 0:
        return out

    vals = x[mask]
    xmin = vals.min()
    xmax = vals.max()

    if np.isclose(xmin, xmax):
        out[mask] = left
    else:
        out[mask] = left + (vals - xmin) * (right - left) / (xmax - xmin)
    return out


def safe_normalize(x: np.ndarray) -> np.ndarray:
    """
    Safe wrapper around min-max normalization.

    Rules:
    - all missing -> all missing
    - constant non-missing vector -> all zeros
    - otherwise -> min-max normalize to [0, 1]
    """
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return np.full_like(x, np.nan, dtype=float)

    valid = x[~np.isnan(x)]
    if np.unique(valid).size == 1:
        return np.zeros_like(x, dtype=float)

    return normalize_vector(x, 0.0, 1.0)


def build_knn_binary_weight_matrix(gdf: gpd.GeoDataFrame, k: int = 12) -> np.ndarray:
    """
    Build a binary K-nearest-neighbor spatial weight matrix.

    The original R workflow used sdsfun::spdep_contiguity_swm(..., k = 12, style = "B").
    According to the package documentation, setting k > 0 switches the function to a
    K-nearest-neighbor weights matrix. Therefore, this Python translation uses a binary
    KNN matrix for consistency.
    """
    centroids = gdf.geometry.centroid
    coords = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])

    w = KNN.from_array(coords, k=k)
    n = len(gdf)
    wt = np.zeros((n, n), dtype=float)

    for i, neighbors in w.neighbors.items():
        wt[i, neighbors] = 1.0

    np.fill_diagonal(wt, 0.0)
    return wt


def calc_gc_moran_parts_one(x: np.ndarray, wt: np.ndarray) -> pd.DataFrame:
    """
    Decompose one variable into two geocomplexity components.

    This follows the custom logic used in the R script:
    - part1_raw : focal-neighbor component
    - part2_raw : neighborhood component
    - gc_raw    : total raw geocomplexity = part1_raw + part2_raw
    - normalized versions of each component and total
    """
    z = standardize_vector(x)
    n = len(z)

    part1_raw = np.full(n, np.nan, dtype=float)
    part2_raw = np.full(n, np.nan, dtype=float)
    gc_raw = np.full(n, np.nan, dtype=float)

    for i in range(n):
        j = np.where(wt[i, :] != 0)[0]
        m = len(j)
        if m == 0:
            continue

        zi = z[i]
        zj = z[j]

        # Part 1: focal-neighbor component
        localf = -(1.0 / m) * zi * np.nansum(wt[i, j] * zj)

        # Part 2: neighborhood component
        surround_sum = 0.0
        for idx_j, jj in enumerate(j):
            k_all = np.where(wt[jj, :] != 0)[0]
            k_shared = np.intersect1d(j, k_all)

            if len(k_shared) > 0:
                surroundv = np.nanmean(wt[i, k_shared] * wt[jj, k_shared] * z[k_shared])
                if not np.isnan(surroundv):
                    surround_sum += zj[idx_j] * surroundv

        surroundf = -(1.0 / m) * surround_sum

        part1_raw[i] = localf
        part2_raw[i] = surroundf
        gc_raw[i] = localf + surroundf

    part1_norm = safe_normalize(part1_raw)
    part2_norm = safe_normalize(part2_raw)
    gc_norm_rebuilt = safe_normalize(gc_raw)

    return pd.DataFrame(
        {
            "part1_raw": part1_raw,
            "part2_raw": part2_raw,
            "gc_raw": gc_raw,
            "part1_norm": part1_norm,
            "part2_norm": part2_norm,
            "gc_norm_rebuilt": gc_norm_rebuilt,
        }
    )


# =========================================================
# Main workflow
# =========================================================

def main() -> None:
    # -----------------------------------------------------
    # 1. Read data
    # -----------------------------------------------------
    gdf = gpd.read_file(SHAPEFILE_PATH)

    # -----------------------------------------------------
    # 2. Check required columns
    # -----------------------------------------------------
    missing_gc_vars = sorted(set(GC_VARS) - set(gdf.columns))
    if missing_gc_vars:
        raise ValueError(
            "The following GC variables are missing from the shapefile: "
            + ", ".join(missing_gc_vars)
        )

    missing_keep_vars = sorted(set(KEEP_VARS) - set(gdf.columns))
    if missing_keep_vars:
        raise ValueError(
            "The following keep variables are missing from the shapefile: "
            + ", ".join(missing_keep_vars)
        )

    # -----------------------------------------------------
    # 3. Separate keep variables (not used in GC calculation)
    # -----------------------------------------------------
    keep_df = gdf[KEEP_VARS].copy()

    # -----------------------------------------------------
    # 4. Keep only GC variables + geometry for projection and weights
    # -----------------------------------------------------
    gdf_gc = gdf[GC_VARS + [gdf.geometry.name]].copy()

    # -----------------------------------------------------
    # 5. Reproject
    # -----------------------------------------------------
    gdf_gc = gdf_gc.to_crs(PROJECTED_CRS)

    # -----------------------------------------------------
    # 6. Build spatial weight matrix (binary KNN)
    # -----------------------------------------------------
    wt = build_knn_binary_weight_matrix(gdf_gc, k=K_NEIGHBORS)

    # -----------------------------------------------------
    # 7. Extract attribute table used for GC calculation
    # -----------------------------------------------------
    attr_df = pd.DataFrame(gdf_gc.drop(columns=gdf_gc.geometry.name))
    var_names = list(attr_df.columns)

    # -----------------------------------------------------
    # 8. Compute total GC and decomposed components for each variable
    # -----------------------------------------------------
    all_parts = []
    total_gc_cols = {}

    for var in var_names:
        parts = calc_gc_moran_parts_one(attr_df[var].to_numpy(dtype=float), wt)

        # Rename columns for this variable
        parts = parts.rename(
            columns={
                "part1_raw": f"GC_part1_raw_{var}",
                "part2_raw": f"GC_part2_raw_{var}",
                "gc_raw": f"GC_raw_{var}",
                "part1_norm": f"GC_part1_norm_{var}",
                "part2_norm": f"GC_part2_norm_{var}",
                "gc_norm_rebuilt": f"GC_norm_rebuilt_{var}",
            }
        )

        # Also expose a "package-like" total GC column for convenience
        total_gc_cols[f"GC_{var}"] = parts[f"GC_norm_rebuilt_{var}"]
        all_parts.append(parts)

    gc_total_df = pd.DataFrame(total_gc_cols)
    parts_df = pd.concat(all_parts, axis=1)

    # -----------------------------------------------------
    # 9. Merge final result table
    # -----------------------------------------------------
    result_df = pd.concat(
        [
            keep_df.reset_index(drop=True),
            attr_df.reset_index(drop=True),
            gc_total_df.reset_index(drop=True),
            parts_df.reset_index(drop=True),
        ],
        axis=1,
    )

    # -----------------------------------------------------
    # 10. Export CSV
    # -----------------------------------------------------
    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    print(f"Selected GC total + parts results saved to: {OUTPUT_CSV}")

    # -----------------------------------------------------
    # 11. Optional check for one variable
    # -----------------------------------------------------
    if "RD_MEAN" in var_names:
        corr = np.corrcoef(
            result_df["GC_RD_MEAN"].to_numpy(dtype=float),
            result_df["GC_norm_rebuilt_RD_MEAN"].to_numpy(dtype=float),
        )[0, 1]
        print("\nCheck correlation between total GC and rebuilt GC for RD_MEAN:")
        print(corr)


if __name__ == "__main__":
    main()
