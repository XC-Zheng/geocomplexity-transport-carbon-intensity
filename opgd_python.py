"""
opgd_python.py

Main functions
--------------
1. Search for the optimal discretization scheme for each continuous explanatory variable
   by maximizing the GeoDetector Factor Detector q-statistic.
2. Run the Factor Detector.
3. Run the Interaction Detector.
4. Optionally compute permutation-based p-values.

Notes
-----
- This script is intended as an open and readable implementation of the OPGD logic.
- It is not an official port of any R package.
- Missing values are dropped pairwise for each calculation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =========================================================
# Basic utilities
# =========================================================

def _dropna_pair(y: pd.Series, x: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Drop rows where either y or x is missing."""
    df = pd.concat([y, x], axis=1).dropna()
    return df.iloc[:, 0], df.iloc[:, 1]


def q_statistic(y: pd.Series, strata: pd.Series) -> float:
    """
    Compute the GeoDetector q-statistic.

    q = 1 - [sum_h(N_h * var_h)] / [N * var_total]

    Parameters
    ----------
    y : pd.Series
        Outcome variable.
    strata : pd.Series
        Categorical strata.

    Returns
    -------
    float
        q-statistic in [0, 1].
    """
    y, strata = _dropna_pair(y, strata)

    if len(y) < 2:
        return np.nan

    var_total = np.var(y, ddof=1)
    if np.isclose(var_total, 0):
        return 0.0

    grouped = pd.DataFrame({"y": y, "strata": strata}).groupby("strata")
    within_ss = 0.0

    for _, group in grouped:
        nh = len(group)
        if nh <= 1:
            var_h = 0.0
        else:
            var_h = np.var(group["y"], ddof=1)
        within_ss += nh * var_h

    q = 1.0 - within_ss / (len(y) * var_total)
    return float(np.clip(q, 0.0, 1.0))


def permutation_pvalue(
    y: pd.Series,
    strata: pd.Series,
    observed_q: float,
    n_permutations: int = 499,
    random_state: int = 42,
) -> float:
    """
    Permutation-based p-value for the q-statistic.

    Parameters
    ----------
    y : pd.Series
        Outcome variable.
    strata : pd.Series
        Categorical strata.
    observed_q : float
        Observed q-statistic.
    n_permutations : int
        Number of permutations.
    random_state : int
        Random seed.

    Returns
    -------
    float
        Empirical p-value.
    """
    y, strata = _dropna_pair(y, strata)
    rng = np.random.default_rng(random_state)

    perm_qs = []
    y_values = y.to_numpy().copy()

    for _ in range(n_permutations):
        rng.shuffle(y_values)
        perm_qs.append(q_statistic(pd.Series(y_values), strata.reset_index(drop=True)))

    perm_qs = np.asarray(perm_qs)
    p = (np.sum(perm_qs >= observed_q) + 1) / (n_permutations + 1)
    return float(p)


# =========================================================
# Discretization methods
# =========================================================

def _cut_series(values: pd.Series, breaks: List[float]) -> Optional[pd.Series]:
    """
    Cut a continuous series into intervals using pd.cut.
    Returns None if the breaks are invalid.
    """
    breaks = sorted(set(breaks))
    if len(breaks) < 3:
        return None

    try:
        strata = pd.cut(values, bins=breaks, include_lowest=True, duplicates="drop")
        strata = strata.astype(str)
        if pd.Series(strata).nunique(dropna=True) < 2:
            return None
        return pd.Series(strata, index=values.index)
    except Exception:
        return None


def discretize_equal_interval(x: pd.Series, n_classes: int) -> Optional[pd.Series]:
    xmin, xmax = x.min(), x.max()
    if np.isclose(xmin, xmax):
        return None
    breaks = np.linspace(xmin, xmax, n_classes + 1).tolist()
    return _cut_series(x, breaks)


def discretize_quantile(x: pd.Series, n_classes: int) -> Optional[pd.Series]:
    probs = np.linspace(0, 1, n_classes + 1)
    breaks = x.quantile(probs).tolist()
    return _cut_series(x, breaks)


def jenks_breaks(data: np.ndarray, n_classes: int) -> List[float]:
    """
    Pure Python/Numpy implementation of Jenks natural breaks.
    Returns the class boundaries.
    """
    data = np.sort(data.astype(float))
    n_data = len(data)

    if n_classes <= 1 or n_classes > n_data:
        raise ValueError("Invalid number of classes for Jenks breaks.")

    lower_class_limits = np.zeros((n_data + 1, n_classes + 1), dtype=int)
    variance_combinations = np.full((n_data + 1, n_classes + 1), np.inf)

    for i in range(1, n_classes + 1):
        lower_class_limits[1, i] = 1
        variance_combinations[1, i] = 0.0

    for l in range(2, n_data + 1):
        s1 = s2 = w = 0.0
        variance = 0.0

        for m in range(1, l + 1):
            i3 = l - m + 1
            val = data[i3 - 1]

            s1 += val
            s2 += val * val
            w += 1
            variance = s2 - (s1 * s1) / w

            if i3 != 1:
                for j in range(2, n_classes + 1):
                    if variance_combinations[l, j] >= variance + variance_combinations[i3 - 1, j - 1]:
                        lower_class_limits[l, j] = i3
                        variance_combinations[l, j] = variance + variance_combinations[i3 - 1, j - 1]

        lower_class_limits[l, 1] = 1
        variance_combinations[l, 1] = variance

    breaks = [0.0] * (n_classes + 1)
    breaks[-1] = data[-1]
    breaks[0] = data[0]

    k = n_data
    count_num = n_classes
    while count_num > 1:
        idx = lower_class_limits[k, count_num] - 1
        breaks[count_num - 1] = data[idx]
        k = idx
        count_num -= 1

    return breaks


def discretize_natural_breaks(x: pd.Series, n_classes: int) -> Optional[pd.Series]:
    x_nonan = x.dropna()
    if x_nonan.nunique() < n_classes:
        return None
    breaks = jenks_breaks(x_nonan.to_numpy(), n_classes)
    return _cut_series(x, breaks)


def discretize_geometric_interval(x: pd.Series, n_classes: int) -> Optional[pd.Series]:
    """
    Geometric interval classification.
    If the data include non-positive values, shift them upward.
    """
    x_nonan = x.dropna().astype(float)
    xmin, xmax = x_nonan.min(), x_nonan.max()

    if np.isclose(xmin, xmax):
        return None

    shift = 0.0
    if xmin <= 0:
        shift = abs(xmin) + 1e-6

    x_shifted = x + shift
    xmin, xmax = x_shifted.min(), x_shifted.max()

    if xmin <= 0 or np.isclose(xmin, xmax):
        return None

    ratio = (xmax / xmin) ** (1.0 / n_classes)
    breaks = [xmin * (ratio ** i) for i in range(n_classes + 1)]
    breaks[0] = x_shifted.min()
    breaks[-1] = x_shifted.max()
    return _cut_series(x_shifted, breaks)


def discretize_standard_deviation(x: pd.Series, n_classes: int) -> Optional[pd.Series]:
    """
    Standard deviation classification.
    Here it is operationalized by dividing the z-score range into equal intervals.
    """
    mean = x.mean()
    std = x.std(ddof=1)

    if np.isclose(std, 0):
        return None

    z = (x - mean) / std
    zmin, zmax = z.min(), z.max()
    if np.isclose(zmin, zmax):
        return None

    z_breaks = np.linspace(zmin, zmax, n_classes + 1)
    breaks = (mean + z_breaks * std).tolist()
    return _cut_series(x, breaks)


DISCRETIZERS = {
    "equal_interval": discretize_equal_interval,
    "quantile": discretize_quantile,
    "natural_breaks": discretize_natural_breaks,
    "geometric_interval": discretize_geometric_interval,
    "standard_deviation": discretize_standard_deviation,
}


# =========================================================
# OPGD search
# =========================================================

@dataclass
class OPGDResult:
    variable: str
    best_method: str
    best_n_classes: int
    best_q: float
    best_strata: pd.Series
    p_value: Optional[float] = None


def search_best_discretization(
    y: pd.Series,
    x: pd.Series,
    var_name: str,
    methods: List[str],
    class_range: List[int],
    n_permutations: int = 0,
    random_state: int = 42,
) -> OPGDResult:
    """
    Search across candidate discretization methods and class numbers
    to maximize the Factor Detector q-statistic.
    """
    best_q = -np.inf
    best_method = None
    best_n_classes = None
    best_strata = None

    for method in methods:
        discretizer = DISCRETIZERS[method]
        for n_classes in class_range:
            strata = discretizer(x, n_classes)
            if strata is None:
                continue

            q = q_statistic(y, strata)
            if np.isnan(q):
                continue

            if q > best_q:
                best_q = q
                best_method = method
                best_n_classes = n_classes
                best_strata = strata

    if best_strata is None:
        raise ValueError(f"No valid discretization found for variable: {var_name}")

    p_value = None
    if n_permutations > 0:
        p_value = permutation_pvalue(
            y=y,
            strata=best_strata,
            observed_q=best_q,
            n_permutations=n_permutations,
            random_state=random_state,
        )

    return OPGDResult(
        variable=var_name,
        best_method=best_method,
        best_n_classes=best_n_classes,
        best_q=best_q,
        best_strata=best_strata,
        p_value=p_value,
    )


# =========================================================
# Interaction detector
# =========================================================

def classify_interaction(q1: float, q2: float, q12: float, tol: float = 1e-8) -> str:
    """
    Classify interaction type using standard GD interpretation logic.

    Returns one of:
    - nonlinear enhancement
    - bi-factor enhancement
    - independence
    - uni-factor weakening
    - nonlinear weakening
    - unclassified
    """
    q_sum = q1 + q2
    q_min = min(q1, q2)
    q_max = max(q1, q2)

    if q12 > q_sum + tol:
        return "nonlinear enhancement"
    elif q_max + tol < q12 <= q_sum + tol:
        return "bi-factor enhancement"
    elif np.isclose(q12, q_sum, atol=tol):
        return "independence"
    elif q_min + tol <= q12 <= q_max + tol:
        return "uni-factor weakening"
    elif q12 < q_min - tol:
        return "nonlinear weakening"
    else:
        return "unclassified"


# =========================================================
# High-level workflow
# =========================================================

def run_factor_detector(
    df: pd.DataFrame,
    y_col: str,
    x_cols: List[str],
    methods: Optional[List[str]] = None,
    class_range: Optional[List[int]] = None,
    n_permutations: int = 0,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, OPGDResult]]:
    """
    Run OPGD factor detector for a list of predictors.

    Returns
    -------
    factor_table : pd.DataFrame
        Table of best discretization settings and q-statistics.
    result_dict : dict
        Dictionary mapping variable names to OPGDResult objects.
    """
    if methods is None:
        methods = list(DISCRETIZERS.keys())
    if class_range is None:
        class_range = [3, 4, 5, 6, 7]

    y = df[y_col]
    results = []
    result_dict: Dict[str, OPGDResult] = {}

    for col in x_cols:
        res = search_best_discretization(
            y=y,
            x=df[col],
            var_name=col,
            methods=methods,
            class_range=class_range,
            n_permutations=n_permutations,
            random_state=random_state,
        )
        result_dict[col] = res
        results.append(
            {
                "variable": res.variable,
                "best_method": res.best_method,
                "best_n_classes": res.best_n_classes,
                "q_statistic": res.best_q,
                "p_value": res.p_value,
            }
        )

    factor_table = pd.DataFrame(results).sort_values("q_statistic", ascending=False)
    return factor_table, result_dict


def run_interaction_detector(
    df: pd.DataFrame,
    y_col: str,
    result_dict: Dict[str, OPGDResult],
    n_permutations: int = 0,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Run interaction detector using the best strata already obtained
    from the OPGD factor detector.
    """
    y = df[y_col]
    records = []

    for var1, var2 in itertools.combinations(result_dict.keys(), 2):
        res1 = result_dict[var1]
        res2 = result_dict[var2]

        tmp = pd.concat(
            [y.rename(y_col), res1.best_strata.rename("s1"), res2.best_strata.rename("s2")],
            axis=1,
        ).dropna()

        y_pair = tmp[y_col]
        joint = tmp["s1"].astype(str) + " | " + tmp["s2"].astype(str)
        q12 = q_statistic(y_pair, joint)

        p12 = None
        if n_permutations > 0:
            p12 = permutation_pvalue(
                y=y_pair,
                strata=joint,
                observed_q=q12,
                n_permutations=n_permutations,
                random_state=random_state,
            )

        interaction_type = classify_interaction(res1.best_q, res2.best_q, q12)

        records.append(
            {
                "var1": var1,
                "var2": var2,
                "q_var1": res1.best_q,
                "q_var2": res2.best_q,
                "q_joint": q12,
                "interaction_type": interaction_type,
                "p_value_joint": p12,
            }
        )

    return pd.DataFrame(records).sort_values("q_joint", ascending=False)


# =========================================================
# Example usage
# =========================================================

if __name__ == "__main__":
    # Replace these placeholders with your own file path and variable names.
    file_path = "your_data.csv"
    df = pd.read_csv(file_path)

    y_col = "transport_carbon_intensity"
    x_cols = [
        "road_density",
        "night_light_index",
        "urbanization_level",
        "settlement_footprint",
        "secondary_industry_share",
    ]

    factor_table, factor_results = run_factor_detector(
        df=df,
        y_col=y_col,
        x_cols=x_cols,
        methods=[
            "equal_interval",
            "quantile",
            "natural_breaks",
            "geometric_interval",
            "standard_deviation",
        ],
        class_range=[3, 4, 5, 6, 7],
        n_permutations=0,
        random_state=42,
    )

    interaction_table = run_interaction_detector(
        df=df,
        y_col=y_col,
        result_dict=factor_results,
        n_permutations=0,
        random_state=42,
    )

    print("\n=== Factor Detector Results ===")
    print(factor_table)

    print("\n=== Interaction Detector Results ===")
    print(interaction_table.head(20))

    factor_table.to_csv("opgd_factor_results.csv", index=False)
    interaction_table.to_csv("opgd_interaction_results.csv", index=False)

    print("\nResults saved to:")
    print("- opgd_factor_results.csv")
    print("- opgd_interaction_results.csv")
