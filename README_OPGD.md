# OPGD Python Implementation

This repository includes a transparent Python implementation of the core **Optimal Parameters-based GeoDetector (OPGD)** workflow used in the manuscript.

## Files

- `opgd_python.py` — Python script implementing:
  - optimal discretization search for continuous explanatory variables,
  - GeoDetector Factor Detector,
  - GeoDetector Interaction Detector,
  - optional permutation-based p-values.

## What the script does

The script searches across multiple discretization methods and class numbers for each continuous explanatory variable and selects the stratification scheme that maximizes the **Factor Detector q-statistic**. The optimized strata are then used for both the **Factor Detector** and the **Interaction Detector** analyses.

### Implemented discretization methods

- equal interval
- quantile
- natural breaks (Jenks)
- geometric interval
- standard deviation

### Interaction types

The script classifies interaction effects using standard GeoDetector rules:

- nonlinear enhancement
- bi-factor enhancement
- independence
- uni-factor weakening
- nonlinear weakening

## Dependencies

Install the required Python packages:

```bash
pip install numpy pandas
```

No specialized GeoDetector package is required.

## Example usage

Open `opgd_python.py` and edit the following placeholders:

- `file_path`
- `y_col`
- `x_cols`

Then run:

```bash
python opgd_python.py
```

The script will generate:

- `opgd_factor_results.csv`
- `opgd_interaction_results.csv`

## Notes

- This implementation is intended for **reproducibility and open-source sharing**.
- It is **not an official port** of any R package.
- Missing values are dropped pairwise for each calculation.
- The current implementation focuses on the core OPGD logic used in the manuscript and can be extended if additional detector modules are needed.

## Suggested citation note

If you use this script in academic work, please cite the original GeoDetector and OPGD references cited in the manuscript.
