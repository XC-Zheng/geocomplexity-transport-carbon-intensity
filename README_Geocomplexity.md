# Geocomplexity Decomposition (Python)

This repository includes a Python translation of the geocomplexity decomposition workflow used in the manuscript.

## Files

- `geocomplexity_decomposition.py` — Python script that:
  - reads a shapefile,
  - selects variables for geocomplexity calculation,
  - projects the data to EPSG:3395,
  - builds a binary K-nearest-neighbor spatial weight matrix (`k = 12`),
  - computes total geocomplexity and its two decomposed components for each selected variable,
  - exports the results to CSV.

## What the script reproduces

The original R workflow:

1. reads the study-area shapefile,
2. selects variables for geocomplexity analysis,
3. constructs a binary spatial weight matrix,
4. decomposes geocomplexity into:
   - a focal-neighbor component,
   - a neighborhood component,
   - total geocomplexity,
5. normalizes each component,
6. exports the final attribute table.

This Python version follows the same logic in a transparent and open format.

## Important note on the weight matrix

The original R code used:

```r
sdsfun::spdep_contiguity_swm(..., k = 12, style = "B")
```

According to the package documentation, when `k` is set to a positive value, the function switches to a **K-nearest-neighbor weights matrix**. Therefore, this Python translation uses a **binary KNN weight matrix with k = 12** for consistency.

## Dependencies

Install the required packages:

```bash
pip install geopandas pandas numpy libpysal
```

Depending on your local environment, you may also need GDAL / Fiona / PyProj support for reading shapefiles.

## How to use

1. Open `geocomplexity_decomposition.py`.
2. Edit the following settings near the top of the script:
   - `SHAPEFILE_PATH`
   - `OUTPUT_CSV`
   - `GC_VARS`
   - `KEEP_VARS`
3. Run:

```bash
python geocomplexity_decomposition.py
```

The script will export a CSV table containing:

- retained identifier columns,
- original GC input variables,
- normalized total geocomplexity for each variable,
- raw and normalized decomposition components.

## Output columns

For each variable `X`, the script generates:

- `GC_X` — normalized total geocomplexity
- `GC_part1_raw_X` — raw focal-neighbor component
- `GC_part2_raw_X` — raw neighborhood component
- `GC_raw_X` — raw total geocomplexity
- `GC_part1_norm_X` — normalized focal-neighbor component
- `GC_part2_norm_X` — normalized neighborhood component
- `GC_norm_rebuilt_X` — normalized rebuilt total geocomplexity

## Notes

- This script computes total geocomplexity directly from the decomposition logic for full transparency.
- It is intended for **reproducibility and open-source sharing**.
- It is not an official Python package for geocomplexity.
- Missing values are handled conservatively and propagated through the decomposition.

## Suggested repository structure

```text
project/
├── data/
│   └── Study_area_mainarea_point_data_filtered.shp
├── opgd_python.py
├── geocomplexity_decomposition.py
├── README_OPGD.md
└── README_Geocomplexity_Decomposition.md
```
