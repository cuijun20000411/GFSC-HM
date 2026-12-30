# Study input format

The input to this repository is the processed station and grid dataset. Access to the measurements and original environmental variables is handled by their providers. The data statement in [Xu et al.](https://doi.org/10.1016/j.ipm.2025.104474) describes access by request. A synthetic example is available with `python run.py demo --out runs/demo`.

## File tree

Use a local directory outside the repository. Each model reads only its own pollutant.

```text
DATA/
├── grid_label.csv
├── no2/
│   ├── no2_features.npy
│   └── no2_label.npy
├── o3/
│   ├── o3_features.npy
│   └── o3_label.npy
└── pm25/
    ├── pm25_features.npy
    └── pm25_label.npy
```

The spelling `pm2_5` is also accepted for the folder and file prefix. Keep only one copy of each array in the input tree.

| Input | Shape or columns | Interpretation |
| --- | --- | --- |
| `grid_label.csv` | `grid_id` with 55 distinct integer rows | One station per occupied grid cell. Prefer IDs from 0 to 998. |
| `*_label.npy` | `(T, 999)` | Station concentration in µg m⁻³. Unmonitored cells hold NaN or a consistent zero fill outside the station set. Use NaN for missing station-hours. |
| `*_features.npy` | `(T, 999, C)` | Numeric environmental covariates in the same cell and time order. C is 39 for NO₂ and O₃ and 40 for PM₂.₅. |

Use numerical arrays, for example float32, without Python objects. Supply measurements in chronological order. The loader retains exactly 720 hours with finite observations at all 55 stations. When multiple pollutants are processed together, their valid hours must coincide. Zero at a monitored site counts as an observation. A full dense interpolated label field is not a valid station label input. The loader ignores files named `*_ss_label.npy`.

## Spatial and temporal indexing

Each 500 m cell is indexed by `grid_id = 37 * row + column` on a 27 × 37 grid, with both indices starting at zero. The network uses a 32 × 40 padded canvas. Only the 999 valid cells enter the reconstruction. Network padding does not change the input array dimensions. Station indices 0–54 refer to ascending grid ID. The data loader checks for ambiguous or inconsistent zero- and one-based numbering against the label support.

| Complete-hour indices | Purpose |
| --- | --- |
| 0–503 | Fit spatial and temporal feature statistics and train models |
| 504–611 | Select training epochs and baseline settings with inner holdouts |
| 612–719 | Evaluate outer holdouts and generate all-station maps |

The feature array must use the same channel order as the study for a direct replication. The following zero-based indices summarize the numeric grouping from the original training data.

| Pollutants | Dynamic spatial | Static spatial | Global temporal |
| --- | --- | --- | --- |
| NO₂ and O₃ | 1–9 | 10–36 | 0, 37, 38 |
| PM₂.₅ | 1–9 and 37 | 10–36 | 0, 38, 39 |

Feature scaling uses training hours only. The grouping routine tests temporal and spatial variation on 64 training snapshots in float64. The channel groups are inferred again from each input and recorded for inspection. Avoid predictors derived from the held-out station concentrations. A numerical check for exact copies cannot detect every type of leakage.

## Check a dataset

```bash
python run.py check --data-root DATA --out runs/preflight
python run.py check --data-root DATA --out runs/preflight-no2 --pollutants no2
```

These commands construct caches, check station support, generate folds and audit the features without fitting the models. The data loader and validation design follow the fixed study dimensions. Applying them to a new region or station count requires code and protocol changes.

For a standalone synthetic dataset with the same shapes, run `python tools/make_demo.py --out runs/example-data --pollutants no2 o3 pm25`. Generated inputs contain a `SYNTHETIC.txt` marker. Keep that marker in place and use `--smoke` when testing training.
