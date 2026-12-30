# Reproducing the experiments

## What can be checked without measurements

- `python tools/check_tables.py` checks the shipped aggregate tables using the Python standard library. It verifies sample counts, fixed reconstruction choices, cross-table metrics, the ablation error decomposition, and ranges of the map statistics.
- `python tools/check_tables.py --markdown benchmark.md` renders both main comparisons from the CSV files. Column winners use the unrounded values.
- `python run.py demo --out runs/demo` runs the pipeline with synthetic NO₂ data. It tests one spatial fold and two classical methods. Use `--all-baselines` to test all 15 methods. Use a new output folder if changing settings.
- To exercise all three pollutants and both validation protocols with generated data, use the commands below. Short runs evaluate only fold zero of each protocol. Their test scores have no scientific interpretation.

```bash
python tools/make_demo.py --out runs/synthetic --pollutants no2 o3 pm25
python run.py paper --data-root runs/synthetic --out runs/smoke --device cpu --smoke
```

## Full evaluation

The original GFSC runs used Python 3.12.3, PyTorch 2.9.1 with CUDA 12.8, NumPy 2.2.6, pandas 2.3.3 and SciPy 1.18.1 on an NVIDIA GeForce RTX 3090. The [requirements](../requirements.txt) specify lower bounds for installation. [protocol.json](../paper/protocol.json) records the original model settings, channel groups and partitions. It contains station indices in ascending grid ID order, without coordinates or observed values.

Use the [processed study inputs](../data/README.md). Commands below assume the repository root is the working directory. Replace `DATA` with the local data directory.

```bash
python run.py check --data-root DATA --out runs/check
python run.py paper --data-root DATA --out runs/paper --device cuda --workers 4
python experiments/branch/verify.py --out runs/paper/branch
python tools/check_protocol.py --branch-root runs/paper/branch
python tools/check_tables.py --tables runs/paper/tables --close runs/paper/close
```

The full command first fits the three candidate reconstruction structures for every pollutant under both validation protocols. It then trains the baselines, calculates paired errors and supplementary statistics, trains the ablations and produces the all-station maps. It does not require outputs from any earlier project. The study run uses seed 42, batch size 32 and four data-loader workers. Keep the same software, data and settings when resuming. Hardware, library versions and parallel execution can affect timing and training results.

The loader computes each split from the station coordinates. The main validation task withholds five spatial blocks of 9, 8, 11, 14 and 13 sites in turn. LOSO withholds one of 55 stations per fold. Inner validation determines the epoch used for a fresh refit. Each pollutant has a fixed reconstruction structure throughout evaluation. Comparisons of alternative heads are reported separately.

### Individual stages

These commands are an alternative to `run.py paper`. Keep all output paths under the same experiment root.

```bash
python experiments/branch/run.py --data-root DATA --out runs/study/branch --all-heads --device cuda
python experiments/bench/run.py --data-root DATA --out runs/study/bench --device cuda
python tools/summarize.py --root runs/study --out runs/study/tables --require-all --all-heads --plots
python experiments/close/run.py --data-root DATA --branch-root runs/study/branch --out runs/study/close --device cuda
```

A finished stage may be reused with its original arguments. A repeated root command uses the next available report directory such as `tables_2` to preserve previous tables. Use its path when checking the new report. If only the GFSC models are needed, use `python run.py model --data-root DATA --out runs/model`. To limit work to one pollutant, append `--pollutants no2`. The table checker expects a complete three-pollutant run with every baseline.

## Output guide

Paths below are relative to `runs/paper/`. The repository's `paper/` directory contains the corresponding numerical summaries from the study.

| Manuscript item | Generated output | Contents |
| --- | --- | --- |
| Tables 1 and 2 | `tables/comparison.csv` | GFSC and 15 comparators for five spatial blocks and LOSO |
| Table 3 | `tables/heads.csv` | Background, Field and Regional models fitted independently |
| Table 4 | `close/ablation.csv` | Full model and three single-component replacements |
| Table 5 | `close/decomposition.csv` | MSE and RMSE for block-hour mean error and centered deviations |
| Table 6 | `close/map_summary.csv` | Drops at adjacent cells and radial variance shares around peak stations |
| Figure 7 | `close/paper/manuscript_profiles.pdf` | First-hour maps and column means over unmonitored cells |
| Figure 8 | `tables/site_errors.pdf` | Per-station RMSE comparison with IDW |
| Figures 9 and 10 | `close/paper/manuscript_fields.pdf` and `manuscript_peaks.pdf` | Shared color scales, typical and high hours, and local windows |
| Table S1 | `tables/S1_weighting.csv` | Fixed heads, equal and constant weights, coverage weighting and background-only adjustment |
| Table S2 | `tables/S2_wins.csv` | Strict GFSC wins against IDW by block, station and hour, and median station RMSE difference |
| Table S3 | `tables/S3_cost.csv` | Parameters, epoch counts and median wall time per spatial fold |

Full-field plots use the numerical grid. The illustrative road overlay, study area basemap and manuscript layout are separate publication artwork. The repository supplies the experimental graphics and numerical outputs for Figures 7–10. Per-hour maps also open locally in `close/maps/<pollutant>/viewer.html`.

### Scoring details

After restoring physical units, scores pool matched station-hour rows without clipping. Each protocol covers the same 55 × 108 values for each pollutant. The reporting script checks fold ID, station ID, hour and measured value before comparing methods. A one-fold smoke test intentionally uses fewer stations.

In S1 the spatial weight is `16 / (16 + d3**2)`, where d3 is measured in grid cells to the third-nearest visible station. The implementation in [routing.py](../tools/routing.py) uses the squared Euclidean distance. For NO₂, mixing uses only the two background terms. For O₃ and PM₂.₅, the complete spatial and regional predictions are combined. The background-only control retains the original local contribution.

For S2, a positive station difference means that GFSC has lower RMSE. Hourly comparisons pool all outer folds for that hour. For S3, the sum of epoch selection and refit time includes prediction and writing output. Pure inference latency is not measured by this column.

## Tests

Run each suite in a separate process so the experiment modules resolve their own training and evaluation helpers.

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s experiments/branch/tests -v
python -m unittest discover -s experiments/bench/tests -v
python -m unittest discover -s experiments/close/tests -v
```

The software is designed for the dimensions and protocols of this study. Changes to station count, grid shape, covariate channels or sampling period require corresponding changes to the models and validation setup.
