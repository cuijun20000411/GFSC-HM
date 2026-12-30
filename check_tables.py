"""Validate the released aggregates and optionally render the two benchmark tables.

Uses only the Python standard library. This checks consistency, not model accuracy
against raw observations. For that purpose use summarize.py after training.
"""
import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXED = json.loads((ROOT / "tools/design.json").read_text(encoding="utf8"))["fixed"]
POLS = list(FIXED)
PROTOCOLS = ["block", "loso"]
METHODS = ["GFSC", "IDW", "KNN", "Kriging", "RBF", "Nearest", "SpatialMean",
           "ExtraTrees", "RandomForest", "XGBoost", "NeighborTransformer", "BSA_TNP26",
           "ViTNP25", "SparseGridCNN", "CovUNet", "PConvUNetCov"]
METRICS = ["RMSE", "MAE", "R2"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dataset(folder, name, fields, domains):
    rows = {}
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fd:
        for row in csv.DictReader(fd):
            key = tuple(row[k] for k in fields)
            require(key not in rows, f"Duplicate key {key} in {name}")
            rows[key] = row
            if "n" in row:
                require(int(row["n"]) == 55 * 108, f"Unexpected sample count in {name} {key}")
                rmse, mae, r2 = [float(row[k]) for k in METRICS]
                require(0 <= mae <= rmse and math.isfinite(rmse) and math.isfinite(r2) and r2 <= 1,
                        f"Invalid scores in {name} {key}")
    require(set(rows) == set(product(*domains)), f"Unexpected row set in {name}")
    return rows


def validate(tables, close):
    cols = ["protocol", "pollutant", "method"]
    def scores(name, labels):
        return dataset(tables, name, cols, [PROTOCOLS, POLS, labels])
    comparison = scores("comparison", METHODS)
    heads = scores("heads", FIXED.values())
    schemes = scores("S1_weighting", ["Fixed", "Coverage", "Constant", "Equal", "BackgroundOnlyDelta"])
    wins = dataset(tables, "S2_wins", ["pollutant"], [POLS])
    costs = dataset(tables, "S3_cost", ["pollutant"], [POLS])
    maps = dataset(close, "map_summary", ["pollutant"], [POLS])
    variants = ["Full", "FixedNeighbors", "InputConcat", "DirectOutput"]
    ab = dataset(close, "ablation", ["pollutant", "variant"], [POLS, variants])
    dec = dataset(close, "decomposition", ["pollutant", "variant"], [POLS, variants])
    for pr, p in product(PROTOCOLS, POLS):
        main = comparison[pr, p, "GFSC"]
        for row in [heads[pr, p, FIXED[p]], schemes[pr, p, "Fixed"]] + (
                [ab[p, "Full"]] if pr == "block" else []):
            require(all(math.isclose(float(main[k]), float(row[k]), abs_tol=1e-8) for k in METRICS),
                    f"Inconsistent fixed GFSC results for {pr}/{p}")
        print(f"{pr:6} {p:4} GFSC   " + "   ".join(f"{k} {float(main[k]):.4f}" for k in METRICS))
    for p in POLS:
        s, c, m = wins[p,], costs[p,], maps[p,]
        require(c["head"] == m["head"] == FIXED[p], f"Wrong head for {p}")
        require(int(c["parameters"]) > 0 and float(c["seconds_median"]) > 0 and
                float(c["epochs_min"]) <= float(c["epochs_median"]) <= float(c["epochs_max"]),
                "Invalid complexity summary")
        for level, total in (("fold", 5), ("station", 55), ("time_idx", 108)):
            require(int(s[level + "_count"]) == total and 0 <= int(s[level + "_wins"]) <= total,
                    f"Invalid S2 count for {p}")
        require(int(m["n_hours"]) == 108 and 0 <= int(m["radial_lower_hours"]) <=
                int(m["radial_valid_hours"]) <= 108 and 0 <= int(m["gfsc_lower_hours"]) <=
                int(m["n_valid"]) <= 108, f"Invalid map counts for {p}")
        for v in variants:
            d = dec[p, v]
            require(math.isclose(float(d["total_mse"]), float(d["fold_hour_mean_mse"]) +
                                 float(d["centered_mse"]), rel_tol=1e-7), "MSE decomposition mismatch")
            require(math.isclose(float(d["total_rmse"]), float(ab[p, v]["RMSE"]), rel_tol=1e-7),
                    "Ablation and decomposition do not match")
    print("Passed consistency checks for 8 files covering Tables 1–6 and S1–S3.")
    return comparison


def render(data):
    text = ["# Benchmark results", "",
            "Each score pools 5,940 held-out station-hours. RMSE and MAE are in µg m⁻³. "
            "Bold marks the best unrounded score in each column. BSA_TNP26 and ViTNP25 are single-hour adaptations."]
    for pr, title in zip(PROTOCOLS, ["Five spatial blocks", "Leave one station out"]):
        text.extend(["", "## " + title, ""])
        cols = list(product(POLS, METRICS))
        text.append("| Method | " + " | ".join(p.upper().replace("PM25", "PM2.5") +
                    " " + k.replace("R2", "R²") for p, k in cols) + " |")
        text.append("| :-- |" + " --: |" * len(cols))
        for name in METHODS:
            cells = [name]
            for p, k in cols:
                values = {m: float(data[pr, p, m][k]) for m in METHODS}
                s = f"{values[name]:.4f}"
                best = (max if k == "R2" else min)(values.values())
                cells.append("**" + s + "**" if values[name] == best else s)
            text.append("| " + " | ".join(cells) + " |")
    return "\n".join(text) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT/"paper")
    parser.add_argument("--close", type=Path, default=ROOT/"paper")
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    scores = validate(args.tables, args.close)
    if args.markdown:
        args.markdown.write_text(render(scores), encoding="utf8")
