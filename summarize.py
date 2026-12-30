"""Rebuild pooled validation tables and S1–S3 from local, matched outer predictions."""
from __future__ import annotations
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from routing import DESIGN, predict, route

FIXED = DESIGN["fixed"]
HEADS = ("Background", "Field", "Regional")
BASELINES = ("IDW", "KNN", "Kriging", "RBF", "Nearest", "SpatialMean", "ExtraTrees",
             "RandomForest", "XGBoost", "NeighborTransformer", "BSA_TNP26", "ViTNP25",
             "SparseGridCNN", "CovUNet", "PConvUNetCov")
KEY = ["fold", "station", "time_idx"]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def save(path, rows):
    if not rows:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(y, pred):
    y, pred = map(lambda a: np.asarray(a, dtype=np.float64), (y, pred))
    check(y.ndim == 1 and y.shape == pred.shape and len(y) > 0, "Invalid paired shapes")
    e = y - pred
    check(np.isfinite(e).all(), "Nonfinite observation or prediction")
    mse, var = np.mean(e**2), np.var(y)
    return dict(n=len(y), RMSE=np.sqrt(mse), MAE=np.mean(np.abs(e)),
                R2=(1-mse/var if var else float(mse == 0)))


def paired(rows, target=None):
    """Never align runs by file order. Require unique keys and identical observations."""
    check(all(np.isfinite(rows[k]).all() and (rows[k] == rows[k].astype(int)).all()
              for k in KEY), "Invalid prediction identifiers")
    order = np.lexsort(tuple(rows[k] for k in KEY[::-1]))
    ans = {k: np.asarray(v)[order] for k, v in rows.items()}
    for k in KEY:
        ans[k] = ans[k].astype(int)
    keys = np.stack([ans[k] for k in KEY], axis=1)
    check(len(keys) == len(np.unique(keys, axis=0)), "Duplicate fold/station/hour")
    if target is not None:
        for k in KEY + ["true"]:
            check(np.array_equal(ans[k], target[k]), f"Mismatched {k} across runs")
    return ans


def branch(root, protocol, pol, head, smoke):
    partial, costs = [], []
    for fold in range(1 if smoke else 5 if protocol == "block" else 55):
        f = root / protocol / pol / f"fold_{fold:02d}" / head
        a, b = read(f / "select.json"), read(f / "refit.json")
        for meta in (a, b):
            check((meta["fold"], meta["head"], meta["protocol"], meta["pollutant"]) ==
                  (fold, head, protocol, pol), f"Wrong fit metadata in {f}")
        check(a["best"] == b["epochs"], f"Refit schedule mismatch in {f}")
        with np.load(f / "outer.npz", allow_pickle=False) as data:
            row = {k: data[k] for k in ("station", "time_idx", "true", "prediction", "background")}
        check(set(row["station"]) == set(b["outer"]), f"Wrong station set in {f}")
        check(len(row["true"]) == 108 * len(b["outer"]), f"Missing test hours in {f}")
        row["fold"] = np.full(len(row["true"]), fold)
        partial.append(row)
        costs.append([b["parameters"], b["epochs"], a["seconds"] + b["seconds"]])
    data = paired({k: np.concatenate([a[k] for a in partial]) for k in partial[0]})
    stations, n = np.unique(data["station"], return_counts=True)
    check(np.all(n == 108) and np.unique(data["time_idx"]).size == 108,
          f"Station-hour coverage mismatch for {protocol}/{pol}")
    if not smoke:
        check(np.array_equal(stations, np.arange(55)), "Not all stations were evaluated")
    params, epochs, seconds = np.asarray(costs).T
    check(np.ptp(params) == 0, "Model size changed across folds")
    size = dict(pollutant=pol, head=head, parameters=int(params[0]),
                epochs_median=float(np.median(epochs)), epochs_min=int(min(epochs)),
                epochs_max=int(max(epochs)), seconds_median=float(np.median(seconds)))
    return data, size


def baselines(path, target):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        names = [k for k in BASELINES if k in reader.fieldnames]
        check(names, f"No baseline columns in {path}")
        columns = KEY + ["true"] + names
        matrix = np.array([[float(row[k]) for k in columns] for row in reader])
    tb = paired(dict(zip(columns, matrix.T)), target)
    return {key: tb[key] for key in names}


def wins(pol, data, idw):
    """Count strict RMSE wins. Site differences are IDW minus GFSC."""
    row = {"pollutant": pol}
    for k in KEY:
        group, idx = np.unique(data[k], return_inverse=True)
        def rms(p):
            sq = (p - data["true"])**2
            return np.sqrt(np.bincount(idx, weights=sq) / np.bincount(idx))
        diff = rms(idw) - rms(data["prediction"])
        row[k + "_wins"] = int((diff > 0).sum())
        row[k + "_count"] = len(group)
        if k == "station":
            row["median_site_difference"] = float(np.median(diff))
    return row


def summarize(root, out, *, all_heads=False, compare=False, require_all=False, plots=False):
    src = root / "branch"
    meta = read(src / "run.json")
    check(meta["completed"], "Branch training is incomplete")
    smoke = meta["smoke"]
    check(meta["fixed"] == FIXED, "The fixed reconstruction protocol differs")
    ids = np.asarray(meta["station_grid_ids"])
    check(ids.shape == (55,) and np.all(np.diff(ids) > 0) and ids[0] >= 0 and ids[-1] < 999,
          "Invalid grid IDs")
    pos = np.asarray(meta.get("station_rc", np.column_stack(np.divmod(ids, 37))))
    check(pos.shape == (55, 2) and pos.dtype.kind in "iu" and np.all(pos >= 0) and
          np.all(pos < [27, 37]) and len(np.unique(pos, axis=0)) == 55, "Invalid station coordinates")
    sites = {}
    master, heads, s1, s2, s3 = [], [], [], [], []
    for protocol in meta["protocols"]:
        for pol in meta["pollutants"]:
            which = FIXED[pol]
            fixed, cost = branch(src, protocol, pol, which, smoke)
            y = fixed["true"]
            def entry(name, pred):
                return dict(protocol=protocol, pollutant=pol, method=name, **scores(y, pred))
            master.append(entry("GFSC", fixed["prediction"]))
            if protocol == "block":
                s3.append(cost)
            if compare:
                path = root / "bench" / protocol / pol / "held_out.csv.gz"
                marker = path.with_name("run.json")
                if marker.exists():
                    info = read(marker)
                    check(info["complete"] and info["smoke"] == smoke, "Incompatible baseline run")
                    if "data_keys" in meta:
                        check(info["data_key"] == meta["data_keys"][pol], "Mismatched data across runs")
                controls = baselines(path, fixed)
                if require_all:
                    check(set(controls) == set(BASELINES), "Expected all 15 baselines")
                master.extend(entry(k, v) for k, v in controls.items())
                if protocol == "block" and "IDW" in controls:
                    s2.append(wins(pol, fixed, controls["IDW"]))
                    if plots:
                        import site_errors
                        sites[pol] = site_errors.per_site(pos, fixed, controls["IDW"])
            if all_heads:
                values = {}
                for head in HEADS:
                    copy = fixed if head == which else branch(src, protocol, pol, head, smoke)[0]
                    aligned = paired(copy, fixed)
                    values[head] = aligned["prediction"]
                    if head != "Background":
                        values[head + "_bg"] = aligned["background"]
                    heads.append(entry(head, values[head]))
                _, w, avg = route(pos, fixed["station"], fixed["fold"], smoke=smoke)
                combined = predict(pol, w, avg, **values)
                check(np.array_equal(combined["Fixed"], fixed["prediction"]), "Fixed head mismatch")
                for variant in ("Fixed", "Equal", "Constant", "Coverage", "BackgroundOnlyDelta"):
                    s1.append(entry(variant, combined[variant]))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use a new report folder to avoid mixing runs: {out}")
    for name, rows in [("comparison", master), ("heads", heads), ("S1_weighting", s1),
                       ("S2_wins", s2), ("S3_cost", s3)]:
        save(out / (name + ".csv"), rows)
    if sites:
        site_errors.plot(sites, out, smoke)
    status = "SMOKE TEST ONLY" if smoke else "Full evaluation for requested settings"
    (out / "status.txt").write_text(status + "\n", encoding="utf8")
    print(f"{status}. Aggregate tables saved under {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True, help="Run containing branch/ and optionally bench/")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--all-heads", action="store_true", help="Recompute Table 3 and S1")
    cli.add_argument("--compare", action="store_true", help="Join baseline results and compute S2 if IDW is present")
    cli.add_argument("--require-all", action="store_true", help="Require 15 baselines")
    cli.add_argument("--plots", action="store_true", help="Draw the station-level comparison with IDW")
    args = cli.parse_args()
    summarize(args.root, args.out, all_heads=args.all_heads,
              compare=args.compare or args.require_all, require_all=args.require_all, plots=args.plots)
