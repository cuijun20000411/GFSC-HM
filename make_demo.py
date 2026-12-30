"""Create synthetic, paper-shaped inputs. No measured station values are used."""
from pathlib import Path
import argparse
import numpy as np


def generate(root, pollutants):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Choose an empty demo directory: {root}")
    rng = np.random.default_rng(1993)
    ids = np.sort(rng.choice(999, size=55, replace=False))
    np.savetxt(root / "grid_label.csv", ids, fmt="%d", comments="", header="grid_id")
    row, col = np.divmod(np.arange(999), 37)
    a, b = row / 26, col / 36
    t = np.arange(720)[:, None]
    day = t * (2 * np.pi / 24)
    for p in pollutants:
        f = root / p
        f.mkdir()
        k = 40 if p == "pm25" else 39
        cov = np.lib.format.open_memmap(f / f"{p}_features.npy", "w+", np.float32, (720, 999, k))
        cov[:, :, 0] = t / 720
        cov[:, :, -2] = np.cos(day)
        cov[:, :, -1] = np.sin(day)
        for j in [*range(1, 10), *([37] if k == 40 else [])]:
            cov[:, :, j] = np.sin(j*a + 0.3*b + day + j*t/397) + 0.2*np.cos(t*0.09 + j*b)
        cov[:, :, 10:37] = rng.normal(size=(999, 27))
        cov.flush()
        del cov
        y = np.full((720, 999), np.nan, dtype=np.float32)
        mean = {"no2": 22, "o3": 31, "pm25": 46}[p]
        y[:, ids] = (mean + 3*np.sin(day + a[ids]) + 4*b[ids] + 2*np.cos(t/23 + 3*b[ids])
                     + rng.normal(size=(720, 55)))
        np.save(f / f"{p}_label.npy", y, allow_pickle=False)
    (root / "SYNTHETIC.txt").write_text("Synthetic workflow test only. Not study data.\n", encoding="utf8")
    print(f"Synthetic inputs written under {root}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pollutants", nargs="+", choices=["no2", "o3", "pm25"], default=["no2"])
    args = cli.parse_args()
    generate(args.out, list(dict.fromkeys(args.pollutants)))
