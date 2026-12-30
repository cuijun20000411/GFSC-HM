"""Compare full GFSC training settings and station partitions with the study record."""
import argparse
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "paper/protocol.json"


def compare(actual):
    ref = json.loads(REFERENCE.read_text(encoding="utf8"))
    if actual.get("smoke") or actual.get("synthetic"):
        raise ValueError("Use a full run with the study inputs for this comparison.")
    if not actual.get("completed"):
        raise ValueError("Incomplete branch run.")
    keys = ["fixed", "seed", "hours", "batch_size", "epoch_cap", "first_selection", "patience"]
    differences = [k for k in keys if ref[k] != actual.get(k)]
    for p in actual["pollutants"]:
        for key, value in ref["config"][p].items():
            got = actual["config"][p].get(key, actual.get(key))
            if value != got:
                differences.append(f"{p}/{key}")
        for pr in actual["protocols"]:
            if actual["runs"][f"{pr}/{p}"]["plans"] != ref["plans"][pr]:
                differences.append(f"{pr}/{p}/station_partition")
    if differences:
        raise ValueError("Different from the reference settings: " + ", ".join(differences))
    print("Matched settings and inner/outer partitions for", actual["protocols"], actual["pollutants"])
    for key, value in ref["versions"].items():
        now = actual["versions"].get(key)
        if now != value:
            print(f"Environment difference in {key}: {now} (study {value})")
    if actual["workers"] != ref["workers"]:
        print("Worker count differs from the study.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--branch-root", type=Path, required=True)
    compare(json.loads((cli.parse_args().branch_root / "run.json").read_text(encoding="utf8")))
