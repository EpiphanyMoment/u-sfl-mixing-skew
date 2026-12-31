"""Train and evaluate the two fixed CIFAR-10 / ResNet-18 configurations."""

import argparse
import csv
from pathlib import Path
import statistics
import subprocess
import sys

from holdout import METRICS, SEEDS
from arms import DEFAULT

HERE = Path(__file__).resolve().parent
ARMS = ("plain", DEFAULT)


def summarize(root):
    result = []
    for arm in ARMS:
        with (root / "metrics" / arm / "means.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for split in ("dev", "test"):
            data = [r for r in rows if r["split"] == split]
            if sorted(int(r["seed"]) for r in data) != sorted(SEEDS) or any(
                r["arm"] != arm for r in data
            ):
                raise ValueError(f"Unexpected seeds or arm in {arm}/{split}")
            row = {"arm": arm, "split": split, "n_seeds": len(data)}
            for metric in METRICS:
                values = [float(r[metric]) for r in data]
                row[metric + "_mean"] = statistics.mean(values)
                row[metric + "_sd"] = statistics.stdev(values)
            result.append(row)
            print(
                arm, split, *(f"{m} {row[m + '_mean']:.2f} ± {row[m + '_sd']:.2f}" for m in METRICS)
            )
    with (root / "metrics" / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--out", type=Path, default=Path("runs/main"))
    parser.add_argument("--eval-only", action="store_true", help="Use existing checkpoints")
    args = parser.parse_args()
    if not args.eval_only:
        for seed in SEEDS:
            subprocess.run(
                [
                    sys.executable,
                    HERE / "train_k.py",
                    "--seed",
                    str(seed),
                    "--jobs",
                    *(arm + ".pool1" for arm in ARMS),
                    "--epochs",
                    "3",
                    "--minutes",
                    "0",
                    "--out",
                    args.out,
                    "--device",
                    args.device,
                ],
                check=True,
            )
    for arm in ARMS:
        subprocess.run(
            [sys.executable, HERE / "holdout.py", arm, args.out, args.device], check=True
        )
    summarize(args.out)


if __name__ == "__main__":
    main()
