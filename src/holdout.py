"""Fixed CIFAR-10 evaluation. Uses the original evaluator; no training on test samples."""

from pathlib import Path
import argparse
import os
import warnings
import json
import csv
import hashlib
import statistics
import platform
import torch
import torchvision
import numpy as np
import eval_k as ev
from core_k import init, data

SEEDS = (640037, 640063, 640117)
METRICS = ["acc", "F2", "B2", "J2", "J3"]
ROOT = Path(__file__).resolve().parent


def testdata(root, device):
    ds = torchvision.datasets.CIFAR10(str(root), train=False, download=False)
    assert len(ds) == 10000
    order = np.random.default_rng(20261230).permutation(10000)
    ids = order[:2048].reshape(2, 1, 32, 32)
    aux = order[2048:6144].reshape(4, 32, 32)
    assert len(set(order[:6144])) == 6144
    idx = np.concatenate(
        [np.concatenate([ids[w], np.roll(aux, w, axis=0)]) for w in range(2)], axis=1
    )
    assert idx.shape == (5, 64, 32)
    X = torch.as_tensor(ds.data, device=device).permute(0, 3, 1, 2).contiguous()
    y = torch.as_tensor(ds.targets, device=device)
    m = torch.tensor([0.4914, 0.4822, 0.4465], device=device)[:, None, None]
    sd = torch.tensor([0.247, 0.2435, 0.2616], device=device)[:, None, None]

    def fetch(ix):
        return (X[torch.as_tensor(ix.ravel(), device=device)].float() / 255 - m) / sd, y[
            torch.as_tensor(ix[0], device=device)
        ]

    return fetch, idx


def dump(p, rows):
    with open(p, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(arm, folder, device, out=None):
    checkpoints = Path(folder)
    folder = Path(out) if out else checkpoints / "metrics" / arm
    folder.mkdir(exist_ok=True, parents=True)
    init(device)
    mixed = arm == "strong5"
    refs = json.loads((ROOT / "reference.json").read_text())[arm]
    results = []
    summary = []
    meta = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "checkpoints": {},
    }
    for split in ("dev", "test"):
        if split == "dev":
            fetch, _, _, _, idx = data(5)
        else:
            fetch, idx = testdata(os.environ.get("SYDATA", ROOT / "data"), device)
            meta["index_sha256"] = hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest()
            np.save(folder / "test_indices.npy", idx)
        for seed in SEEDS:
            pt = checkpoints / f"{seed}_{arm}_pool1.pt"
            if arm == "plain" and not pt.exists():
                pt = checkpoints / f"{seed}_plain.pt"
            net, hist = ev.load_ckpt(pt, seed, arm, expected_arch="resnet18")
            assert hist["epoch"] == 3 and hist["recipe"] == "pool1", hist
            meta["checkpoints"][seed] = hashlib.sha256(pt.read_bytes()).hexdigest()
            rows = []
            for win in (0, 1):
                for mi, donor in ev.SETTINGS if mixed else ev.SETTINGS[:1]:
                    f = ev.window_run if mixed else ev.window_run_plain
                    r = f(net, fetch, idx, seed, arm, mi, donor, win, 0.1, pos=False)
                    row = dict(
                        split=split,
                        arm=arm,
                        seed=seed,
                        win=win,
                        mi=mi if mixed else "",
                        donor=donor if mixed else "",
                    )
                    row.update({m: r[m] for m in METRICS})
                    assert all(0 <= row[m] <= 100 for m in METRICS)
                    rows.append(row)
            results += rows
            avg = {m: statistics.mean(x[m] for x in rows) for m in METRICS}
            ss = dict(split=split, arm=arm, seed=seed, **avg)
            if split == "dev":
                ss.update({"diff_" + k: avg[k] - v for k, v in refs[str(seed)].items()})
            print(ss, flush=True)
            summary.append({**ss, **{"diff_" + m: ss.get("diff_" + m, "") for m in METRICS}})
            dump(folder / "rows.csv", results)
            dump(folder / "means.csv", summary)
            del net
        del fetch
        if split == "dev":
            # Detect configuration errors before opening the official test set.
            # Replicated GPU training can differ across software versions.
            limit = 7 if mixed else 0.3
            if not all(
                abs(r["diff_" + m]) <= limit for r in summary for m in ["acc", "F2", "B2", "J2"]
            ):
                warnings.warn(
                    "Development metrics differ from the reference. Check the configuration and retain all seeds."
                )
    (folder / "evaluation.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["plain", "strong5"])
    parser.add_argument("folder")
    parser.add_argument("device", choices=["cuda", "cpu"])
    parser.add_argument("--out", help="Output directory (defaults to FOLDER/metrics/ARM)")
    run(**vars(parser.parse_args()))
