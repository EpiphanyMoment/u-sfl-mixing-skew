"""Local smoke: one training step of train_k for 5- and 9-stream arms on CPU with random data."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch as T
import torchvision as tv
import core_k
import train_k
import eval_k
from arms import LEGACY, base_arm

core_k.init("cpu")
T.set_num_threads(6)

for k in (3, 5, 9):
    for rotation in (False, True):
        arm = f"ours_rotation_k{k}" if rotation else f"ours_k{k}"
        assert arm in train_k.ARMS
        assert train_k.config(arm, 1) == (True, rotation, "skew", k, None)
        assert (base_arm(arm) in eval_k.ROT_BASE) == rotation
        assert eval_k.dp_side(arm) is None
for previous, current in LEGACY.items():
    assert train_k.config(previous, 1) == train_k.config(current, 1)

rng = np.random.default_rng(0)
labels = rng.integers(0, 10, 50000)
t = rng.permutation(50000)[:36864]
u = rng.permutation(50000)[36864 : 36864 + 4096]
for k in (3, 5, 9):
    parts = next(train_k.long_plan_k(640037, labels, t, u, k))
    ids = np.stack([x for part in parts for chunk in part for _, x in chunk])
    assert ids.shape == (1152, k, 32)
    assert len(np.unique(ids[:, 0])) == 1152 * 32
    print("plan k=%d ok" % k, ids.shape)

T.manual_seed(1)
for arm in ("ours_k5", "ours_rotation_k5", "ours_k9", "ours_rotation_k9"):
    cfg = train_k.config(arm, 1)
    k = cfg[3]
    net = tv.models.resnet18(weights=None)
    net.fc = T.nn.Linear(512, 10)
    net.maxpool.stride = 1
    net = net.eval()
    opt = train_k.optimizer(net)
    x = T.randn(k * 32, 3, 32, 32)
    y = T.randint(0, 10, (32,))

    def fetch(ids, aug=None, x=x, y=y):
        return x, y

    ids = np.vstack([np.arange(32)[None, :]] * k) + 100 * np.arange(k)[:, None]
    gen = T.Generator().manual_seed(7)
    tic = time.time()
    val, payload = train_k.step(net, opt, fetch, ids, 41000000, 640037, "pool1", cfg, gen)
    print(
        arm,
        "k=%d" % k,
        "loss %.3f acc %.2f payload %d bytes  %.1fs"
        % (float(val[0]), float(val[1]), payload, time.time() - tic),
    )
    assert T.isfinite(val).all()
print("TRAIN SMOKE OK")
