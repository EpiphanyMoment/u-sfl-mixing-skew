"""Synthetic check: does the SO(r) Cayley search recover the unordered nonnegative tuple?"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch as T
from torch.nn import functional as F
import eval_k as ek

T.manual_seed(0)
T.set_num_threads(6)
for r in (2, 4):
    B, Dd = 32, 8192
    # structured nonnegative features: sparse-ish relu of correlated gaussians
    z = T.randn(B, r, Dd)
    x = T.relu(z * 0.8 + 0.2).double()  # (B, r, D) nonnegative
    g = T.Generator().manual_seed(5)
    Q = T.linalg.qr(T.randn(B, r, r, generator=g, dtype=T.float64))[0]
    p = T.einsum("bij,bjd->bid", Q, x).float()  # eigen-projections = Q x
    for restarts, steps in ((1, 150), (1, 250), (2, 250)):
        tic = time.time()
        v, R, l = ek.pos_recover(p, steps=steps, restarts=restarts, seed=1)
        cs = (
            F.cosine_similarity(v.double()[:, :, None, :], x[:, None, :, :], dim=3)
            .abs()
            .max(2)
            .values
        )
        print(
            f"r={r} restarts={restarts} steps={steps}: rec_cos mean={cs.mean():.4f} min={cs.min():.4f} "
            f"frac={float((l / v.pow(2).sum(-1).sum(-1)).mean()):.2e}  {time.time() - tic:.1f}s"
        )
