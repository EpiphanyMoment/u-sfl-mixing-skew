"""Data partitions, split models and baseline mechanisms."""

import os
import hashlib
import numpy as np
import torch as T
import torchvision as tv
from functools import lru_cache
from torch.nn import functional as F
from pathlib import Path
import protocol as p
import protocol_k as pk

D = Path(__file__).resolve().parent


def init(device):
    p.dev = device
    T.set_num_threads(4)
    T.backends.cudnn.benchmark = False
    T.backends.cudnn.deterministic = True
    T.backends.cuda.matmul.allow_tf32 = False
    T.backends.cudnn.allow_tf32 = False


def _svhn_nchw(arr):
    """torchvision SVHN returns (N,3,32,32); accept HWC (N,32,32,3) too and normalise to NCHW."""
    arr = np.asarray(arr)
    if arr.shape[1:] == (32, 32, 3):
        arr = np.transpose(arr, (0, 3, 1, 2))
    assert arr.shape[1:] == (3, 32, 32), arr.shape
    return arr


def _dataset(ds):
    """CIFAR-10 (frozen split, hashes asserted) or SVHN train split (same split sizes)."""
    root = Path(os.environ.get("SYDATA", D / "data"))
    if ds == "cifar10":
        d = tv.datasets.CIFAR10(str(root), train=True, download="SYDATA" not in os.environ)
        labels = np.asarray(d.targets)
        assert (
            hashlib.sha256(labels.astype("<i8").tobytes()).hexdigest()
            == "f5cfe00b0f00968c0cc5ff3b1d2de51b10e33efa277c2986f4e0fa63e58c9f4f"
        )
        pixels = T.as_tensor(d.data).permute(0, 3, 1, 2).contiguous()
        mean = [0.4914, 0.4822, 0.4465]
        std = [0.247, 0.2435, 0.2616]
        n = 50000
    elif ds == "svhn":
        d = tv.datasets.SVHN(str(root), split="train", download="SYDATA" not in os.environ)
        labels = np.asarray(d.labels).astype(np.int64)
        if labels.max() == 10:
            labels = labels % 10  # torchvision SVHN uses 1..10
        assert len(labels) == 73257 and labels.min() == 0 and labels.max() == 9
        pixels = T.as_tensor(_svhn_nchw(d.data)).contiguous()
        mean = [0.4377, 0.4438, 0.4728]
        std = [0.1980, 0.2010, 0.1970]
        n = len(labels)
    else:
        raise ValueError(ds)
    t, u, v, a, _ = np.split(
        np.random.default_rng(400100).permutation(n), [36864, 40960, 43008, 47104]
    )
    if ds == "cifar10":
        assert all(
            hashlib.sha256(i.astype("<i8").tobytes()).hexdigest().startswith(h)
            for i, h in zip(
                (t, u, v, a),
                ("6d5b00644cc0261b", "cbab0b4b2e78c701", "4ebad197b9169d03", "cff1e80924ae4f89"),
            )
        )
    return pixels, labels, mean, std, t, u, v, a


def data(k=3, ds="cifar10"):
    """Development split.  val: (k, 64, 32) = 2 windows x 32 batches x 32 targets.
    k=3 is the frozen val exactly (aux = a.reshape(2,-1)).
    k>3: the 4096-image aux pool a gives k-1 aux streams (1024 each for k=5; 512 each for k=9,
    tiled twice with a cyclic stream shift); window 1 is the window-0 streams shifted by one."""
    pixels, labels, mean, std, t, u, v, a = _dataset(ds)
    pixels = pixels.to(p.dev)
    mean = T.tensor(mean, device=p.dev)[:, None, None]
    std = T.tensor(std, device=p.dev)[:, None, None]

    def fetch(ids, aug=None):
        x = pixels[T.as_tensor(ids.ravel(), device=p.dev)].float() / 255
        if aug is not None:
            rng = np.random.default_rng([*aug, 337])
            params = T.as_tensor(rng.integers([9, 9, 2], size=(len(x), 3)), device=p.dev)
            i = T.arange(32, device=p.dev)
            row = params[:, 0, None] + i
            col = params[:, 1, None] + T.where(params[:, 2, None].bool(), 31 - i, i)
            a_ = F.pad(x, (4,) * 4).permute(0, 2, 3, 1)
            x = (
                a_[T.arange(len(x), device=p.dev)[:, None, None], row[:, :, None], col[:, None, :]]
                .permute(0, 3, 1, 2)
                .contiguous()
            )
        return (x - mean) / std, T.as_tensor(labels[ids[0]], device=p.dev)

    if k == 3:
        val = np.vstack([v, a.reshape(2, -1)]).reshape(3, 64, 32)
    else:
        per = 4096 // (k - 1)  # 1024 (k=5) or 512 (k=9)
        aux = a.reshape(k - 1, per)
        if per >= 1024:
            aux0 = aux[:, :1024]
            aux1 = np.roll(aux, 1, axis=0)[:, :1024]
        else:
            reps = 1024 // per
            aux0 = np.concatenate([np.roll(aux, i, axis=0) for i in range(reps)], 1)
            aux1 = np.concatenate([np.roll(aux, i + reps, axis=0) for i in range(reps)], 1)
        tg = v.reshape(2, 1, 32, 32)
        val = np.concatenate(
            [
                np.concatenate([tg[0], aux0.reshape(k - 1, 32, 32)], 0),
                np.concatenate([tg[1], aux1.reshape(k - 1, 32, 32)], 0),
            ],
            1,
        )  # (k, 64, 32)
    return fetch, labels, t, u, val


def dp_noise(x, sigma, seed, tag):
    """Noise baseline: iid Gaussian noise with std = sigma * RMS(x), deterministic in (seed, tag)."""
    if sigma <= 0:
        return x
    g = T.Generator(device=x.device).manual_seed(int((seed * 1000003 + tag) % (2**63)))
    rms = x.detach().double().pow(2).mean().sqrt().to(x.dtype)
    return x + (sigma * rms) * T.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)


def head(net, x):
    if getattr(net, "_arch", "resnet18") == "vgg11":
        return net.features[:8](x)  # -> (N, 128, 8, 8), same 8192-d cut
    return net.layer2(net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x))))))


def middle(net, x):
    if getattr(net, "_arch", "resnet18") == "vgg11":
        return net.features[8:](x)  # server side: blocks 3-5
    return net.layer3(x)


def tail(net, z):
    if getattr(net, "_arch", "resnet18") == "vgg11":
        return net.classifier(F.adaptive_avg_pool2d(z, 1).flatten(1))  # z = middle output (512,1,1)
    return net.fc(net.avgpool(net.layer4(z)).flatten(1))


def finish_k(net, X, mi, seed, key, rot, gen=None):
    k = X.shape[0]
    q, ctx, R = pk.wire_k(X, mi, seed, key, rot, k, gen)
    Y = middle(net, q.flatten(0, 1)).unflatten(0, (k, 32))
    z = pk.dual_k(Y, ctx)
    return Y, z, ctx, R


def compensate(z, R):
    return p.turn(R.T, z) if R is not None else z


def fingerprint(sd):
    h = hashlib.sha256()
    for v in sd.values():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ---- supplementary baselines (2026-12-29): calibrated noise + label distance correlation ----
DP_Q = 32 / 9216  # per-client sampling rate per step (batch 32 of the client's 9216 targets)
DP_T = 864  # per-client releases per channel: 3 epochs x 288 steps
DP_DELTA = 1e-5
DPC_H = 35.3  # clip threshold for the forward feature (median per-target norm, seed 640037 plain)
DPC_G = (
    0.016  # clip threshold for the returned gradient (median per-target norm, seed 640037 plain)
)
_RDP_ALPHAS = tuple(list(range(2, 65)) + [96, 128, 192, 256, 384, 512])


def dp_clip_noise(x, C, sigma, seed, tag):
    """Gaussian noise baseline: per-target (row) L2 clip to C, then iid N(0, (sigma*C)^2).
    Deterministic in (seed, tag). Rows are targets (dim 0)."""
    if sigma <= 0:
        return x
    flat = x.reshape(x.shape[0], -1)
    nrm = flat.detach().double().norm(dim=1).clamp_min(1e-12)
    scale = (C / nrm).clamp(max=1.0).to(x.dtype)
    y = flat * scale[:, None]
    g = T.Generator(device=x.device).manual_seed(int((seed * 1000003 + tag) % (2**63)))
    y = y + (sigma * C) * T.randn(y.shape, generator=g, device=x.device, dtype=y.dtype)
    return y.reshape(x.shape)


def rdp_sampled_gaussian(q, sigma, alpha):
    """RDP of the q-sampled Gaussian mechanism at integer alpha >= 2 (Mironov et al. 2019)."""
    from math import lgamma, log, exp

    ls = []
    for k in range(alpha + 1):
        if k < alpha and q >= 1.0:
            continue
        v = (
            lgamma(alpha + 1)
            - lgamma(k + 1)
            - lgamma(alpha - k + 1)
            + ((alpha - k) * log(1 - q) if k < alpha else 0.0)
            + (k * log(q) if k else 0.0)
            + k * (k - 1) / (2 * sigma * sigma)
        )
        ls.append(v)
    m = max(ls)
    return (m + log(sum(exp(v - m) for v in ls))) / (alpha - 1)


def dp_eps_from_sigma(q, sigma, T, delta, alphas=_RDP_ALPHAS):
    """(eps, delta)-DP upper bound after T compositions of the q-sampled Gaussian mechanism."""
    from math import log

    return min(T * rdp_sampled_gaussian(q, sigma, a) + log(1.0 / delta) / (a - 1) for a in alphas)


def dp_sigma(eps, delta=DP_DELTA, q=DP_Q, T=DP_T):
    """Smallest sigma with dp_eps_from_sigma(q, sigma, T, delta) <= eps (bisection on log sigma)."""
    return _dp_sigma_cached(float(eps), delta, q, T)


@lru_cache(maxsize=None)
def _dp_sigma_cached(eps, delta, q, T):
    lo, hi = 1e-3, 1e4
    if dp_eps_from_sigma(q, hi, T, delta) > eps:
        return hi
    for _ in range(80):
        mid = (lo * hi) ** 0.5
        if dp_eps_from_sigma(q, mid, T, delta) <= eps:
            hi = mid
        else:
            lo = mid
    return hi


def dcor(x, y, eps=1e-12):
    """Distance correlation between the rows of x (n, d) and y (n, m); differentiable."""
    A = T.cdist(x, x)
    B = T.cdist(y, y)
    A = A - A.mean(0, keepdim=True) - A.mean(1, keepdim=True) + A.mean()
    B = B - B.mean(0, keepdim=True) - B.mean(1, keepdim=True) + B.mean()
    cov = (A * B).mean()
    va = (A * A).mean()
    vb = (B * B).mean()
    return T.sqrt(cov.clamp_min(0) / (T.sqrt(va * vb) + eps))


# ---- Marvell baseline (Li et al., arXiv:2102.08504) : class-conditional gradient perturbation ----
def _marvell_golden(f, lo, hi, it=30):
    if hi <= lo:
        return lo
    gr = (5**0.5 - 1) / 2
    c = hi - gr * (hi - lo)
    e = lo + gr * (hi - lo)
    fc, fe = f(c), f(e)
    for _ in range(it):
        if fc < fe:
            hi, e, fe = e, c, fc
            c = hi - gr * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, e, fe
            e = lo + gr * (hi - lo)
            fe = f(e)
    return 0.5 * (lo + hi)


def marvell_solve(p, v, u, D, s, d, sweeps=4, it=30):
    """Solve the 4-scalar Marvell program (arXiv:2102.08504, Theorem 2) by pairwise SMO-style
    line searches on the budget simplex; returns (lam1_pos, lam2_pos, lam1_neg, lam2_neg)."""
    P = s * D
    if P <= 0:
        return 0.0, 0.0, 0.0, 0.0
    w = (p, p * (d - 1), 1 - p, (1 - p) * (d - 1))

    def xof(z):
        return tuple(P * z[k] / w[k] for k in range(4))

    def F4(a1, b1, a0, b0):
        return (
            (d - 1) * (b0 + u) / (b1 + v)
            + (d - 1) * (b1 + v) / (b0 + u)
            + (a0 + u + D) / (a1 + v)
            + (a1 + v + D) / (a0 + u)
        )

    def Fz(z):
        return F4(*xof(z))

    z = [0.25, 0.25, 0.25, 0.25]
    pairs = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
    for _ in range(sweeps):
        for i, j in pairs:
            lo, hi = -z[i], z[j]
            if i == 1 and j == 0:
                hi = min(hi, ((d - 1) * z[0] - z[1]) / d)
            if i == 0 and j == 1:
                lo = max(lo, (z[1] - (d - 1) * z[0]) / d)
            if i == 3 and j == 2:
                hi = min(hi, ((d - 1) * z[2] - z[3]) / d)
            if i == 2 and j == 3:
                lo = max(lo, (z[3] - (d - 1) * z[2]) / d)
            if hi <= lo:
                continue

            def f(t):
                zz = list(z)
                zz[i] += t
                zz[j] -= t
                return Fz(zz)

            t = _marvell_golden(f, lo, hi, it)
            if f(t) < f(0.0):
                z[i] += t
                z[j] -= t
            z = [max(q, 0.0) for q in z]
            ssum = sum(z)
            z = [q / ssum for q in z]
    return xof(z)


def marvell_noise(g, y, s, gen=None):
    """Marvell class-conditional gradient perturbation, one-vs-rest per class.
    g: (B, d) per-target gradients; y: (B,) labels; s: knob with budget P = s*||Δg||^2.
    Rows of class c receive N(0, Sigma_c) with Sigma_c the positive-class optimum of the
    binary (c vs rest) problem: ((lam1-lam2)/||Δg||^2) Δg Δg^T + lam2 I."""
    if s <= 0:
        return g
    B, d = g.shape
    gd = g.double()
    out = gd.clone()
    yn = y.detach().cpu().numpy()
    for c in np.unique(yn):
        pos = T.as_tensor(yn == c, device=g.device)
        n1 = int(pos.sum())
        n0 = B - n1
        if n1 < 1 or n0 < 1:
            continue
        g1 = gd[pos]
        g0 = gd[~pos]
        m1 = g1.mean(0)
        m0 = g0.mean(0)
        delta = m1 - m0
        D = float(delta.pow(2).sum())
        if D <= 0:
            continue
        v = float((g1 - m1).pow(2).sum(1).mean() / d)
        u = float((g0 - m0).pow(2).sum(1).mean() / d)
        a1, b1, a0, b0 = marvell_solve(n1 / B, v, u, D, s, d)
        k1 = max(a1 - b1, 0.0)
        k2 = max(b1, 0.0)
        z = T.randn(n1, generator=gen, device=g.device, dtype=T.float64)
        eps = T.randn(n1, d, generator=gen, device=g.device, dtype=T.float64)
        dirn = delta / delta.norm()
        out[pos] += (k1**0.5) * z[:, None] * dirn[None, :] + (k2**0.5) * eps
    return out.to(g.dtype)
